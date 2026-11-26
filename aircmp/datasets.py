"""Dataset baseado em manifests (le as imagens originais in-place), transformacoes e balanceamento."""
from __future__ import annotations

import io
import math
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile, ImageFilter
from timm.data.random_erasing import RandomErasing as TimmRandomErasing
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from .gbgm import GBGMask

ImageFile.LOAD_TRUNCATED_IMAGES = False


def load_rgb(path: str, target: int) -> Image.Image:
    """Abre a imagem original (somente leitura). `draft` acelera a decodificacao de JPEGs grandes
    reduzindo-os por fator 2^k na propria DCT, sem ficar abaixo de 2x o tamanho alvo."""
    im = Image.open(path)
    if im.format == "JPEG":
        im.draft("RGB", (target * 2, target * 2))
    if im.mode in ("P", "LA") or (im.mode == "RGBA"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert("RGB")


class ManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform, image_size: int):
        self.paths = df["path"].tolist()
        self.labels = df["class_idx"].astype(int).tolist()
        self.transform = transform
        self.image_size = image_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = load_rgb(self.paths[i], self.image_size)
        return self.transform(img), self.labels[i], i


# ----------------------------------------------------------------------------- transformacoes opcionais
# Todas usam o gerador do torch (semeado por worker), para serem reprodutiveis como as do torchvision.
def _uniform(lo: float, hi: float) -> float:
    return float(torch.empty(1).uniform_(float(lo), float(hi)))


def _chance(p: float) -> bool:
    return p > 0 and float(torch.rand(1)) < p


def pad_fill_color(cfg: dict, mean) -> tuple[int, int, int]:
    fill = (cfg.get("geometry") or {}).get("pad_fill", "mean")
    if fill == "black":
        return (0, 0, 0)
    if fill == "white":
        return (255, 255, 255)
    return tuple(int(round(255 * m)) for m in mean)  # "mean": vira ~0 apos a normalizacao


class Letterbox:
    """Redimensiona o LADO MAIOR para `size` (mantendo a proporcao) e preenche ate um quadrado size x size.
    Nada da imagem e cortado. Com `scale` (treino), o lado maior vira size*u, u ~ U(scale), e a imagem
    e colocada numa posicao aleatoria do quadrado (zoom/translacao sem cortar a aeronave)."""

    def __init__(self, size: int, fill, scale=None):
        self.size, self.fill, self.scale = int(size), tuple(fill), scale

    def __call__(self, im: Image.Image) -> Image.Image:
        target = self.size if self.scale is None else max(8, round(self.size * _uniform(*self.scale)))
        r = target / max(im.size)
        w, h = max(1, round(im.width * r)), max(1, round(im.height * r))
        im = im.resize((w, h), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        if self.scale is None:
            x, y = (self.size - w) // 2, (self.size - h) // 2
        else:
            x = min(int(_uniform(0, self.size - w + 1)), self.size - w)
            y = min(int(_uniform(0, self.size - h + 1)), self.size - h)
        canvas.paste(im, (x, y))
        return canvas


class Degrade:
    """Simula fotos de baixa qualidade a partir das boas: reduz a resolucao (pixelizacao), desfoca e
    comprime em JPEG, cada um com sua probabilidade. So no treino."""

    def __init__(self, d: dict):
        self.d = d

    def __call__(self, im: Image.Image) -> Image.Image:
        d = self.d
        lo, hi = d.get("downscale_min_side", [32, 112])
        if _chance(d.get("downscale_p", 0)) and min(im.size) > lo:
            target = _uniform(lo, min(hi, min(im.size)))
            r = target / min(im.size)
            small = im.resize((max(1, round(im.width * r)), max(1, round(im.height * r))), Image.Resampling.BILINEAR)
            im = small.resize(im.size, Image.Resampling.BILINEAR)
        if _chance(d.get("blur_p", 0)):
            im = im.filter(ImageFilter.GaussianBlur(radius=_uniform(*d.get("blur_sigma", [0.5, 1.5]))))
        if _chance(d.get("jpeg_p", 0)):
            buf = io.BytesIO()
            q = int(_uniform(*d.get("jpeg_quality", [30, 75])))
            im.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
        return im


def timm_random_erasing(c: dict) -> TimmRandomErasing:
    """Random Erasing do timm (DA4): 1 a `max_count` retangulos por imagem; a area sorteada para cada um e
    dividida pelo numero de retangulos, entao a area total apagada segue a mesma faixa de um retangulo so.
    Aplicado ao tensor ja normalizado (mode 'pixel' = ruido N(0, 1) por pixel, como o value="random" do
    torchvision no DA3). Roda nos workers do DataLoader -> device cpu (o padrao do timm e cuda)."""
    min_count = int(c.get("min_count", 1))
    return TimmRandomErasing(probability=float(c["probability"]), min_area=float(c.get("min_area", 0.02)),
                             max_area=float(c.get("max_area", 0.33)), min_aspect=float(c.get("min_aspect", 0.3)),
                             max_aspect=None if c.get("max_aspect") is None else float(c["max_aspect"]),
                             mode=str(c.get("mode", "pixel")), min_count=min_count,
                             max_count=int(c.get("max_count", min_count)), num_splits=0, device="cpu")


def build_transforms(cfg: dict, mean, std, train: bool):
    """Pipeline de entrada. Avaliacao (validacao/teste) e sempre deterministico.

    Treino = [degradacao] -> [GBGM (DA5), so na foto] -> geometria -> [flip] -> [rotacao] -> [fotometrico]
             -> [auto_augment] -> tensor/normalizacao -> [Random Erasing do torchvision (DA3)]
             -> [Random Erasing do timm (DA4)]. Com tudo desligado (DA0) e com letterbox sem `train_scale`,
             o treino usa exatamente o mesmo pipeline da avaliacao.
    """
    size = int(cfg["image_size"])
    norm = T.Normalize(mean=list(mean), std=list(std))
    geo = cfg.get("geometry") or {}
    letterbox = geo.get("mode", "crop") == "letterbox"
    fill = pad_fill_color(cfg, mean)
    if not train:
        if letterbox:  # eval_crop_pct nao se aplica: a imagem inteira e mantida
            return T.Compose([Letterbox(size, fill), T.ToTensor(), norm])
        resize = int(math.floor(size / float(cfg["eval_crop_pct"])))
        return T.Compose([T.Resize(resize, interpolation=T.InterpolationMode.BICUBIC),
                          T.CenterCrop(size), T.ToTensor(), norm])
    a = cfg["augment"]
    ops = []
    deg = a.get("degradation") or {}
    if deg.get("enabled"):
        ops.append(Degrade(deg))
    gb = a.get("gbgm") or {}
    if float(gb.get("probability") or 0) > 0:   # antes do letterbox: so a foto, nunca o preenchimento
        ops.append(GBGMask(size, fill, **gb))
    if letterbox:
        scale = geo.get("train_scale", [0.6, 1.0])   # null -> letterbox centralizado (deterministico)
        ops.append(Letterbox(size, fill, scale=tuple(scale) if scale else None))
    else:   # modo crop (fase exploratoria)
        ops.append(T.RandomResizedCrop(size, scale=tuple(a["random_resized_crop_scale"]),
                                       ratio=tuple(a["random_resized_crop_ratio"]),
                                       interpolation=T.InterpolationMode.BICUBIC))
    if a.get("hflip", 0) > 0:
        ops.append(T.RandomHorizontalFlip(a["hflip"]))
    if a.get("rotation_deg", 0) > 0:
        ops.append(T.RandomRotation(a["rotation_deg"], interpolation=T.InterpolationMode.BILINEAR,
                                    fill=list(fill) if letterbox else 0))
    photometric = {k: float(a.get(k) or 0) for k in ("brightness", "contrast", "saturation", "hue")}
    if any(v > 0 for v in photometric.values()):
        ops.append(T.ColorJitter(**photometric))
    cj = a.get("color_jitter", 0)   # forma combinada da fase exploratoria
    if cj > 0:
        ops.append(T.ColorJitter(brightness=cj, contrast=cj, saturation=cj))
    auto = a.get("auto_augment", "none") or "none"
    if auto == "trivialaugment":
        ops.append(T.TrivialAugmentWide(interpolation=T.InterpolationMode.BILINEAR, fill=list(fill)))
    elif auto == "randaugment":
        ra = a.get("randaugment") or {}
        ops.append(T.RandAugment(num_ops=int(ra.get("num_ops", 2)), magnitude=int(ra.get("magnitude", 9)),
                                 interpolation=T.InterpolationMode.BILINEAR, fill=list(fill)))
    elif auto != "none":
        raise ValueError(f"augment.auto_augment invalido: {auto}")
    ops += [T.ToTensor(), norm]
    if a.get("random_erasing", 0) > 0:
        ops.append(T.RandomErasing(p=a["random_erasing"], scale=tuple(a.get("random_erasing_scale", (0.02, 0.33))),
                                   ratio=tuple(a.get("random_erasing_ratio", (0.3, 3.3))), value="random"))
    ret = a.get("random_erasing_timm") or {}
    if float(ret.get("probability") or 0) > 0:
        ops.append(timm_random_erasing(ret))
    return T.Compose(ops)


# ----------------------------------------------------------------------------- balanceamento
def class_weight_vector(train_labels: np.ndarray, n_classes: int, power: float) -> np.ndarray:
    """Peso por classe = (1/n_c)^power normalizado para media 1 sobre as amostras de treino."""
    counts = np.bincount(train_labels, minlength=n_classes).astype(float)
    if (counts == 0).any():
        raise ValueError("Classe sem exemplos de treino nesta rodada")
    w = (1.0 / counts) ** power
    w = w / (w[train_labels].mean())
    return w


def make_train_sampler(train_labels: np.ndarray, n_classes: int, cfg: dict, seed: int):
    b = cfg["balancing"]
    if b["strategy"] not in ("weighted_sampler", "both"):
        return None
    w = class_weight_vector(train_labels, n_classes, float(b["power"]))
    sample_w = torch.as_tensor(w[train_labels], dtype=torch.double)
    g = torch.Generator()
    g.manual_seed(seed)
    n = b.get("sampler_num_samples") or len(train_labels)
    return WeightedRandomSampler(sample_w, num_samples=int(n), replacement=bool(b["sampler_replacement"]),
                                 generator=g)


# ----------------------------------------------------------------------------- loaders
def seed_worker(worker_id: int):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, batch_size: int, cfg: dict, shuffle: bool = False, sampler=None, seed: int = 0,
                drop_last: bool = False) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    nw = int(cfg["num_workers"])
    return DataLoader(ds, batch_size=batch_size, shuffle=(shuffle and sampler is None), sampler=sampler,
                      num_workers=nw, pin_memory=bool(cfg["pin_memory"]) and torch.cuda.is_available(),
                      worker_init_fn=seed_worker, generator=g, drop_last=drop_last,
                      persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None)
