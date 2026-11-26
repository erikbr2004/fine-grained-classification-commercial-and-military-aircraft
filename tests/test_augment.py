"""Pre-processamento e augmentation: DA0 deterministico, presets DA1-DA5, letterbox, Random Erasing do timm (DA4)
e MixUp/CutMix."""
import math
import random

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms as T

from aircmp.config import PROJECT_ROOT, deep_merge, load_config
from aircmp.datasets import Degrade, Letterbox, build_transforms
from aircmp.train import mix_batch

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EXP = PROJECT_ROOT / "experiments"
SEL = ["protocol.selected_model=convnext_tiny", "models.convnext_tiny.lr=0.0001"]


def _wide_image(w=400, h=100):
    """Faixa larga com pontas coloridas: permite ver se o nariz/cauda foram cortados."""
    a = np.full((h, w, 3), 128, np.uint8)
    a[:, :20] = (255, 0, 0)
    a[:, -20:] = (0, 0, 255)
    return Image.fromarray(a)


def test_da0_training_pipeline_equals_evaluation_pipeline():
    cfg = load_config()
    im = _wide_image()
    for seed in range(3):
        torch.manual_seed(seed)
        assert torch.equal(build_transforms(cfg, MEAN, STD, train=True)(im),
                           build_transforms(cfg, MEAN, STD, train=False)(im))


def test_letterbox_keeps_whole_aircraft():
    out = Letterbox(224, (0, 0, 0))(_wide_image())
    a = np.asarray(out)
    assert out.size == (224, 224)
    assert a[112, 0, 0] > 200 and a[112, -1, 2] > 200       # nariz e cauda nas bordas
    assert a[0].max() == 0 and a[-1].max() == 0              # preenchimento em cima e embaixo


def test_da1_moves_and_zooms_but_never_crops():
    cfg = load_config(EXP / "fase2_DA1.yaml", overrides=SEL + ["augment.rotation_deg=0", "augment.hflip=0"])
    tf = build_transforms(cfg, (0, 0, 0), (1, 1, 1), train=True)
    outs = []
    for seed in range(20):
        torch.manual_seed(seed)
        x = tf(_wide_image()).numpy()
        assert (x[0] > 0.8).any() and (x[2] > 0.8).any()    # as duas pontas sempre visiveis
        outs.append(x)
    assert any(not np.array_equal(outs[0], o) for o in outs[1:])   # ha variacao aleatoria


@pytest.mark.parametrize("name", ["fase2_DA1.yaml", "fase2_DA2.yaml", "fase2_DA3.yaml"])
def test_presets_are_random_and_keep_shape(name):
    cfg = load_config(EXP / name, overrides=SEL)
    tf = build_transforms(cfg, MEAN, STD, train=True)
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (150, 600, 3), dtype=np.uint8))
    xs = []
    for seed in range(6):
        torch.manual_seed(seed)
        xs.append(tf(im))
    assert all(x.shape == (3, 224, 224) for x in xs)
    assert any(not torch.equal(xs[0], x) for x in xs[1:])


def test_random_erasing_uses_configured_area():
    cfg = load_config(overrides=["augment.random_erasing=1.0", "augment.random_erasing_scale=[0.1, 0.1]"])
    tf = build_transforms(cfg, (0, 0, 0), (1, 1, 1), train=True)
    im = Image.fromarray(np.full((224, 224, 3), 255, np.uint8))
    torch.manual_seed(0)
    x = tf(im)
    changed = (x != 1.0).any(dim=0).float().mean().item()
    assert 0.07 < changed < 0.13


# ----------------------------------------------------------------------------- DA4: Random Erasing do timm
def _da4_cfg(extra=None):
    return load_config(EXP / "fase2_DA4.yaml", overrides=SEL + (extra or []))


def _white():
    return Image.fromarray(np.full((224, 224, 3), 255, np.uint8))


def _seeded(tf, im, seed):
    """O timm sorteia com o modulo random (e o ruido com o torch); o DataLoader semeia os dois em cada worker."""
    random.seed(seed)
    torch.manual_seed(seed)
    return tf(im)


def test_da4_uses_timm_random_erasing_with_the_preset_values():
    tf = build_transforms(_da4_cfg(), MEAN, STD, train=True)
    re = tf.transforms[-1]
    assert type(re).__module__.startswith("timm") and isinstance(tf.transforms[-2], T.Normalize)  # apos normalizar
    assert not any(isinstance(t, T.RandomErasing) for t in tf.transforms)   # o Random Erasing do DA3 fica fora
    assert re.probability == 0.25 and re.per_pixel and not re.rand_color   # ruido N(0, 1) por pixel
    assert (re.min_area, re.max_area) == (0.02, 0.33) and (re.min_count, re.max_count) == (1, 3)
    assert re.log_aspect_ratio == pytest.approx((math.log(0.3), math.log(3.3)))
    assert re.device == "cpu" and re.num_splits == 0                        # roda nos workers (CPU)


def test_da4_erases_about_a_quarter_of_the_images_and_is_reproducible():
    tf = build_transforms(_da4_cfg(), (0, 0, 0), (1, 1, 1), train=True)
    hits = sum(bool((_seeded(tf, _white(), s) != 1.0).any()) for s in range(400))
    assert 0.18 < hits / 400 < 0.32
    tf1 = build_transforms(_da4_cfg(["augment.random_erasing_timm.probability=1.0"]), MEAN, STD, train=True)
    im = _wide_image()
    assert torch.equal(_seeded(tf1, im, 3), _seeded(tf1, im, 3))
    assert not torch.equal(_seeded(tf1, im, 3), _seeded(tf1, im, 4))


def _fill_ratio(mask: torch.Tensor) -> float:
    """Area apagada / area da caixa que envolve tudo o que foi apagado (1,0 = um unico retangulo cheio)."""
    ys, xs = torch.nonzero(mask, as_tuple=True)
    return mask.sum().item() / float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))


@pytest.mark.parametrize("count", [1, 3])
def test_timm_random_erasing_splits_the_area_among_blocks(count):
    """Area total fixa em 12%: com 1 bloco, um retangulo cheio; com 3, blocos espalhados que somam ~12%
    (a sobreposicao entre eles so reduz a area)."""
    over = [f"augment.random_erasing_timm.{k}={v}" for k, v in
            (("probability", 1.0), ("min_area", 0.12), ("max_area", 0.12), ("min_count", count), ("max_count", count))]
    tf = build_transforms(_da4_cfg(over), (0, 0, 0), (1, 1, 1), train=True)
    masks = [(_seeded(tf, _white(), s) != 1.0).any(dim=0) for s in range(20)]
    fracs = [m.float().mean().item() for m in masks]
    assert max(fracs) < 0.125 and np.mean(fracs) > 0.10
    fills = [_fill_ratio(m) for m in masks]
    if count == 1:
        assert all(f == 1.0 for f in fills)
    else:
        assert np.mean([f < 0.95 for f in fills]) > 0.8


def test_crop_mode_of_exploratory_phase_is_unchanged():
    cfg = deep_merge(load_config(), {"geometry": {"mode": "crop"}, "eval_crop_pct": 0.875})
    size = cfg["image_size"]
    old = T.Compose([T.Resize(int(math.floor(size / 0.875)), interpolation=T.InterpolationMode.BICUBIC),
                     T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])
    im = _wide_image()
    assert torch.equal(build_transforms(cfg, MEAN, STD, train=False)(im), old(im))


def test_degradation_runs_and_keeps_size():
    torch.manual_seed(0)
    d = Degrade({"downscale_p": 1.0, "downscale_min_side": [32, 40], "blur_p": 1.0, "blur_sigma": [1, 1],
                 "jpeg_p": 1.0, "jpeg_quality": [30, 30]})
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (300, 500, 3), dtype=np.uint8))
    out = d(im)
    assert out.size == im.size
    diff = lambda x: np.abs(np.diff(np.asarray(x, dtype=float), axis=1)).mean()  # noqa: E731
    assert diff(out) < 0.3 * diff(im)


def test_mix_batch_off_mixup_cutmix():
    x = torch.randn(8, 3, 32, 32)
    y = torch.arange(8)
    g = lambda: torch.Generator().manual_seed(1)  # noqa: E731
    xo, ya, yb, lam = mix_batch(x, y, {"mixup_alpha": 0, "cutmix_alpha": 0}, g())
    assert lam == 1.0 and xo is x
    xm, ya, yb, lam = mix_batch(x, y, {"mixup_alpha": 0.2, "cutmix_alpha": 0}, g())
    assert 0 <= lam <= 1 and torch.allclose(xm, lam * x + (1 - lam) * x[[int(i) for i in yb]])
    xc, ya, yb, lam = mix_batch(x, y, {"mixup_alpha": 0, "cutmix_alpha": 1.0}, g())
    changed = (xc != x).any(dim=1)[0].float().mean().item()
    if (yb[0] != ya[0]).item():
        assert abs((1 - lam) - changed) < 1e-6
    xr, *_ = mix_batch(x, y, {"mixup_alpha": 0, "cutmix_alpha": 1.0}, g())
    assert torch.equal(xc, xr)
