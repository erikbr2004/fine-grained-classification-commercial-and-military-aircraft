"""Construcao dos modelos e ficha do checkpoint pre-treinado.

- kind=timm: qualquer arquitetura do timm com pesos pre-treinados; a cabeca e substituida por uma camada de
  saida com 77 classes (num_classes) e toda a rede passa por fine-tuning.
- kind=ultralytics_yolo / frozen_linear: modelos da fase exploratoria (YOLO26-cls e baseline congelado),
  mantidos para reproduzir os experimentos antigos.
"""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import torch
from torch import nn

from .config import resolve_path

log = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- ficha do checkpoint
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_card(model: nn.Module, mcfg: dict) -> dict:
    """Origem, versao, licenca, resolucao/normalizacao esperadas e hash do arquivo de pesos usado."""
    pc = getattr(model, "pretrained_cfg", {}) or {}
    card = {"timm_name": mcfg.get("timm_name"), "pretrained": bool(mcfg.get("pretrained", True)),
            "architecture": pc.get("architecture"), "tag": pc.get("tag"), "hf_hub_id": pc.get("hf_hub_id"),
            "license": pc.get("license"), "input_size": pc.get("input_size"),
            "test_input_size": pc.get("test_input_size"), "crop_pct": pc.get("crop_pct"),
            "interpolation": pc.get("interpolation"), "mean": pc.get("mean"), "std": pc.get("std"),
            "num_classes_original": pc.get("num_classes"), "global_pool": mcfg.get("global_pool"),
            "drop_path_rate": mcfg.get("drop_path_rate")}
    if card["pretrained"] and pc.get("hf_hub_id"):
        try:
            from huggingface_hub import try_to_load_from_cache
            for fname in ("model.safetensors", "pytorch_model.bin", "open_clip_pytorch_model.bin"):
                p = try_to_load_from_cache(pc["hf_hub_id"], fname)
                if isinstance(p, str) and Path(p).exists():
                    p = Path(p)
                    card.update({"weights_file": str(p), "weights_sha256": _sha256(p),
                                 "weights_bytes": p.stat().st_size,
                                 "hf_revision": p.parent.name if p.parent.parent.name == "snapshots" else None})
                    break
        except Exception as e:  # noqa: BLE001 - a ficha nao pode impedir o treino
            card["weights_lookup_error"] = f"{type(e).__name__}: {e}"
    return card


# ----------------------------------------------------------------------------- timm (protocolo)
def build_timm(name: str, cfg: dict, n_classes: int):
    import timm
    mcfg = cfg["models"][name]
    kwargs = {}
    if mcfg.get("drop_path_rate") is not None:
        kwargs["drop_path_rate"] = float(mcfg["drop_path_rate"])
    if mcfg.get("global_pool"):
        kwargs["global_pool"] = mcfg["global_pool"]
    pretrained = bool(mcfg.get("pretrained", True))
    model = timm.create_model(mcfg["timm_name"], pretrained=pretrained, num_classes=n_classes, **kwargs)
    pc = model.pretrained_cfg
    card = checkpoint_card(model, mcfg)
    info = {"source": f"timm.create_model('{mcfg['timm_name']}', pretrained={pretrained}, "
                      f"num_classes={n_classes}, {kwargs})",
            "mean": tuple(pc.get("mean", IMAGENET_MEAN)), "std": tuple(pc.get("std", IMAGENET_STD)),
            "pretraining": f"{pc.get('tag', '')} / {pc.get('hf_hub_id', '')}", "card": card}
    return model, info


# ----------------------------------------------------------------------------- legado (fase exploratoria)
class YoloClsWrapper(nn.Module):
    """Envolve o ClassificationModel da Ultralytics para devolver sempre logits (o cabecalho `Classify`
    devolve logits em treino e (softmax, logits) em avaliacao)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(x)
        if isinstance(out, (tuple, list)):
            out = out[1]
        return out


def build_yolo(name: str, cfg: dict, n_classes: int):
    os.environ.setdefault("YOLO_VERBOSE", "False")
    from ultralytics import YOLO
    from ultralytics.data.augment import DEFAULT_MEAN, DEFAULT_STD
    from ultralytics.nn.tasks import ClassificationModel

    wdir = resolve_path(cfg, "weights_dir")
    wdir.mkdir(parents=True, exist_ok=True)
    wname = cfg["models"][name]["weights"]
    wpath = Path(wname) if Path(wname).is_absolute() else wdir / wname
    yolo = YOLO(str(wpath))  # baixa os pesos oficiais para weights/ se ausentes
    net = yolo.model
    if not isinstance(net, ClassificationModel):
        raise TypeError(f"{wname} nao e um modelo de classificacao Ultralytics ({type(net)})")
    ClassificationModel.reshape_outputs(net, n_classes)
    net.float()
    for p in net.parameters():
        p.requires_grad_(True)
    info = {"source": f"ultralytics YOLO('{wpath.name}') -> ClassificationModel, cabecalho redimensionado "
                      f"para {n_classes} classes via ClassificationModel.reshape_outputs",
            "weights_file": str(wpath), "mean": tuple(DEFAULT_MEAN), "std": tuple(DEFAULT_STD),
            "pretraining": "ImageNet-1k (pesos oficiais Ultralytics)",
            "card": {"weights_file": str(wpath), "weights_sha256": _sha256(wpath) if wpath.exists() else None}}
    return YoloClsWrapper(net), info


def build_frozen_backbone(cfg: dict, name: str = "baseline_linear"):
    import timm
    bname = cfg["models"][name]["backbone"]
    model = timm.create_model(bname, pretrained=True, num_classes=0)  # num_classes=0 -> embeddings
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pc = model.pretrained_cfg
    info = {"source": f"timm.create_model('{bname}', pretrained=True, num_classes=0) congelado",
            "mean": tuple(pc.get("mean", IMAGENET_MEAN)), "std": tuple(pc.get("std", IMAGENET_STD)),
            "embedding_dim": int(model.num_features), "pretraining": str(pc.get("hf_hub_id", ""))}
    return model, info


# ----------------------------------------------------------------------------- despacho
def build_model(name: str, cfg: dict, n_classes: int):
    kind = cfg["models"][name]["kind"]
    if kind == "timm":
        return build_timm(name, cfg, n_classes)
    if kind == "ultralytics_yolo":
        return build_yolo(name, cfg, n_classes)
    raise ValueError(f"{name}: kind={kind} nao e construido por build_model")


def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"params_total": int(total), "params_trainable": int(trainable)}


def state_dict_mb(model: nn.Module) -> float:
    return sum(t.numel() * t.element_size() for t in model.state_dict().values()) / 1024**2


def load_weights(model: nn.Module, ckpt: Path) -> None:
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
