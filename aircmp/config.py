"""Carregamento, heranca (`extends`), presets de augmentation, validacao e hash da configuracao."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_MODES = ("holdout", "cv")
MODEL_KINDS = ("timm", "ultralytics_yolo", "frozen_linear")
LOSS_TYPES = ("ce", "weighted_ce", "focal")
TEST_POLICIES = ("sealed", "open")


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_value(raw: str) -> Any:
    return yaml.safe_load(raw)


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Aplica overrides no formato chave.aninhada=valor (valor interpretado como YAML)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override invalido (use chave=valor): {item}")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(raw)
    return cfg


def _read_chain(path: Path, seen: tuple = ()) -> tuple[dict, Path]:
    """Le um YAML resolvendo `extends` (caminho relativo ao proprio arquivo).

    Retorna (config mesclada, pasta do arquivo-raiz da cadeia). Os caminhos de `paths` sao resolvidos a
    partir da pasta do arquivo-raiz (o config.yaml do projeto), nao da pasta do experimento.
    """
    path = path.resolve()
    if path in seen:
        raise ValueError(f"`extends` circular: {' -> '.join(str(p) for p in seen + (path,))}")
    with open(path, encoding="utf-8-sig") as f:   # -sig: aceita arquivos salvos com BOM (Bloco de Notas)
        data = yaml.safe_load(f) or {}
    parent = data.pop("extends", None)
    if not parent:
        return data, path.parent
    base, root = _read_chain((path.parent / parent), seen + (path,))
    return deep_merge(base, data), root


def apply_presets(cfg: dict, names: list[str]) -> dict:
    """Aplica, em ordem, os presets de augmentation (DA1..DA5) definidos em `augment_preset_library`."""
    lib = cfg.get("augment_preset_library") or {}
    unknown = [n for n in names if n not in lib]
    if unknown:
        raise ValueError(f"Preset de augmentation desconhecido: {unknown} (disponiveis: {sorted(lib)}). "
                         "Se o YAML contem PREENCHER_..., substitua pelos presets escolhidos na analise.")
    for n in names:
        cfg = deep_merge(cfg, lib[n])
    return cfg


def _infer_kind(name: str, mcfg: dict) -> str:
    if mcfg.get("kind"):
        return mcfg["kind"]
    if name == "baseline_linear" or "backbone" in mcfg:
        return "frozen_linear"
    if name.startswith("yolo") or "weights" in mcfg:
        return "ultralytics_yolo"
    return "timm"


def _apply_defaults(cfg: dict) -> dict:
    """Preenche chaves ausentes. Configs da fase exploratoria (sem `split`) continuam carregando, com o
    comportamento antigo: validacao cruzada, teste visivel e perda derivada de `balancing`."""
    legacy = "split" not in cfg
    cfg.setdefault("split", {"mode": "cv"} if legacy else {"mode": "holdout"})
    cfg["split"].setdefault("mode", "holdout")
    cfg["split"].setdefault("ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    cfg["split"].setdefault("seed", 42)
    cfg.setdefault("cv", {})
    cfg["cv"].setdefault("n_folds", 7)
    cfg["cv"].setdefault("seed", 42)
    cfg["cv"].setdefault("rounds", list(range(int(cfg["cv"]["n_folds"]))))
    cfg["cv"].setdefault("stop_after_fold", None)
    cfg.setdefault("geometry", {"mode": "crop"})
    cfg.setdefault("augment", {})
    cfg.setdefault("augment_presets", [])
    cfg.setdefault("augment_preset_library", {})
    cfg.setdefault("balancing", {"strategy": "none", "power": 0.5, "sampler_num_samples": None,
                                 "sampler_replacement": True})
    if "loss" not in cfg:
        b = cfg["balancing"]
        cfg["loss"] = {"type": "weighted_ce" if b.get("strategy") in ("class_weights", "both") else "ce",
                       "label_smoothing": float(cfg.get("train", {}).get("label_smoothing", 0.0)),
                       "class_weight_power": float(b.get("power", 1.0))}
    cfg["loss"].setdefault("label_smoothing", 0.0)
    cfg["loss"].setdefault("class_weight_power", 1.0)
    cfg["loss"].setdefault("focal_gamma", 2.0)
    cfg["loss"].setdefault("focal_alpha", None)
    cfg.setdefault("evaluation", {})
    cfg["evaluation"].setdefault("test_policy", "open" if legacy else "sealed")
    cfg.setdefault("protocol", {})
    cfg["protocol"].setdefault("selected_model", None)
    cfg["protocol"].setdefault("minority_classes", 19)
    cfg["protocol"].setdefault("lr_tie_tolerance", 0.005)
    for name, mcfg in (cfg.get("models") or {}).items():
        if isinstance(mcfg, dict):
            mcfg["kind"] = _infer_kind(name, mcfg)
            mcfg.setdefault("lr", None)
    return cfg


def load_config(path: str | Path | None = None, quick: bool = False,
                overrides: list[str] | None = None) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    cfg, root = _read_chain(path)
    quick_cfg = cfg.pop("quick", {}) or {}
    if quick:
        cfg = deep_merge(cfg, quick_cfg)
    cfg["quick_mode"] = bool(quick)
    # presets primeiro (com a lista final, ja considerando --set), depois os overrides explicitos vencem
    presets = list(apply_overrides(cfg, overrides).get("augment_presets") or [])
    cfg = apply_presets(cfg, presets)
    cfg = apply_overrides(cfg, overrides)
    cfg["augment_presets"] = presets
    cfg = _apply_defaults(cfg)
    if cfg.get("use_selected_model"):
        sel = cfg["protocol"].get("selected_model")
        if not sel:
            raise ValueError("Este experimento usa a arquitetura escolhida na Fase 1, mas protocol.selected_model "
                             "esta vazio no config.yaml. Preencha-o (e models.<modelo>.lr) antes de rodar.")
        cfg["models"]["enabled"] = [sel]
    cfg["_config_path"] = str(path.resolve())
    cfg["_base_dir"] = str(root)
    validate_config(cfg)
    return cfg


def resolve_path(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    if not p.is_absolute():
        p = Path(cfg["_base_dir"]) / p
    return p.resolve()


def _prob(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


TIMM_ERASING_KEYS = ("probability", "mode", "min_area", "max_area", "min_aspect", "max_aspect", "min_count",
                     "max_count")


def _timm_erasing_errors(c) -> list[str]:
    """augment.random_erasing_timm (DA4): parametros do timm.data.random_erasing.RandomErasing."""
    p = "augment.random_erasing_timm"
    if not isinstance(c, dict):
        return [f"{p} deve ser um dicionario com {list(TIMM_ERASING_KEYS)}"]
    errors = []
    unknown = sorted(set(c) - set(TIMM_ERASING_KEYS))
    if unknown:
        errors.append(f"{p}: chaves desconhecidas {unknown} (validas: {list(TIMM_ERASING_KEYS)})")
    if not _prob(c.get("probability")):
        errors.append(f"{p}.probability deve ser uma probabilidade em [0, 1]")
    if str(c.get("mode", "pixel")).lower() not in ("const", "rand", "pixel"):
        errors.append(f"{p}.mode deve ser const, rand ou pixel")
    lo, hi = c.get("min_area", 0.02), c.get("max_area", 0.33)
    if not (_num(lo) and _num(hi) and 0 < lo <= hi < 1):
        errors.append(f"{p}: deve valer 0 < min_area <= max_area < 1")
    amin, amax = c.get("min_aspect", 0.3), c.get("max_aspect")
    if not (_num(amin) and amin > 0) or (amax is not None and not (_num(amax) and amax >= amin)):
        errors.append(f"{p}: min_aspect deve ser > 0 e max_aspect, se definido, >= min_aspect")
    cmin = c.get("min_count", 1)
    cmax = c.get("max_count", cmin)
    if not (isinstance(cmin, int) and isinstance(cmax, int) and not isinstance(cmin, bool)
            and not isinstance(cmax, bool) and 1 <= cmin <= cmax):
        errors.append(f"{p}: min_count e max_count devem ser inteiros com 1 <= min_count <= max_count")
    return errors


GBGM_KEYS = ("probability", "block", "stage1_ratio", "stage2_ratio", "center", "epsilon")


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _gbgm_errors(c) -> list[str]:
    """augment.gbgm (DA5): parametros do GBGM (aircmp/gbgm.py)."""
    p = "augment.gbgm"
    if not isinstance(c, dict):
        return [f"{p} deve ser um dicionario com {list(GBGM_KEYS)}"]
    errors = []
    unknown = sorted(set(c) - set(GBGM_KEYS))
    if unknown:
        errors.append(f"{p}: chaves desconhecidas {unknown} (validas: {list(GBGM_KEYS)})")
    if not _prob(c.get("probability")):
        errors.append(f"{p}.probability deve ser uma probabilidade em [0, 1]")
    block = c.get("block", 32)
    if not (_int(block) and block >= 4 and block % 2 == 0):
        errors.append(f"{p}.block deve ser um inteiro par >= 4 (os sub-blocos tem block/2 px)")
    r1, r2 = c.get("stage1_ratio", 0.10), c.get("stage2_ratio", 0.10)
    if not (_num(r1) and 0 < r1 <= 1):
        errors.append(f"{p}.stage1_ratio deve estar em (0, 1]")
    if not (_num(r2) and 0 <= r2 < 1):
        errors.append(f"{p}.stage2_ratio deve estar em [0, 1)")
    center = c.get("center", 2)
    if not (_int(center) and center >= 1 and (not _int(block) or center <= block // 2)):
        errors.append(f"{p}.center deve ser um inteiro entre 1 e block/2")
    eps = c.get("epsilon", 0.01)
    if not (_num(eps) and 0 < eps < 0.5):
        errors.append(f"{p}.epsilon deve estar em (0, 0,5)")
    return errors


def validate_config(cfg: dict) -> None:
    errors = []
    for key in ("military_dir", "commercial_dir"):
        p = resolve_path(cfg, key)
        if not p.is_dir():
            errors.append(f"paths.{key} nao existe: {p}")
    sp = cfg["split"]
    if sp["mode"] not in SPLIT_MODES:
        errors.append(f"split.mode deve ser um de {SPLIT_MODES}")
    r = sp.get("ratios") or {}
    if set(r) != {"train", "val", "test"} or any(not isinstance(v, (int, float)) or v <= 0 for v in r.values()) \
            or abs(sum(r.values()) - 1.0) > 1e-6:
        errors.append("split.ratios deve ter train/val/test positivos somando 1")
    if sp["mode"] == "cv":
        n = cfg["cv"]["n_folds"]
        if n < 3:
            errors.append("cv.n_folds deve ser >= 3 (teste, validacao e treino disjuntos)")
        bad_rounds = [x for x in cfg["cv"]["rounds"] if not 0 <= x < n]
        if bad_rounds:
            errors.append(f"cv.rounds fora de [0, {n - 1}]: {bad_rounds}")
        stop = cfg["cv"].get("stop_after_fold")
        if stop is not None and (not isinstance(stop, int) or isinstance(stop, bool) or stop not in cfg["cv"]["rounds"]):
            errors.append(f"cv.stop_after_fold deve ser null ou um dos folds de cv.rounds {cfg['cv']['rounds']}: {stop!r}")
    models = cfg.get("models") or {}
    enabled = models.get("enabled") or []
    if not enabled:
        errors.append("models.enabled esta vazio")
    for m in enabled:
        mcfg = models.get(m)
        if not isinstance(mcfg, dict):
            errors.append(f"modelo {m} esta em models.enabled mas nao tem secao models.{m}")
            continue
        if mcfg["kind"] not in MODEL_KINDS:
            errors.append(f"models.{m}.kind deve ser um de {MODEL_KINDS}")
        if mcfg["kind"] == "timm" and not mcfg.get("timm_name"):
            errors.append(f"models.{m}.timm_name e obrigatorio para kind=timm")
        if mcfg.get("lr") is not None and not (isinstance(mcfg["lr"], (int, float)) and mcfg["lr"] > 0):
            errors.append(f"models.{m}.lr deve ser null ou positivo")
        if (cfg.get("require_model_lr") or cfg.get("use_selected_model")) and mcfg.get("lr") is None \
                and mcfg["kind"] == "timm":
            errors.append(f"models.{m}.lr esta vazio: preencha com o learning rate escolhido no piloto (Fase 1)")
    if cfg["balancing"]["strategy"] not in ("none", "weighted_sampler", "class_weights", "both"):
        errors.append("balancing.strategy invalido")
    lo = cfg["loss"]
    if lo["type"] not in LOSS_TYPES:
        errors.append(f"loss.type deve ser um de {LOSS_TYPES} (recebido {lo['type']!r})")
    if not (0.0 <= float(lo["label_smoothing"]) < 1.0):
        errors.append("loss.label_smoothing deve estar em [0, 1)")
    if float(lo["focal_gamma"]) < 0 or float(lo["class_weight_power"]) < 0:
        errors.append("loss.focal_gamma e loss.class_weight_power devem ser >= 0")
    if lo.get("focal_alpha") not in (None, "class_weights"):
        errors.append("loss.focal_alpha deve ser null ou 'class_weights'")
    if cfg["duplicates"]["conflict_policy"] not in ("exclude", "keep_all", "majority"):
        errors.append("duplicates.conflict_policy invalido")
    if cfg["duplicates"]["same_label_policy"] not in ("keep_all", "keep_one"):
        errors.append("duplicates.same_label_policy invalido")
    geo = cfg.get("geometry") or {}
    if geo.get("mode", "crop") not in ("crop", "letterbox"):
        errors.append("geometry.mode deve ser crop ou letterbox")
    if geo.get("pad_fill", "mean") not in ("mean", "black", "white"):
        errors.append("geometry.pad_fill deve ser mean, black ou white")
    ts = geo.get("train_scale")
    if ts is not None and not (isinstance(ts, (list, tuple)) and len(ts) == 2 and 0 < ts[0] <= ts[1] <= 1):
        errors.append("geometry.train_scale deve ser null ou [min, max] com 0 < min <= max <= 1")
    a = cfg.get("augment") or {}
    if (a.get("auto_augment") or "none") not in ("none", "trivialaugment", "randaugment"):
        errors.append("augment.auto_augment deve ser none, trivialaugment ou randaugment")
    for k in ("mixup_alpha", "cutmix_alpha", "rotation_deg", "brightness", "contrast", "saturation"):
        if float(a.get(k) or 0) < 0:
            errors.append(f"augment.{k} deve ser >= 0")
    if not 0 <= float(a.get("hue") or 0) <= 0.5:
        errors.append("augment.hue deve estar em [0, 0.5]")
    for k in ("hflip", "random_erasing", "mix_prob", "mix_switch_prob"):
        if k in a and not _prob(a[k]):
            errors.append(f"augment.{k} deve ser uma probabilidade em [0, 1]")
    if a.get("random_erasing_timm") is not None:
        errors += _timm_erasing_errors(a["random_erasing_timm"])
    if a.get("gbgm") is not None:
        errors += _gbgm_errors(a["gbgm"])
    if cfg["evaluation"]["test_policy"] not in TEST_POLICIES:
        errors.append(f"evaluation.test_policy deve ser um de {TEST_POLICIES}")
    if errors:
        raise ValueError("Configuracao invalida:\n  - " + "\n  - ".join(errors))


def effective_rounds(cfg: dict, requested: list[int] | None = None) -> list[int]:
    """(Validacao cruzada, legado) --rounds explicito tem prioridade; senao cv.rounds cortado em stop_after_fold."""
    if requested is not None:
        return list(requested)
    rounds = list(cfg["cv"]["rounds"])
    stop = cfg["cv"].get("stop_after_fold")
    return rounds if stop is None else rounds[: rounds.index(stop) + 1]


def model_label(cfg: dict, model: str) -> str:
    return (cfg.get("models", {}).get(model) or {}).get("label") or model


def model_train_cfg(cfg: dict, model: str) -> dict:
    """Hiperparametros efetivos de treino de um modelo: train.* + overrides do modelo + models.<m>.lr."""
    mcfg = cfg["models"].get(model, {}) or {}
    if mcfg.get("kind") == "frozen_linear":
        base = deep_merge(cfg["train"], {k: v for k, v in mcfg.items()
                                         if k in ("epochs", "batch_size", "lr", "weight_decay",
                                                  "early_stopping") and v is not None})
        # Classificador linear sobre embeddings: sem aumento, sem label smoothing, sem warmup.
        base.update({"label_smoothing": 0.0, "warmup_epochs": 0})
        return base
    t = deep_merge(cfg["train"], mcfg.get("overrides", {}) or {})
    if mcfg.get("lr") is not None:
        t["lr"] = float(mcfg["lr"])
    return t


def model_runtime_cfg(cfg: dict, model: str) -> dict:
    """Config efetiva para um modelo: aplica models.<modelo>.amp_dtype, se definido."""
    dtype = (cfg["models"].get(model) or {}).get("amp_dtype")
    return dict(cfg, amp_dtype=dtype) if dtype else cfg


def public_config(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def model_config_hash(cfg: dict, model: str) -> str:
    """Hash de tudo o que afeta o treino de `model` (ignora workers, logs, rodadas e avaliacao).

    Impede que uma retomada misture checkpoints treinados com configuracoes diferentes.
    """
    relevant = {
        "quick_mode": cfg.get("quick_mode"), "subset_per_class": cfg.get("subset_per_class"),
        "data": cfg["data"], "duplicates": cfg["duplicates"],
        "split": cfg["split"] if cfg["split"]["mode"] == "holdout" else
        {"mode": "cv", **{k: v for k, v in cfg["cv"].items() if k not in ("rounds", "stop_after_fold")}},
        "seed": cfg["seed"], "deterministic": cfg["deterministic"],
        "amp": cfg["amp"], "amp_dtype": model_runtime_cfg(cfg, model)["amp_dtype"],
        "image_size": cfg["image_size"], "geometry": cfg.get("geometry"),
        "eval_crop_pct": cfg.get("eval_crop_pct") if (cfg.get("geometry") or {}).get("mode", "crop") == "crop" else None,
        "augment": cfg["augment"], "balancing": cfg["balancing"], "loss": cfg["loss"],
        "train": model_train_cfg(cfg, model), "model": cfg["models"].get(model),
    }
    blob = json.dumps(relevant, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
