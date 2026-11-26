"""Orquestracao: treino e avaliacao na validacao; teste oculto ate o congelamento do protocolo.

Politica de teste (evaluation.test_policy):
- sealed (protocolo): o treino NAO faz inferencia no teste. Depois de `freeze` (que registra as escolhas e a
  data), `reveal-test` avalia o teste de todos os treinos concluidos e registra quando isso foi feito.
- open (fase exploratoria): o teste e avaliado ao fim de cada treino, como antes.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from torch import nn
from torch.utils.data import Dataset

from . import plots as P
from .config import (PROJECT_ROOT, model_config_hash, model_label, model_runtime_cfg, model_train_cfg,
                     public_config, resolve_path)
from .datasets import ManifestDataset, build_transforms, class_weight_vector, make_loader, make_train_sampler
from .env import code_version, get_device, hardware_info, library_versions, set_seed, snapshot_code
from .evaluate import evaluate_split, predictions_frame
from .models import build_frozen_backbone, build_model, count_params, load_weights, state_dict_mb
from .split import fingerprint_for, load_classes_any, manifest_dir_for, partitions, require_split
from .train import autocast_ctx, fit, make_loss, predict, save_history

log = logging.getLogger(__name__)


def experiment_dir(cfg: dict) -> Path:
    return resolve_path(cfg, "outputs_dir") / cfg["experiment_name"]


def require_manifests(cfg: dict) -> Path:
    return require_split(cfg)


def save_experiment_metadata(cfg: dict, exp: Path) -> None:
    """Config efetiva, ambiente (bibliotecas + hardware), versao e copia compactada do codigo da sessao."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    runs = exp / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    with open(runs / f"config_effective_{stamp}.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(public_config(cfg), f, allow_unicode=True, sort_keys=False)
    env = {"libraries": library_versions(), "hardware": hardware_info(), "code": code_version(PROJECT_ROOT)}
    with open(runs / f"environment_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(env, f, ensure_ascii=False, indent=1, default=str)
    snapshot_code(PROJECT_ROOT, runs / f"code_{stamp}_{env['code']['source_sha256']}.zip")


# ----------------------------------------------------------------------------- utilitarios
def _forward_latency(model: nn.Module, device, cfg: dict, size: int, batch: int, reps: int = 20) -> float:
    """ms por imagem de um forward puro (sem I/O) com tensores aleatorios (medida rapida; o comando
    `benchmark` faz a medicao completa com P50/P95)."""
    model.eval()
    x = torch.randn(batch, 3, size, size, device=device)
    with torch.no_grad():
        for _ in range(3):
            with autocast_ctx(device, cfg):
                model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            with autocast_ctx(device, cfg):
                model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / (reps * batch)


class TensorIdxDataset(Dataset):
    def __init__(self, x: torch.Tensor, y: np.ndarray):
        self.x, self.y = x, torch.as_tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i], i


class LinearOnFrozen(nn.Module):
    """(Legado) baseline congelado ponta a ponta: backbone -> padronizacao -> linear."""

    def __init__(self, backbone, mean, std, head):
        super().__init__()
        self.backbone, self.head = backbone, head
        self.register_buffer("mu", torch.as_tensor(mean))
        self.register_buffer("sd", torch.as_tensor(std))

    def forward(self, x):
        return self.head((self.backbone(x).float() - self.mu) / self.sd)


def get_embeddings(cfg: dict, df: pd.DataFrame, device, name: str = "baseline_linear"):
    """(Legado) embeddings do backbone congelado, com cache por hash de conteudo."""
    backbone, info = build_frozen_backbone(cfg, name)
    bname = cfg["models"][name]["backbone"].replace("/", "_")
    amp = cfg["amp_dtype"] if cfg.get("amp") and device.type == "cuda" else "fp32"
    geo = cfg.get("geometry") or {}
    view = (f"lb{geo.get('pad_fill', 'mean')}" if geo.get("mode", "crop") == "letterbox"
            else f"c{cfg['eval_crop_pct']}")
    tag = f"{bname}__s{cfg['image_size']}_{view}_{amp}"
    cdir = resolve_path(cfg, "cache_dir") / "embeddings"
    cdir.mkdir(parents=True, exist_ok=True)
    f_emb, f_dig = cdir / f"{tag}_emb.npy", cdir / f"{tag}_digests.npy"
    digests = np.load(f_dig, allow_pickle=False) if f_dig.exists() else np.array([], dtype="<U128")
    emb = np.load(f_emb) if f_emb.exists() else np.zeros((0, info["embedding_dim"]), np.float32)
    pos = {d: i for i, d in enumerate(digests)}
    need = df.drop_duplicates("digest")
    need = need[~need["digest"].isin(pos)]
    if len(need):
        log.info("Calculando embeddings (%s) de %d imagens unicas", bname, len(need))
        tf = build_transforms(cfg, info["mean"], info["std"], train=False)
        loader = make_loader(ManifestDataset(need, tf, cfg["image_size"]), cfg["evaluation"]["batch_size"], cfg)
        backbone.to(device).eval()
        feats = []
        with torch.no_grad():
            for x, _, _ in loader:
                with autocast_ctx(device, cfg):
                    feats.append(backbone(x.to(device, non_blocking=True)).float().cpu().numpy())
        new = np.concatenate(feats).astype(np.float32)
        digests = np.concatenate([digests, need["digest"].to_numpy().astype(digests.dtype if len(digests) else "<U128")])
        emb = np.concatenate([emb, new])
        tmp_e, tmp_d = f_emb.with_suffix(".tmp.npy"), f_dig.with_suffix(".tmp.npy")
        np.save(tmp_e, emb)
        np.save(tmp_d, digests)
        os.replace(tmp_e, f_emb)
        os.replace(tmp_d, f_dig)
        pos = {d: i for i, d in enumerate(digests)}
    info["cache_file"] = str(f_emb)
    info["backbone_model"] = backbone
    return emb[[pos[d] for d in df["digest"]]], info


def _criterion(cfg: dict, ytr: np.ndarray, n: int, out: Path, classes: list[str]):
    """Perda de treino da configuracao. Pesos de classe (WCE / focal com alpha) usam SO o treino."""
    lcfg = cfg["loss"]
    need_w = lcfg["type"] == "weighted_ce" or (lcfg["type"] == "focal" and lcfg.get("focal_alpha") == "class_weights")
    w = None
    if need_w:
        wv = class_weight_vector(ytr, n, float(lcfg["class_weight_power"]))
        pd.DataFrame({"class": classes, "n_train": np.bincount(ytr, minlength=n), "weight": wv}).to_csv(
            out / "class_weights.csv", index=False)
        w = torch.as_tensor(wv, dtype=torch.float32)
    return make_loss(lcfg, w)


# ----------------------------------------------------------------------------- um treino
def run_one(cfg: dict, model_name: str, run_id: str, parts: dict, seed: int, part_info: dict, mdir: Path,
            classes: list[str], exp: Path) -> Path:
    cfg = model_runtime_cfg(cfg, model_name)
    label = model_label(cfg, model_name)
    out = exp / model_name / run_id
    if (out / "DONE.json").exists():
        log.info("[%s %s] ja concluido - pulando (%s)", model_name, run_id, out)
        return out
    out.mkdir(parents=True, exist_ok=True)
    chash = model_config_hash(cfg, model_name)
    fp = fingerprint_for(mdir)
    info_file = out / "run_info.json"
    if info_file.exists():
        prev = json.loads(info_file.read_text(encoding="utf-8"))
        if prev.get("config_hash") != chash or prev.get("manifest_fingerprint") != fp:
            raise RuntimeError(
                f"{out} contem uma execucao parcial com outra configuracao/particao "
                f"(hash {prev.get('config_hash')} != {chash}). Use outro experiment_name para nao misturar "
                "resultados, ou mova a pasta manualmente.")
    n = len(classes)
    set_seed(seed, bool(cfg["deterministic"]))
    device = get_device(cfg)
    tcfg = model_train_cfg(cfg, model_name)
    sealed = cfg["evaluation"]["test_policy"] == "sealed"
    run_info = {"model": model_name, "label": label, "run_id": run_id, **part_info, "seed": seed,
                "config_hash": chash, "manifest_dir": str(mdir), "manifest_fingerprint": fp, "device": str(device),
                "n_train": len(parts["train"]), "n_val": len(parts["val"]), "n_test": len(parts["test"]),
                "quick_mode": cfg.get("quick_mode", False), "train_config": tcfg, "loss": cfg["loss"],
                "augment_presets": cfg.get("augment_presets", []), "geometry": cfg.get("geometry"),
                "augment": cfg["augment"], "balancing": cfg["balancing"], "amp": cfg["amp"],
                "amp_dtype": cfg["amp_dtype"], "test_policy": cfg["evaluation"]["test_policy"],
                "code": code_version(PROJECT_ROOT), "environment": library_versions(),
                "started": datetime.now().isoformat(timespec="seconds")}
    info_file.write_text(json.dumps(run_info, indent=1, default=str), encoding="utf-8")
    with open(out / "run_config.yaml", "w", encoding="utf-8") as f:   # usado por reveal-test e benchmark
        yaml.safe_dump(public_config(cfg), f, allow_unicode=True, sort_keys=False)
    log.info("[%s %s] treino=%d val=%d teste=%d | device=%s | lr=%g | perda=%s | presets=%s | teste %s",
             model_name, run_id, len(parts["train"]), len(parts["val"]), len(parts["test"]), device,
             float(tcfg["lr"]), cfg["loss"]["type"], cfg.get("augment_presets") or "DA0",
             "OCULTO" if sealed else "visivel")
    ytr = parts["train"]["class_idx"].to_numpy()
    yva = parts["val"]["class_idx"].to_numpy()
    sampler = make_train_sampler(ytr, n, cfg, seed)
    criterion = _criterion(cfg, ytr, n, out, classes)
    ckpt = out / "checkpoints"
    extra: dict = {}
    proc = psutil.Process()
    p_test = None
    kind = cfg["models"][model_name]["kind"]

    if kind == "frozen_linear":   # legado
        all_df = pd.concat([parts["train"], parts["val"], parts["test"]])
        emb, binfo = get_embeddings(cfg, all_df, device, model_name)
        backbone = binfo.pop("backbone_model")
        ntr, nva = len(parts["train"]), len(parts["val"])
        xtr, xva, xte = emb[:ntr], emb[ntr:ntr + nva], emb[ntr + nva:]
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-6       # padronizacao estimada SO no treino
        tens = [torch.as_tensor((x - mu) / sd, dtype=torch.float32) for x in (xtr, xva, xte)]
        head = nn.Linear(emb.shape[1], n)
        lcfg = dict(cfg, num_workers=0)
        train_loader = make_loader(TensorIdxDataset(tens[0], ytr), int(tcfg["batch_size"]), lcfg,
                                   shuffle=True, sampler=sampler, seed=seed)
        val_loader = make_loader(TensorIdxDataset(tens[1], yva), 4096, lcfg)
        state = fit(head, train_loader, val_loader, yva, n, tcfg, cfg, device, ckpt, seed, use_amp=False,
                    criterion=criterion)
        load_weights(head, ckpt / "best.pt")
        head.to(device)
        p_val, _ = predict(head, val_loader, device, cfg, use_amp=False)
        if not sealed:
            test_loader = make_loader(TensorIdxDataset(tens[2], parts["test"]["class_idx"].to_numpy()), 4096, lcfg)
            p_test, _ = predict(head, test_loader, device, cfg, use_amp=False)
        model_for_latency = LinearOnFrozen(backbone, mu, sd, head).to(device)
        extra["model_info"] = {**binfo, **count_params(model_for_latency)}
        extra["timing"] = {}
        card = {}
    else:
        model, minfo = build_model(model_name, cfg, n)
        card = minfo.pop("card", {})
        tf_tr = build_transforms(cfg, minfo["mean"], minfo["std"], train=True)
        tf_ev = build_transforms(cfg, minfo["mean"], minfo["std"], train=False)
        size = int(cfg["image_size"])
        bs = int(tcfg["batch_size"])
        train_loader = make_loader(ManifestDataset(parts["train"], tf_tr, size), bs, cfg, shuffle=True,
                                   sampler=sampler, seed=seed, drop_last=len(parts["train"]) > bs)
        val_loader = make_loader(ManifestDataset(parts["val"], tf_ev, size), cfg["evaluation"]["batch_size"], cfg)
        state = fit(model, train_loader, val_loader, yva, n, tcfg, cfg, device, ckpt, seed, mix=True,
                    criterion=criterion)
        load_weights(model, ckpt / "best.pt")
        model.to(device)
        p_val, t_val = predict(model, val_loader, device, cfg)
        extra["timing"] = {"val_pass_seconds_incl_io": t_val,
                           "val_ms_per_image_incl_io": 1000 * t_val / max(1, len(parts["val"]))}
        if not sealed:
            test_loader = make_loader(ManifestDataset(parts["test"], tf_ev, size), cfg["evaluation"]["batch_size"], cfg)
            p_test, t_test = predict(model, test_loader, device, cfg)
            extra["timing"]["test_pass_seconds_incl_io"] = t_test
            del test_loader
        extra["model_info"] = {**minfo, **count_params(model), "state_dict_mb": state_dict_mb(model)}
        model_for_latency = model
        del train_loader, val_loader
        with open(out / "checkpoint_card.json", "w", encoding="utf-8") as f:
            json.dump(card, f, ensure_ascii=False, indent=1, default=str)

    size = int(cfg["image_size"])
    hist = pd.DataFrame(state["history"])
    extra["timing"].update({
        "train_seconds_total": state["train_seconds"], "epochs_run": state["epoch"],
        "best_epoch": state["best_epoch"], "stopped_early": state.get("stopped_early", False),
        "lr_at_stop_over_max": float(hist["lr"].iloc[-1] / hist["lr"].max()) if len(hist) else None,
        "forward_ms_per_image_bs1": _forward_latency(model_for_latency, device, cfg, size, 1),
        "forward_ms_per_image_bs64": _forward_latency(model_for_latency, device, cfg, size, 64),
        "latency_note": "medida rapida (forward puro, tensores aleatorios); a medicao do protocolo "
                        "(P50/P95, pipeline completo, CPU e GPU) e feita pelo comando benchmark"})
    extra["memory"] = {"peak_gpu_memory_train_mb": state.get("peak_gpu_memory_mb"),
                       "process_rss_mb": proc.memory_info().rss / 1024**2,
                       "best_checkpoint_mb": (ckpt / "best.pt").stat().st_size / 1024**2}
    extra["run"] = {k: run_info.get(k) for k in ("model", "label", "run_id", "seed", "n_train", "n_val", "n_test",
                                                 "quick_mode", "config_hash", "test_policy")}
    extra["checkpoint_card"] = card
    save_history(state, out)
    P.history_figure(hist, out / "history.png", f"{label} - {run_id}", state["best_epoch"])
    pred_val = predictions_frame(parts["val"], p_val, classes, model_name, run_id, "val")
    pred_val.to_csv(out / "predictions_val.csv", index=False, float_format="%.6g")
    val_res = evaluate_split(pred_val, classes, cfg, out, f"{label} - {run_id} (validacao)", prefix="val_",
                             figures=True)
    with open(out / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=1, default=float)
    done = {"finished": datetime.now().isoformat(timespec="seconds"), "val_metrics": val_res["metrics"]}
    if p_test is not None:
        pred_test = predictions_frame(parts["test"], p_test, classes, model_name, run_id, "test")
        pred_test.to_csv(out / "predictions_test.csv", index=False, float_format="%.6g")
        done["test_metrics"] = evaluate_split(pred_test, classes, cfg, out, f"{label} - {run_id} (teste)",
                                              extra=extra)["metrics"]
    (out / "DONE.json").write_text(json.dumps(done, indent=1, default=float), encoding="utf-8")
    if not cfg.get("keep_last_checkpoint", True) and (ckpt / "last.pt").exists():
        (ckpt / "last.pt").unlink()   # best.pt permanece; last.pt so era necessario para retomar
    m = val_res["metrics"]
    log.info("[%s %s] VALIDACAO macroF1=%.4f acc=%.4f bal_acc=%.4f%s", model_name, run_id, m["f1_macro"],
             m["accuracy"], m["balanced_accuracy"], " (teste oculto)" if sealed else "")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _acquire_lock(exp: Path) -> Path:
    """Impede duas execucoes simultaneas no mesmo experimento."""
    exp.mkdir(parents=True, exist_ok=True)
    lock = exp / ".run.lock"
    if lock.exists():
        try:
            info = json.loads(lock.read_text(encoding="utf-8"))
            p = psutil.Process(int(info["pid"]))
            if p.is_running() and "aircmp" in " ".join(p.cmdline()) and p.pid != os.getpid():
                raise RuntimeError(
                    f"Ja existe uma execucao ativa deste experimento (PID {p.pid}, iniciada {info.get('started')}). "
                    f"Encerre-a antes de retomar, p.ex.: taskkill /PID {p.pid} /T /F")
        except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, KeyError, json.JSONDecodeError):
            pass  # lock antigo de processo que ja terminou
    lock.write_text(json.dumps({"pid": os.getpid(), "started": datetime.now().isoformat(timespec="seconds")}),
                    encoding="utf-8")
    return lock


def run_training(cfg: dict, models: list[str], rounds: list[int] | None = None) -> None:
    mdir = require_split(cfg)
    classes = load_classes_any(mdir)
    exp = experiment_dir(cfg)
    lock = _acquire_lock(exp)
    try:
        save_experiment_metadata(cfg, exp)
        for run_id, parts, seed, info in partitions(cfg, mdir, rounds):
            for m in models:
                run_one(cfg, m, run_id, parts, seed, info, mdir, classes, exp)
    finally:
        lock.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- congelamento e teste
def _completed_runs(outputs: Path, experiments: list[str] | None = None):
    exps = [outputs / e for e in experiments] if experiments else sorted(d for d in outputs.iterdir() if d.is_dir())
    for exp in exps:
        if not exp.is_dir():
            raise FileNotFoundError(f"Experimento nao encontrado: {exp}")
        for rd in sorted(exp.glob("*/*")):
            if (rd / "DONE.json").exists() and (rd / "run_info.json").exists():
                yield exp, rd


def freeze(cfg: dict, note: str = "") -> Path:
    """Registra o protocolo congelado (escolhas, treinos, versoes) antes de qualquer consulta ao teste."""
    prot = cfg["protocol"]
    if not prot.get("selected_model"):
        raise ValueError("protocol.selected_model esta vazio: registre a arquitetura escolhida antes de congelar.")
    outputs = resolve_path(cfg, "outputs_dir")
    runs = []
    for exp, rd in _completed_runs(outputs):
        info = json.loads((rd / "run_info.json").read_text(encoding="utf-8"))
        if info.get("test_policy") != "sealed":
            continue   # fase exploratoria: teste ja era visivel, nao entra no protocolo
        done = json.loads((rd / "DONE.json").read_text(encoding="utf-8"))
        runs.append({"experiment": exp.name, "model": info["model"], "run_id": info.get("run_id"),
                     "seed": info.get("seed"), "config_hash": info["config_hash"],
                     "manifest_fingerprint": info["manifest_fingerprint"], "quick_mode": info.get("quick_mode"),
                     "val_f1_macro": done.get("val_metrics", {}).get("f1_macro"),
                     "code": info.get("code", {}).get("source_sha256")})
    if not runs:
        raise RuntimeError("Nenhum treino com teste oculto concluido para congelar.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = outputs / f"PROTOCOLO_CONGELADO_{stamp}.json"
    if path.exists():
        raise FileExistsError(path)
    record = {"frozen_at": datetime.now().isoformat(timespec="seconds"), "note": note,
              "protocol": {k: v for k, v in prot.items()}, "code": code_version(PROJECT_ROOT),
              "n_runs": len(runs), "runs": runs}
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log.info("Protocolo congelado em %s (%d treinos registrados)", path, len(runs))
    return path


def reveal_test(cfg: dict, experiments: list[str] | None = None) -> list[Path]:
    """Avalia no teste os treinos com teste oculto - somente depois de existir um registro de congelamento."""
    outputs = resolve_path(cfg, "outputs_dir")
    freezes = sorted(outputs.glob("PROTOCOLO_CONGELADO_*.json"))
    if not freezes:
        raise RuntimeError("O teste esta oculto: congele o protocolo antes (python -m aircmp freeze --nota \"...\").")
    revealed = []
    log_file = outputs / "REVELACOES_TESTE.jsonl"
    for exp, rd in _completed_runs(outputs, experiments):
        info = json.loads((rd / "run_info.json").read_text(encoding="utf-8"))
        if info.get("test_policy") != "sealed" or (rd / "TEST_REVEALED.json").exists():
            continue
        if not (rd / "checkpoints" / "best.pt").exists() or not (rd / "run_config.yaml").exists():
            log.warning("Sem checkpoint/config para revelar: %s", rd)
            continue
        run_cfg = yaml.safe_load((rd / "run_config.yaml").read_text(encoding="utf-8"))
        run_cfg["_base_dir"], run_cfg["_config_path"] = cfg["_base_dir"], cfg["_config_path"]
        model_name = info["model"]
        if run_cfg["models"][model_name]["kind"] != "timm":
            log.warning("reveal-test so trata modelos timm do protocolo; ignorando %s", rd)
            continue
        mdir = manifest_dir_for(run_cfg)
        if fingerprint_for(mdir) != info["manifest_fingerprint"]:
            raise RuntimeError(f"A particao atual nao e a usada no treino de {rd} (fingerprint diferente).")
        classes = load_classes_any(mdir)
        parts = next(p for rid, p, _, _ in partitions(run_cfg, mdir) if rid == info["run_id"])
        device = get_device(run_cfg)
        mcfg = copy.deepcopy(run_cfg)
        mcfg["models"][model_name]["pretrained"] = False   # os pesos vem do best.pt
        model, minfo = build_model(model_name, mcfg, len(classes))
        load_weights(model, rd / "checkpoints" / "best.pt")
        tf = build_transforms(run_cfg, minfo["mean"], minfo["std"], train=False)
        loader = make_loader(ManifestDataset(parts["test"], tf, int(run_cfg["image_size"])),
                             run_cfg["evaluation"]["batch_size"], run_cfg)
        probs, t_test = predict(model.to(device), loader, device, run_cfg)
        pred = predictions_frame(parts["test"], probs, classes, model_name, info["run_id"], "test")
        pred.to_csv(rd / "predictions_test.csv", index=False, float_format="%.6g")
        summary = json.loads((rd / "run_summary.json").read_text(encoding="utf-8")) \
            if (rd / "run_summary.json").exists() else {}
        summary.setdefault("timing", {})["test_pass_seconds_incl_io"] = t_test
        res = evaluate_split(pred, classes, run_cfg, rd, f"{model_label(run_cfg, model_name)} - {info['run_id']} (teste)",
                             extra=summary)
        stamp = datetime.now().isoformat(timespec="seconds")
        rec = {"revealed_at": stamp, "freeze_file": freezes[-1].name, "experiment": exp.name,
               "model": model_name, "run_id": info["run_id"], "n_test": len(pred),
               "test_f1_macro": res["metrics"]["f1_macro"]}
        (rd / "TEST_REVEALED.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        log.info("[teste revelado] %s/%s/%s macroF1=%.4f", exp.name, model_name, info["run_id"],
                 res["metrics"]["f1_macro"])
        revealed.append(rd)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return revealed


# ----------------------------------------------------------------------------- legado (validacao cruzada)
def reevaluate(cfg: dict, models: list[str], rounds: list[int], which: str = "best") -> None:
    """(Fase exploratoria, CV) reavalia checkpoints no teste de cada rodada, gravando em reeval_<data>/."""
    if cfg["split"]["mode"] != "cv" or cfg["evaluation"]["test_policy"] == "sealed":
        raise RuntimeError("`evaluate` e da fase exploratoria (CV com teste visivel). No protocolo, use "
                           "freeze + reveal-test.")
    from .folds import load_round, subset_round
    mdir = require_split(cfg)
    classes = load_classes_any(mdir)
    exp = experiment_dir(cfg)
    device = get_device(cfg)
    n = len(classes)
    for r in rounds:
        parts = subset_round(load_round(mdir, r), cfg.get("subset_per_class"), cfg["seed"], r)
        for m in models:
            cfg_m = model_runtime_cfg(cfg, m)
            fdir = exp / m / f"fold_{r}"
            ck = fdir / "checkpoints" / f"{which}.pt"
            if not ck.exists():
                log.warning("Checkpoint ausente: %s", ck)
                continue
            out = fdir / f"reeval_{which}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            if cfg["models"][m]["kind"] == "frozen_linear":
                log.warning("reavaliacao do baseline congelado nao suportada; ignorando %s", fdir)
                continue
            net, minfo = build_model(m, cfg, n)
            load_weights(net, ck)
            tf = build_transforms(cfg, minfo["mean"], minfo["std"], train=False)
            loader = make_loader(ManifestDataset(parts["test"], tf, cfg["image_size"]), cfg["evaluation"]["batch_size"], cfg)
            probs, _ = predict(net.to(device), loader, device, cfg_m)
            pred = predictions_frame(parts["test"], probs, classes, m, r, "test")
            out.mkdir(parents=True)
            pred.to_csv(out / "predictions_test.csv", index=False, float_format="%.6g")
            res = evaluate_split(pred, classes, cfg, out, f"{model_label(cfg, m)} - fold {r} ({which}.pt)")
            log.info("[reeval %s fold %d] acc=%.4f macroF1=%.4f -> %s", m, r, res["metrics"]["accuracy"],
                     res["metrics"]["f1_macro"], out)
