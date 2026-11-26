"""Loop de treino comum (fine-tuning e classificador linear), checkpoints, retomada e early stopping."""
from __future__ import annotations

import json
import logging
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .metrics import summary_metrics

log = logging.getLogger(__name__)

MAXIMIZE = {"val_macro_f1": True, "val_balanced_accuracy": True, "val_accuracy": True, "val_loss": False}


class FocalLoss(nn.Module):
    """Focal Loss multiclasse (Lin et al., 2017): FL = -sum_c q_c (1 - p_c)^gamma log p_c.

    q e o alvo one-hot (ou suavizado, se label_smoothing > 0). Com gamma = 0, sem pesos e sem suavizacao,
    e identica a entropia cruzada. `weight` (opcional) pondera cada classe e, como na entropia cruzada
    ponderada do PyTorch, a media e normalizada pela soma dos pesos dos alvos.
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None, label_smoothing: float = 0.0):
        super().__init__()
        self.gamma, self.label_smoothing = float(gamma), float(label_smoothing)
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(logits.float(), dim=1)
        n = logits.size(1)
        q = torch.nn.functional.one_hot(target, n).float()
        if self.label_smoothing > 0:
            q = q * (1 - self.label_smoothing) + self.label_smoothing / n
        per_class = -q * (1 - logp.exp()).pow(self.gamma) * logp
        if self.weight is not None:
            per_class = per_class * self.weight[None, :]
            return per_class.sum(1).sum() / self.weight[target].sum()
        return per_class.sum(1).mean()


def make_loss(loss_cfg: dict, class_weights: torch.Tensor | None = None) -> nn.Module:
    """CE (L1), Weighted CE (L2, pesos calculados so no treino) ou Focal Loss (L3)."""
    t, ls = loss_cfg["type"], float(loss_cfg.get("label_smoothing", 0.0))
    if t == "ce":
        return nn.CrossEntropyLoss(label_smoothing=ls)
    if t == "weighted_ce":
        if class_weights is None:
            raise ValueError("weighted_ce requer pesos de classe calculados no treino")
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=ls)
    if t == "focal":
        w = class_weights if loss_cfg.get("focal_alpha") == "class_weights" else None
        return FocalLoss(gamma=float(loss_cfg.get("focal_gamma", 2.0)), weight=w, label_smoothing=ls)
    raise ValueError(f"loss.type desconhecido: {t}")


def make_optimizer(model: nn.Module, tcfg: dict):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    groups = [{"params": decay, "weight_decay": float(tcfg["weight_decay"])},
              {"params": no_decay, "weight_decay": 0.0}]
    lr = float(tcfg["lr"])
    if tcfg["optimizer"] == "adamw":
        return torch.optim.AdamW(groups, lr=lr)
    if tcfg["optimizer"] == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=float(tcfg["momentum"]), nesterov=True)
    raise ValueError(f"optimizer desconhecido: {tcfg['optimizer']}")


def make_scheduler(opt, tcfg: dict, steps_per_epoch: int):
    total = max(1, int(tcfg["epochs"]) * steps_per_epoch)
    warm = int(tcfg.get("warmup_epochs", 0)) * steps_per_epoch
    min_ratio = float(tcfg.get("min_lr_ratio", 0.0))
    kind = tcfg.get("scheduler", "cosine")

    def f(step):
        if warm and step < warm:
            return (step + 1) / warm
        if kind == "cosine":
            prog = (step - warm) / max(1, total - warm)
            return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
        if kind == "step":
            return float(tcfg["step_gamma"]) ** ((step // steps_per_epoch) // int(tcfg["step_size"]))
        return 1.0
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def autocast_ctx(device: torch.device, cfg: dict, enabled: bool = True):
    use = enabled and bool(cfg.get("amp")) and device.type == "cuda"
    dtype = torch.bfloat16 if cfg.get("amp_dtype", "bfloat16") == "bfloat16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=use)


@torch.no_grad()
def predict(model: nn.Module, loader, device, cfg: dict, use_amp: bool = True):
    """Retorna (probs float32 [N, C], indices das amostras, segundos)."""
    model.eval()
    probs, idxs = [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for x, _, i in loader:
        x = x.to(device, non_blocking=True)
        with autocast_ctx(device, cfg, use_amp):
            logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        idxs.append(i)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    p = torch.cat(probs).numpy()
    order = torch.cat(idxs).numpy()
    out = np.zeros_like(p)
    out[order] = p
    return out, dt


def atomic_save(obj, path: Path) -> None:
    """Grava em arquivo temporario e troca de uma vez: uma interrupcao no meio da gravacao
    deixa o checkpoint anterior intacto (nunca um arquivo pela metade)."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def mix_batch(x: torch.Tensor, y: torch.Tensor, acfg: dict, gen: torch.Generator):
    """MixUp / CutMix no lote. Retorna (x_misturado, y_a, y_b, lam); perda = lam*CE(y_a) + (1-lam)*CE(y_b).

    Desligado (lam=1) quando mixup_alpha e cutmix_alpha sao 0, ou com probabilidade 1 - mix_prob.
    Usa um gerador proprio, ressemeado por epoca, para ser reprodutivel e identico entre retomadas.
    """
    ma, ca = float(acfg.get("mixup_alpha", 0.0)), float(acfg.get("cutmix_alpha", 0.0))
    if (ma <= 0 and ca <= 0) or float(torch.rand(1, generator=gen)) >= float(acfg.get("mix_prob", 1.0)):
        return x, y, y, 1.0
    use_cutmix = ca > 0 and (ma <= 0 or float(torch.rand(1, generator=gen)) < float(acfg.get("mix_switch_prob", 0.5)))
    alpha = ca if use_cutmix else ma
    lam = float(np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,), generator=gen))).beta(alpha, alpha))
    perm = torch.randperm(x.size(0), generator=gen).to(x.device)
    if use_cutmix:
        h, w = x.shape[-2:]
        cut = math.sqrt(1.0 - lam)
        ch, cw = int(h * cut), int(w * cut)
        cy, cx = int(torch.randint(0, h, (1,), generator=gen)), int(torch.randint(0, w, (1,), generator=gen))
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        x = x.clone()
        x[..., y1:y2, x1:x2] = x[perm][..., y1:y2, x1:x2]
        lam = 1.0 - (y2 - y1) * (x2 - x1) / float(h * w)  # proporcao real de area mantida
    else:
        x = lam * x + (1.0 - lam) * x[perm]
    return x, y, y[perm], lam


def fit(model: nn.Module, train_loader, val_loader, val_labels: np.ndarray, n_classes: int,
        tcfg: dict, cfg: dict, device: torch.device, ckpt_dir: Path, seed: int,
        class_weights: torch.Tensor | None = None, use_amp: bool = True, mix: bool = False,
        criterion: nn.Module | None = None) -> dict:
    """Treina com early stopping na validacao. Salva last.pt (toda epoca) e best.pt.

    `criterion` e a perda de treino (make_loss); sem ela, usa a entropia cruzada da fase exploratoria
    (pesos de classe opcionais + label smoothing de train.*). Retoma automaticamente de last.pt.
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    opt = make_optimizer(model, tcfg)
    sched = make_scheduler(opt, tcfg, len(train_loader))
    use_scaler = use_amp and cfg.get("amp") and cfg.get("amp_dtype") == "float16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=bool(use_scaler))
    if criterion is None:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(tcfg.get("label_smoothing", 0.0)))
    crit = criterion.to(device)
    val_crit = nn.CrossEntropyLoss()  # perda de validacao sem pesos/suavizacao (distribuicao real)
    es = tcfg["early_stopping"]
    monitor, maximize = es["monitor"], MAXIMIZE[es["monitor"]]
    state = {"epoch": 0, "best": -math.inf if maximize else math.inf, "best_epoch": -1, "bad_epochs": 0,
             "history": [], "train_seconds": 0.0, "stopped_early": False}
    last = ckpt_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        _set_rng_state(ck["rng"])
        log.info("Retomando de %s (epoca %d concluida, melhor %s=%.4f na epoca %d)", last, state["epoch"],
                 monitor, state["best"], state["best_epoch"])
        if state.get("finished"):
            return state
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    epochs = int(tcfg["epochs"])
    clip = tcfg.get("grad_clip_norm")
    for epoch in range(state["epoch"], epochs):
        # Resemeadura por epoca: torna a ordem/amostragem identica entre modelos e entre retomadas.
        if getattr(train_loader, "generator", None) is not None:
            train_loader.generator.manual_seed(seed * 1000 + epoch)
        sampler = getattr(train_loader, "sampler", None)
        if getattr(sampler, "generator", None) is not None:
            sampler.generator.manual_seed(seed * 1000 + epoch)
        mix_gen = torch.Generator().manual_seed(seed * 1000 + epoch + 7)
        model.train()
        t0 = time.perf_counter()
        tot_loss, tot_correct, tot_n, skipped, amp_skipped = 0.0, 0, 0, 0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            y_b, lam = y, 1.0
            if mix:
                x, y, y_b, lam = mix_batch(x, y, cfg["augment"], mix_gen)
            with autocast_ctx(device, cfg, use_amp):
                logits = model(x)
                loss = crit(logits.float(), y)
                if lam < 1.0:
                    loss = lam * loss + (1.0 - lam) * crit(logits.float(), y_b)
            if not torch.isfinite(loss):
                # Estouro numerico neste batch: pula a atualizacao (como o GradScaler faz com gradientes).
                # Se pesos ou buffers (p.ex. BatchNorm) ja estiverem corrompidos, aborta.
                skipped += 1
                state["skipped_steps"] = state.get("skipped_steps", 0) + 1
                corrupted = [n for n, t in list(model.named_parameters()) + list(model.named_buffers())
                             if t.is_floating_point() and not torch.isfinite(t).all()]
                if corrupted or skipped > 20:
                    raise FloatingPointError(f"Perda nao finita na epoca {epoch + 1} (passos pulados={skipped}; "
                                             f"tensores corrompidos={corrupted[:3]}). Tente amp_dtype=bfloat16.")
                log.warning("Perda nao finita na epoca %d: batch pulado (%d nesta epoca)", epoch + 1, skipped)
                sched.step()
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            scale_before = scaler.get_scale() if scaler.is_enabled() else None
            scaler.step(opt)
            scaler.update()
            if scale_before is not None and scaler.get_scale() < scale_before:
                # O GradScaler descartou o passo (gradiente nao finito). Alguns descartes no inicio sao normais
                # (calibracao da escala); escala < 1 significa gradientes nao finitos mesmo sem escalar.
                amp_skipped += 1
                state["amp_skipped_steps"] = state.get("amp_skipped_steps", 0) + 1
                if scaler.get_scale() < 1.0:
                    raise FloatingPointError(
                        f"Gradientes nao finitos em fp16 em todos os passos (epoca {epoch + 1}; o GradScaler "
                        f"descartou {amp_skipped} passos e a escala caiu abaixo de 1). Use amp_dtype=bfloat16 "
                        "neste modelo (models.<modelo>.amp_dtype).")
            sched.step()
            tot_loss += loss.item() * len(y)
            # com MixUp/CutMix, compara com o rotulo dominante da mistura
            tot_correct += (logits.argmax(1) == (y if lam >= 0.5 else y_b)).sum().item()
            tot_n += len(y)
        train_time = time.perf_counter() - t0
        probs, val_time = predict(model, val_loader, device, cfg, use_amp)
        yv = val_labels
        pred = probs.argmax(1)
        vm = summary_metrics(yv, pred, None, n_classes)
        vloss = float(val_crit(torch.log(torch.tensor(probs).clamp_min(1e-12)), torch.tensor(yv)).item())
        row = {"epoch": epoch + 1, "lr": opt.param_groups[0]["lr"],
               "train_loss": tot_loss / tot_n, "train_accuracy": tot_correct / tot_n,
               "val_loss": vloss, "val_accuracy": vm["accuracy"],
               "val_balanced_accuracy": vm["balanced_accuracy"], "val_macro_f1": vm["f1_macro"],
               "val_macro_precision": vm["precision_macro"], "val_macro_recall": vm["recall_macro"],
               "skipped_steps": skipped, "amp_skipped_steps": amp_skipped,
               "epoch_train_seconds": train_time, "epoch_val_seconds": val_time}
        state["history"].append(row)
        if amp_skipped:
            log.warning("Epoca %d: %d passo(s) descartado(s) pelo GradScaler (gradiente nao finito)",
                        epoch + 1, amp_skipped)
        state["train_seconds"] += train_time
        cur = row[monitor]
        improved = (cur > state["best"] + es["min_delta"]) if maximize else (cur < state["best"] - es["min_delta"])
        if improved:
            state.update(best=cur, best_epoch=epoch + 1, bad_epochs=0)
            atomic_save({"model": model.state_dict(), "epoch": epoch + 1, "metric": monitor, "value": cur},
                        ckpt_dir / "best.pt")
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch + 1
        log.info("ep %d/%d  train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f macroF1=%.4f bal=%.4f | %.0fs%s",
                 epoch + 1, epochs, row["train_loss"], row["train_accuracy"], vloss, vm["accuracy"],
                 vm["f1_macro"], vm["balanced_accuracy"], train_time + val_time, "  *" if improved else "")
        stop = state["bad_epochs"] >= int(es["patience"])
        if stop:
            state["stopped_early"] = True
        if stop or epoch + 1 == epochs:
            state["finished"] = True
        if device.type == "cuda":
            state["peak_gpu_memory_mb"] = max(state.get("peak_gpu_memory_mb", 0),
                                              torch.cuda.max_memory_allocated() / 1024**2)
        atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                     "scaler": scaler.state_dict(), "state": state, "rng": _rng_state()}, last)
        if stop:
            log.info("Early stopping: %d epocas sem melhora em %s", es["patience"], monitor)
            break
    return state


def save_history(state: dict, out_dir: Path) -> None:
    import pandas as pd
    pd.DataFrame(state["history"]).to_csv(out_dir / "history.csv", index=False)
    with open(out_dir / "training_state.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in state.items() if k != "history"}, f, indent=1, default=float)
