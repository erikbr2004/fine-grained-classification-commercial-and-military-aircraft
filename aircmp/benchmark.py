"""Medicao de eficiencia para inferencia (secao 9 do protocolo).

Para cada modelo e dispositivo:
- latencia com lote 1 do forward puro (tensores fixos) e do pipeline completo (ler o arquivo do disco,
  decodificar, pre-processar, transferir, forward, softmax e argmax), com aquecimento e P50/P95/media;
- throughput (imagens/s) com lote 1 e lotes maiores (forward puro);
- pico de memoria da GPU na inferencia, RSS do processo, parametros e tamanho do checkpoint;
- registro de hardware e software.
A amostra do pipeline completo vem da VALIDACAO (o teste nao e usado para medir tempo).
Na CPU, as camadas lineares sao calculadas pelo oneDNN (ver cpu_linear_via_onednn).
"""
from __future__ import annotations

import contextlib
import copy
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn.functional as F
import yaml

from .config import model_label, model_runtime_cfg, resolve_path
from .datasets import build_transforms, load_rgb
from .env import hardware_info, library_versions
from .models import build_model, count_params, load_weights, state_dict_mb
from .split import load_classes_any, load_split, require_split
from .train import autocast_ctx

log = logging.getLogger(__name__)

_TORCH_LINEAR = F.linear


def _linear_via_onednn(x, weight, bias=None):
    """F.linear na CPU calculada como convolucao 1x1 (oneDNN): a mesma conta, sem o BLAS da build."""
    if x.device.type != "cpu" or not x.is_floating_point() or x.dim() < 2:
        return _TORCH_LINEAR(x, weight, bias)
    shape = x.shape
    y = F.conv2d(x.reshape(-1, shape[-1], 1, 1), weight.reshape(weight.shape[0], -1, 1, 1), bias)
    return y.reshape(*shape[:-1], weight.shape[0])


@contextlib.contextmanager
def cpu_linear_via_onednn():
    """Durante a medicao na CPU, as camadas lineares usam o oneDNN, o mesmo das convolucoes.

    A build do PyTorch ROCm para Windows nao tem MKL: F.linear cai no OpenBLAS dela, ~20x mais lento que o oneDNN e
    que ainda disputa os nucleos com as threads do OpenMP. Sem isto, ConvNeXt e ViT pareciam ~30x mais lentos na CPU
    do que sao (ConvNeXt-Tiny: ~980 ms contra ~33 ms); redes so de convolucao nao mudam. Vale para nn.Linear e para
    chamadas diretas a F.linear, e e desfeito ao sair do bloco.
    """
    F.linear = _linear_via_onednn
    try:
        yield
    finally:
        F.linear = _TORCH_LINEAR


@torch.no_grad()
def _cpu_linear_max_diff(model, size: int) -> float:
    """Maior diferenca absoluta nos logits entre o caminho padrao e o oneDNN (mesma entrada, CPU)."""
    x = torch.randn(1, 3, size, size, generator=torch.Generator().manual_seed(0))
    ref = model(x)
    with cpu_linear_via_onednn():
        alt = model(x)
    return float((ref - alt).abs().max())


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _stats(ms: list[float], target: float | None = None) -> dict:
    a = np.asarray(ms)
    out = {"n": int(len(a)), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
           "mean_ms": float(a.mean()), "std_ms": float(a.std()), "min_ms": float(a.min()), "max_ms": float(a.max())}
    if target is not None:
        out["meets_target"] = bool(out["p95_ms"] <= target)
    return out


@torch.no_grad()
def _forward_latency(model, cfg, device, size, warmup, reps):
    x = torch.randn(1, 3, size, size, device=device)
    times = []
    for i in range(warmup + reps):
        _sync(device)
        t0 = time.perf_counter()
        with autocast_ctx(device, cfg):
            model(x)
        _sync(device)
        if i >= warmup:
            times.append(1000 * (time.perf_counter() - t0))
    return times


@torch.no_grad()
def _pipeline_latency(model, cfg, device, tf, paths, warmup, size):
    """Tempo por imagem do arquivo em disco ate a classe prevista (lote 1, sequencial)."""
    times, pre = [], []
    seq = list(paths[:warmup]) + list(paths)
    for i, p in enumerate(seq):
        _sync(device)
        t0 = time.perf_counter()
        x = tf(load_rgb(p, size)).unsqueeze(0)
        t1 = time.perf_counter()
        x = x.to(device)
        with autocast_ctx(device, cfg):
            logits = model(x)
        int(torch.softmax(logits.float(), 1).argmax(1).item())   # .item() sincroniza
        t2 = time.perf_counter()
        if i >= warmup:
            times.append(1000 * (t2 - t0))
            pre.append(1000 * (t1 - t0))
    return times, pre


@torch.no_grad()
def _throughput(model, cfg, device, size, batch, min_seconds=3.0, max_iters=200):
    x = torch.randn(batch, 3, size, size, device=device)
    for _ in range(5):
        with autocast_ctx(device, cfg):
            model(x)
    _sync(device)
    n, t0 = 0, time.perf_counter()
    while n < max_iters and (time.perf_counter() - t0) < min_seconds or n < 3:
        with autocast_ctx(device, cfg):
            model(x)
        n += 1
    _sync(device)
    dt = time.perf_counter() - t0
    return {"batch": batch, "images_per_s": n * batch / dt, "ms_per_batch": 1000 * dt / n}


def run_benchmark(cfg: dict, models: list[str], experiment: str | None = None, devices: list[str] | None = None) -> Path:
    bcfg = cfg.get("benchmark") or {}
    devices = devices or bcfg.get("devices", ["cuda", "cpu"])
    devices = [d for d in devices if d != "cuda" or torch.cuda.is_available()]
    n_img, warm, reps = int(bcfg.get("n_images", 500)), int(bcfg.get("warmup", 50)), int(bcfg.get("repetitions", 500))
    target = float(bcfg.get("latency_target_ms", 100))
    mdir = require_split(cfg)
    classes = load_classes_any(mdir)
    val = load_split(mdir)["val"]
    sample = val.sample(n=min(n_img, len(val)), random_state=int(cfg["seed"]))["path"].tolist()
    outputs = resolve_path(cfg, "outputs_dir")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = outputs / "benchmark" / stamp
    out.mkdir(parents=True, exist_ok=True)
    size = int(cfg["image_size"])
    results = []
    for m in models:
        mcfg_all = model_runtime_cfg(cfg, m)
        ckpt, run_cfg = None, mcfg_all
        if experiment:
            rd = outputs / experiment / m / "holdout"
            if (rd / "checkpoints" / "best.pt").exists():
                ckpt = rd / "checkpoints" / "best.pt"
                run_cfg = yaml.safe_load((rd / "run_config.yaml").read_text(encoding="utf-8"))
                run_cfg["_base_dir"], run_cfg["_config_path"] = cfg["_base_dir"], cfg["_config_path"]
        build_cfg = copy.deepcopy(run_cfg)
        if ckpt is not None:
            build_cfg["models"][m]["pretrained"] = False
        model, minfo = build_model(m, build_cfg, len(classes))
        if ckpt is not None:
            load_weights(model, ckpt)
        tf = build_transforms(run_cfg, minfo["mean"], minfo["std"], train=False)
        params = {**count_params(model), "weights_fp32_mb": state_dict_mb(model)}
        for dev in devices:
            device = torch.device(dev)
            dcfg = dict(run_cfg, amp=bool(run_cfg.get("amp")) and dev == "cuda")
            model.to(device).eval()
            if dev == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            log.info("[benchmark] %s em %s ...", m, dev)
            cpu = dev == "cpu"
            diff = _cpu_linear_max_diff(model, size) if cpu else None
            if cpu and diff > 1e-3:
                log.warning("[benchmark] %s: logits diferem %.2e entre F.linear padrao e oneDNN", m, diff)
            with cpu_linear_via_onednn() if cpu else contextlib.nullcontext():
                fw = _forward_latency(model, dcfg, device, size, warm, max(100, reps // 5) if cpu else reps)
                pipe, pre = _pipeline_latency(model, dcfg, device, tf, sample[:200] if cpu else sample,
                                              min(warm, 20), size)
                batches = bcfg.get("batch_sizes_cpu", [1, 32]) if cpu else bcfg.get("batch_sizes_gpu", [1, 32, 128])
                thr = [_throughput(model, dcfg, device, size, b) for b in batches]
            res = {"model": m, "label": model_label(cfg, m), "device": dev,
                   "precision": (dcfg.get("amp_dtype") if dcfg.get("amp") else "float32"),
                   "cpu_linear": "oneDNN (convolucao 1x1 equivalente)" if cpu else None,
                   "cpu_linear_max_abs_diff": diff,
                   "checkpoint": str(ckpt) if ckpt else "pesos pre-treinados (tempo independe dos pesos)",
                   "checkpoint_mb": ckpt.stat().st_size / 1024**2 if ckpt else None, **params,
                   "forward_bs1": _stats(fw), "pipeline_bs1": _stats(pipe, target),
                   "pipeline_preprocess_mean_ms": float(np.mean(pre)), "throughput": thr,
                   "peak_gpu_memory_inference_mb": torch.cuda.max_memory_allocated() / 1024**2 if dev == "cuda" else None,
                   "process_rss_mb": psutil.Process().memory_info().rss / 1024**2,
                   "n_pipeline_images": len(pipe)}
            results.append(res)
            model.to("cpu")
        del model
    report = {"created": datetime.now().isoformat(timespec="seconds"), "image_size": size,
              "latency_target_ms": target, "warmup": warm, "repetitions_gpu": reps,
              "hardware": hardware_info(), "libraries": library_versions(), "results": results}
    (out / "benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float),
                                        encoding="utf-8")
    rows = []
    for r in results:
        rows.append({"modelo": r["label"], "dispositivo": r["device"], "precisao": r["precision"],
                     "parametros": r["params_total"],
                     "forward lote 1 P50 (ms)": round(r["forward_bs1"]["p50_ms"], 2),
                     "forward lote 1 P95 (ms)": round(r["forward_bs1"]["p95_ms"], 2),
                     "pipeline lote 1 P50 (ms)": round(r["pipeline_bs1"]["p50_ms"], 2),
                     "pipeline lote 1 P95 (ms)": round(r["pipeline_bs1"]["p95_ms"], 2),
                     f"P95 <= {target:.0f} ms": "sim" if r["pipeline_bs1"]["meets_target"] else "nao",
                     **{f"img/s lote {t['batch']}": round(t["images_per_s"], 1) for t in r["throughput"]},
                     "pico VRAM inferencia (MB)": None if r["peak_gpu_memory_inference_mb"] is None
                     else round(r["peak_gpu_memory_inference_mb"]),
                     "RAM do processo (MB)": round(r["process_rss_mb"]),
                     "pesos fp32 (MB)": round(r["weights_fp32_mb"], 1),
                     "checkpoint (MB)": None if r["checkpoint_mb"] is None else round(r["checkpoint_mb"], 1)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "benchmark.csv", index=False)
    from .compare import md_table
    hw = report["hardware"]
    md = [f"# Benchmark de inferencia ({stamp})",
          f"Entrada {size}x{size}; lote 1 sequencial; {warm} repeticoes de aquecimento; P50/P95 sobre "
          f"{reps} medidas na GPU (CPU: menos repeticoes). Pipeline completo = arquivo em disco -> classe prevista, "
          f"em imagens da validacao. Meta de engenharia: P95 <= {target:.0f} ms."]
    cpu_diffs = [f"{r['label']} {r['cpu_linear_max_abs_diff']:.1e}" for r in results if r["device"] == "cpu"]
    if cpu_diffs:
        md.append("\nNa CPU, as camadas lineares sao calculadas como convolucao 1x1 pelo oneDNN: a build do PyTorch "
                  "ROCm para Windows nao tem MKL, e o OpenBLAS dela deixava ConvNeXt e ViT ~30x mais lentos que o "
                  "real. A conta e a mesma; maior diferenca nos logits entre os dois caminhos: "
                  + ", ".join(cpu_diffs) + ".")
    md += [f"\nHardware: {hw.get('cpu')} ({hw.get('cpu_cores_physical')} nucleos), {hw.get('ram_total_gb')} GB RAM, "
           f"GPU {hw.get('gpu')} ({hw.get('gpu_vram_gb')} GB), {hw.get('os')}; torch {hw.get('torch')} "
           f"(HIP {hw.get('torch_hip')}).\n", md_table(df)]
    (out / "BENCHMARK.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log.info("Benchmark gravado em %s", out)
    return out
