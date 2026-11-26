"""Ambiente: sementes, dispositivo, versoes de bibliotecas e logging."""
from __future__ import annotations

import importlib
import logging
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = False
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_device(cfg: dict) -> torch.device:
    d = cfg.get("device", "auto")
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if d.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device=cuda solicitado mas nenhuma GPU disponivel no PyTorch")
    return torch.device(d)


def library_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform(),
           "processor": platform.processor()}
    for mod in ("torch", "torchvision", "timm", "ultralytics", "sklearn", "numpy", "pandas", "PIL",
                "matplotlib", "scipy", "yaml"):
        try:
            out[mod] = importlib.import_module(mod).__version__
        except Exception as e:  # noqa: BLE001
            out[mod] = f"indisponivel ({e})"
    out["torch_hip"] = getattr(torch.version, "hip", None)
    out["torch_cuda"] = torch.version.cuda
    out["gpu_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        out["gpu_name"] = torch.cuda.get_device_name(0)
        out["gpu_total_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
    return out


def _powershell_json(command: str):
    """Consulta WMI/CIM no Windows (somente leitura). Retorna None fora do Windows ou em caso de erro."""
    if os.name != "nt":
        return None
    import json
    import subprocess
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", f"{command} | ConvertTo-Json -Compress"],
                             capture_output=True, text=True, timeout=30)
        return json.loads(out.stdout) if out.stdout.strip() else None
    except Exception:  # noqa: BLE001
        return None


def hardware_info() -> dict:
    """CPU, nucleos, RAM, GPU/VRAM, versao do driver de video e sistema operacional."""
    import psutil
    info = {"os": platform.platform(), "os_version": platform.version(), "python": sys.version.split()[0],
            "cpu": platform.processor(), "cpu_cores_physical": psutil.cpu_count(logical=False),
            "cpu_cores_logical": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / 1024**3, 2),
            "torch": torch.__version__, "torch_hip": getattr(torch.version, "hip", None),
            "torch_cuda": torch.version.cuda, "torch_threads": torch.get_num_threads()}
    cpu = _powershell_json("Get-CimInstance Win32_Processor | Select-Object -First 1 Name")
    if isinstance(cpu, dict) and cpu.get("Name"):
        info["cpu"] = cpu["Name"].strip()
    gpus = _powershell_json("Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, DriverDate")
    if gpus:
        info["video_controllers"] = gpus if isinstance(gpus, list) else [gpus]
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_vram_gb"] = round(p.total_memory / 1024**3, 2)
    return info


def code_version(project_root: Path) -> dict:
    """Versao do codigo: hash SHA-256 dos fontes (aircmp, scripts, configs e experimentos) e, se o Git
    estiver instalado e o projeto for um repositorio, o commit atual."""
    import hashlib
    import subprocess
    files = sorted([*project_root.glob("aircmp/*.py"), *project_root.glob("scripts/*.py"),
                    project_root / "config.yaml", *project_root.glob("experiments/**/*.yaml")])
    h = hashlib.sha256()
    for f in files:
        if f.exists():
            h.update(f.relative_to(project_root).as_posix().encode())
            h.update(f.read_bytes())
    out = {"source_sha256": h.hexdigest()[:16], "n_files": len(files), "git_commit": None, "git_dirty": None}
    try:
        r = subprocess.run(["git", "-C", str(project_root), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=10)
        if r.returncode == 0:
            out["git_commit"] = r.stdout.strip()
            s = subprocess.run(["git", "-C", str(project_root), "status", "--porcelain"], capture_output=True,
                               text=True, timeout=10)
            out["git_dirty"] = bool(s.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass   # Git nao instalado: fica so o hash dos fontes
    return out


def snapshot_code(project_root: Path, dest_zip: Path) -> Path:
    """Copia compactada dos fontes usados numa execucao (para reproduzir sem depender do Git)."""
    import zipfile
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted([*project_root.glob("aircmp/*.py"), *project_root.glob("scripts/*.py"),
                         project_root / "config.yaml", *project_root.glob("experiments/**/*.yaml"),
                         project_root / "requirements.txt"]):
            if f.exists():
                z.write(f, f.relative_to(project_root).as_posix())
    return dest_zip


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), handlers=handlers, force=True,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("PIL", "matplotlib", "urllib3", "httpx", "httpcore", "huggingface_hub", "timm", "httpx2", "httpcore2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
