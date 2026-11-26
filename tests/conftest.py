import copy
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aircmp.config import PROJECT_ROOT, deep_merge, load_config


def _img(path: Path, seed: int):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (24, 40, 3), dtype=np.uint8)).save(path)


def _make_dataset(root: Path) -> tuple[Path, Path]:
    """Dataset sintetico (gerado em tmp, nunca toca nos dados reais) com copias renomeadas, recortes da
    mesma foto-fonte e um conflito de rotulo."""
    mil, com = root / "Mil", root / "Com"
    seed = 0
    for i, c in enumerate(["Alpha", "Bravo", "Charlie", "Delta", "Echo"]):
        (mil / c).mkdir(parents=True)
        for k in range(12 + 6 * i):
            seed += 1
            _img(mil / c / f"{k}.jpg", seed)
        src = f"{i:032x}"                       # 3 recortes da mesma foto-fonte (md5 ficticio)
        for k in range(3):
            seed += 1
            _img(mil / c / f"{src}_{k}.jpg", seed)
        shutil.copyfile(mil / c / "0.jpg", mil / c / "copia_de_0.jpg")   # copia exata com outro nome
    com.mkdir()
    for k in range(40):
        seed += 1
        _img(com / f"TF_{k}.jpg", seed)
    shutil.copyfile(mil / "Alpha" / "1.jpg", mil / "Bravo" / "conflito.jpg")   # mesmo arquivo em 2 classes
    return mil, com


def _cfg_for(tmp_path: Path, extra: dict) -> dict:
    mil, com = _make_dataset(tmp_path)
    base = load_config(PROJECT_ROOT / "config.yaml")
    cfg = deep_merge(base, {
        "paths": {"military_dir": str(mil), "commercial_dir": str(com),
                  "manifests_dir": str(tmp_path / "manifests"), "outputs_dir": str(tmp_path / "outputs"),
                  "cache_dir": str(tmp_path / "cache")},
        "data": {"expected_num_classes": 6},
    })
    return copy.deepcopy(deep_merge(cfg, extra))


@pytest.fixture
def synthetic_cfg(tmp_path):
    """Config do protocolo (holdout) apontando para o dataset sintetico."""
    return _cfg_for(tmp_path, {})


@pytest.fixture
def synthetic_cfg_cv(tmp_path):
    """Config da fase exploratoria (validacao cruzada de 7 rodadas) apontando para o dataset sintetico."""
    return _cfg_for(tmp_path, {"split": {"mode": "cv"}, "data": {"min_groups_per_class": 7},
                               "evaluation": {"test_policy": "open"}})
