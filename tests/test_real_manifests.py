"""Verificacoes sobre a particao holdout REAL (pulado se `make-split` ainda nao foi executado)."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from aircmp.config import load_config, resolve_path
from aircmp.split import (load_classes_any, load_index_any, load_split, manifest_dir_for, minority_classes,
                          verify_holdout)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


@pytest.fixture(scope="module")
def real():
    cfg = load_config()
    mdir = manifest_dir_for(cfg)
    if not (mdir / "dataset_index.csv").exists():
        pytest.skip("particao holdout real ainda nao gerada (python -m aircmp make-split)")
    return cfg, mdir


def test_all_verifications_pass(real):
    _, mdir = real
    res = verify_holdout(mdir)
    failed = {k: v for k, v in res["checks"].items() if not v["passed"]}
    assert not failed, failed


def test_77_classes_and_commercial(real):
    cfg, mdir = real
    classes = load_classes_any(mdir)
    assert len(classes) == 77 and classes[-1] == cfg["data"]["commercial_label"]
    mil = resolve_path(cfg, "military_dir")
    assert sorted(classes[:-1], key=str.lower) == sorted((d.name for d in mil.iterdir() if d.is_dir()), key=str.lower)


def test_all_paths_point_to_original_data(real):
    cfg, mdir = real
    idx = load_index_any(mdir)
    roots = (str(resolve_path(cfg, "military_dir")), str(resolve_path(cfg, "commercial_dir")))
    assert idx["path"].map(lambda p: Path(p).is_absolute() and p.startswith(roots)).all()
    com = idx[idx.label == cfg["data"]["commercial_label"]]
    assert com["path"].str.startswith(roots[1]).all()
    assert idx[idx.label != cfg["data"]["commercial_label"]]["path"].str.startswith(roots[0]).all()


def test_holdout_proportions_overall_and_per_class(real):
    _, mdir = real
    parts = load_split(mdir)
    n = sum(len(p) for p in parts.values())
    for s, r in RATIOS.items():
        assert abs(len(parts[s]) / n - r) < 0.005
        assert parts[s]["label"].nunique() == 77
    t = pd.read_csv(mdir / "split_counts_by_class.csv", index_col=0).drop(index="__TOTAL__")
    for s, r in RATIOS.items():                     # pior caso medido: 0,37 p.p. (KIZILELMA)
        assert ((t[f"pct_{s}"] - 100 * r).abs() <= 1.0).all(), t[f"pct_{s}"].describe()
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    assert meta["ratios"] == RATIOS and meta["seed"] == 42 and sum(meta["n_per_split"].values()) == n


def test_minority_classes_rule(real):
    _, mdir = real
    minority = minority_classes(mdir, 19)
    sizes = pd.read_csv(mdir / "class_sizes.csv", index_col=0)["n_images"]
    assert len(minority) == 19 and sizes[minority].max() <= sizes.drop(index=minority).min()


def test_no_image_copies_in_project_outputs(real):
    """Nenhum arquivo de imagem nas pastas do projeto tem o conteudo (SHA-256) de uma imagem do dataset.
    Os .png gerados (graficos) sao permitidos; copias das imagens originais nao."""
    cfg, mdir = real
    dataset_digests = set(load_index_any(mdir)["digest"])
    algo = cfg["duplicates"]["hash_algorithm"]
    for key in ("outputs_dir", "manifests_dir", "cache_dir", "weights_dir"):
        d = resolve_path(cfg, key)
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXT:
                assert hashlib.new(algo, p.read_bytes()).hexdigest() not in dataset_digests, f"copia: {p}"
