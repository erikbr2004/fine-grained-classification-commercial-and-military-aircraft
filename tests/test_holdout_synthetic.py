"""Particao holdout 70/15/15 num dataset sintetico: grupos indivisiveis, metas por classe, reutilizacao,
deteccao de vazamento e imagens originais intactas."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aircmp.config import deep_merge, resolve_path
from aircmp.split import (SPLITS, assign_holdout, check_groups_per_class, fingerprint_for, load_index_any,
                          load_split, make_split, manifest_dir_for, minority_classes, partitions, subset_parts,
                          verify_any)

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def _digests(*roots: Path) -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for root in roots for p in sorted(root.rglob("*")) if p.is_file()}


def test_holdout_invariants(synthetic_cfg):
    mil, com = resolve_path(synthetic_cfg, "military_dir"), resolve_path(synthetic_cfg, "commercial_dir")
    before = _digests(mil, com)
    out = make_split(synthetic_cfg, workers=2)
    assert out == manifest_dir_for(synthetic_cfg) and out.name.startswith("holdout_70-15-15_seed42_")
    assert json.loads((out / "verification.json").read_text(encoding="utf-8"))["all_passed"]
    assert verify_any(out)["all_passed"]
    assert _digests(mil, com) == before                      # nada copiado, movido ou alterado
    idx = load_index_any(out)
    ok = idx[idx.status == "ok"]

    excl = idx[idx.status != "ok"]                           # conflito de rotulo: excluido e sem particao
    assert len(excl) == 2 and (excl.split == "").all()
    for c in ["Alpha", "Bravo", "Charlie", "Delta", "Echo"]:  # copia exata com outro nome: mesma particao
        pair = ok[(ok.label == c) & ok.path.str.contains(r"[\\/](?:0|copia_de_0)\.jpg$", regex=True)]
        assert len(pair) == 2 and pair.split.nunique() == 1
    src = ok[ok.source_id != ""]                             # recortes da mesma foto-fonte: mesma particao
    assert len(src) == 15 and (src.groupby("source_id").split.nunique() == 1).all()

    t = pd.crosstab(ok.label, ok.split)
    for s, r in RATIOS.items():                              # toda classe nas 3 particoes, perto da meta
        assert (t[s] > 0).all()
        assert ((t[s] - r * t.sum(1)).abs() <= 3).all(), t
    parts = load_split(out)
    sets = {s: set(df.path) for s, df in parts.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    assert set().union(*sets.values()) == set(ok.path)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["fingerprint"] == fingerprint_for(out) and sum(meta["n_per_split"].values()) == len(ok)
    images = set(before.values())                            # nenhuma copia de imagem nos manifests
    assert not any(hashlib.sha256(p.read_bytes()).hexdigest() in images for p in out.rglob("*") if p.is_file())


def test_holdout_is_reused_and_detects_changed_data(synthetic_cfg):
    out1 = make_split(synthetic_cfg, workers=2)
    before = (out1 / "dataset_index.csv").read_bytes()
    out2 = make_split(synthetic_cfg, workers=2)
    assert out1 == out2 and (out2 / "dataset_index.csv").read_bytes() == before
    mil = resolve_path(synthetic_cfg, "military_dir")        # dataset sintetico em tmp, nunca o real
    shutil.copyfile(mil / "Echo" / "2.jpg", mil / "Echo" / "nova.jpg")
    with pytest.raises(RuntimeError, match="mudou"):
        make_split(synthetic_cfg, workers=2)


def test_split_settings_define_the_directory(synthetic_cfg):
    a = manifest_dir_for(synthetic_cfg)
    b = manifest_dir_for(deep_merge(synthetic_cfg, {"split": {"seed": 7}}))
    c = manifest_dir_for(deep_merge(synthetic_cfg, {"split": {"ratios": {"train": 0.8, "val": 0.1, "test": 0.1}}}))
    d = manifest_dir_for(deep_merge(synthetic_cfg, {"seed": 43}))   # semente de treino nao muda a particao
    assert len({a, b, c}) == 3 and d == a and c.name.startswith("holdout_80-10-10_")


def test_verification_detects_a_leak(synthetic_cfg, tmp_path):
    out = make_split(synthetic_cfg, workers=2)
    bad = tmp_path / "particao_adulterada"
    shutil.copytree(out, bad)
    idx = load_index_any(bad)
    i = idx.index[idx.path.str.endswith("copia_de_0.jpg") & (idx.label == "Echo")][0]
    idx.loc[i, "split"] = "train" if idx.loc[i, "split"] != "train" else "test"
    idx.to_csv(bad / "dataset_index.csv", index=False)
    res = verify_any(bad)
    assert not res["all_passed"]
    for check in ("grupo_em_uma_unica_particao", "hash_identico_em_uma_unica_particao",
                  "arquivos_de_particao_iguais_ao_indice"):
        assert not res["checks"][check]["passed"], check


def _toy_index(seed=0):
    rng = np.random.default_rng(seed)
    rows, gid = [], 0
    for c, n in enumerate([200, 60, 21, 9]):
        k = 0
        while k < n:
            for _ in range(int(min(n - k, rng.choice([1, 1, 1, 2, 3])))):
                rows.append({"path": f"/x/{c}/{k}.jpg", "class_idx": c, "group_id": f"g{gid}", "status": "ok"})
                k += 1
            gid += 1
    rows.append({"path": "/x/excluida.jpg", "class_idx": 0, "group_id": "gx", "status": "excluded"})
    return pd.DataFrame(rows)


def test_assign_holdout_meets_class_targets_deterministically():
    idx = _toy_index()
    a = assign_holdout(idx, RATIOS, 42)
    assert a.equals(assign_holdout(idx, RATIOS, 42))
    assert a.iloc[-1] == ""
    ok = idx.status == "ok"
    assert (idx[ok].assign(s=a[ok]).groupby("group_id").s.nunique() == 1).all()
    t = pd.crosstab(idx[ok].class_idx, a[ok])
    for s, r in RATIOS.items():
        assert ((t[s] - r * t.sum(1)).abs() <= 3).all(), t


def test_class_with_too_few_groups_is_rejected():
    idx = pd.DataFrame({"path": list("abcd"), "label": ["A", "A", "A", "B"], "group_id": ["1", "1", "2", "3"],
                        "status": "ok"})
    with pytest.raises(ValueError, match="menos de 3 grupos"):
        check_groups_per_class(idx, {"data": {"min_groups_per_class": 3}})


def test_minority_partitions_and_quick_subset(synthetic_cfg):
    out = make_split(synthetic_cfg, workers=2)
    assert minority_classes(out, 2) == ["Alpha", "Bravo"]     # 15 e 22 imagens validas
    runs = list(partitions(synthetic_cfg, out))
    assert len(runs) == 1
    run_id, parts, seed, info = runs[0]
    assert run_id == "holdout" and seed == synthetic_cfg["seed"] and info == {"partition": "holdout"}
    small = subset_parts(parts, {"train": 3, "val": 1, "test": 1}, 42)
    assert small["val"].groupby("label").size().eq(1).all() and small["train"].groupby("label").size().le(3).all()
    for s in SPLITS:
        assert set(small[s].path) <= set(parts[s].path)
