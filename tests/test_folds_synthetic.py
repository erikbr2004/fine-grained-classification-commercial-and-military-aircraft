"""Invariantes do construtor de folds em um dataset sintetico controlado."""
import pandas as pd
import pytest

from aircmp.folds import load_index, load_round, make_folds, round_roles, subset_round, verify_manifests


def _all_checks(res):
    return {k: v["passed"] for k, v in res["checks"].items()}


def test_round_roles_cover_each_fold_once():
    k = 7
    tests = [round_roles(r, k)["test"] for r in range(k)]
    vals = [round_roles(r, k)["val"] for r in range(k)]
    assert sorted(tests) == list(range(k)) and sorted(vals) == list(range(k))
    for r in range(k):
        ro = round_roles(r, k)
        assert ro["test"] != ro["val"] and len(ro["train"]) == k - 2
        assert set(ro["train"]).isdisjoint({ro["test"], ro["val"]})


def test_make_folds_invariants(synthetic_cfg_cv):
    out = make_folds(synthetic_cfg_cv, workers=2)
    res = verify_manifests(out)
    assert all(_all_checks(res).values()), res
    idx = load_index(out)
    ok = idx[idx.status == "ok"]

    # conflito de rotulo -> excluido pela politica padrao
    excl = idx[idx.status != "ok"]
    assert set(excl.exclude_reason) == {"conflito_rotulo_duplicata"} and len(excl) == 2

    # duplicata exata com nome diferente fica no mesmo fold
    for c in ["Alpha", "Bravo", "Charlie"]:
        pair = ok[(ok.label == c) & ok.path.str.contains(r"[\\/](?:0|copia_de_0)\.jpg$", regex=True)]
        assert len(pair) == 2 and pair.fold.nunique() == 1 and pair.group_id.nunique() == 1

    # recortes da mesma foto-fonte no mesmo fold
    src = ok[ok.source_id != ""]
    assert (src.groupby("source_id").fold.nunique() == 1).all()

    # cada imagem: teste 1x, validacao 1x, nunca as duas na mesma rodada; rodadas particionam o conjunto
    test_seen, val_seen = [], []
    for r in range(7):
        p = load_round(out, r)
        s = {k: set(v.path) for k, v in p.items()}
        assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])
        assert s["train"] | s["val"] | s["test"] == set(ok.path)
        test_seen += list(s["test"])
        val_seen += list(s["val"])
    assert pd.Series(test_seen).value_counts().eq(1).all() and len(test_seen) == len(ok)
    assert pd.Series(val_seen).value_counts().eq(1).all() and len(val_seen) == len(ok)


def test_manifests_are_reused_not_resampled(synthetic_cfg_cv):
    out1 = make_folds(synthetic_cfg_cv, workers=2)
    before = (out1 / "dataset_index.csv").read_bytes()
    out2 = make_folds(synthetic_cfg_cv, workers=2)
    assert out1 == out2 and (out2 / "dataset_index.csv").read_bytes() == before


def test_force_does_not_overwrite(synthetic_cfg_cv):
    make_folds(synthetic_cfg_cv, workers=2)
    with pytest.raises(FileExistsError):
        make_folds(synthetic_cfg_cv, force=True, workers=2)


def test_majority_and_keep_one_policies(synthetic_cfg_cv):
    cfg = dict(synthetic_cfg_cv)
    cfg["duplicates"] = dict(cfg["duplicates"], conflict_policy="majority", same_label_policy="keep_one")
    out = make_folds(cfg, workers=2)
    idx = load_index(out)
    reasons = idx[idx.status != "ok"].exclude_reason.value_counts().to_dict()
    assert reasons.get("conflito_rotulo_empate") == 2          # 1 x 1 -> empate -> exclui ambos
    assert reasons.get("duplicata_mesmo_rotulo") == 5          # uma copia removida por classe militar
    ok = idx[idx.status == "ok"]
    assert not ok.duplicated(["digest", "label"]).any()


def test_quick_subset_keeps_separation(synthetic_cfg_cv):
    out = make_folds(synthetic_cfg_cv, workers=2)
    parts = subset_round(load_round(out, 0), {"train": 3, "val": 1, "test": 1}, 42, 0)
    s = {k: set(v.path) for k, v in parts.items()}
    assert not (s["train"] & s["val"] or s["train"] & s["test"] or s["val"] & s["test"])
    assert parts["test"].groupby("label").size().eq(1).all()
    full = load_round(out, 0)
    assert s["test"] <= set(full["test"].path) and s["train"] <= set(full["train"].path)


