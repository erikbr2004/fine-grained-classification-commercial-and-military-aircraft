"""Metricas, analise de erros, bootstrap e balanceamento."""
import numpy as np
import torch

from aircmp import metrics as M
from aircmp.datasets import class_weight_vector, make_train_sampler

CLASSES = ["F16", "F35", "Su57", "comercial"]


def test_error_analysis_counts():
    y = np.array([0, 0, 1, 2, 3, 3, 3])
    p = np.array([3, 1, 1, 0, 3, 2, 3])
    e = M.error_analysis(y, p, CLASSES, "comercial")
    assert e["militar_previsto_como_comercial"]["count"] == 1
    assert e["comercial_previsto_como_militar"]["count"] == 1
    assert e["militar_confundido_com_outro_militar"]["count"] == 2
    assert e["total_errors"] == 4
    pairs = M.military_pair_confusions(y, p, CLASSES, "comercial")
    assert set(map(tuple, pairs[["class_a", "class_b"]].values)) == {("F16", "F35"), ("F16", "Su57")}


def test_summary_metrics_and_auc_not_applicable():
    y = np.array([0, 1, 1, 3])
    probs = np.eye(4)[[0, 1, 0, 3]] * 0.9 + 0.025
    m = M.summary_metrics(y, probs.argmax(1), probs, 4)
    assert abs(m["accuracy"] - 0.75) < 1e-9
    assert abs(m["f1_micro"] - m["accuracy"]) < 1e-9
    auc = M.per_class_auc(y, probs, 4)
    assert np.isnan(auc.loc[2, "roc_auc"])      # classe sem positivos -> nao aplicavel


def test_group_bootstrap_pairs_models():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 200)
    a = np.where(rng.random(200) < 0.8, y, (y + 1) % 4)
    b = np.where(rng.random(200) < 0.5, y, (y + 1) % 4)
    res = M.group_bootstrap(y, {"a": a, "b": b}, np.arange(200) // 2, 4, 200, 0.95, 0)
    d = res["differences"]["a - b"]["accuracy"]
    assert d["ci_low"] <= d["point"] <= d["ci_high"] and d["ci_low"] > 0
    ma = res["models"]["a"]["f1_macro"]
    assert ma["ci_low"] <= ma["point"] <= ma["ci_high"]


def test_bootstrap_macro_ignores_classes_absent_from_a_resample():
    """Classe sem imagens e sem predicoes numa reamostra nao entra como F1 = 0 (convencao do scikit-learn)."""
    from sklearn.metrics import f1_score
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    m = M._fast_metrics(y, p, 4)                       # classe 3 ausente e nunca prevista
    assert abs(m["f1_macro"] - f1_score(y, p, average="macro")) < 1e-12
    p2 = np.array([0, 3, 1, 1, 2, 0])                  # classe 3 prevista sem existir: conta como F1 = 0
    assert abs(M._fast_metrics(y, p2, 4)["f1_macro"] - f1_score(y, p2, average="macro")) < 1e-12
    full = M.summary_metrics(np.arange(4).repeat(2), np.array([0, 1, 1, 1, 2, 2, 3, 0]), None, 4)
    fast = M._fast_metrics(np.arange(4).repeat(2), np.array([0, 1, 1, 1, 2, 2, 3, 0]), 4)
    assert abs(full["f1_macro"] - fast["f1_macro"]) < 1e-12   # todas presentes: igual a media completa


def test_class_weights_and_sampler_are_deterministic():
    labels = np.array([0] * 100 + [1] * 10 + [2] * 1)
    w = class_weight_vector(labels, 3, 1.0)
    assert w[2] > w[1] > w[0] and abs(w[labels].mean() - 1) < 1e-9
    cfg = {"balancing": {"strategy": "weighted_sampler", "power": 1.0, "sampler_num_samples": None,
                         "sampler_replacement": True}}
    s1 = list(make_train_sampler(labels, 3, cfg, seed=7))
    s2 = list(make_train_sampler(labels, 3, cfg, seed=7))
    assert s1 == s2 and len(s1) == len(labels)
    counts = np.bincount(labels[s1], minlength=3)
    assert counts[2] > 10            # classe com 1 imagem e superamostrada
    cfg["balancing"]["strategy"] = "none"
    assert make_train_sampler(labels, 3, cfg, seed=7) is None


def test_mcnemar():
    a = np.array([True] * 10 + [False] * 2)
    b = np.array([False] * 10 + [True] * 2)
    r = M.mcnemar(a, b)
    assert r["a_right_b_wrong"] == 10 and r["a_wrong_b_right"] == 2 and 0 < r["p_value_exact"] < 0.05
