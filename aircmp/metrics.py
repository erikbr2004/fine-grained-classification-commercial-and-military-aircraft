"""Metricas multiclasse (77 classes), analise de erros e bootstrap por grupos."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, precision_recall_fscore_support, roc_auc_score,
                             top_k_accuracy_score)


def summary_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None,
                    n_classes: int, topk=(1, 5)) -> dict:
    labels = np.arange(n_classes)
    m = {"n_samples": int(len(y_true)),
         "accuracy": float(accuracy_score(y_true, y_pred)),
         "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred))}
    for avg in ("macro", "micro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=avg,
                                                     zero_division=0)
        m[f"precision_{avg}"], m[f"recall_{avg}"], m[f"f1_{avg}"] = float(p), float(r), float(f)
    if probs is not None:
        for k in topk:
            if k > 1:
                m[f"top{k}_accuracy"] = float(top_k_accuracy_score(y_true, probs, k=k, labels=labels))
        present = np.unique(y_true)
        m["n_classes_present"] = int(len(present))
        auc = per_class_auc(y_true, probs, n_classes)
        m["roc_auc_ovr_macro"] = float(np.nanmean(auc["roc_auc"])) if auc["roc_auc"].notna().any() else None
        m["average_precision_macro"] = float(np.nanmean(auc["average_precision"])) \
            if auc["average_precision"].notna().any() else None
        onehot = np.eye(n_classes)[y_true]
        m["average_precision_micro"] = float(average_precision_score(onehot, probs, average="micro"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m["roc_auc_ovr_micro"] = float(roc_auc_score(onehot, probs, average="micro"))
            except ValueError:
                m["roc_auc_ovr_micro"] = None
        m["log_loss"] = float(-np.mean(np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1))))
    return m


def per_class_auc(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> pd.DataFrame:
    """ROC-AUC e AP one-vs-rest por classe. Classe sem positivos no conjunto -> NaN (nao aplicavel)."""
    rows = []
    for c in range(n_classes):
        pos = (y_true == c)
        if pos.sum() == 0 or pos.all():
            rows.append((np.nan, np.nan))
            continue
        rows.append((roc_auc_score(pos, probs[:, c]), average_precision_score(pos, probs[:, c])))
    return pd.DataFrame(rows, columns=["roc_auc", "average_precision"])


def per_class_table(y_true, y_pred, probs, classes: list[str]) -> pd.DataFrame:
    n = len(classes)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=np.arange(n), zero_division=0)
    df = pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f, "support": s})
    df["n_predicted"] = np.bincount(y_pred, minlength=n)
    if probs is not None:
        auc = per_class_auc(y_true, probs, n)
        df["roc_auc_ovr"] = auc["roc_auc"].to_numpy()
        df["average_precision"] = auc["average_precision"].to_numpy()
    return df


def confusion_tables(y_true, y_pred, classes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(classes)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n))
    counts = pd.DataFrame(cm, index=classes, columns=classes)
    counts.index.name = "true\\pred"
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = cm / cm.sum(axis=1, keepdims=True)
    normalized = pd.DataFrame(np.nan_to_num(norm), index=classes, columns=classes)
    normalized.index.name = "true\\pred (normalizado por linha = recall)"
    return counts, normalized


def error_analysis(y_true, y_pred, classes: list[str], commercial_label: str, top_n: int = 30) -> dict:
    n = len(classes)
    com = classes.index(commercial_label)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n))
    is_mil_true = y_true != com
    res = {}
    n_mil = int(is_mil_true.sum())
    mil_as_com = int(((y_pred == com) & is_mil_true).sum())
    n_com = int((~is_mil_true).sum())
    com_as_mil = int(((y_pred != com) & ~is_mil_true).sum())
    mil_wrong = (y_pred != y_true) & is_mil_true & (y_pred != com)
    res["militar_previsto_como_comercial"] = {"count": mil_as_com, "of_military": n_mil,
                                               "rate": mil_as_com / n_mil if n_mil else None}
    res["comercial_previsto_como_militar"] = {"count": com_as_mil, "of_commercial": n_com,
                                               "rate": com_as_mil / n_com if n_com else None}
    res["militar_confundido_com_outro_militar"] = {"count": int(mil_wrong.sum()), "of_military": n_mil,
                                                    "rate": float(mil_wrong.sum()) / n_mil if n_mil else None}
    # Composicao dos erros
    total_err = int((y_pred != y_true).sum())
    res["total_errors"] = total_err
    res["error_breakdown_pct"] = {
        "militar->comercial": 100 * mil_as_com / total_err if total_err else 0.0,
        "comercial->militar": 100 * com_as_mil / total_err if total_err else 0.0,
        "militar->outro militar": 100 * int(mil_wrong.sum()) / total_err if total_err else 0.0}
    # Por classe militar: taxa prevista como comercial
    rows = []
    for c in range(n):
        if c == com:
            continue
        sup = int(cm[c].sum())
        rows.append({"class": classes[c], "support": sup, "pred_comercial": int(cm[c, com]),
                     "rate": cm[c, com] / sup if sup else np.nan})
    res["military_to_commercial_by_class"] = sorted(rows, key=lambda d: -d["pred_comercial"])[:top_n]
    res["commercial_predicted_as"] = sorted(
        [{"class": classes[c], "count": int(cm[com, c])} for c in range(n) if c != com and cm[com, c] > 0],
        key=lambda d: -d["count"])[:top_n]
    return res


def top_confusions(y_true, y_pred, classes: list[str], top_n: int = 30) -> pd.DataFrame:
    n = len(classes)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n))
    support = cm.sum(axis=1)
    rows = [{"true": classes[i], "pred": classes[j], "count": int(cm[i, j]),
             "rate_of_true": cm[i, j] / support[i] if support[i] else np.nan}
            for i in range(n) for j in range(n) if i != j and cm[i, j] > 0]
    df = pd.DataFrame(rows, columns=["true", "pred", "count", "rate_of_true"])
    return df.sort_values(["count", "rate_of_true"], ascending=False).head(top_n).reset_index(drop=True)


def military_pair_confusions(y_true, y_pred, classes: list[str], commercial_label: str,
                             top_n: int = 30) -> pd.DataFrame:
    """Pares (nao ordenados) de modelos militares mais confundidos: A->B + B->A."""
    n = len(classes)
    com = classes.index(commercial_label)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n))
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            if com in (i, j):
                continue
            tot = cm[i, j] + cm[j, i]
            if tot:
                rows.append({"class_a": classes[i], "class_b": classes[j], "a_as_b": int(cm[i, j]),
                             "b_as_a": int(cm[j, i]), "total": int(tot)})
    df = pd.DataFrame(rows, columns=["class_a", "class_b", "a_as_b", "b_as_a", "total"])
    return df.sort_values("total", ascending=False).head(top_n).reset_index(drop=True)


# ----------------------------------------------------------------------------- bootstrap
BOOT_METRICS = ("accuracy", "balanced_accuracy", "f1_macro", "precision_macro", "recall_macro", "f1_weighted")


def _fast_metrics(y_true, y_pred, n_classes) -> dict:
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(float)
    sup = cm.sum(1).astype(float)
    pred = cm.sum(0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = np.where(sup > 0, tp / sup, 0.0)
        prec = np.where(pred > 0, tp / pred, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    present = sup > 0
    # Medias macro sobre as classes presentes em y_true ou em y_pred (convencao do scikit-learn): uma
    # reamostra do bootstrap sem nenhuma imagem de uma classe pequena nao conta essa classe como F1 = 0.
    # No conjunto completo (todas as classes presentes) e identico a media sobre todas as classes.
    seen = present | (pred > 0)
    return {"accuracy": tp.sum() / len(y_true),
            "balanced_accuracy": rec[present].mean(),
            "f1_macro": f1[seen].mean(), "precision_macro": prec[seen].mean(), "recall_macro": rec[seen].mean(),
            "f1_weighted": (f1 * sup).sum() / sup.sum()}


def group_bootstrap(y_true, preds: dict[str, np.ndarray], groups: np.ndarray, n_classes: int,
                    n_resamples: int, confidence: float, seed: int, unit: str = "group") -> dict:
    """IC percentil por bootstrap das predicoes fora da amostra.

    unit='group': reamostra grupos (duplicatas/foto-fonte) com reposicao, preservando a dependencia
    entre imagens do mesmo grupo. Para varios modelos, usa as MESMAS reamostras (bootstrap pareado),
    o que permite IC da diferenca entre modelos.
    """
    rng = np.random.default_rng(seed)
    if unit == "group":
        uniq, inv = np.unique(groups, return_inverse=True)
        members = [[] for _ in range(len(uniq))]
        for i, g in enumerate(inv):
            members[g].append(i)
        members = [np.array(m) for m in members]
    else:
        members = [np.array([i]) for i in range(len(y_true))]
    names = list(preds)
    samples = {m: {k: [] for k in BOOT_METRICS} for m in names}
    diffs = {(a, b): {k: [] for k in BOOT_METRICS} for i, a in enumerate(names) for b in names[i + 1:]}
    for _ in range(n_resamples):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[p] for p in pick])
        vals = {m: _fast_metrics(y_true[idx], preds[m][idx], n_classes) for m in names}
        for m in names:
            for k in BOOT_METRICS:
                samples[m][k].append(vals[m][k])
        for (a, b) in diffs:
            for k in BOOT_METRICS:
                diffs[(a, b)][k].append(vals[a][k] - vals[b][k])
    lo, hi = (1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100
    out = {"method": f"bootstrap percentil, {n_resamples} reamostras, unidade={unit}, nivel={confidence}",
           "models": {}, "differences": {}}
    for m in names:
        point = _fast_metrics(y_true, preds[m], n_classes)
        out["models"][m] = {k: {"point": float(point[k]), "ci_low": float(np.percentile(samples[m][k], lo)),
                                "ci_high": float(np.percentile(samples[m][k], hi))} for k in BOOT_METRICS}
    for (a, b), d in diffs.items():
        pa, pb = _fast_metrics(y_true, preds[a], n_classes), _fast_metrics(y_true, preds[b], n_classes)
        out["differences"][f"{a} - {b}"] = {
            k: {"point": float(pa[k] - pb[k]), "ci_low": float(np.percentile(v, lo)),
                "ci_high": float(np.percentile(v, hi)),
                "p_boot_two_sided": float(min(1.0, 2 * min(np.mean(np.array(v) <= 0), np.mean(np.array(v) >= 0))))}
            for k, v in d.items()}
    return out


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Teste de McNemar exato (binomial) sobre acertos pareados. Assume independencia entre imagens."""
    from scipy.stats import binomtest
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value_exact": float(p)}
