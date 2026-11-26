"""Geracao dos artefatos de avaliacao de um modelo em um fold (ou das predicoes fora da amostra)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from . import metrics as M
from . import plots as P


def predictions_frame(df: pd.DataFrame, probs: np.ndarray, classes: list[str], model: str,
                      fold: int | None, split: str) -> pd.DataFrame:
    pred = probs.argmax(1)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    out = pd.DataFrame({
        "path": df["path"].to_numpy(), "true_label": df["label"].to_numpy(),
        "true_idx": df["class_idx"].to_numpy(), "pred_label": [classes[i] for i in pred], "pred_idx": pred,
        "confidence": probs.max(1), "prob_true_class": probs[np.arange(len(df)), df["class_idx"].to_numpy()],
        "correct": pred == df["class_idx"].to_numpy(),
        "top5": ["|".join(f"{classes[j]}:{probs[i, j]:.4f}" for j in top5[i]) for i in range(len(df))],
        "model": model, "fold": fold if fold is not None else df["fold"].to_numpy(), "split": split,
        "group_id": df["group_id"].to_numpy()})
    probs_df = pd.DataFrame(probs.astype(np.float32), columns=[f"p_{c}" for c in classes])
    return pd.concat([out, probs_df], axis=1)


def probs_from_predictions(pred_df: pd.DataFrame, classes: list[str]) -> np.ndarray:
    return pred_df[[f"p_{c}" for c in classes]].to_numpy(dtype=np.float64)


def evaluate_split(pred_df: pd.DataFrame, classes: list[str], cfg: dict, out_dir: Path, title: str,
                   prefix: str = "", figures: bool = True, extra: dict | None = None) -> dict:
    """Escreve metricas, tabelas e figuras para um conjunto de predicoes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ecfg = cfg["evaluation"]
    commercial = cfg["data"]["commercial_label"]
    n = len(classes)
    y = pred_df["true_idx"].to_numpy().astype(int)
    yp = pred_df["pred_idx"].to_numpy().astype(int)
    probs = probs_from_predictions(pred_df, classes)
    summ = M.summary_metrics(y, yp, probs, n, tuple(ecfg["topk"]))
    per_class = M.per_class_table(y, yp, probs, classes)
    counts, normalized = M.confusion_tables(y, yp, classes)
    err = M.error_analysis(y, yp, classes, commercial, ecfg["top_confusions"])
    topc = M.top_confusions(y, yp, classes, ecfg["top_confusions"])
    pairs = M.military_pair_confusions(y, yp, classes, commercial, ecfg["top_confusions"])

    per_class.to_csv(out_dir / f"{prefix}per_class_metrics.csv", index=False)
    counts.to_csv(out_dir / f"{prefix}confusion_counts.csv")
    normalized.round(5).to_csv(out_dir / f"{prefix}confusion_normalized.csv")
    topc.to_csv(out_dir / f"{prefix}top_confusions.csv", index=False)
    pairs.to_csv(out_dir / f"{prefix}military_pair_confusions.csv", index=False)
    with open(out_dir / f"{prefix}classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(y, yp, labels=np.arange(n), target_names=classes, digits=4,
                                      zero_division=0))
    with open(out_dir / f"{prefix}error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(err, f, ensure_ascii=False, indent=1, default=float)
    notes = {
        "roc_auc/average_precision": "one-vs-rest por classe a partir das probabilidades softmax; classe sem "
                                     "exemplos positivos no conjunto -> NaN (nao aplicavel); macro = media "
                                     "das classes aplicaveis",
        "micro": "em classificacao multiclasse de rotulo unico, precisao/recall/F1 micro = acuracia",
        "balanced_accuracy": "media do recall por classe",
    }
    if figures:
        dpi = int(ecfg.get("figure_dpi", 200))
        P.confusion_figure(counts, out_dir / f"{prefix}confusion_counts.png", f"{title} - contagens", False, dpi)
        P.confusion_figure(normalized, out_dir / f"{prefix}confusion_normalized.png",
                           f"{title} - normalizada por linha", True, dpi)
        if not prefix:
            P.pr_roc_figures(y, probs, classes, commercial, out_dir, title)
    result = {"metrics": summ, "error_analysis_summary": {k: v for k, v in err.items()
                                                          if not isinstance(v, list)},
              "notes": notes, **(extra or {})}
    with open(out_dir / f"{prefix}metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, default=float)
    return result
