"""Consolidacao fora da amostra (out-of-fold), media/desvio entre folds, bootstrap e comparacao de modelos."""
from __future__ import annotations

import json
import logging
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from . import plots as P
from .evaluate import evaluate_split
from .folds import load_classes, load_index
from .runner import experiment_dir, require_manifests

log = logging.getLogger(__name__)

FOLD_METRICS = ["accuracy", "balanced_accuracy", "f1_macro", "precision_macro", "recall_macro",
                "f1_weighted", "precision_weighted", "recall_weighted", "f1_micro", "top5_accuracy",
                "roc_auc_ovr_macro", "average_precision_macro", "log_loss"]


def completed_folds(exp: Path, model: str) -> list[int]:
    d = exp / model
    if not d.exists():
        return []
    return sorted(int(p.parent.name.split("_")[1]) for p in d.glob("fold_*/DONE.json"))


def aggregate(cfg: dict, models: list[str]) -> Path:
    mdir = require_manifests(cfg)
    classes = load_classes(mdir)
    exp = experiment_dir(cfg)
    comp = exp / "comparison"
    comp.mkdir(parents=True, exist_ok=True)
    n = len(classes)
    index = load_index(mdir)
    n_valid = int((index["status"] == "ok").sum())
    rows, oof, oof_res, fold_lists = [], {}, {}, {}
    for m in models:
        folds = completed_folds(exp, m)
        if not folds:
            log.warning("Nenhum fold concluido para %s", m)
            continue
        fold_lists[m] = folds
        parts = []
        for f in folds:
            fdir = exp / m / f"fold_{f}"
            res = json.loads((fdir / "metrics.json").read_text(encoding="utf-8"))
            row = {"model": m, "fold": f, **{k: res["metrics"].get(k) for k in FOLD_METRICS}}
            row.update({f"timing_{k}": v for k, v in res.get("timing", {}).items() if not isinstance(v, str)})
            row.update({f"memory_{k}": v for k, v in res.get("memory", {}).items()})
            mi = res.get("model_info", {})
            row.update({"params_total": mi.get("params_total"), "params_trainable": mi.get("params_trainable")})
            row.update({f"err_{k}": v.get("rate") for k, v in res.get("error_analysis_summary", {}).items()
                        if isinstance(v, dict) and "rate" in v})
            rows.append(row)
            parts.append(pd.read_csv(fdir / "predictions_test.csv"))
        preds = pd.concat(parts, ignore_index=True)
        if preds["path"].duplicated().any():
            raise RuntimeError(f"{m}: imagem repetida nas predicoes de teste de folds diferentes (vazamento?)")
        odir = exp / m / "oof"
        odir.mkdir(exist_ok=True)
        preds.to_csv(odir / "oof_predictions.csv", index=False, float_format="%.6g")
        title = f"{P.MODEL_LABELS.get(m, m)} - fora da amostra ({len(folds)} folds)"
        oof_res[m] = evaluate_split(preds, classes, cfg, odir, title,
                                    extra={"folds": folds, "n_predictions": int(len(preds)),
                                           "coverage_of_valid_images": len(preds) / n_valid})
        oof[m] = preds.set_index("path")
    if not rows:
        raise RuntimeError("Nada para agregar: nenhum fold concluido.")
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(comp / "per_fold_metrics.csv", index=False)

    # Media e desvio padrao (amostral, ddof=1) entre folds + metricas OOF
    num_cols = [c for c in per_fold.columns if c not in ("model", "fold")]
    agg = per_fold.groupby("model")[num_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    for m in agg.index:
        for k in FOLD_METRICS:
            agg.loc[m, f"{k}_oof"] = oof_res[m]["metrics"].get(k)
        agg.loc[m, "n_folds"] = len(fold_lists[m])
    agg = agg.reindex([m for m in models if m in agg.index])
    agg.to_csv(comp / "summary_mean_std_oof.csv")

    # Comparacao apenas sobre imagens avaliadas por TODOS os modelos (mesmos folds)
    names = list(oof)
    common = sorted(set.intersection(*(set(df.index) for df in oof.values())))
    result: dict = {"models": names, "folds_per_model": fold_lists, "n_common_predictions": len(common)}
    if common:
        base = oof[names[0]].loc[common]
        y = base["true_idx"].to_numpy().astype(int)
        groups = base["group_id"].to_numpy()
        preds_c = {m: oof[m].loc[common, "pred_idx"].to_numpy().astype(int) for m in names}
        b = cfg["evaluation"]["bootstrap"]
        result["bootstrap"] = M.group_bootstrap(y, preds_c, groups, n, int(b["n_resamples"]),
                                                float(b["confidence"]), int(b["seed"]), b.get("unit", "group"))
        result["mcnemar"] = {f"{a} vs {c}": M.mcnemar(preds_c[a] == y, preds_c[c] == y)
                             for a, c in combinations(names, 2)}
        # Wilcoxon pareado por fold (n = numero de folds; com 7 folds o menor p bilateral possivel e 0.0156)
        from scipy.stats import wilcoxon
        wil = {}
        for a, c in combinations(names, 2):
            fa = per_fold[per_fold.model == a].set_index("fold")
            fc = per_fold[per_fold.model == c].set_index("fold")
            fs = sorted(set(fa.index) & set(fc.index))
            if len(fs) >= 5:
                d = fa.loc[fs, "f1_macro"] - fc.loc[fs, "f1_macro"]
                try:
                    wil[f"{a} vs {c}"] = {"n_folds": len(fs), "mean_diff_f1_macro": float(d.mean()),
                                          "p_value": float(wilcoxon(d).pvalue)}
                except ValueError as e:
                    wil[f"{a} vs {c}"] = {"n_folds": len(fs), "erro": str(e)}
        result["wilcoxon_f1_macro_per_fold"] = wil
        # F1 por classe (OOF) lado a lado
        pc = pd.DataFrame({m: pd.read_csv(exp / m / "oof" / "per_class_metrics.csv").set_index("class")["f1"]
                           for m in names})
        pc.to_csv(comp / "per_class_f1_oof.csv")
        P.per_class_f1_figure(pc, comp / "per_class_f1_oof.png")
    # Erros por tipo
    err_rows = []
    for m in names:
        e = json.loads((exp / m / "oof" / "error_analysis.json").read_text(encoding="utf-8"))
        err_rows.append({"model": m,
                         "militar->comercial (n)": e["militar_previsto_como_comercial"]["count"],
                         "militar->comercial (taxa)": e["militar_previsto_como_comercial"]["rate"],
                         "comercial->militar (n)": e["comercial_previsto_como_militar"]["count"],
                         "comercial->militar (taxa)": e["comercial_previsto_como_militar"]["rate"],
                         "militar->outro militar (n)": e["militar_confundido_com_outro_militar"]["count"],
                         "militar->outro militar (taxa)": e["militar_confundido_com_outro_militar"]["rate"],
                         "erros totais": e["total_errors"]})
    pd.DataFrame(err_rows).to_csv(comp / "error_types_oof.csv", index=False)
    with open(comp / "statistics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, default=float)
    P.comparison_bars(agg, comp / "metrics_mean_std.png",
                      ["accuracy", "balanced_accuracy", "f1_macro", "precision_macro", "recall_macro"])
    for metric in ("f1_macro", "accuracy", "balanced_accuracy"):
        P.per_fold_figure(per_fold, comp / f"per_fold_{metric}.png", metric)
    log.info("Agregacao gravada em %s", comp)
    return comp
