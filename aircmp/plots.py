"""Graficos: matrizes de confusao 77x77, curvas de treino, PR/ROC e comparacoes entre modelos."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from sklearn.metrics import auc, precision_recall_curve, roc_curve  # noqa: E402

MODEL_COLORS = {"yolo26n_cls": "#1f77b4", "yolo26m_cls": "#1f77b4", "convnext_tiny": "#d62728",
                "baseline_linear": "#7f7f7f", "resnet50": "#2a78d6", "mobilenetv4_conv_medium": "#1baf7a",
                "mobilenetv4_conv_large": "#1baf7a", "dinov3_vits16plus": "#6250d6"}
MODEL_LABELS = {"yolo26n_cls": "YOLO26n-cls", "yolo26m_cls": "YOLO26m-cls", "convnext_tiny": "ConvNeXt-Tiny",
                "baseline_linear": "Baseline (backbone congelado + linear)", "resnet50": "ResNet-50",
                "mobilenetv4_conv_medium": "MobileNetV4-Conv-Medium", "mobilenetv4_conv_large": "MobileNetV4-Conv-Large",
                "dinov3_vits16plus": "DINOv3 ViT-S+/16"}


def confusion_figure(cm: pd.DataFrame, path: Path, title: str, normalized: bool, dpi: int = 200) -> None:
    n = len(cm)
    fig, ax = plt.subplots(figsize=(max(12, n * 0.32), max(11, n * 0.30)))
    data = cm.to_numpy().astype(float)
    if normalized:
        im = ax.imshow(data, cmap="viridis", vmin=0, vmax=1)
        label = "fracao da classe verdadeira (recall na diagonal)"
    else:
        im = ax.imshow(np.where(data > 0, data, np.nan), cmap="viridis",
                       norm=LogNorm(vmin=1, vmax=max(1, data.max())))
        label = "contagem (escala log; vazio = 0)"
    ax.set_xticks(range(n), cm.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(n), cm.index, fontsize=6)
    ax.set_xlabel("classe prevista")
    ax.set_ylabel("classe verdadeira")
    ax.set_title(title)
    if n <= 80:
        for i in range(n):
            for j in range(n):
                v = data[i, j]
                if v > 0 and (not normalized or v >= 0.01):
                    txt = f"{v:.2f}".lstrip("0") if normalized else f"{int(v)}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=3.2,
                            color="white" if (normalized and v < 0.5) or (not normalized) else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label=label)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def history_figure(hist: pd.DataFrame, path: Path, title: str, best_epoch: int | None = None) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    e = hist["epoch"]
    axes[0, 0].plot(e, hist["train_loss"], "o-", label="treino (aumentado/amostrado)")
    axes[0, 0].plot(e, hist["val_loss"], "o-", label="validacao")
    axes[0, 0].set_title("Perda (entropia cruzada)")
    axes[0, 1].plot(e, hist["train_accuracy"], "o-", label="treino (aumentado/amostrado)")
    axes[0, 1].plot(e, hist["val_accuracy"], "o-", label="validacao")
    axes[0, 1].set_title("Acuracia")
    axes[1, 0].plot(e, hist["val_macro_f1"], "o-", label="F1 macro (val)")
    axes[1, 0].plot(e, hist["val_balanced_accuracy"], "o-", label="acuracia balanceada (val)")
    axes[1, 0].plot(e, hist["val_macro_precision"], "--", label="precisao macro (val)")
    axes[1, 0].plot(e, hist["val_macro_recall"], ":", label="recall macro (val)")
    axes[1, 0].set_title("Metricas macro na validacao")
    axes[1, 1].plot(e, hist["lr"], "o-")
    axes[1, 1].set_title("Learning rate (fim da epoca)")
    for ax in axes.flat:
        ax.set_xlabel("epoca")
        ax.grid(alpha=0.3)
        if best_epoch:
            ax.axvline(best_epoch, color="k", ls=":", lw=1)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.suptitle(title + (f"  (melhor epoca = {best_epoch})" if best_epoch else ""))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pr_roc_figures(y_true: np.ndarray, probs: np.ndarray, classes: list[str], commercial: str,
                   out_dir: Path, title: str, dpi: int = 150) -> dict:
    """Curvas PR e ROC one-vs-rest: micro-media, comercial e as 5 melhores/piores classes por AP.
    Com 77 classes, desenhar todas tornaria a figura ilegivel; as AUCs de todas estao nas tabelas."""
    n = len(classes)
    onehot = np.eye(n)[y_true]
    from sklearn.metrics import average_precision_score
    ap = np.array([average_precision_score(onehot[:, c], probs[:, c]) if onehot[:, c].any() else np.nan
                   for c in range(n)])
    valid = np.where(~np.isnan(ap))[0]
    order = valid[np.argsort(ap[valid])]
    chosen = list(dict.fromkeys([classes.index(commercial)] + list(order[-5:][::-1]) + list(order[:5])))
    res = {}
    for kind in ("pr", "roc"):
        fig, ax = plt.subplots(figsize=(8, 7))
        if kind == "pr":
            p, r, _ = precision_recall_curve(onehot.ravel(), probs.ravel())
            ax.plot(r, p, "k-", lw=2, label=f"micro-media (AP={average_precision_score(onehot, probs, average='micro'):.3f})")
        else:
            fpr, tpr, _ = roc_curve(onehot.ravel(), probs.ravel())
            res["roc_auc_micro"] = float(auc(fpr, tpr))
            ax.plot(fpr, tpr, "k-", lw=2, label=f"micro-media (AUC={res['roc_auc_micro']:.3f})")
            ax.plot([0, 1], [0, 1], color="0.7", ls="--")
        for c in chosen:
            if not onehot[:, c].any():
                continue
            if kind == "pr":
                p, r, _ = precision_recall_curve(onehot[:, c], probs[:, c])
                ax.plot(r, p, lw=1, label=f"{classes[c]} (AP={ap[c]:.3f})")
            else:
                fpr, tpr, _ = roc_curve(onehot[:, c], probs[:, c])
                ax.plot(fpr, tpr, lw=1, label=f"{classes[c]} (AUC={auc(fpr, tpr):.3f})")
        ax.set_xlabel("recall" if kind == "pr" else "taxa de falsos positivos")
        ax.set_ylabel("precisao" if kind == "pr" else "taxa de verdadeiros positivos")
        ax.set_title(f"{title} - {'Precisao-Recall' if kind == 'pr' else 'ROC'} (one-vs-rest)\n"
                     "comercial + 5 melhores e 5 piores classes por AP")
        ax.legend(fontsize=7, loc="lower left" if kind == "pr" else "lower right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"{kind}_curves.png", dpi=dpi)
        plt.close(fig)
    return res


def comparison_bars(summary: pd.DataFrame, path: Path, metrics: list[str]) -> None:
    """summary: linhas = modelos; colunas <metric>_mean, <metric>_std, <metric>_oof, <metric>_ci_low/high."""
    fig, ax = plt.subplots(figsize=(max(8, 2.2 * len(metrics)), 5))
    models = list(summary.index)
    w = 0.8 / len(models)
    x = np.arange(len(metrics))
    for k, m in enumerate(models):
        mean = [summary.loc[m, f"{mt}_mean"] for mt in metrics]
        std = [summary.loc[m, f"{mt}_std"] for mt in metrics]
        ax.bar(x + k * w, mean, w, yerr=std, capsize=3, label=MODEL_LABELS.get(m, m),
               color=MODEL_COLORS.get(m))
        for xi, v in zip(x + k * w, mean):
            ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x + w * (len(models) - 1) / 2, metrics)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("media entre folds (barra de erro = desvio padrao)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def per_class_f1_figure(per_class: pd.DataFrame, path: Path) -> None:
    """per_class: index = classe, colunas = modelos (F1 OOF)."""
    order = per_class.mean(axis=1).sort_values().index
    fig, ax = plt.subplots(figsize=(10, max(8, 0.18 * len(order))))
    y = np.arange(len(order))
    for m in per_class.columns:
        ax.plot(per_class.loc[order, m], y, "o", ms=3.5, label=MODEL_LABELS.get(m, m), color=MODEL_COLORS.get(m))
    ax.set_yticks(y, order, fontsize=6)
    ax.set_xlabel("F1 por classe (predicoes fora da amostra, todos os folds)")
    ax.set_xlim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def per_fold_figure(per_fold: pd.DataFrame, path: Path, metric: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m, g in per_fold.groupby("model"):
        g = g.sort_values("fold")
        ax.plot(g["fold"], g[metric], "o-", label=MODEL_LABELS.get(m, m), color=MODEL_COLORS.get(m))
    ax.set_xlabel("fold de teste (rodada)")
    ax.set_ylabel(metric)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def class_distribution_figure(counts: pd.DataFrame, path: Path) -> None:
    c = counts.sort_values("n_images")
    fig, ax = plt.subplots(figsize=(10, max(8, 0.17 * len(c))))
    ax.barh(range(len(c)), c["n_images"], color=["#d62728" if i == "comercial" else "#1f77b4" for i in c.index])
    ax.set_yticks(range(len(c)), c.index, fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("imagens validas (escala log)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
