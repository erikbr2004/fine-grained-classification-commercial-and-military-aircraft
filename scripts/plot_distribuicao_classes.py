"""Graficos da distribuicao das imagens de cada classe em treino, validacao e teste.

Le os arquivos train.csv, val.csv e test.csv da particao holdout e gera:
  1. distribuicao_contagens   - barras empilhadas por classe (numero de imagens em cada particao)
  2. distribuicao_proporcoes  - proporcao de cada classe em cada particao, com as metas 70% e 85%
  3. distribuicao_paineis     - um painel por particao, mesma ordem de classes
  4. distribuicao_por_classe.csv - tabela com contagens e percentuais (acompanha os graficos)

Uso (na pasta aircraft-comparison):
  .venv\\Scripts\\python.exe scripts\\plot_distribuicao_classes.py
  .venv\\Scripts\\python.exe scripts\\plot_distribuicao_classes.py --formatos png pdf --ordem alfabetica
Sem --manifest, usa a particao definida no config.yaml.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS = {"train": "Treino", "val": "Validação", "test": "Teste"}
COLORS = {"Treino": "#2a78d6", "Validação": "#eb6834", "Teste": "#1baf7a"}   # paleta validada (daltonismo)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def br(v: float, nd: int = 0) -> str:
    """Numero no padrao brasileiro: milhar com ponto, decimal com virgula."""
    s = f"{v:,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def default_manifest(config: str | None) -> Path:
    sys.path.insert(0, str(PROJECT_ROOT))
    from aircmp.config import load_config
    from aircmp.split import manifest_dir_for
    return manifest_dir_for(load_config(config))


def load_table(mdir: Path, order: str) -> pd.DataFrame:
    frames = []
    for key, name in SPLITS.items():
        f = mdir / f"{key}.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} nao existe: esta pasta nao e uma particao holdout (rode make-split).")
        df = pd.read_csv(f, usecols=["label"])
        df["particao"] = name
        frames.append(df)
    allp = pd.concat(frames, ignore_index=True)
    tab = pd.crosstab(allp["label"], allp["particao"]).reindex(columns=list(SPLITS.values()), fill_value=0)
    tab["Total"] = tab.sum(axis=1)
    if order == "alfabetica":
        return tab.sort_index(key=lambda s: s.str.lower(), ascending=False)   # barh: A no topo
    return tab.sort_values("Total")                                           # barh: maior no topo


def style(ax, xlabel: str, n: int) -> None:
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="y", length=0, labelsize=6.8)
    ax.tick_params(axis="x", labelsize=7.5, colors=MUTED)
    ax.set_ylim(-0.7, n - 0.3)


def header(fig, H: float, title: str, subtitle: str, with_legend: bool) -> None:
    fig.text(0.012, 1 - 0.32 / H, title, fontsize=12, color=INK, weight="bold")
    fig.text(0.012, 1 - 0.58 / H, subtitle, fontsize=8.5, color=INK2)
    if with_legend:
        fig.legend(handles=[Patch(facecolor=COLORS[s], label=s) for s in SPLITS.values()], loc="upper left",
                   ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.012, 1 - 0.72 / H), handlelength=1.0,
                   handleheight=1.0, columnspacing=1.6, labelcolor=INK2)


def save(fig, out: Path, stem: str, formats: list[str], dpi: int) -> list[Path]:
    paths = []
    for fmt in formats:
        p = out / f"{stem}.{fmt}"
        fig.savefig(p, dpi=dpi)
        paths.append(p)
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=None, help="pasta da particao (padrao: a do config.yaml)")
    ap.add_argument("--config", default=None, help="config/experimento para localizar a particao")
    ap.add_argument("--saida", default=None, help="pasta de saida (padrao: <manifest>/figuras)")
    ap.add_argument("--formatos", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--ordem", choices=["total", "alfabetica"], default="total")
    args = ap.parse_args(argv)

    mdir = Path(args.manifest) if args.manifest else default_manifest(args.config)
    out = Path(args.saida) if args.saida else mdir / "figuras"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2})
    tab = load_table(mdir, args.ordem)
    names = list(SPLITS.values())
    pct = tab[names].div(tab["Total"], axis=0) * 100
    n = {s: int(tab[s].sum()) for s in names}
    N = int(tab["Total"].sum())
    k = len(tab)
    resumo = " · ".join(f"{s} {br(n[s])} ({br(100 * n[s] / N, 1)}%)" for s in names)
    table = tab.copy()
    for s in names:
        table[f"{s} (%)"] = pct[s].round(2)
    table.sort_values("Total", ascending=False).to_csv(out / "distribuicao_por_classe.csv", encoding="utf-8-sig")
    H = 0.19 * k + 1.7
    y = np.arange(k)
    written = []

    # 1) contagens empilhadas
    fig, ax = plt.subplots(figsize=(8.6, H))
    left = np.zeros(k)
    for s in names:
        ax.barh(y, tab[s], left=left, height=0.62, color=COLORS[s], edgecolor=SURFACE, linewidth=0.7)
        left += tab[s].to_numpy()
    ax.set_yticks(y, tab.index)
    style(ax, "Número de imagens", k)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v)))
    header(fig, H, "Imagens por classe em cada partição", f"{br(N)} imagens em {k} classes · {resumo}", True)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.05 / H))
    written += save(fig, out, "distribuicao_contagens", args.formatos, args.dpi)

    # 2) proporcoes por classe com as metas
    fig, ax = plt.subplots(figsize=(8.6, H))
    left = np.zeros(k)
    for s in names:
        ax.barh(y, pct[s], left=left, height=0.62, color=COLORS[s], edgecolor=SURFACE, linewidth=0.7)
        left += pct[s].to_numpy()
    for xref in (70, 85):
        ax.axvline(xref, color=INK, linewidth=0.8, alpha=0.55, zorder=3)
        ax.text(xref, k - 0.1, f"{xref}%", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlim(0, 100)
    ax.set_yticks(y, tab.index)
    style(ax, "Proporção das imagens da classe (%)", k)
    dev = (pct - [70, 15, 15]).abs().to_numpy().max()
    header(fig, H, "Proporção de cada classe em treino, validação e teste",
           f"Linhas verticais = metas de 70% e 85% (70 + 15). Maior desvio de uma classe em relação à meta: "
           f"{br(dev, 1)} p.p.", True)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.05 / H))
    written += save(fig, out, "distribuicao_proporcoes", args.formatos, args.dpi)

    # 3) um painel por particao
    fig, axes = plt.subplots(1, 3, figsize=(11, H), sharey=True)
    for ax, s in zip(axes, names):
        ax.barh(y, tab[s], height=0.62, color=COLORS[s])
        ax.set_title(f"{s} — {br(n[s])} imagens", fontsize=9.5, color=INK, loc="left")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v)))
        style(ax, "Número de imagens", k)
    axes[0].set_yticks(y, tab.index)
    header(fig, H, "Imagens por classe, separadas por partição",
           "Mesma ordem de classes nos três painéis; cada painel tem a própria escala horizontal.", False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.8 / H))
    written += save(fig, out, "distribuicao_paineis", args.formatos, args.dpi)

    print(f"Particao: {mdir}")
    for p in written + [out / "distribuicao_por_classe.csv"]:
        print(f"  {p}")


if __name__ == "__main__":
    main()
