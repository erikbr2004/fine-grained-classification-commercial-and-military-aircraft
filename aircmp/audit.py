"""Auditoria do conjunto de dados (checklist do protocolo): classes, grupos correlacionados e imagens."""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import resolve_path
from .split import load_index_any, require_split

log = logging.getLogger(__name__)


def _size(path: str):
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:  # noqa: BLE001
        return (np.nan, np.nan)


def image_sizes(cfg: dict, paths: pd.Series) -> pd.DataFrame:
    """Largura e altura (so o cabecalho do arquivo), com cache por caminho + data de modificacao."""
    cache = resolve_path(cfg, "cache_dir") / "image_sizes.csv"
    mt = [Path(p).stat().st_mtime_ns for p in paths]
    df = pd.DataFrame({"path": paths.to_numpy(), "mtime_ns": mt})
    if cache.exists():
        old = pd.read_csv(cache)
        df = df.merge(old, on=["path", "mtime_ns"], how="left")
    else:
        df["w"], df["h"] = np.nan, np.nan
    todo = df["w"].isna()
    if todo.any():
        with ThreadPoolExecutor(16) as ex:
            sz = list(ex.map(_size, df.loc[todo, "path"], chunksize=256))
        df.loc[todo, "w"] = [s[0] for s in sz]
        df.loc[todo, "h"] = [s[1] for s in sz]
        cache.parent.mkdir(parents=True, exist_ok=True)
        df[["path", "mtime_ns", "w", "h"]].to_csv(cache, index=False)
    return df


def run_audit(cfg: dict) -> Path:
    mdir = require_split(cfg)
    idx = load_index_any(mdir)
    ok = idx[idx["status"] == "ok"].copy()
    part_col = "split" if "split" in ok.columns else "fold"
    sz = image_sizes(cfg, ok["path"])
    ok = ok.merge(sz[["path", "w", "h"]], on="path", how="left")
    ok["min_side"] = ok[["w", "h"]].min(axis=1)
    ok["aspect"] = ok[["w", "h"]].max(axis=1) / ok["min_side"]
    out = mdir / "auditoria"
    out.mkdir(exist_ok=True)
    g = ok.groupby("label")
    tab = pd.DataFrame({
        "imagens": g.size(), "grupos_independentes": g["group_id"].nunique(),
        "maior_grupo": ok.groupby(["label", "group_id"]).size().groupby("label").max(),
        "conteudos_unicos": g["digest"].nunique(),
        "lado_menor_mediana_px": g["min_side"].median(),
        "pct_lado_menor_<112px": 100 * g["min_side"].apply(lambda s: (s < 112).mean()),
        "pct_proporcao_>2:1": 100 * g["aspect"].apply(lambda s: (s > 2).mean())})
    if part_col == "split":
        tab = tab.join(pd.crosstab(ok["label"], ok["split"]).reindex(columns=["train", "val", "test"], fill_value=0))
    tab["imagens_por_grupo"] = (tab["imagens"] / tab["grupos_independentes"]).round(2)
    tab = tab.sort_values("imagens", ascending=False).round(2)
    tab.to_csv(out / "classes.csv")
    dup = json.loads((mdir / "duplicates_report.json").read_text(encoding="utf-8"))
    mil = ok[ok["domain"] == "military"]
    com = ok[ok["domain"] == "commercial"]
    summary = {
        "imagens_validas": int(len(ok)), "classes": int(ok["label"].nunique()),
        "conteudos_unicos": int(ok["digest"].nunique()), "grupos_independentes": int(ok["group_id"].nunique()),
        "maior_classe": [tab.index[0], int(tab["imagens"].iloc[0])],
        "menor_classe": [tab.index[-1], int(tab["imagens"].iloc[-1])],
        "razao_maior_menor": round(float(tab["imagens"].iloc[0] / tab["imagens"].iloc[-1]), 1),
        "duplicatas_exatas_conjuntos": dup["exact_duplicate_sets"],
        "fotos_com_varios_recortes": dup["source_photos_with_multiple_crops"],
        "fotos_com_recortes_de_classes_diferentes": dup["source_photos_spanning_multiple_classes"],
        "militares_lado_menor_quantis_px": {str(q): float(mil["min_side"].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "militares_pct_lado_menor_<64px": round(100 * float((mil["min_side"] < 64).mean()), 2),
        "militares_pct_lado_menor_<112px": round(100 * float((mil["min_side"] < 112).mean()), 2),
        "militares_pct_lado_menor_<224px": round(100 * float((mil["min_side"] < 224).mean()), 2),
        "comercial_pct_lado_menor_<224px": round(100 * float((com["min_side"] < 224).mean()), 2),
        "militares_pct_proporcao_>2:1": round(100 * float((mil["aspect"] > 2).mean()), 2),
        "observacao": "Diferencas sistematicas de resolucao entre a classe comercial e as militares podem servir de "
                      "atalho ao modelo (hipotese nao testada); imagens alongadas sao a razao do letterbox."}
    (out / "resumo.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    _figures(ok, out)
    log.info("Auditoria gravada em %s", out)
    return out


def _figures(ok: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    surface, ink2, muted, grid = "#fcfcfb", "#52514e", "#898781", "#e1e0d9"
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    fig.patch.set_facecolor(surface)
    data = [(np.log10(ok["min_side"].clip(lower=1)), "Lado menor da imagem (px, escala log)",
             [np.log10(v) for v in (32, 64, 112, 224, 448, 1000)], ["32", "64", "112", "224", "448", "1000"]),
            (ok["aspect"].clip(upper=6), "Proporcao (lado maior / lado menor; >6 agrupado em 6)", None, None)]
    for ax, (vals, xlabel, ticks, tlabels) in zip(axes, data):
        ax.set_facecolor(surface)
        ax.hist(vals, bins=50, color="#2a78d6", edgecolor=surface, linewidth=0.5)
        ax.set_xlabel(xlabel, fontsize=9, color=ink2)
        ax.set_ylabel("imagens", fontsize=9, color=ink2)
        if ticks:
            ax.set_xticks(ticks, tlabels)
        ax.grid(axis="y", color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=muted, labelsize=8)
    fig.suptitle(f"{len(ok):,} imagens validas".replace(",", "."), fontsize=10, color=ink2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "tamanhos_e_proporcoes.png", dpi=180)
    plt.close(fig)
