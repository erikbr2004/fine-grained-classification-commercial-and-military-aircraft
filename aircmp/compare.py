"""Comparacao entre treinos com as regras pre-registradas do protocolo.

Por padrao usa a VALIDACAO (o teste so pode ser usado depois de revelado). Regras:
- protocolo: maior F1 macro; "resultados proximos" = IC 95% da diferenca pareada (bootstrap por grupos)
  em relacao ao melhor inclui zero; desempates, nesta ordem: acuracia balanceada, F1 macro nas classes de
  menor suporte, eficiencia (latencia P95 do pipeline completo com lote 1, se houver benchmark).
- lr: por arquitetura, maior F1 macro; se outro learning rate ficar a menos de `protocol.lr_tie_tolerance`
  (0,005 = 0,5 ponto) do melhor, escolhe o menor learning rate.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import metrics as M
from .config import model_label, resolve_path
from .split import fingerprint_for, load_classes_any, manifest_dir_for, minority_classes

log = logging.getLogger(__name__)

METRIC_LABELS = {"f1_macro": "F1 macro", "accuracy": "acuracia", "balanced_accuracy": "acur. balanceada",
                 "precision_macro": "precisao macro", "recall_macro": "recall macro", "f1_weighted": "F1 ponderado",
                 "minority_f1_macro": "F1 macro (classes minoritarias)"}


def parse_spec(spec: str) -> tuple[str, str, str]:
    """'NOME=EXPERIMENTO:MODELO' ou 'EXPERIMENTO:MODELO' -> (nome, experimento, modelo)."""
    name, _, rest = spec.rpartition("=")
    if ":" not in rest:
        raise ValueError(f"Especificacao invalida (use EXPERIMENTO:MODELO ou NOME=EXPERIMENTO:MODELO): {spec}")
    exp, model = rest.split(":", 1)
    return (name or rest), exp, model


def _run_dir(outputs: Path, exp: str, model: str) -> Path:
    base = outputs / exp / model
    dirs = [d for d in sorted(base.glob("*")) if (d / "DONE.json").exists()] if base.exists() else []
    if not dirs:
        raise FileNotFoundError(f"Nenhum treino concluido em {base}")
    if len(dirs) > 1:
        names = [d.name for d in dirs]
        if "holdout" in names:
            return base / "holdout"
        raise ValueError(f"{base} tem varios treinos ({names}); a comparacao do protocolo usa o holdout.")
    return dirs[0]


def load_runs(cfg: dict, specs: list[str], split: str = "val") -> list[dict]:
    outputs = resolve_path(cfg, "outputs_dir")
    runs = []
    for spec in specs:
        name, exp, model = parse_spec(spec)
        rd = _run_dir(outputs, exp, model)
        info = json.loads((rd / "run_info.json").read_text(encoding="utf-8"))
        if split == "test" and info.get("test_policy") == "sealed" and not (rd / "TEST_REVEALED.json").exists():
            raise RuntimeError(f"O teste de {exp}:{model} ainda esta oculto (congele e revele antes).")
        f = rd / f"predictions_{split}.csv"
        if not f.exists():
            raise FileNotFoundError(f)
        preds = pd.read_csv(f).set_index("path").sort_index()
        runs.append({"name": name, "experiment": exp, "model": model, "dir": rd, "info": info, "preds": preds,
                     "lr": float(info.get("train_config", {}).get("lr", float("nan"))), "seed": info.get("seed"),
                     "label": info.get("label") or model_label(cfg, model)})
    fps = {r["info"]["manifest_fingerprint"] for r in runs}
    if len(fps) != 1:
        raise RuntimeError(f"Os treinos usam particoes diferentes (fingerprints {fps}); nao sao comparaveis.")
    quick = {bool(r["info"].get("quick_mode")) for r in runs}
    if len(quick) != 1:
        raise RuntimeError("Misturando treinos do modo rapido com treinos completos.")
    idx0 = runs[0]["preds"].index
    for r in runs[1:]:
        if not r["preds"].index.equals(idx0):
            raise RuntimeError(f"{r['name']} foi avaliado em imagens diferentes de {runs[0]['name']}.")
    return runs


def point_metrics(y: np.ndarray, yp: np.ndarray, n_classes: int, minority_idx: list[int]) -> dict:
    m = M.summary_metrics(y, yp, None, n_classes)
    out = {k: m[k] for k in ("f1_macro", "accuracy", "balanced_accuracy", "precision_macro", "recall_macro",
                             "f1_weighted")}
    out["minority_f1_macro"] = float(np.mean(f1_score(y, yp, labels=minority_idx, average=None, zero_division=0)))
    return out


def load_benchmark(path: str | None) -> dict:
    """Mapa modelo -> latencia P95 (ms) do pipeline completo, lote 1, GPU (ou o primeiro dispositivo)."""
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for r in data.get("results", []):
        if "pipeline_bs1" in r and (r["device"] == "cuda" or r["model"] not in out):
            out[r["model"]] = {"p95_ms": r["pipeline_bs1"]["p95_ms"], "device": r["device"],
                               "meets_target": r["pipeline_bs1"].get("meets_target")}
    return out


def _fmt(v, nd=4):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def _for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Learning rate em notacao curta (3e-05, nao 0.0000) e percentuais com 1 casa, so na tabela Markdown."""
    d = df.copy()
    for col, fmt in (("lr", "{:g}"), ("LR na parada (% max)", "{:.1f}")):
        if col in d:
            d[col] = d[col].map(lambda v: v if isinstance(v, str) else "n/a" if v is None or pd.isna(v)
                                else fmt.format(v))
    return d


def md_table(df: pd.DataFrame) -> str:
    df = _for_display(df)
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v) if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def analyse(cfg: dict, runs: list[dict]) -> dict:
    """Metricas pontuais, IC por bootstrap de grupos e diferencas pareadas entre todos os treinos."""
    mdir = manifest_dir_for(cfg)
    if fingerprint_for(mdir) != runs[0]["info"]["manifest_fingerprint"]:
        raise RuntimeError("A particao configurada nao e a dos treinos comparados (fingerprint diferente).")
    classes = load_classes_any(mdir)
    n = len(classes)
    minority = minority_classes(mdir, int(cfg["protocol"]["minority_classes"]))
    min_idx = [classes.index(c) for c in minority]
    y = runs[0]["preds"]["true_idx"].to_numpy().astype(int)
    groups = runs[0]["preds"]["group_id"].to_numpy()
    keys = [f"{r['name']}#{i}" for i, r in enumerate(runs)]
    preds = {k: r["preds"]["pred_idx"].to_numpy().astype(int) for k, r in zip(keys, runs)}
    b = cfg["evaluation"]["bootstrap"]
    boot = M.group_bootstrap(y, preds, groups, n, int(b["n_resamples"]), float(b["confidence"]), int(b["seed"]),
                             b.get("unit", "group"))
    pts = {k: point_metrics(y, preds[k], n, min_idx) for k in keys}
    return {"keys": keys, "points": pts, "boot": boot, "minority": minority, "n_images": int(len(y)),
            "n_classes": n}


def _diff(boot: dict, a: str, b: str, metric: str = "f1_macro") -> dict:
    """Diferenca a - b com IC (o bootstrap guarda os pares numa so ordem)."""
    d = boot["differences"].get(f"{a} - {b}")
    if d is not None:
        return d[metric]
    d = boot["differences"][f"{b} - {a}"][metric]
    return {"point": -d["point"], "ci_low": -d["ci_high"], "ci_high": -d["ci_low"]}


def decide_protocol(an: dict, runs: list[dict], bench: dict) -> dict:
    keys, pts = an["keys"], an["points"]
    winner = max(keys, key=lambda k: pts[k]["f1_macro"])
    trace = [f"Maior F1 macro: {winner.split('#')[0]} ({pts[winner]['f1_macro']:.4f})."]
    tied = [winner]
    for k in keys:
        if k == winner:
            continue
        d = _diff(an["boot"], k, winner)
        if d["ci_low"] <= 0 <= d["ci_high"]:
            tied.append(k)
            trace.append(f"{k.split('#')[0]}: diferenca {d['point']:+.4f} [{d['ci_low']:+.4f}; {d['ci_high']:+.4f}] "
                         "inclui zero -> empate tecnico.")
    if len(tied) == 1:
        trace.append("Nenhum empate tecnico: decisao pelo criterio primario.")
        return {"winner": winner, "tied": tied, "trace": trace}

    def lat(k):
        model = runs[keys.index(k)]["model"]
        return bench.get(model, {}).get("p95_ms", float("inf"))

    order = [("balanced_accuracy", True), ("minority_f1_macro", True)]
    cand = tied
    for metric, higher in order:
        best = max(pts[k][metric] for k in cand) if higher else min(pts[k][metric] for k in cand)
        cand_new = [k for k in cand if abs(pts[k][metric] - best) < 1e-12]
        trace.append(f"Desempate por {METRIC_LABELS[metric]}: " + ", ".join(
            f"{k.split('#')[0]}={pts[k][metric]:.4f}" for k in cand) + f" -> {', '.join(k.split('#')[0] for k in cand_new)}.")
        cand = cand_new
        if len(cand) == 1:
            break
    if len(cand) > 1 and bench:
        best = min(lat(k) for k in cand)
        cand = [k for k in cand if lat(k) == best]
        trace.append(f"Desempate por latencia P95 (benchmark): {', '.join(k.split('#')[0] for k in cand)}.")
    return {"winner": cand[0], "tied": tied, "trace": trace}


def decide_lr(an: dict, runs: list[dict], tol: float) -> pd.DataFrame:
    rows = []
    by_model: dict[str, list[int]] = {}
    for i, r in enumerate(runs):
        by_model.setdefault(r["model"], []).append(i)
    for model, ids in by_model.items():
        f1s = {i: an["points"][an["keys"][i]]["f1_macro"] for i in ids}
        best = max(f1s.values())
        cands = [i for i in ids if f1s[i] >= best - tol]
        chosen = min(cands, key=lambda i: runs[i]["lr"])
        for i in sorted(ids, key=lambda i: runs[i]["lr"]):
            rows.append({"modelo": runs[i]["label"], "experimento": runs[i]["experiment"], "lr": runs[i]["lr"],
                         "F1 macro (val)": f1s[i], "diferenca para o melhor": f1s[i] - best,
                         "escolhido": "**sim**" if i == chosen else ""})
    return pd.DataFrame(rows)


def seed_summary(table: pd.DataFrame) -> pd.DataFrame | None:
    """Treinos nomeados CONFIGURACAO@SEMENTE (ex.: REF@43) -> media e dp amostral por configuracao."""
    if not table["nome"].str.contains("@").any():
        return None
    t = table.assign(configuracao=table["nome"].str.split("@").str[0])
    rows = []
    for name, g in t.groupby("configuracao", sort=False):
        row = {"configuracao": name, "sementes": ", ".join(str(s) for s in g["semente"]), "n": len(g)}
        for col in ("F1 macro", "acur. balanceada", "acuracia", "F1 minoritarias"):
            row[f"{col} media"] = float(g[col].mean())
            row[f"{col} dp"] = float(g[col].std(ddof=1)) if len(g) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("F1 macro media", ascending=False)


def compare(cfg: dict, specs: list[str], out_name: str, split: str = "val", reference: str | None = None,
            rule: str = "protocolo", benchmark: str | None = None) -> Path:
    runs = load_runs(cfg, specs, split)
    an = analyse(cfg, runs)
    keys, pts, boot = an["keys"], an["points"], an["boot"]
    out = resolve_path(cfg, "outputs_dir") / "comparacoes" / out_name
    out.mkdir(parents=True, exist_ok=True)
    part = "validacao" if split == "val" else "TESTE"
    rows = []
    for k, r in zip(keys, runs):
        ci = boot["models"][k]["f1_macro"]
        t = json.loads((r["dir"] / "run_summary.json").read_text(encoding="utf-8")).get("timing", {}) \
            if (r["dir"] / "run_summary.json").exists() else {}
        rows.append({"nome": r["name"], "experimento": r["experiment"], "modelo": r["label"], "lr": r["lr"],
                     "semente": r["seed"], "F1 macro": pts[k]["f1_macro"],
                     "IC 95%": f"[{ci['ci_low']:.4f}; {ci['ci_high']:.4f}]",
                     "acur. balanceada": pts[k]["balanced_accuracy"], "acuracia": pts[k]["accuracy"],
                     "precisao macro": pts[k]["precision_macro"], "recall macro": pts[k]["recall_macro"],
                     "F1 ponderado": pts[k]["f1_weighted"], "F1 minoritarias": pts[k]["minority_f1_macro"],
                     "epocas": t.get("epochs_run"), "melhor epoca": t.get("best_epoch"),
                     "LR na parada (% max)": None if t.get("lr_at_stop_over_max") is None
                     else round(100 * t["lr_at_stop_over_max"], 1)})
    table = pd.DataFrame(rows).sort_values("F1 macro", ascending=False)
    table.to_csv(out / "comparacao.csv", index=False)
    L = [f"# Comparacao: {out_name}",
         f"Gerado em {datetime.now().isoformat(timespec='seconds')} · particao: **{part}** "
         f"({an['n_images']} imagens, {an['n_classes']} classes) · {boot['method']}."]
    if split == "test":
        L.append("\n> Resultados de TESTE: so devem ser lidos depois do congelamento do protocolo.")
    if runs[0]["info"].get("quick_mode"):
        L.append("\n> MODO RAPIDO: numeros sem valor experimental (verificacao do fluxo).")
    L.append("\n## Metricas\n")
    L.append(md_table(table))
    L.append(f"\nClasses minoritarias (as {len(an['minority'])} com menos imagens): {', '.join(an['minority'])}.")
    seeds = seed_summary(table)
    if seeds is not None:
        seeds.to_csv(out / "media_entre_sementes.csv", index=False)
        L.append("\n## Media e desvio padrao entre sementes (nomes CONFIGURACAO@SEMENTE)\n")
        L.append(md_table(seeds))
        L.append("\nO desvio padrao entre sementes mede a variacao do treino; os IC acima medem a variacao da "
                 "amostra de imagens.")
    decision = {}
    if rule == "lr":
        lr_table = decide_lr(an, runs, float(cfg["protocol"]["lr_tie_tolerance"]))
        lr_table.to_csv(out / "escolha_lr.csv", index=False)
        L.append(f"\n## Escolha do learning rate (maior F1 macro; diferencas < "
                 f"{cfg['protocol']['lr_tie_tolerance']} -> menor learning rate)\n")
        L.append(md_table(lr_table))
        decision["lr"] = lr_table.to_dict("records")
    else:
        bench = load_benchmark(benchmark)
        dec = decide_protocol(an, runs, bench)
        decision = {"winner": dec["winner"].split("#")[0], "tied": [t.split("#")[0] for t in dec["tied"]],
                    "trace": dec["trace"]}
        L.append("\n## Aplicacao do criterio pre-registrado\n")
        L += [f"- {t}" for t in dec["trace"]]
        L.append(f"\n**Escolha pela regra: {decision['winner']}**")
        w = dec["winner"]
        diffs = []
        for k, r in zip(keys, runs):
            if k == w:
                continue
            d = _diff(boot, k, w)
            diffs.append({"comparacao": f"{r['name']} − {w.split('#')[0]}", "diferenca F1 macro": d["point"],
                          "IC 95%": f"[{d['ci_low']:+.4f}; {d['ci_high']:+.4f}]",
                          "IC inclui 0": "sim" if d["ci_low"] <= 0 <= d["ci_high"] else "nao"})
        if diffs:
            L.append("\n### Diferencas pareadas em relacao ao escolhido\n")
            L.append(md_table(pd.DataFrame(diffs)))
    if reference:
        ref = [k for k in keys if k.split("#")[0] == reference]
        if not ref:
            raise ValueError(f"Referencia {reference} nao esta entre os treinos comparados.")
        rows = []
        for k, r in zip(keys, runs):
            if k == ref[0]:
                continue
            d = _diff(boot, k, ref[0])
            rows.append({"configuracao": r["name"], "diferenca F1 macro": d["point"],
                         "IC 95%": f"[{d['ci_low']:+.4f}; {d['ci_high']:+.4f}]",
                         "supera a referencia (IC > 0)": "sim" if d["ci_low"] > 0 else "nao"})
        L.append(f"\n## Em relacao a referencia ({reference})\n")
        L.append(md_table(pd.DataFrame(rows)))
        decision["vs_reference"] = rows
    _figure(table, out / "f1_macro_ic.png", boot, keys, runs, part)
    L.append(f"\n![F1 macro com IC 95%](f1_macro_ic.png)")
    (out / "COMPARACAO.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(out / "comparacao.json", "w", encoding="utf-8") as f:
        json.dump({"split": split, "runs": [{"name": r["name"], "experiment": r["experiment"], "model": r["model"],
                                             "dir": os.fspath(r["dir"])} for r in runs],
                   "points": pts, "bootstrap": boot, "decision": decision, "minority_classes": an["minority"]},
                  f, ensure_ascii=False, indent=1, default=float)
    log.info("Comparacao gravada em %s", out)
    return out


def _figure(table: pd.DataFrame, path: Path, boot: dict, keys: list[str], runs: list[dict], part: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = sorted(range(len(keys)), key=lambda i: boot["models"][keys[i]]["f1_macro"]["point"])
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(keys) + 1.4))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for y, i in enumerate(order):
        c = boot["models"][keys[i]]["f1_macro"]
        ax.plot([c["ci_low"], c["ci_high"]], [y, y], color="#2a78d6", linewidth=2, solid_capstyle="round")
        ax.plot(c["point"], y, "o", color="#2a78d6", markersize=7, markeredgecolor="#fcfcfb", markeredgewidth=1.5)
        ax.text(c["ci_high"], y, f"  {c['point']:.4f}", va="center", fontsize=8, color="#52514e")
    ax.set_yticks(range(len(order)), [runs[i]["name"] for i in order], fontsize=8, color="#52514e")
    ax.set_xlabel(f"F1 macro na {part} (ponto e IC 95%, bootstrap por grupos)", fontsize=9, color="#52514e")
    ax.grid(axis="x", color="#e1e0d9", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(axis="x", labelsize=8, colors="#898781")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
