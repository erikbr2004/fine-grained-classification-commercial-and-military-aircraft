"""Relatorio final em Markdown com tabelas e links para os artefatos."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from .aggregate import completed_folds
from .folds import load_index, manifest_dir
from .plots import MODEL_LABELS
from .runner import experiment_dir


def _rel(p: Path, base: Path) -> str:
    return os.path.relpath(p, base).replace("\\", "/")


def _fmt(v, nd=4):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "n/a"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def _table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):  # itertuples preserva o tipo de cada coluna (int nao vira float)
        lines.append("| " + " | ".join(_fmt(v) if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def build_report(cfg: dict, models: list[str]) -> Path:
    if cfg["split"]["mode"] == "holdout":
        return build_report_holdout(cfg, models)
    return build_report_cv(cfg, models)


def build_report_holdout(cfg: dict, models: list[str]) -> Path:
    """REPORT.md de um experimento do protocolo (holdout): validacao sempre; teste so depois de revelado."""
    from .compare import analyse, load_runs, md_table
    from .config import model_label
    from .split import manifest_dir_for

    exp = experiment_dir(cfg)
    mdir = manifest_dir_for(cfg)
    out = exp / "REPORT.md"
    done = [m for m in models if (exp / m / "holdout" / "DONE.json").exists()]
    L: list[str] = [f"# Relatorio - {cfg['experiment_name']}",
                    f"Gerado em {datetime.now().isoformat(timespec='seconds')}. Classificacao multiclasse unica com "
                    f"**77 rotulos** (76 modelos militares + `comercial`), holdout estratificado por classe."]
    if cfg.get("quick_mode"):
        L.append("\n> **MODO RAPIDO**: poucas epocas e subamostra de imagens; os numeros nao tem valor experimental.")
    # ------------------------------------------------------------------ dados e particao
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    dup = json.loads((mdir / "duplicates_report.json").read_text(encoding="utf-8"))
    ver = json.loads((mdir / "verification.json").read_text(encoding="utf-8"))
    L.append("\n## 1. Dados e particao")
    L.append(f"- Particao: `{_rel(mdir, exp)}` (fingerprint `{meta['fingerprint']}`, semente {meta['seed']}); "
             f"proporcoes-alvo {meta['ratios']}; imagens por particao {meta['n_per_split']}.")
    L.append(f"- Metodo: {meta['method']}.")
    L.append(f"- Duplicatas exatas: {dup['exact_duplicate_sets']} conjuntos ({dup['files_in_exact_duplicate_sets']} "
             f"arquivos); conflitos de rotulo: {dup['exact_duplicate_sets_cross_class']} (politica "
             f"`{dup['conflict_policy']}`); fotos com varios recortes: {dup['source_photos_with_multiple_crops']}; "
             f"grupos indivisiveis: {dup['n_groups']} (maior: {dup['largest_group_size']} arquivos).")
    sc = pd.read_csv(mdir / "split_counts_by_class.csv", index_col=0)
    cls = sc.drop(index="__TOTAL__")
    L.append("- Proporcao por classe: " + "; ".join(
        f"{s} {cls[f'pct_{s}'].min():.1f}-{cls[f'pct_{s}'].max():.1f}%" for s in ("train", "val", "test"))
        + f" ([tabela]({_rel(mdir / 'split_counts_by_class.csv', exp)})).")
    L.append("\nVerificacoes automaticas da particao:\n")
    L.append(_table(pd.DataFrame([{"verificacao": k, "ok": "sim" if v["passed"] else "**NAO**",
                                   "detalhe": v["detail"]} for k, v in ver["checks"].items()])))
    # ------------------------------------------------------------------ configuracao
    L.append("\n## 2. Configuracao do experimento")
    a = cfg["augment"]
    L.append(f"- Presets de augmentation: {cfg.get('augment_presets') or ['DA0 (nenhuma transformacao aleatoria)']}; "
             f"geometria: {cfg.get('geometry')}.")
    ret = a.get("random_erasing_timm") or {}
    ret_txt = (f", random erasing do timm p {ret.get('probability')} ({ret.get('min_count', 1)}-"
               f"{ret.get('max_count', ret.get('min_count', 1))} retangulos, modo {ret.get('mode', 'pixel')})"
               if ret else "")
    gb = a.get("gbgm") or {}
    gb_txt = (f", GBGM p {gb.get('probability')} (blocos {gb.get('block', 32)}->{gb.get('block', 32) // 2} px, "
              f"estagios {gb.get('stage1_ratio', 0.10)}/{gb.get('stage2_ratio', 0.10)})" if gb else "")
    L.append(f"- Augmentation efetiva: flip {a.get('hflip')}, rotacao {a.get('rotation_deg')}°, "
             f"brilho/contraste/saturacao/matiz {a.get('brightness')}/{a.get('contrast')}/{a.get('saturation')}/"
             f"{a.get('hue')}, random erasing {a.get('random_erasing')}{ret_txt}{gb_txt}, "
             f"MixUp α {a.get('mixup_alpha')}, CutMix α {a.get('cutmix_alpha')}.")
    L.append(f"- Perda: {cfg['loss']}; amostragem: {cfg['balancing']['strategy']}; teste: "
             f"{cfg['evaluation']['test_policy']}.")
    if not done:
        L.append("\nNenhum treino concluido ainda.")
        out.write_text("\n".join(L) + "\n", encoding="utf-8")
        return out
    specs = [f"{m}={exp.name}:{m}" for m in done]
    runs = load_runs(cfg, specs, "val")
    an = analyse(cfg, runs)
    rows, costs, cards = [], [], []
    for k, r in zip(an["keys"], runs):
        p, ci = an["points"][k], an["boot"]["models"][k]["f1_macro"]
        rows.append({"modelo": r["label"], "lr": r["lr"], "F1 macro": p["f1_macro"],
                     "IC 95%": f"[{ci['ci_low']:.4f}; {ci['ci_high']:.4f}]", "acur. balanceada": p["balanced_accuracy"],
                     "acuracia": p["accuracy"], "precisao macro": p["precision_macro"],
                     "recall macro": p["recall_macro"], "F1 ponderado": p["f1_weighted"],
                     "F1 minoritarias": p["minority_f1_macro"]})
        s = json.loads((r["dir"] / "run_summary.json").read_text(encoding="utf-8"))
        t, mem, mi = s.get("timing", {}), s.get("memory", {}), s.get("model_info", {})
        costs.append({"modelo": r["label"], "parametros": f"{mi.get('params_total', 0):,}".replace(",", "."),
                      "epocas": t.get("epochs_run"), "melhor epoca": t.get("best_epoch"),
                      "LR na parada (% max)": f"{100 * (t.get('lr_at_stop_over_max') or 0):.1f}",
                      "treino (min)": f"{(t.get('train_seconds_total') or 0) / 60:.1f}",
                      "pico GPU treino (MB)": round(mem.get("peak_gpu_memory_train_mb") or 0),
                      "checkpoint (MB)": f"{mem.get('best_checkpoint_mb') or 0:.1f}"})
        c = s.get("checkpoint_card", {})
        cards.append({"modelo": r["label"], "checkpoint": c.get("timm_name"), "licenca": c.get("license"),
                      "entrada nativa": c.get("input_size"), "media": c.get("mean"),
                      "revisao": (c.get("hf_revision") or "")[:10], "sha256 pesos": (c.get("weights_sha256") or "")[:12]})
    L.append(f"\n## 3. Resultados na validacao ({an['n_images']} imagens; {an['boot']['method']})\n")
    L.append(md_table(pd.DataFrame(rows).sort_values("F1 macro", ascending=False)))
    if len(runs) > 1:
        diffs = []
        for i, a_ in enumerate(an["keys"]):
            for b_ in an["keys"][i + 1:]:
                d = an["boot"]["differences"][f"{a_} - {b_}"]["f1_macro"]
                diffs.append({"comparacao": f"{a_.split('#')[0]} − {b_.split('#')[0]}", "diferenca F1 macro": d["point"],
                              "IC 95%": f"[{d['ci_low']:+.4f}; {d['ci_high']:+.4f}]",
                              "IC exclui 0": "sim" if d["ci_low"] > 0 or d["ci_high"] < 0 else "nao"})
        L.append("\nDiferencas pareadas (mesmas imagens e mesmas reamostras):\n")
        L.append(md_table(pd.DataFrame(diffs)))
    L.append(f"\nClasses minoritarias consideradas: {', '.join(an['minority'])}.")
    L.append("\n## 4. Treino e custo\n")
    L.append(md_table(pd.DataFrame(costs)))
    L.append("\n## 5. Fichas dos checkpoints pre-treinados\n")
    L.append(md_table(pd.DataFrame(cards)))
    # ------------------------------------------------------------------ teste
    L.append("\n## 6. Teste")
    revealed = [r for r in runs if (r["dir"] / "TEST_REVEALED.json").exists()]
    if cfg["evaluation"]["test_policy"] == "sealed" and len(revealed) < len(runs):
        L.append(f"\nTeste **oculto** pelo protocolo ({len(revealed)} de {len(runs)} treinos revelados). "
                 "Os resultados de teste so sao calculados por `reveal-test`, depois de `freeze`.")
    else:
        truns = load_runs(cfg, specs, "test")
        tan = analyse(cfg, truns)
        trows = []
        for k, r in zip(tan["keys"], truns):
            p, ci = tan["points"][k], tan["boot"]["models"][k]["f1_macro"]
            trows.append({"modelo": r["label"], "F1 macro": p["f1_macro"],
                          "IC 95%": f"[{ci['ci_low']:.4f}; {ci['ci_high']:.4f}]",
                          "acur. balanceada": p["balanced_accuracy"], "acuracia": p["accuracy"],
                          "F1 minoritarias": p["minority_f1_macro"]})
        L.append(f"\n{tan['n_images']} imagens de teste:\n")
        L.append(md_table(pd.DataFrame(trows).sort_values("F1 macro", ascending=False)))
    # ------------------------------------------------------------------ artefatos
    L.append("\n## 7. Artefatos")
    for r in runs:
        rd = r["dir"]
        L.append(f"- **{r['label']}**: [{_rel(rd, exp)}/]({_rel(rd, exp)}/) · "
                 f"[historico]({_rel(rd / 'history.png', exp)}) · "
                 f"[matriz de confusao (validacao)]({_rel(rd / 'val_confusion_normalized.png', exp)}) · "
                 f"[metricas por classe]({_rel(rd / 'val_per_class_metrics.csv', exp)}) · "
                 f"[predicoes]({_rel(rd / 'predictions_val.csv', exp)})")
    L.append(f"- Configuracoes efetivas, ambiente e copia do codigo: [runs/]({_rel(exp / 'runs', exp)}/)")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def build_report_cv(cfg: dict, models: list[str]) -> Path:
    """REPORT.md da fase exploratoria (validacao cruzada, teste visivel)."""
    exp = experiment_dir(cfg)
    comp = exp / "comparison"
    mdir = manifest_dir(cfg)
    out = exp / "REPORT.md"
    L: list[str] = []
    L.append(f"# Relatorio - {cfg['experiment_name']}")
    L.append(f"Gerado em {datetime.now().isoformat(timespec='seconds')}. Tarefa: classificacao multiclasse unica "
             "com **77 rotulos** (76 modelos militares + `comercial`).")
    if cfg.get("quick_mode"):
        L.append("\n> **MODO RAPIDO (verificacao do fluxo)**: poucas epocas, subamostra de imagens e apenas "
                 f"as rodadas {cfg['cv']['rounds']}. Os numeros abaixo **nao** sao resultados experimentais "
                 "validos; servem apenas para demonstrar que leitura, folds, treino, metricas e graficos funcionam.")
    else:
        k = cfg["cv"]["n_folds"]
        partial = {m: f for m in models if len(f := completed_folds(exp, m)) < k}
        if partial:
            done = "; ".join(f"{MODEL_LABELS.get(m, m)}: folds {f or 'nenhum'}" for m, f in partial.items())
            L.append(f"\n> **VALIDACAO CRUZADA PARCIAL** ({done}, de {k}). Media e desvio usam so os folds "
                     "concluidos e as predicoes fora da amostra cobrem so parte das imagens. Use para comparar "
                     "configuracoes, nao como resultado final; complete os folds com `cv.stop_after_fold: null`.")
    # ------------------------------------------------------------------ dados e folds
    L.append("\n## 1. Dados, duplicatas e particao")
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    dup = json.loads((mdir / "duplicates_report.json").read_text(encoding="utf-8"))
    ver = json.loads((mdir / "verification.json").read_text(encoding="utf-8"))
    idx = load_index(mdir)
    ok = idx[idx["status"] == "ok"]
    L.append(f"- Manifests: `{_rel(mdir, exp)}` (fingerprint `{meta['fingerprint']}`; metodo "
             f"{meta['method']}, semente {meta['seed']}).")
    L.append(f"- Imagens encontradas: {dup['n_files_scanned']}; validas: {len(ok)}; excluidas: "
             f"{dup['n_files_excluded']} {dup.get('excluded_by_reason', {})}.")
    L.append(f"- Duplicatas exatas (SHA-256): {dup['exact_duplicate_sets']} conjuntos com "
             f"{dup['files_in_exact_duplicate_sets']} arquivos; {dup['exact_duplicate_sets_cross_class']} conjuntos "
             f"com rotulos conflitantes (politica `{dup['conflict_policy']}`).")
    L.append(f"- Foto-fonte (`<md5>_<k>`): agrupamento={'ativo' if dup['source_photo_grouping'] else 'inativo'}; "
             f"{dup['source_photos_with_multiple_crops']} fotos com varios recortes; "
             f"{dup['source_photos_spanning_multiple_classes']} fotos com recortes de classes diferentes.")
    if dup.get("near_duplicates_enabled"):
        L.append(f"- Quase-duplicatas (dHash): {dup['near_duplicate_pairs']} pares, "
                 f"{dup['near_duplicate_pairs_not_already_grouped']} fora de grupos ja existentes "
                 f"(acao `{dup['near_duplicate_action']}`).")
    else:
        L.append("- Quase-duplicatas: deteccao desativada nesta configuracao.")
    L.append(f"- Grupos indivisiveis: {dup['n_groups']} (maior grupo: {dup['largest_group_size']} arquivos).")
    sc = pd.read_csv(mdir / "split_counts_by_round_class.csv")
    tot = sc[sc.label == "__TOTAL__"][["round", "test_fold", "val_fold", "n_train", "n_val", "n_test",
                                       "pct_train", "pct_val", "pct_test"]]
    L.append("\nParticao efetiva por rodada (todas as classes). Meta 70/15/15; com 7 folds o desenho "
             "circular resulta em ~71,4/14,3/14,3 (ver README):\n")
    L.append(_table(tot.round(2)))
    cls = sc[sc.label != "__TOTAL__"]
    L.append(f"\nPor classe, os percentuais variam: treino {cls.pct_train.min():.1f}-{cls.pct_train.max():.1f}%, "
             f"validacao {cls.pct_val.min():.1f}-{cls.pct_val.max():.1f}%, teste "
             f"{cls.pct_test.min():.1f}-{cls.pct_test.max():.1f}% "
             f"([tabela completa]({_rel(mdir / 'split_counts_by_round_class.csv', exp)}), "
             f"[contagens por fold]({_rel(mdir / 'fold_class_counts.csv', exp)})).")
    L.append("\nVerificacoes automaticas dos manifests:\n")
    L.append(_table(pd.DataFrame([{"verificacao": k, "ok": "sim" if v["passed"] else "**NAO**",
                                   "detalhe": v["detail"]} for k, v in ver["checks"].items()])))
    # ------------------------------------------------------------------ resultados
    L.append("\n## 2. Resultados no teste (77 classes)")
    summ_f = comp / "summary_mean_std_oof.csv"
    if not summ_f.exists():
        L.append("Nenhum resultado agregado ainda.")
        out.write_text("\n".join(L), encoding="utf-8")
        return out
    summ = pd.read_csv(summ_f, index_col=0)
    stats = json.loads((comp / "statistics.json").read_text(encoding="utf-8"))
    boot = stats.get("bootstrap", {})
    rows = []
    for m in summ.index:
        r = {"modelo": MODEL_LABELS.get(m, m), "folds": int(summ.loc[m, "n_folds"])}
        for k, lab in (("accuracy", "acuracia"), ("balanced_accuracy", "acur. balanceada"),
                       ("f1_macro", "F1 macro"), ("precision_macro", "precisao macro"),
                       ("recall_macro", "recall macro"), ("f1_weighted", "F1 ponderado"),
                       ("top5_accuracy", "top-5"), ("roc_auc_ovr_macro", "ROC-AUC macro (OvR)"),
                       ("average_precision_macro", "AP macro")):
            mean, std = summ.loc[m, f"{k}_mean"], summ.loc[m, f"{k}_std"]
            r[lab] = f"{mean:.4f} ± {std:.4f}" if pd.notna(std) else f"{mean:.4f}"
        rows.append(r)
    L.append("\n### 2.1 Media ± desvio padrao entre folds (cada fold avaliado no seu teste)\n")
    L.append(_table(pd.DataFrame(rows)))
    if boot:
        L.append(f"\n### 2.2 Predicoes fora da amostra consolidadas ({stats['n_common_predictions']} imagens) "
                 f"com IC {boot['method']}\n")
        rows = []
        for m, d in boot["models"].items():
            rows.append({"modelo": MODEL_LABELS.get(m, m), **{
                k: f"{v['point']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}]" for k, v in d.items()}})
        L.append(_table(pd.DataFrame(rows)))
        L.append("\nO bootstrap reamostra **grupos** (duplicatas/foto-fonte) com reposicao, pois imagens do mesmo "
                 "grupo nao sao independentes; as mesmas reamostras sao usadas para todos os modelos (pareado).")
        L.append("\n### 2.3 Diferencas pareadas entre modelos\n")
        rows = []
        for pair, d in boot["differences"].items():
            a, b = pair.split(" - ")
            for k in ("accuracy", "balanced_accuracy", "f1_macro"):
                v = d[k]
                rows.append({"comparacao": f"{MODEL_LABELS.get(a, a)} − {MODEL_LABELS.get(b, b)}", "metrica": k,
                             "diferenca": f"{v['point']:+.4f}", "IC": f"[{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]",
                             "IC exclui 0": "sim" if v["ci_low"] > 0 or v["ci_high"] < 0 else "nao"})
        L.append(_table(pd.DataFrame(rows)))
        mc = stats.get("mcnemar", {})
        if mc:
            L.append("\nMcNemar exato (acertos pareados por imagem; assume independencia entre imagens, o que e "
                     "otimista na presenca de grupos):\n")
            L.append(_table(pd.DataFrame([{"comparacao": k, **v} for k, v in mc.items()])))
        wil = stats.get("wilcoxon_f1_macro_per_fold", {})
        if wil:
            L.append("\nWilcoxon pareado sobre o F1 macro por fold (n pequeno; menor p bilateral possivel com 7 "
                     "folds = 0,0156):\n")
            L.append(_table(pd.DataFrame([{"comparacao": k, **v} for k, v in wil.items()])))
    L.append(f"\n![metricas]({_rel(comp / 'metrics_mean_std.png', exp)})")
    L.append(f"\n![F1 por fold]({_rel(comp / 'per_fold_f1_macro.png', exp)})")
    if (comp / "per_class_f1_oof.png").exists():
        L.append(f"\n[F1 por classe (figura)]({_rel(comp / 'per_class_f1_oof.png', exp)}) · "
                 f"[tabela]({_rel(comp / 'per_class_f1_oof.csv', exp)})")
    # ------------------------------------------------------------------ erros
    L.append("\n## 3. Analise de erros (fora da amostra)")
    et = pd.read_csv(comp / "error_types_oof.csv")
    et["model"] = et["model"].map(lambda m: MODEL_LABELS.get(m, m))
    L.append("\nTaxas relativas ao numero de imagens da classe verdadeira (militar ou comercial):\n")
    L.append(_table(et))
    for m in summ.index:
        odir = exp / m / "oof"
        pairs = pd.read_csv(odir / "military_pair_confusions.csv").head(10)
        L.append(f"\n**{MODEL_LABELS.get(m, m)}** - pares de modelos militares mais confundidos (A→B + B→A):\n")
        L.append(_table(pairs) if len(pairs) else "_nenhuma confusao_")
        pc = pd.read_csv(odir / "per_class_metrics.csv").sort_values("f1").head(8)
        L.append(f"\nClasses com menor F1: " + ", ".join(f"{r['class']} ({r.f1:.3f}, n={r.support})"
                                                          for _, r in pc.iterrows()))
    # ------------------------------------------------------------------ custo
    L.append("\n## 4. Custo computacional")
    pf = pd.read_csv(comp / "per_fold_metrics.csv")
    cols = {"params_total": "parametros", "params_trainable": "treinaveis",
            "timing_train_seconds_total": "treino (s/fold)", "timing_epochs_run": "epocas",
            "timing_best_epoch": "melhor epoca", "timing_forward_ms_per_image_bs1": "ms/img (bs=1)",
            "timing_forward_ms_per_image_bs64": "ms/img (bs=64)",
            "memory_peak_gpu_memory_train_mb": "pico GPU treino (MB)",
            "memory_best_checkpoint_mb": "checkpoint (MB)"}
    cost = pf.groupby("model")[[c for c in cols if c in pf.columns]].mean().rename(columns=cols)
    cost.index = [MODEL_LABELS.get(m, m) for m in cost.index]
    for c in cost.columns:  # inteiros como inteiros; demais com 2 casas
        as_int = c in ("parametros", "treinaveis")
        cost[c] = cost[c].map(lambda v, i=as_int: "n/a" if pd.isna(v) else (f"{v:,.0f}" if i else f"{v:,.2f}"))
    L.append("\nMedias entre folds. Latencia = forward puro em GPU, sem decodificacao de JPEG. Para o baseline, "
             "'treino' cobre so a camada linear (embeddings em cache); a latencia inclui backbone + linear.\n")
    L.append(_table(cost.reset_index().rename(columns={"index": "modelo"})))
    # ------------------------------------------------------------------ leitura objetiva
    L.append("\n## 5. Leitura objetiva")
    if boot:
        best = max(boot["models"], key=lambda m: boot["models"][m]["f1_macro"]["point"])
        L.append(f"- Maior F1 macro fora da amostra: **{MODEL_LABELS.get(best, best)}** "
                 f"({boot['models'][best]['f1_macro']['point']:.4f}).")
        for pair, d in boot["differences"].items():
            v = d["f1_macro"]
            a, b = pair.split(" - ")
            concl = "o IC 95% da diferenca exclui zero" if v["ci_low"] > 0 or v["ci_high"] < 0 else \
                "o IC 95% da diferenca inclui zero (diferenca nao distinguivel com esta amostra)"
            L.append(f"- F1 macro {MODEL_LABELS.get(a, a)} − {MODEL_LABELS.get(b, b)} = {v['point']:+.4f}; {concl}.")
    L.append("- Possiveis fatores para diferencas (hipoteses **nao testadas** aqui, sem atribuicao causal): "
             "capacidade (numero de parametros), arquitetura (convolucional leve vs. ConvNeXt), normalizacao de "
             "entrada propria de cada pre-treino, e a interacao com o desbalanceamento (classe comercial muito maior). "
             "Testar exigiria ablacoes especificas (p.ex. mesma resolucao/epocas com outra estrategia de balanceamento).")
    # ------------------------------------------------------------------ artefatos
    L.append("\n## 6. Artefatos")
    for m in models:
        folds = completed_folds(exp, m)
        if not folds:
            continue
        links = " · ".join(f"[fold {f}]({_rel(exp / m / f'fold_{f}', exp)}/)" for f in folds)
        L.append(f"- **{MODEL_LABELS.get(m, m)}**: {links} · [OOF]({_rel(exp / m / 'oof', exp)}/) "
                 f"([matriz normalizada]({_rel(exp / m / 'oof' / 'confusion_normalized.png', exp)}), "
                 f"[predicoes]({_rel(exp / m / 'oof' / 'oof_predictions.csv', exp)}))")
    L.append(f"- Comparacao: [{_rel(comp, exp)}/]({_rel(comp, exp)}/) · configuracoes efetivas e versoes: "
             f"[runs/]({_rel(exp / 'runs', exp)}/)")
    L.append("\nCada pasta `fold_k` contem: `metrics.json`, `per_class_metrics.csv`, `classification_report.txt`, "
             "`confusion_counts.{csv,png}`, `confusion_normalized.{csv,png}`, `history.{csv,png}`, `pr_curves.png`, "
             "`roc_curves.png`, `top_confusions.csv`, `military_pair_confusions.csv`, `error_analysis.json`, "
             "`predictions_test.csv`, `predictions_val.csv`, metricas de validacao (`val_*`), `run_info.json` e "
             "`checkpoints/{best,last}.pt`.")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out
