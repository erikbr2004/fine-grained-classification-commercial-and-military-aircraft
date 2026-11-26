"""Linha de comando: python -m aircmp <comando> [opcoes]."""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime

from .config import effective_rounds, load_config, resolve_path

log = logging.getLogger("aircmp")

# Windows sem modo desenvolvedor nao cria symlinks: o cache do Hugging Face funciona (copiando arquivos)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("YOLO_VERBOSE", "False")

COMMANDS = (
    ("check-data", "valida caminhos e conta imagens/classes"),
    ("make-split", "indexa imagens, detecta duplicatas e grava a particao (reutiliza se existir; nunca resorteia)"),
    ("make-folds", "sinonimo de make-split (nome da fase exploratoria)"),
    ("verify-split", "reexecuta as verificacoes de vazamento/estratificacao da particao"),
    ("verify-folds", "sinonimo de verify-split"),
    ("audit", "auditoria do conjunto: classes, grupos, tamanhos e proporcoes das imagens"),
    ("near-duplicates", "auditoria de quase-duplicatas (dHash)"),
    ("train", "treina e avalia na validacao (retoma execucoes interrompidas; teste oculto no protocolo)"),
    ("report", "gera o REPORT.md do experimento"),
    ("aggregate", "(fase exploratoria, CV) consolida predicoes fora da amostra; no holdout gera o REPORT.md"),
    ("run-all", "make-split + train + report"),
    ("compare", "compara treinos com as regras pre-registradas (validacao; teste so depois de revelado)"),
    ("freeze", "congela o protocolo (registra escolhas, treinos e versoes) antes de consultar o teste"),
    ("reveal-test", "avalia o teste dos treinos com teste oculto (exige freeze)"),
    ("benchmark", "latencia (P50/P95), throughput e memoria de inferencia em GPU e CPU"),
    ("evaluate", "(fase exploratoria, CV) reavalia checkpoints no teste sem sobrescrever"),
    ("env", "mostra versoes das bibliotecas e o hardware"),
)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None,
                   help="YAML do experimento (ex.: experiments/fase1_lr1e-04.yaml); padrao: config.yaml")
    p.add_argument("--quick", action="store_true", help="modo rapido de verificacao (secao quick: do config)")
    p.add_argument("--set", nargs="*", default=[], metavar="CHAVE=VALOR",
                   help="sobrescreve chaves do config, ex.: --set train.epochs=5 experiment_name=teste")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="aircmp", description="Classificacao de aeronaves em 77 classes - protocolo "
                                                            "experimental (holdout 70/15/15)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in COMMANDS:
        p = sub.add_parser(name, help=hlp)
        _common(p)
        if name in ("train", "evaluate", "report", "aggregate", "run-all", "benchmark"):
            p.add_argument("--models", nargs="*", default=None, help="subconjunto de models.enabled")
        if name in ("train", "evaluate", "run-all"):
            p.add_argument("--rounds", nargs="*", type=int, default=None, help="(CV, legado) subconjunto de cv.rounds")
        if name in ("make-split", "make-folds", "near-duplicates"):
            p.add_argument("--workers", type=int, default=16 if name != "near-duplicates" else 8)
        if name == "evaluate":
            p.add_argument("--checkpoint", choices=("best", "last"), default="best")
        if name == "compare":
            p.add_argument("--runs", nargs="+", required=True, metavar="[NOME=]EXPERIMENTO:MODELO")
            p.add_argument("--saida", required=True, help="nome da pasta em outputs/comparacoes/")
            p.add_argument("--particao", choices=("val", "test"), default="val")
            p.add_argument("--regra", choices=("protocolo", "lr"), default="protocolo")
            p.add_argument("--referencia", default=None, help="NOME de um dos treinos (ex.: DA0)")
            p.add_argument("--benchmark", default=None, help="benchmark.json para o desempate por eficiencia")
        if name == "freeze":
            p.add_argument("--nota", default="", help="descricao das escolhas congeladas")
        if name == "reveal-test":
            p.add_argument("--experimentos", nargs="*", default=None, help="padrao: todos os experimentos")
        if name == "benchmark":
            p.add_argument("--experimento", default=None, help="usa os best.pt deste experimento (opcional)")
            p.add_argument("--dispositivos", nargs="*", default=None, help="cuda e/ou cpu (padrao: benchmark.devices)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, quick=args.quick, overrides=args.set)

    from .env import hardware_info, library_versions, setup_logging
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = resolve_path(cfg, "outputs_dir") / (cfg["experiment_name"] if args.cmd not in
                                                  ("compare", "freeze", "reveal-test", "benchmark") else "_logs")
    setup_logging(cfg["log_level"], log_dir / "logs" / f"{args.cmd}_{stamp}.log")
    models = getattr(args, "models", None) or cfg["models"]["enabled"]
    holdout = cfg["split"]["mode"] == "holdout"
    rounds = None
    if not holdout and args.cmd in ("train", "evaluate", "run-all"):
        rounds = effective_rounds(cfg, getattr(args, "rounds", None))
        stop = cfg["cv"].get("stop_after_fold")
        if stop is not None and getattr(args, "rounds", None) is None:
            log.warning("cv.stop_after_fold=%s: executando so as rodadas %s (validacao cruzada PARCIAL)", stop, rounds)

    if args.cmd == "env":
        print(json.dumps({"libraries": library_versions(), "hardware": hardware_info()}, indent=1, default=str))
    elif args.cmd == "check-data":
        from .data_index import class_names, scan_files
        df = scan_files(cfg)
        print(f"military_dir = {resolve_path(cfg, 'military_dir')}")
        print(f"commercial_dir = {resolve_path(cfg, 'commercial_dir')}")
        print(f"{len(df)} imagens, {df['label'].nunique()} classes ({len(class_names(cfg))} esperadas pelo nome)")
        print(df["label"].value_counts().sort_values().to_string())
    elif args.cmd in ("make-split", "make-folds"):
        from .split import make_split
        print(make_split(cfg, workers=args.workers))
    elif args.cmd in ("verify-split", "verify-folds"):
        from .split import require_split, verify_any
        mdir = require_split(cfg)
        res = verify_any(mdir)
        out = json.dumps(res, indent=1, ensure_ascii=False)
        (mdir / "verification.json").write_text(out, encoding="utf-8")
        print(out)
        if not res["all_passed"]:
            raise SystemExit(1)
    elif args.cmd == "audit":
        from .audit import run_audit
        print(run_audit(cfg))
    elif args.cmd == "near-duplicates":
        if holdout:
            from .split import near_duplicate_audit_holdout, require_split
            print(json.dumps(near_duplicate_audit_holdout(cfg, require_split(cfg), workers=args.workers), indent=1))
        else:
            from .folds import near_duplicate_audit
            print(json.dumps(near_duplicate_audit(cfg, workers=args.workers), indent=1, ensure_ascii=False))
    elif args.cmd == "train":
        from .runner import run_training
        run_training(cfg, models, rounds)
    elif args.cmd == "evaluate":
        from .runner import reevaluate
        reevaluate(cfg, models, rounds, args.checkpoint)
    elif args.cmd in ("report", "aggregate"):
        if args.cmd == "aggregate" and not holdout:
            from .aggregate import aggregate
            aggregate(cfg, models)
        from .report import build_report
        print(build_report(cfg, models))
    elif args.cmd == "run-all":
        from .report import build_report
        from .runner import run_training
        from .split import make_split
        make_split(cfg)
        run_training(cfg, models, rounds)
        if not holdout:
            from .aggregate import aggregate
            aggregate(cfg, models)
        print(build_report(cfg, models))
    elif args.cmd == "compare":
        from .compare import compare
        print(compare(cfg, args.runs, args.saida, split=args.particao, reference=args.referencia,
                      rule=args.regra, benchmark=args.benchmark))
    elif args.cmd == "freeze":
        from .runner import freeze
        print(freeze(cfg, note=args.nota))
    elif args.cmd == "reveal-test":
        from .runner import reveal_test
        done = reveal_test(cfg, args.experimentos)
        print(f"{len(done)} treino(s) avaliados no teste.")
    elif args.cmd == "benchmark":
        from .benchmark import run_benchmark
        print(run_benchmark(cfg, models, experiment=args.experimento, devices=args.dispositivos))


if __name__ == "__main__":
    main()
