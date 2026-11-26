"""Fluxo completo do protocolo num dataset sintetico (CPU, rede minuscula sem pesos pre-treinados):
particao -> treinos com teste oculto -> comparacoes -> congelamento -> revelacao do teste -> relatorio
-> benchmark -> linha de comando."""
import json
import logging

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from aircmp.benchmark import run_benchmark
from aircmp.cli import main as cli
from aircmp.compare import compare, load_benchmark
from aircmp.config import apply_presets, deep_merge, public_config, resolve_path
from aircmp.datasets import ManifestDataset, build_transforms, make_loader
from aircmp.models import build_model, load_weights
from aircmp.report import build_report
from aircmp.runner import freeze, reveal_test, run_training
from aircmp.split import load_classes_any, load_split, make_split
from aircmp.train import predict

TINY = {"kind": "timm", "label": "Tiny", "timm_name": "mobilenetv3_small_050", "pretrained": False,
        "drop_path_rate": 0.0, "lr": None}


def _cfg(base: dict, name: str, extra: dict | None = None, presets: list | None = None) -> dict:
    cfg = deep_merge(base, {
        "experiment_name": name, "device": "cpu", "amp": False, "num_workers": 0, "pin_memory": False,
        "image_size": 32, "models": {"enabled": ["tiny"], "tiny": TINY},
        "protocol": {"selected_model": None},   # independente das escolhas ja registradas no config.yaml real
        "train": {"epochs": 2, "batch_size": 16, "warmup_epochs": 0, "lr": 1e-3, "early_stopping": {"patience": 5}},
        "evaluation": {"batch_size": 32, "bootstrap": {"n_resamples": 50}, "figure_dpi": 40},
        "benchmark": {"devices": ["cpu"], "n_images": 4, "warmup": 2, "repetitions": 5, "batch_sizes_cpu": [1]}})
    if presets:
        cfg = apply_presets(cfg, presets)
        cfg["augment_presets"] = presets
    return deep_merge(cfg, extra or {})


@pytest.fixture(autouse=True)
def _restore_logging():
    """A CLI configura o logging (stdout capturado + arquivo em tmp); desfaz ao final do teste."""
    yield
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()


def _run_dir(cfg, exp):
    return resolve_path(cfg, "outputs_dir") / exp / "tiny" / "holdout"


def test_protocol_end_to_end(synthetic_cfg, tmp_path):
    mdir = make_split(synthetic_cfg, workers=2)
    classes = load_classes_any(mdir)
    cfg_a = _cfg(synthetic_cfg, "exp_a")                                          # DA0 + CE
    cfg_b = _cfg(synthetic_cfg, "exp_b", {"loss": {"type": "focal"}}, ["DA1"])    # DA1 + focal
    cfg_c = _cfg(synthetic_cfg, "exp_c", {"train": {"lr": 3e-4}})                 # outro learning rate
    for cfg in (cfg_a, cfg_b, cfg_c):
        run_training(cfg, ["tiny"])
    outputs = resolve_path(cfg_a, "outputs_dir")

    # ---- teste oculto: nenhum artefato de teste foi produzido no treino
    for exp in ("exp_a", "exp_b", "exp_c"):
        rd = _run_dir(cfg_a, exp)
        assert (rd / "predictions_val.csv").exists() and (rd / "val_metrics.json").exists()
        assert (rd / "checkpoints" / "best.pt").exists() and (rd / "run_config.yaml").exists()
        assert not (rd / "predictions_test.csv").exists() and not (rd / "metrics.json").exists()
        assert "test_metrics" not in json.loads((rd / "DONE.json").read_text(encoding="utf-8"))
        assert json.loads((rd / "run_info.json").read_text(encoding="utf-8"))["test_policy"] == "sealed"
    info_b = json.loads((_run_dir(cfg_a, "exp_b") / "run_info.json").read_text(encoding="utf-8"))
    assert info_b["loss"]["type"] == "focal" and info_b["augment_presets"] == ["DA1"]
    assert info_b["augment"]["hflip"] == 0.5 and info_b["geometry"]["train_scale"] == [0.75, 1.0]

    # ---- treino concluido nao e refeito
    done = (_run_dir(cfg_a, "exp_a") / "DONE.json").read_bytes()
    run_training(cfg_a, ["tiny"])
    assert (_run_dir(cfg_a, "exp_a") / "DONE.json").read_bytes() == done

    # ---- best.pt + run_config.yaml reproduzem as predicoes de validacao gravadas no treino
    rd = _run_dir(cfg_a, "exp_a")
    run_cfg = yaml.safe_load((rd / "run_config.yaml").read_text(encoding="utf-8"))
    run_cfg["models"]["tiny"]["pretrained"] = False
    model, minfo = build_model("tiny", run_cfg, len(classes))
    load_weights(model, rd / "checkpoints" / "best.pt")
    val = load_split(mdir)["val"]
    tf = build_transforms(run_cfg, minfo["mean"], minfo["std"], train=False)
    probs, _ = predict(model, make_loader(ManifestDataset(val, tf, 32), 32, run_cfg), torch.device("cpu"), run_cfg)
    saved = pd.read_csv(rd / "predictions_val.csv")
    assert list(saved["path"]) == list(val["path"])
    assert np.allclose(probs, saved[[f"p_{c}" for c in classes]].to_numpy(), atol=1e-5)

    # ---- comparacoes na validacao
    out = compare(cfg_a, ["A=exp_a:tiny", "B=exp_b:tiny"], "cmp_ab", reference="A")
    res = json.loads((out / "comparacao.json").read_text(encoding="utf-8"))
    assert res["split"] == "val" and res["decision"]["winner"] in ("A", "B")
    assert len(res["decision"]["vs_reference"]) == 1 and (out / "f1_macro_ic.png").exists()
    out = compare(cfg_a, ["lr1e-3=exp_a:tiny", "lr3e-4=exp_c:tiny"], "cmp_lr", rule="lr")
    lr = pd.read_csv(out / "escolha_lr.csv", keep_default_na=False)
    best = lr["F1 macro (val)"].max()
    expected = lr[lr["F1 macro (val)"] >= best - cfg_a["protocol"]["lr_tie_tolerance"]]["lr"].min()
    assert list(lr.loc[lr["escolhido"] == "**sim**", "lr"]) == [expected]

    # ---- o teste continua inacessivel antes do congelamento
    with pytest.raises(RuntimeError, match="oculto"):
        compare(cfg_a, ["A=exp_a:tiny", "B=exp_b:tiny"], "cmp_test", split="test")
    report = build_report(cfg_a, ["tiny"]).read_text(encoding="utf-8")
    assert "Resultados na validacao" in report and "Teste **oculto**" in report
    with pytest.raises(RuntimeError, match="congele"):
        reveal_test(cfg_a)
    with pytest.raises(ValueError, match="selected_model"):
        freeze(cfg_a)

    # ---- congelamento e revelacao (uma unica vez, com registro)
    cfg_a["protocol"]["selected_model"] = "tiny"
    frozen = json.loads(freeze(cfg_a, note="teste sintetico").read_text(encoding="utf-8"))
    assert frozen["n_runs"] == 3 and frozen["protocol"]["selected_model"] == "tiny"
    revealed = reveal_test(cfg_a)
    assert len(revealed) == 3
    n_test = len(load_split(mdir)["test"])
    for rd in revealed:
        assert (rd / "TEST_REVEALED.json").exists() and (rd / "metrics.json").exists()
        assert len(pd.read_csv(rd / "predictions_test.csv")) == n_test
    log = (outputs / "REVELACOES_TESTE.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log) == 3 and all(json.loads(x)["freeze_file"].startswith("PROTOCOLO_CONGELADO_") for x in log)
    assert reveal_test(cfg_a) == []                                 # nada e reavaliado

    out = compare(cfg_a, ["A=exp_a:tiny", "B=exp_b:tiny"], "cmp_test", split="test")
    assert "TESTE" in (out / "COMPARACAO.md").read_text(encoding="utf-8")
    out = compare(cfg_a, ["X@1=exp_a:tiny", "X@2=exp_c:tiny", "Y@1=exp_b:tiny"], "cmp_seeds", split="test")
    seeds = pd.read_csv(out / "media_entre_sementes.csv")
    assert sorted(seeds["configuracao"]) == ["X", "Y"] and dict(zip(seeds["configuracao"], seeds["n"])) == {"X": 2, "Y": 1}
    pts = json.loads((out / "comparacao.json").read_text(encoding="utf-8"))["points"]
    x = seeds.set_index("configuracao").loc["X"]
    assert np.isclose(x["F1 macro media"], np.mean([pts["X@1#0"]["f1_macro"], pts["X@2#1"]["f1_macro"]]))
    report = build_report(cfg_a, ["tiny"]).read_text(encoding="utf-8")
    assert "imagens de teste" in report and "Teste **oculto**" not in report

    # ---- benchmark com o best.pt do experimento (so CPU)
    bdir = run_benchmark(cfg_a, ["tiny"], experiment="exp_a", devices=["cpu"])
    bench = json.loads((bdir / "benchmark.json").read_text(encoding="utf-8"))
    r = bench["results"][0]
    assert r["checkpoint"].endswith("best.pt") and r["device"] == "cpu" and r["precision"] == "float32"
    assert r["n_pipeline_images"] == 4 and r["pipeline_bs1"]["p95_ms"] > 0 and (bdir / "BENCHMARK.md").exists()
    assert r["cpu_linear"].startswith("oneDNN") and r["cpu_linear_max_abs_diff"] < 1e-4
    assert "tiny" in load_benchmark(str(bdir / "benchmark.json"))
    compare(cfg_a, ["A=exp_a:tiny", "B=exp_b:tiny"], "cmp_bench", benchmark=str(bdir / "benchmark.json"))

    # ---- linha de comando (mesma configuracao gravada em YAML)
    yml = tmp_path / "cfg_cli.yaml"
    yml.write_text(yaml.safe_dump(public_config(cfg_a), allow_unicode=True), encoding="utf-8")
    cli(["verify-split", "--config", str(yml)])
    cli(["compare", "--config", str(yml), "--runs", "A=exp_a:tiny", "C=exp_c:tiny", "--saida", "cli",
         "--particao", "test", "--referencia", "A"])
    assert (outputs / "comparacoes" / "cli" / "COMPARACAO.md").exists()
    cli(["report", "--config", str(yml)])
