"""Regressao: mudancas na configuracao (p.ex. a emenda do DA4, 2026-11-11) nao podem alterar a configuracao efetiva
dos treinos ja concluidos. Recalcula o hash de cada treino do protocolo (outputs/<exp>/<modelo>/holdout) a partir do
YAML de experiments/ (o de mesmo nome; nos treinos da emenda, o YAML que passou a gravar neles) e compara com o
run_info.json gravado no treino. Pulado se nao houver treinos nesta maquina."""
import json

import pytest

from aircmp.config import PROJECT_ROOT, load_config, model_config_hash

OUT, EXP = PROJECT_ROOT / "outputs", PROJECT_ROOT / "experiments"
# experimentos cujo YAML passou a descrever outra configuracao (o treino antigo fica so como registro)
REPLACED = {"fase2_DA4": "fase2_DA4_retimm",   # MixUp -> Random Erasing do timm
            "fase2_DA5": "fase2_DA5_gbgm"}     # CutMix -> GBGM
# os treinos novos desses experimentos gravam numa pasta de outro nome: conferidos pelo YAML de origem
YAML_OF = {new: old for old, new in REPLACED.items()}


def _completed_runs() -> list[tuple[str, str, str]]:
    runs = []
    for info_file in sorted(OUT.glob("*/*/holdout/run_info.json")) if OUT.is_dir() else []:
        rd = info_file.parent
        if not (rd / "DONE.json").exists():
            continue
        info = json.loads(info_file.read_text(encoding="utf-8"))
        if info.get("test_policy") != "sealed" or info.get("quick_mode"):
            continue   # fase exploratoria (teste aberto) e verificacoes rapidas ficam de fora
        runs.append((rd.parent.parent.name, info["model"], info["config_hash"]))
    return runs


RUNS = _completed_runs()


@pytest.mark.skipif(not RUNS, reason="nenhum treino do protocolo concluido nesta maquina")
def test_completed_runs_keep_their_config_hash():
    cache, checked = {}, 0
    for exp, model, recorded in RUNS:
        yml = EXP / f"{YAML_OF.get(exp, exp)}.yaml"
        if exp in REPLACED or not yml.exists():
            continue
        cfg = cache.setdefault(exp, load_config(yml))
        assert model_config_hash(cfg, model) == recorded, f"{exp}:{model} mudou de configuracao"
        checked += 1
    assert checked > 0


@pytest.mark.skipif(not any(e in REPLACED for e, _, _ in RUNS), reason="treino antigo substituido nao existe aqui")
def test_replaced_experiments_now_train_elsewhere():
    for exp, model, recorded in RUNS:
        if exp not in REPLACED:
            continue
        cfg = load_config(EXP / f"{exp}.yaml")
        assert cfg["experiment_name"] == REPLACED[exp]          # nao reaproveita a pasta do treino antigo
        assert model_config_hash(cfg, model) != recorded
