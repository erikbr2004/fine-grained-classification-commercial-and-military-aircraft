"""Configuracao: heranca (extends), presets DA, modelo selecionado, learning rate, legado e CV."""
import pytest

from aircmp.config import PROJECT_ROOT, effective_rounds, load_config, model_config_hash, model_train_cfg

EXP = PROJECT_ROOT / "experiments"
SEL = ["protocol.selected_model=convnext_tiny", "models.convnext_tiny.lr=0.0001"]
# DA4 (emenda de 2026-11-11): Random Erasing do timm com 1 a 3 blocos; p, area, proporcao e ruido iguais ao DA3
DA4_TIMM = {"probability": 0.25, "mode": "pixel", "min_area": 0.02, "max_area": 0.33, "min_aspect": 0.3,
            "max_aspect": 3.3, "min_count": 1, "max_count": 3}
# DA5 (emenda de 2026-11-11): GBGM em toda imagem (Algoritmo 1 de Xia et al., 2025; aircmp/gbgm.py)
DA5_GBGM = {"probability": 1.0, "block": 32, "stage1_ratio": 0.10, "stage2_ratio": 0.10, "center": 2,
            "epsilon": 0.01}


def test_base_is_the_protocol():
    cfg = load_config()
    assert cfg["split"] == {"mode": "holdout", "ratios": {"train": 0.70, "val": 0.15, "test": 0.15}, "seed": 42}
    assert cfg["models"]["enabled"] == ["resnet50", "convnext_tiny", "mobilenetv4_conv_medium", "dinov3_vits16plus"]
    assert cfg["models"]["mobilenetv4_conv_medium"]["amp_dtype"] == "bfloat16"   # fp16 gera gradientes NaN
    assert cfg["loss"]["type"] == "ce" and cfg["loss"]["label_smoothing"] == 0.0
    assert cfg["balancing"]["strategy"] == "none"
    assert cfg["evaluation"]["test_policy"] == "sealed"
    assert cfg["train"]["early_stopping"] == {"monitor": "val_macro_f1", "patience": 10, "min_delta": 0.001}
    assert cfg["geometry"]["mode"] == "letterbox" and cfg["geometry"]["train_scale"] is None
    a = cfg["augment"]
    assert all(a[k] == 0 for k in ("hflip", "rotation_deg", "brightness", "contrast", "saturation", "hue",
                                   "random_erasing", "mixup_alpha", "cutmix_alpha"))   # DA0


def test_extends_keeps_paths_of_the_base():
    base, pilot = load_config(), load_config(EXP / "fase1_lr3e-04.yaml")
    assert pilot["experiment_name"] == "fase1_lr3e-04"
    assert pilot["_base_dir"] == base["_base_dir"]                  # caminhos relativos ao config.yaml
    for m in pilot["models"]["enabled"]:
        assert model_train_cfg(pilot, m)["lr"] == pytest.approx(3e-4)


def test_pilot_forces_grid_lr_even_if_model_lr_was_filled():
    cfg = load_config(EXP / "fase1_lr1e-03.yaml")
    assert all(cfg["models"][m]["lr"] is None for m in cfg["models"]["enabled"])
    assert model_train_cfg(cfg, "resnet50")["lr"] == pytest.approx(1e-3)


def test_phase2_requires_selected_model_and_lr():
    # forca o estado "ainda nao escolhido", independente do que ja foi registrado no config.yaml real
    with pytest.raises(ValueError, match="selected_model"):
        load_config(EXP / "fase2_DA1.yaml", overrides=["protocol.selected_model=null"])
    with pytest.raises(ValueError, match="lr esta vazio"):
        load_config(EXP / "fase2_DA1.yaml", overrides=["protocol.selected_model=convnext_tiny",
                                                       "models.convnext_tiny.lr=null"])
    cfg = load_config(EXP / "fase2_DA1.yaml", overrides=SEL)
    assert cfg["models"]["enabled"] == ["convnext_tiny"]
    assert cfg["augment"]["hflip"] == 0.5 and cfg["augment"]["rotation_deg"] == 10
    assert cfg["geometry"]["train_scale"] == [0.75, 1.0]
    assert cfg["augment_presets"] == ["DA1"]


@pytest.mark.parametrize("name,checks", [
    ("fase2_DA2.yaml", {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.02}),
    ("fase2_DA3.yaml", {"random_erasing": 0.25}),
    ("fase2_DA4.yaml", {"random_erasing_timm": DA4_TIMM}),
    ("fase2_DA5.yaml", {"gbgm": DA5_GBGM}),
])
def test_each_preset_turns_on_only_its_block(name, checks):
    cfg = load_config(EXP / name, overrides=SEL)
    base = load_config()["augment"]
    for k, v in cfg["augment"].items():
        assert v == (checks[k] if k in checks else base[k]), k
    assert set(cfg["augment"]) - set(base) <= set(checks)       # nenhuma chave nova fora do bloco do preset
    assert cfg["geometry"]["train_scale"] is None


def test_da4_is_timm_random_erasing_in_a_new_experiment():
    """Emenda: o DA4 deixou de ser MixUp. O treino do MixUp fica em outputs/fase2_DA4 (com DONE.json), entao o
    DA4 novo precisa de outro experimento - senao o treino seria pulado como 'ja concluido'."""
    cfg = load_config(EXP / "fase2_DA4.yaml", overrides=SEL)
    assert cfg["experiment_name"] == "fase2_DA4_retimm"
    assert cfg["augment"]["mixup_alpha"] == 0 and cfg["augment"]["cutmix_alpha"] == 0
    assert cfg["augment"]["random_erasing"] == 0                 # o Random Erasing do torchvision (DA3) fica desligado
    lib = load_config()["augment_preset_library"]
    assert all("mixup_alpha" not in (lib[n].get("augment") or {}) for n in lib)   # nenhum preset usa MixUp


def test_da5_is_gbgm_in_a_new_experiment():
    """Emenda: o DA5 deixou de ser CutMix. O treino do CutMix fica em outputs/fase2_DA5 (com DONE.json)."""
    cfg = load_config(EXP / "fase2_DA5.yaml", overrides=SEL)
    assert cfg["experiment_name"] == "fase2_DA5_gbgm"
    assert cfg["augment"]["cutmix_alpha"] == 0 and cfg["augment"]["mixup_alpha"] == 0
    lib = load_config()["augment_preset_library"]
    assert all("cutmix_alpha" not in (lib[n].get("augment") or {}) for n in lib)  # nenhum preset usa CutMix


def test_placeholders_block_premature_runs(tmp_path):
    """Marcadores PREENCHER_... (como nos YAMLs do DA6 e da Fase 4 antes de preenchidos) impedem o treino.
    Usa copias temporarias: os YAMLs reais deixam de ter marcadores quando as fases sao concluidas."""
    base = (PROJECT_ROOT / "config.yaml").as_posix()
    da6, f4 = tmp_path / "da6.yaml", tmp_path / "f4.yaml"
    da6.write_text(f"extends: '{base}'\nuse_selected_model: true\n"
                   "augment_presets: [PREENCHER_DA1_OU_DA2, PREENCHER_DA3_DA4_OU_DA5]\n", encoding="utf-8")
    f4.write_text(f"extends: '{base}'\nuse_selected_model: true\nloss: {{type: PREENCHER_PERDA_DA_FASE_3}}\n",
                  encoding="utf-8")
    with pytest.raises(ValueError, match="PREENCHER"):
        load_config(da6, overrides=SEL)
    with pytest.raises(ValueError, match="loss.type"):
        load_config(f4, overrides=SEL)
    with pytest.raises(ValueError, match="resnet50.lr esta vazio"):
        load_config(EXP / "final_baseline_seed43.yaml", overrides=["models.resnet50.lr=null"])
    cfg = load_config(da6, overrides=SEL + ["augment_presets=[DA1, DA3]"])
    assert cfg["augment"]["hflip"] == 0.5 and cfg["augment"]["random_erasing"] == 0.25


def test_explicit_override_beats_preset():
    cfg = load_config(EXP / "fase2_DA1.yaml", overrides=SEL + ["augment.hflip=0.0"])
    assert cfg["augment"]["hflip"] == 0.0 and cfg["augment"]["rotation_deg"] == 10


def test_loss_phase3_and_final_seeds():
    l2 = load_config(EXP / "fase3_L2_weighted_ce.yaml", overrides=SEL)
    l3 = load_config(EXP / "fase3_L3_focal.yaml", overrides=SEL)
    assert l2["loss"]["type"] == "weighted_ce" and l2["loss"]["class_weight_power"] == 1.0
    assert l3["loss"]["type"] == "focal" and l3["loss"]["focal_gamma"] == 2.0 and l3["loss"]["focal_alpha"] is None
    assert l2["balancing"]["strategy"] == l3["balancing"]["strategy"] == "none"
    ref = load_config(EXP / "final_referencia_seed44.yaml", overrides=SEL)
    assert ref["seed"] == 44 and ref["split"]["seed"] == 42      # a divisao nao muda com a semente de treino


def test_hash_tracks_what_changes_training():
    a = load_config(overrides=["models.convnext_tiny.lr=0.0001"])
    for over in (["loss.type=focal"], ["augment_presets=[DA2]"], ["models.convnext_tiny.lr=0.0003"], ["seed=43"]):
        b = load_config(overrides=["models.convnext_tiny.lr=0.0001"] + over)
        assert model_config_hash(a, "convnext_tiny") != model_config_hash(b, "convnext_tiny"), over
    c = load_config(overrides=["models.convnext_tiny.lr=0.0001", "num_workers=2", "log_level=DEBUG"])
    assert model_config_hash(a, "convnext_tiny") == model_config_hash(c, "convnext_tiny")


@pytest.mark.parametrize("bad", ["loss.type=hinge", "loss.label_smoothing=1.5", "split.ratios={train: 0.8, val: 0.15, test: 0.15}",
                                 "split.mode=kfold", "evaluation.test_policy=peek", "models.resnet50.lr=-1",
                                 "augment.hue=0.9", "augment.hflip=2", "geometry.train_scale=[0.5, 2.0]",
                                 "models.enabled=[]", "augment_presets=[DA9]",
                                 "augment.random_erasing_timm={probability: 1.5}",
                                 "augment.random_erasing_timm={probability: 0.5, mode: gaussian}",
                                 "augment.random_erasing_timm={probability: 0.5, min_count: 3, max_count: 1}",
                                 "augment.random_erasing_timm={probability: 0.5, min_count: 1.5}",
                                 "augment.random_erasing_timm={probability: 0.5, min_area: 0.5, max_area: 0.1}",
                                 "augment.random_erasing_timm={probability: 0.5, min_aspect: 0.3, max_aspect: 0.2}",
                                 "augment.random_erasing_timm={probability: 0.5, count: 3}",
                                 "augment.random_erasing_timm=0.25",
                                 "augment.gbgm={probability: 1.5}",
                                 "augment.gbgm={probability: 1.0, block: 31}",
                                 "augment.gbgm={probability: 1.0, block: 2}",
                                 "augment.gbgm={probability: 1.0, stage1_ratio: 0}",
                                 "augment.gbgm={probability: 1.0, stage2_ratio: 1.0}",
                                 "augment.gbgm={probability: 1.0, center: 20}",
                                 "augment.gbgm={probability: 1.0, epsilon: 0.5}",
                                 "augment.gbgm={probability: 1.0, grid: 7}",
                                 "augment.gbgm=1.0"])
def test_invalid_values_are_rejected(bad):
    with pytest.raises(ValueError):
        load_config(overrides=[bad])


def test_legacy_exploratory_config_still_loads():
    cfg = load_config(EXP / "legado" / "config_exploratoria.yaml")
    assert cfg["split"]["mode"] == "cv" and cfg["evaluation"]["test_policy"] == "open"
    assert cfg["loss"]["type"] == "ce" and cfg["loss"]["label_smoothing"] == 0.1   # derivado de train.*
    assert cfg["models"]["yolo26m_cls"]["kind"] == "ultralytics_yolo"
    assert cfg["models"]["baseline_linear"]["kind"] == "frozen_linear"
    assert cfg["models"]["convnext_tiny"]["kind"] == "timm"


# ----------------------------------------------------------------------------- CV (fase exploratoria)
def _cv(stop):
    return load_config(overrides=["split.mode=cv", f"cv.stop_after_fold={'null' if stop is None else stop}",
                                  "cv.rounds=[0, 1, 2, 3, 4, 5, 6]"])


def test_stop_after_fold_cuts_rounds():
    assert effective_rounds(_cv(None)) == [0, 1, 2, 3, 4, 5, 6]
    assert effective_rounds(_cv(0)) == [0]
    assert effective_rounds(_cv(2)) == [0, 1, 2]
    assert effective_rounds(_cv(0), [4, 5]) == [4, 5]


@pytest.mark.parametrize("bad", [9, -1, "'2'", "true"])
def test_invalid_stop_is_rejected(bad):
    with pytest.raises(ValueError, match="stop_after_fold"):
        load_config(overrides=["split.mode=cv", f"cv.stop_after_fold={bad}"])
