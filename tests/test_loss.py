"""Funcoes de perda do protocolo: Cross-Entropy (L1), Weighted Cross-Entropy (L2) e Focal Loss (L3)."""
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from aircmp.runner import _criterion
from aircmp.train import FocalLoss, make_loss

_g = torch.Generator().manual_seed(0)
LOGITS = torch.randn(32, 7, generator=_g) * 3
TARGET = torch.randint(0, 7, (32,), generator=_g)
W = torch.rand(7, generator=_g) + 0.2


def test_focal_with_gamma_zero_is_cross_entropy():
    assert torch.allclose(FocalLoss(gamma=0)(LOGITS, TARGET), nn.CrossEntropyLoss()(LOGITS, TARGET), atol=1e-6)


@pytest.mark.parametrize("ls", [0.0, 0.1])
def test_focal_gamma_zero_matches_pytorch_weights_and_smoothing(ls):
    ref_w = nn.CrossEntropyLoss(weight=W, label_smoothing=ls)(LOGITS, TARGET)
    assert torch.allclose(FocalLoss(gamma=0, weight=W, label_smoothing=ls)(LOGITS, TARGET), ref_w, atol=1e-6)
    ref = nn.CrossEntropyLoss(label_smoothing=ls)(LOGITS, TARGET)
    assert torch.allclose(FocalLoss(gamma=0, label_smoothing=ls)(LOGITS, TARGET), ref, atol=1e-6)


def test_focal_down_weights_easy_examples():
    y = torch.tensor([0])
    ce, fl = nn.CrossEntropyLoss(), FocalLoss(gamma=2.0)
    easy, hard = torch.tensor([[8.0, 0.0, 0.0]]), torch.tensor([[0.5, 0.4, 0.0]])
    assert fl(easy, y) / ce(easy, y) < 1e-5                  # p ~ 0,999 -> (1-p)^2 ~ 5e-7
    p = torch.softmax(hard, 1)[0, 0]
    assert torch.allclose(fl(hard, y) / ce(hard, y), (1 - p) ** 2, atol=1e-6)


def test_focal_is_stable_with_half_precision_logits():
    out = FocalLoss(gamma=2.0)((LOGITS * 10).half(), TARGET)
    assert out.dtype == torch.float32 and torch.isfinite(out)


def test_make_loss_dispatch():
    assert isinstance(make_loss({"type": "ce", "label_smoothing": 0.0}), nn.CrossEntropyLoss)
    with pytest.raises(ValueError, match="pesos"):
        make_loss({"type": "weighted_ce"})
    assert torch.equal(make_loss({"type": "weighted_ce"}, W).weight, W)
    assert make_loss({"type": "focal", "focal_gamma": 2.0, "focal_alpha": None}, W).weight is None
    assert torch.equal(make_loss({"type": "focal", "focal_gamma": 2.0, "focal_alpha": "class_weights"}, W).weight, W)
    with pytest.raises(ValueError):
        make_loss({"type": "hinge"})


def test_weighted_ce_weights_use_training_counts_only(tmp_path):
    ytr = np.array([0] * 70 + [1] * 20 + [2] * 10)
    cfg = {"loss": {"type": "weighted_ce", "label_smoothing": 0.0, "class_weight_power": 1.0}}
    crit = _criterion(cfg, ytr, 3, tmp_path, ["a", "b", "c"])
    w = pd.read_csv(tmp_path / "class_weights.csv")
    assert list(w["n_train"]) == [70, 20, 10]
    prod = (w["weight"] * w["n_train"]).to_numpy()
    assert np.allclose(prod, prod[0])                                    # w_c proporcional a 1/n_c
    assert abs(np.average(w["weight"], weights=w["n_train"]) - 1) < 1e-9  # media 1 sobre as amostras
    assert torch.allclose(crit.weight, torch.tensor(w["weight"].to_numpy(), dtype=torch.float32))
    (tmp_path / "class_weights.csv").unlink()
    cfg["loss"]["type"] = "ce"
    assert _criterion(cfg, ytr, 3, tmp_path, ["a", "b", "c"]).weight is None
    assert not (tmp_path / "class_weights.csv").exists()
