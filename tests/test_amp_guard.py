"""Precisao mista: um modelo cujos gradientes em fp16 sao sempre NaN deve abortar com mensagem clara, em vez
de "treinar" sem atualizar os pesos (o GradScaler descartaria todos os passos em silencio)."""
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from aircmp.train import fit

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="o GradScaler so atua na GPU")

TCFG = {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.0, "epochs": 5, "warmup_epochs": 0,
        "min_lr_ratio": 0.0, "scheduler": "cosine", "grad_clip_norm": 5.0,
        "early_stopping": {"monitor": "val_macro_f1", "patience": 10, "min_delta": 0.0}}
CFG = {"amp": True, "amp_dtype": "float16", "augment": {}}


class _NanGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        return torch.full_like(g, float("nan"))


class _NanNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 3)

    def forward(self, x):
        return _NanGrad.apply(self.fc(x))


def _loaders():
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(64, 8, generator=g), torch.randint(0, 3, (64,), generator=g)
    ds = TensorDataset(x, y, torch.arange(64))
    return (DataLoader(ds, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0)),
            DataLoader(ds, batch_size=64), y.numpy())


def test_fp16_nan_gradients_abort_with_clear_message(tmp_path):
    tl, vl, y = _loaders()
    with pytest.raises(FloatingPointError, match="bfloat16"):
        fit(_NanNet(), tl, vl, y, 3, TCFG, CFG, torch.device("cuda"), tmp_path / "ck", 0)


def test_healthy_fp16_training_records_discarded_steps(tmp_path):
    tl, vl, y = _loaders()
    state = fit(nn.Linear(8, 3), tl, vl, y, 3, TCFG, CFG, torch.device("cuda"), tmp_path / "ck", 0)
    assert all("amp_skipped_steps" in row for row in state["history"])
    assert sum(row["amp_skipped_steps"] for row in state["history"]) <= 3
