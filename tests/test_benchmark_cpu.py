"""Benchmark na CPU: F.linear calculada pelo oneDNN (convolucao 1x1) e a mesma conta e e desfeita ao sair."""
import pytest
import timm
import torch
import torch.nn.functional as F
from torch import nn

from aircmp.benchmark import cpu_linear_via_onednn


@pytest.mark.parametrize("shape", [(5, 16), (2, 7, 16), (2, 4, 4, 16)])
@pytest.mark.parametrize("bias", [True, False])
def test_same_computation_as_linear(shape, bias):
    lin = nn.Linear(16, 24, bias=bias)
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(0))
    ref = lin(x)
    original = F.linear
    with torch.no_grad(), cpu_linear_via_onednn():
        assert F.linear is not original
        out, direct = lin(x), F.linear(x, lin.weight, lin.bias)
    assert F.linear is original
    assert out.shape == ref.shape and torch.allclose(out, ref, atol=1e-5) and torch.allclose(direct, ref, atol=1e-5)


def test_restored_even_after_an_error():
    original = F.linear
    with pytest.raises(RuntimeError), cpu_linear_via_onednn():
        raise RuntimeError("falha no meio da medicao")
    assert F.linear is original


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sem GPU")
def test_gpu_tensors_use_the_normal_path():
    lin = nn.Linear(16, 24).cuda()
    x = torch.randn(3, 16, device="cuda")
    with torch.no_grad():
        ref = lin(x)
        with cpu_linear_via_onednn():
            assert torch.equal(lin(x), ref)


@pytest.mark.parametrize("name,kw,size", [("vit_tiny_patch16_224", {"img_size": 64}, 64),
                                          ("convnext_atto", {}, 64),
                                          ("vit_small_plus_patch16_dinov3", {"global_pool": "token"}, 224)])
def test_real_architectures_give_the_same_logits(name, kw, size):
    torch.manual_seed(0)
    model = timm.create_model(name, pretrained=False, num_classes=7, **kw).eval()
    x = torch.randn(2, 3, size, size)
    with torch.no_grad():
        ref = model(x)
        with cpu_linear_via_onednn():
            out = model(x)
    assert torch.allclose(out, ref, atol=1e-4), (out - ref).abs().max()
