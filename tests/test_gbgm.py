"""GBGM (DA5): implementacao do Algoritmo 1 de Xia et al. (2025) com as convencoes de aircmp/gbgm.py."""
import numpy as np
import pytest
import torch
from PIL import Image

from aircmp.config import PROJECT_ROOT, load_config
from aircmp.datasets import Letterbox, build_transforms
from aircmp.gbgm import GBGMask, gbgm_keep_mask, grid_shape, purity

EXP = PROJECT_ROOT / "experiments"
SEL = ["protocol.selected_model=convnext_tiny", "models.convnext_tiny.lr=0.0001"]
FILL = (124, 116, 104)                                  # cor media do ImageNet (= preenchimento do letterbox)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _half_textured(w=448, h=224, seed=0):
    """Metade esquerda lisa (cinza uniforme), metade direita com ruido (textura)."""
    rng = np.random.default_rng(seed)
    a = np.full((h, w, 3), 90, np.uint8)
    a[:, w // 2:] = rng.integers(0, 256, (h, w - w // 2, 3), dtype=np.uint8)
    return Image.fromarray(a)


def _noise(w=224, h=224, seed=0):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


def _da5_cfg():
    return load_config(EXP / "fase2_DA5.yaml", overrides=SEL)


def test_purity_is_zero_for_flat_blocks_and_high_on_edges():
    g = np.zeros((32, 64), np.float32)
    g[:, 48:] = 1.0                                     # o bloco da direita tem uma borda vertical no centro
    assert purity(g, 0, 32, 0, 32) == 0.0
    assert purity(g, 0, 32, 32, 64) == pytest.approx(0.5)


@pytest.mark.parametrize("h,w", [(224, 224), (112, 224), (56, 224), (224, 100), (20, 224)])
def test_blocks_are_square_and_follow_the_aspect_ratio(h, w):
    gy, gx = grid_shape(h, w, 32)
    torch.manual_seed(0)
    keep, ys, xs = gbgm_keep_mask(np.random.default_rng(0).random((h, w)).astype(np.float32))
    assert keep.shape == (2 * gy, 2 * gx) and ys[-1] == h and xs[-1] == w
    assert np.all(np.diff(ys) > 0) and np.all(np.diff(xs) > 0)
    if min(h, w) >= 32:
        assert 0.75 < np.diff(ys).mean() / np.diff(xs).mean() < 1.34     # sub-blocos ~quadrados de 16 px


def test_masks_the_most_homogeneous_regions():
    """So os blocos lisos sao refinados (estagio 1) e a mascara fica neles e no entorno imediato (estagio 3)."""
    im = _half_textured()
    t = GBGMask(224, FILL, probability=1.0)
    for seed in range(10):
        torch.manual_seed(seed)
        out = np.asarray(t(im))
        changed = (out != np.asarray(im)).any(axis=2)
        assert changed.any() and (out[changed] == FILL).all()
        assert changed[:, im.width // 2:].sum() <= 0.02 * changed.sum()   # quase nada na metade texturizada


def test_masked_fraction_follows_the_stage_budget():
    """Sem regioes lisas grandes, o estagio 1 escolhe 10% dos blocos: a area apagada fica perto disso."""
    t = GBGMask(224, FILL, probability=1.0)
    fracs = []
    for seed in range(10):
        im = _noise(seed=seed)
        torch.manual_seed(seed)
        fracs.append((np.asarray(t(im)) != np.asarray(im)).any(axis=2).mean())
    assert all(0.05 < f < 0.30 for f in fracs)


def test_only_the_photo_is_masked_never_the_letterbox_padding():
    cfg = _da5_cfg()
    tr, ev = build_transforms(cfg, MEAN, STD, train=True), build_transforms(cfg, MEAN, STD, train=False)
    assert isinstance(tr.transforms[0], GBGMask) and isinstance(tr.transforms[1], Letterbox)  # antes do letterbox
    assert not any(isinstance(t, GBGMask) for t in ev.transforms)                           # avaliacao nunca mascara
    im = _half_textured(w=600, h=150)       # foto larga: no letterbox, linhas 84-139 sao a foto
    torch.manual_seed(0)
    x, y = tr(im), ev(im)
    assert torch.equal(x[:, :84], y[:, :84]) and torch.equal(x[:, 140:], y[:, 140:])
    assert not torch.equal(x, y)


def test_da5_preset_values_and_reproducibility():
    t = build_transforms(_da5_cfg(), MEAN, STD, train=True).transforms[0]
    assert (t.probability, t.block, t.stage1_ratio, t.stage2_ratio, t.center, t.epsilon) == (1.0, 32, 0.10, 0.10,
                                                                                            2, 0.01)
    assert t.fill == FILL
    im = _half_textured()

    def run(seed):
        torch.manual_seed(seed)
        return np.asarray(t(im))

    assert np.array_equal(run(1), run(1)) and not np.array_equal(run(1), run(2))


def test_probability_controls_how_often_the_photo_is_masked():
    im = _half_textured()
    assert GBGMask(224, FILL, probability=0.0)(im) is im
    assert not any(isinstance(t, GBGMask) for t in build_transforms(load_config(), MEAN, STD, train=True).transforms)
    t = GBGMask(224, FILL, probability=0.5)
    torch.manual_seed(0)
    hits = sum(t(im) is not im for _ in range(200))
    assert 0.40 < hits / 200 < 0.60
