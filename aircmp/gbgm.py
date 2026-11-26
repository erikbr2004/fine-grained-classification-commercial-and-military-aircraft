"""GBGM - Granular Ball Guided Masking (Xia et al., 2025; arXiv:2512.21011): DA5 do protocolo (emenda de 11/11/2026).

O artigo nao publica codigo e tem lacunas e contradicoes. Esta e a implementacao do seu Algoritmo 1 com as
convencoes abaixo, aprovadas antes do treino (README, secao 15):

1. So a foto: o GBGM roda antes do letterbox. As faixas de preenchimento, totalmente uniformes, seriam sempre os
   blocos "menos informativos" e o metodo apagaria so preenchimento.
2. Escala e intensidade: as notas sao calculadas na foto reduzida para lado maior = `size` (224, a escala que a
   rede ve), em luminancia (PIL "L") com valores em [0, 1].
3. Blocos ~quadrados: `block` px no estagio 1 (32) e block/2 no estagio 2 (16), como no artigo para 224 px. O numero
   de blocos por eixo e round(lado / block), no minimo 1, com os limites distribuidos por igual: a grade segue a
   proporcao da foto (uma grade 7x7 esticada viraria tracos de 16x4 px nas fotos largas).
4. Pureza (Eq. 3): desvio absoluto medio dos `center` x `center` pixels centrais do bloco em relacao a media do
   bloco. Nota baixa = bloco homogeneo; nota alta = bordas e estrutura.
5. Estagio 1 (Eq. 4): os round(stage1_ratio * n) blocos de menor pureza (no minimo 1) ficam com M1 = 0 e sao
   refinados.
6. Estagio 2 (Eq. 8): cada bloco refinado vira 2 x 2 sub-blocos; entre todos eles, os round(stage2_ratio * m) de
   menor pureza ficam com M2 = 0 e os demais com M2 = 1. Fora dos blocos refinados, M2 = 0 (como no Algoritmo 1).
7. Estagio 3 (Eq. 9-11): I = convolucao 3 x 3 de uns (borda zero) sobre M2; I_hat = (I - min I) / (max I - min I +
   eps); R ~ U(eps, 1 - eps) por sub-bloco; o sub-bloco e MANTIDO se I_hat < R (mascara multiplicativa, 1 = manter).
   Efeito: apaga o interior das regioes mais homogeneas e, com probabilidade menor, o entorno imediato delas.
8. Empates de pureza (regioes perfeitamente uniformes) sao desfeitos por sorteio, sem preferencia de posicao.
9. A divisao adaptativa por "bolas granulares" (secao III do artigo) nao faz parte do Algoritmo 1 e nao e usada.
10. A area apagada recebe a cor `fill` (cor media da normalizacao, que vira 0 depois de normalizar), o que equivale
    a multiplicar a imagem normalizada pela mascara.

Aplicado a cada imagem de treino com probabilidade `probability` (1,0 no DA5, como no artigo). Os sorteios usam o
gerador do torch, semeado por worker do DataLoader: reprodutivel como as demais transformacoes.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def _round(x: float) -> int:
    """Arredondamento usual (0,5 sobe), em vez do arredondamento bancario do round() do Python."""
    return int(np.floor(x + 0.5))


def grid_shape(h: int, w: int, block: int) -> tuple[int, int]:
    """Numero de blocos do estagio 1 por eixo: ~quadrados de `block` px, seguindo a proporcao da foto."""
    return max(1, _round(h / block)), max(1, _round(w / block))


def _bounds(n_px: int, n_cells: int) -> np.ndarray:
    return np.floor(np.linspace(0, n_px, n_cells + 1) + 0.5).astype(int)


def purity(g: np.ndarray, y0: int, y1: int, x0: int, x1: int, center: int = 2) -> float:
    """Eq. 3: desvio absoluto medio dos center x center pixels centrais em relacao a media do bloco."""
    blk = g[y0:y1, x0:x1]
    bh, bw = blk.shape
    ch, cw = min(center, bh), min(center, bw)
    py, px = (bh - ch) // 2, (bw - cw) // 2
    return float(np.abs(blk[py:py + ch, px:px + cw] - blk.mean()).mean())


def _ascending(scores) -> np.ndarray:
    """Indices em ordem crescente de pureza; empates desfeitos por sorteio (gerador do torch)."""
    scores = np.asarray(scores, dtype=np.float64)
    return np.lexsort((torch.rand(len(scores)).numpy(), scores))


def gbgm_keep_mask(g: np.ndarray, block: int = 32, stage1_ratio: float = 0.10, stage2_ratio: float = 0.10,
                   center: int = 2, epsilon: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mascara do GBGM na grade fina (sub-blocos do estagio 2) para a luminancia `g` em [0, 1].

    Retorna (manter, ys, xs): manter[i, j] == False apaga o sub-bloco g[ys[i]:ys[i+1], xs[j]:xs[j+1]].
    """
    gy, gx = grid_shape(g.shape[0], g.shape[1], block)
    ys, xs = _bounds(g.shape[0], 2 * gy), _bounds(g.shape[1], 2 * gx)
    coarse = [purity(g, ys[2 * i], ys[2 * i + 2], xs[2 * j], xs[2 * j + 2], center)
              for i in range(gy) for j in range(gx)]
    k1 = min(len(coarse), max(1, _round(stage1_ratio * len(coarse))))
    cells, scores = [], []
    for idx in _ascending(coarse)[:k1]:                     # estagio 1: os menos puros (M1 = 0) sao refinados
        i, j = divmod(int(idx), gx)
        for a in (0, 1):
            for b in (0, 1):
                fi, fj = 2 * i + a, 2 * j + b
                cells.append((fi, fj))
                scores.append(purity(g, ys[fi], ys[fi + 1], xs[fj], xs[fj + 1], center))
    m2 = np.zeros((2 * gy, 2 * gx), np.float32)
    for idx in _ascending(scores)[_round(stage2_ratio * len(cells)):]:   # estagio 2: M2 = 1, menos os menos puros
        m2[cells[int(idx)]] = 1.0
    pad = np.pad(m2, 1)
    imp = sum(pad[dy:dy + 2 * gy, dx:dx + 2 * gx] for dy in range(3) for dx in range(3))   # Eq. 9
    imp_hat = (imp - imp.min()) / (imp.max() - imp.min() + epsilon)                       # Eq. 10
    r = epsilon + (1.0 - 2.0 * epsilon) * torch.rand(imp.shape).numpy()                   # R ~ U(eps, 1 - eps)
    return imp_hat < r, ys, xs                                                            # Eq. 11 (1 = manter)


class GBGMask:
    """Transformacao de treino PIL -> PIL, aplicada a foto antes do letterbox (ver o docstring do modulo)."""

    def __init__(self, size: int, fill, probability: float = 1.0, block: int = 32, stage1_ratio: float = 0.10,
                 stage2_ratio: float = 0.10, center: int = 2, epsilon: float = 0.01):
        self.size, self.fill = int(size), tuple(int(v) for v in fill)
        self.probability, self.block, self.center = float(probability), int(block), int(center)
        self.stage1_ratio, self.stage2_ratio, self.epsilon = float(stage1_ratio), float(stage2_ratio), float(epsilon)

    def __repr__(self) -> str:
        return (f"GBGMask(p={self.probability}, block={self.block}->{self.block // 2}, "
                f"stage1={self.stage1_ratio}, stage2={self.stage2_ratio}, center={self.center}, eps={self.epsilon})")

    def __call__(self, im: Image.Image) -> Image.Image:
        if self.probability <= 0 or (self.probability < 1 and float(torch.rand(1)) >= self.probability):
            return im
        s = self.size / max(im.size)
        sw, sh = max(1, _round(im.width * s)), max(1, _round(im.height * s))
        if min(sw, sh) < 4:          # foto estreita demais para a grade de sub-blocos
            return im
        g = np.asarray(im.convert("L").resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        keep, ys, xs = gbgm_keep_mask(g, self.block, self.stage1_ratio, self.stage2_ratio, self.center, self.epsilon)
        if keep.all():
            return im
        yb = np.floor(ys * (im.height / sh) + 0.5).astype(int)    # limites da grade na resolucao da foto
        xb = np.floor(xs * (im.width / sw) + 0.5).astype(int)
        a = np.array(im.convert("RGB"))
        for i, j in zip(*np.nonzero(~keep)):
            a[yb[i]:yb[i + 1], xb[j]:xb[j + 1]] = self.fill
        return Image.fromarray(a)
