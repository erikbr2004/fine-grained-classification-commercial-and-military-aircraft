# Comparacao: fase3
Gerado em 2026-11-08T00:06:06 · particao: **validacao** (7860 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8331 | [0.8195; 0.8431] | 0.8319 | 0.8506 | 0.8397 | 0.8319 | 0.8502 | 0.8239 | 50 | 48 | 1.0 |
| L3 | fase3_L3_focal | ConvNeXt-Tiny | 0.0003 | 42 | 0.8310 | [0.8177; 0.8414] | 0.8311 | 0.8480 | 0.8375 | 0.8311 | 0.8476 | 0.8218 | 50 | 45 | 1.0 |
| L2 | fase3_L2_weighted_ce | ConvNeXt-Tiny | 0.0003 | 42 | 0.8001 | [0.7856; 0.8104] | 0.7952 | 0.8145 | 0.8161 | 0.7952 | 0.8138 | 0.8052 | 23 | 13 | 58.4 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: L1 (0.8331).
- L3: diferenca -0.0021 [-0.0124; +0.0072] inclui zero -> empate tecnico.
- Desempate por acur. balanceada: L1=0.8319, L3=0.8311 -> L1.

**Escolha pela regra: L1**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| L2 − L1 | -0.0331 | [-0.0449; -0.0229] | nao |
| L3 − L1 | -0.0021 | [-0.0124; +0.0072] | sim |

## Em relacao a referencia (L1)

| configuracao | diferenca F1 macro | IC 95% | supera a referencia (IC > 0) |
|---|---|---|---|
| L2 | -0.0331 | [-0.0449; -0.0229] | nao |
| L3 | -0.0021 | [-0.0124; +0.0072] | nao |

![F1 macro com IC 95%](f1_macro_ic.png)
