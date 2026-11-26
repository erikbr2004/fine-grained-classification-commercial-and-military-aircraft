# Comparacao: fase2_emenda_com_DA6
Gerado em 2026-11-12T01:11:02 · particao: **validacao** (7860 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DA6 | fase2_DA6_emenda | ConvNeXt-Tiny | 0.0003 | 42 | 0.8701 | [0.8585; 0.8789] | 0.8724 | 0.8817 | 0.8735 | 0.8724 | 0.8814 | 0.8643 | 50 | 42 | 1.0 |
| DA4 | fase2_DA4_retimm | ConvNeXt-Tiny | 0.0003 | 42 | 0.8537 | [0.8408; 0.8630] | 0.8550 | 0.8695 | 0.8580 | 0.8550 | 0.8690 | 0.8387 | 50 | 50 | 1.0 |
| DA3 | fase2_DA3 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8512 | [0.8380; 0.8609] | 0.8517 | 0.8664 | 0.8571 | 0.8517 | 0.8661 | 0.8390 | 50 | 49 | 1.0 |
| DA1 | fase2_DA1 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8471 | [0.8337; 0.8566] | 0.8493 | 0.8639 | 0.8512 | 0.8493 | 0.8637 | 0.8372 | 50 | 45 | 1.0 |
| DA0 | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8331 | [0.8195; 0.8431] | 0.8319 | 0.8506 | 0.8397 | 0.8319 | 0.8502 | 0.8239 | 50 | 48 | 1.0 |
| DA2 | fase2_DA2 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8264 | [0.8118; 0.8367] | 0.8264 | 0.8453 | 0.8339 | 0.8264 | 0.8444 | 0.8133 | 50 | 48 | 1.0 |
| DA5 | fase2_DA5_gbgm | ConvNeXt-Tiny | 0.0003 | 42 | 0.8132 | [0.7992; 0.8235] | 0.8078 | 0.8337 | 0.8266 | 0.8078 | 0.8336 | 0.7992 | 38 | 28 | 14.9 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: DA6 (0.8701).
- Nenhum empate tecnico: decisao pelo criterio primario.

**Escolha pela regra: DA6**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| DA0 − DA6 | -0.0370 | [-0.0476; -0.0266] | nao |
| DA1 − DA6 | -0.0230 | [-0.0329; -0.0144] | nao |
| DA2 − DA6 | -0.0438 | [-0.0546; -0.0346] | nao |
| DA3 − DA6 | -0.0189 | [-0.0285; -0.0093] | nao |
| DA4 − DA6 | -0.0164 | [-0.0264; -0.0066] | nao |
| DA5 − DA6 | -0.0570 | [-0.0683; -0.0467] | nao |

## Em relacao a referencia (DA0)

| configuracao | diferenca F1 macro | IC 95% | supera a referencia (IC > 0) |
|---|---|---|---|
| DA1 | 0.0139 | [+0.0027; +0.0240] | sim |
| DA2 | -0.0068 | [-0.0172; +0.0036] | nao |
| DA3 | 0.0180 | [+0.0074; +0.0280] | sim |
| DA4 | 0.0206 | [+0.0098; +0.0313] | sim |
| DA5 | -0.0200 | [-0.0313; -0.0099] | nao |
| DA6 | 0.0370 | [+0.0266; +0.0476] | sim |

![F1 macro com IC 95%](f1_macro_ic.png)
