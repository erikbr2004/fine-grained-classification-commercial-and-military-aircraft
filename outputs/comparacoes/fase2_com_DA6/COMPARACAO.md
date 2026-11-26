# Comparacao: fase2_com_DA6
Gerado em 2026-11-07T18:02:37 · particao: **validacao** (7860 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DA6 | fase2_DA6 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8644 | [0.8513; 0.8739] | 0.8685 | 0.8796 | 0.8658 | 0.8685 | 0.8794 | 0.8506 | 50 | 42 | 1.0 |
| DA4 | fase2_DA4 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8521 | [0.8373; 0.8619] | 0.8516 | 0.8691 | 0.8584 | 0.8516 | 0.8683 | 0.8290 | 50 | 46 | 1.0 |
| DA3 | fase2_DA3 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8512 | [0.8380; 0.8609] | 0.8517 | 0.8664 | 0.8571 | 0.8517 | 0.8661 | 0.8390 | 50 | 49 | 1.0 |
| DA1 | fase2_DA1 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8471 | [0.8337; 0.8566] | 0.8493 | 0.8639 | 0.8512 | 0.8493 | 0.8637 | 0.8372 | 50 | 45 | 1.0 |
| DA5 | fase2_DA5 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8441 | [0.8316; 0.8533] | 0.8422 | 0.8564 | 0.8522 | 0.8422 | 0.8558 | 0.8439 | 50 | 47 | 1.0 |
| DA0 | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8331 | [0.8195; 0.8431] | 0.8319 | 0.8506 | 0.8397 | 0.8319 | 0.8502 | 0.8239 | 50 | 48 | 1.0 |
| DA2 | fase2_DA2 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8264 | [0.8118; 0.8367] | 0.8264 | 0.8453 | 0.8339 | 0.8264 | 0.8444 | 0.8133 | 50 | 48 | 1.0 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: DA6 (0.8644).
- Nenhum empate tecnico: decisao pelo criterio primario.

**Escolha pela regra: DA6**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| DA0 − DA6 | -0.0312 | [-0.0420; -0.0192] | nao |
| DA1 − DA6 | -0.0173 | [-0.0279; -0.0082] | nao |
| DA2 − DA6 | -0.0380 | [-0.0492; -0.0282] | nao |
| DA3 − DA6 | -0.0132 | [-0.0239; -0.0033] | nao |
| DA4 − DA6 | -0.0123 | [-0.0225; -0.0014] | nao |
| DA5 − DA6 | -0.0202 | [-0.0314; -0.0097] | nao |

## Em relacao a referencia (DA0)

| configuracao | diferenca F1 macro | IC 95% | supera a referencia (IC > 0) |
|---|---|---|---|
| DA1 | 0.0139 | [+0.0027; +0.0240] | sim |
| DA2 | -0.0068 | [-0.0172; +0.0036] | nao |
| DA3 | 0.0180 | [+0.0074; +0.0280] | sim |
| DA4 | 0.0190 | [+0.0081; +0.0299] | sim |
| DA5 | 0.0110 | [-0.0003; +0.0218] | nao |
| DA6 | 0.0312 | [+0.0192; +0.0420] | sim |

![F1 macro com IC 95%](f1_macro_ic.png)
