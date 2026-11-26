# Comparacao: fase2_emenda_teste
Gerado em 2026-11-12T09:05:34 · particao: **TESTE** (7858 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

> Resultados de TESTE: so devem ser lidos depois do congelamento do protocolo.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DA6 | fase2_DA6_emenda | ConvNeXt-Tiny | 0.0003 | 42 | 0.8674 | [0.8553; 0.8770] | 0.8682 | 0.8802 | 0.8720 | 0.8682 | 0.8803 | 0.8659 | 50 | 42 | 1.0 |
| DA4 | fase2_DA4_retimm | ConvNeXt-Tiny | 0.0003 | 42 | 0.8537 | [0.8410; 0.8632] | 0.8528 | 0.8691 | 0.8591 | 0.8528 | 0.8687 | 0.8431 | 50 | 50 | 1.0 |
| DA3 | fase2_DA3 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8535 | [0.8402; 0.8636] | 0.8519 | 0.8684 | 0.8621 | 0.8519 | 0.8677 | 0.8507 | 50 | 49 | 1.0 |
| DA1 | fase2_DA1 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8501 | [0.8377; 0.8607] | 0.8539 | 0.8673 | 0.8525 | 0.8539 | 0.8669 | 0.8371 | 50 | 45 | 1.0 |
| DA0 | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8308 | [0.8176; 0.8399] | 0.8285 | 0.8487 | 0.8399 | 0.8285 | 0.8486 | 0.8245 | 50 | 48 | 1.0 |
| DA2 | fase2_DA2 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8277 | [0.8137; 0.8375] | 0.8232 | 0.8470 | 0.8426 | 0.8232 | 0.8458 | 0.8170 | 50 | 48 | 1.0 |
| DA5 | fase2_DA5_gbgm | ConvNeXt-Tiny | 0.0003 | 42 | 0.8045 | [0.7896; 0.8149] | 0.8001 | 0.8245 | 0.8175 | 0.8001 | 0.8242 | 0.7954 | 38 | 28 | 14.9 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: DA6 (0.8674).
- Nenhum empate tecnico: decisao pelo criterio primario.

**Escolha pela regra: DA6**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| DA0 − DA6 | -0.0366 | [-0.0475; -0.0263] | nao |
| DA1 − DA6 | -0.0173 | [-0.0272; -0.0083] | nao |
| DA2 − DA6 | -0.0397 | [-0.0506; -0.0301] | nao |
| DA3 − DA6 | -0.0139 | [-0.0240; -0.0049] | nao |
| DA4 − DA6 | -0.0137 | [-0.0241; -0.0047] | nao |
| DA5 − DA6 | -0.0630 | [-0.0755; -0.0526] | nao |

## Em relacao a referencia (DA0)

| configuracao | diferenca F1 macro | IC 95% | supera a referencia (IC > 0) |
|---|---|---|---|
| DA1 | 0.0193 | [+0.0099; +0.0292] | sim |
| DA2 | -0.0031 | [-0.0132; +0.0068] | nao |
| DA3 | 0.0227 | [+0.0122; +0.0325] | sim |
| DA4 | 0.0229 | [+0.0132; +0.0329] | sim |
| DA5 | -0.0264 | [-0.0380; -0.0166] | nao |
| DA6 | 0.0366 | [+0.0263; +0.0475] | sim |

![F1 macro com IC 95%](f1_macro_ic.png)
