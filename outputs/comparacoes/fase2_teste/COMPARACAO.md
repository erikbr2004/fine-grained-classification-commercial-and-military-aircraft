# Comparacao: fase2_teste
Gerado em 2026-11-08T13:50:01 · particao: **TESTE** (7858 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

> Resultados de TESTE: so devem ser lidos depois do congelamento do protocolo.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DA6 | fase2_DA6 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8617 | [0.8504; 0.8714] | 0.8668 | 0.8778 | 0.8644 | 0.8668 | 0.8784 | 0.8391 | 50 | 42 | 1.0 |
| DA3 | fase2_DA3 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8535 | [0.8402; 0.8636] | 0.8519 | 0.8684 | 0.8621 | 0.8519 | 0.8677 | 0.8507 | 50 | 49 | 1.0 |
| DA4 | fase2_DA4 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8520 | [0.8394; 0.8616] | 0.8472 | 0.8657 | 0.8626 | 0.8472 | 0.8651 | 0.8548 | 50 | 46 | 1.0 |
| DA1 | fase2_DA1 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8501 | [0.8377; 0.8607] | 0.8539 | 0.8673 | 0.8525 | 0.8539 | 0.8669 | 0.8371 | 50 | 45 | 1.0 |
| DA5 | fase2_DA5 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8470 | [0.8348; 0.8571] | 0.8449 | 0.8618 | 0.8554 | 0.8449 | 0.8614 | 0.8487 | 50 | 47 | 1.0 |
| DA0 | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8308 | [0.8176; 0.8399] | 0.8285 | 0.8487 | 0.8399 | 0.8285 | 0.8486 | 0.8245 | 50 | 48 | 1.0 |
| DA2 | fase2_DA2 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8277 | [0.8137; 0.8375] | 0.8232 | 0.8470 | 0.8426 | 0.8232 | 0.8458 | 0.8170 | 50 | 48 | 1.0 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: DA6 (0.8617).
- DA3: diferenca -0.0082 [-0.0176; +0.0004] inclui zero -> empate tecnico.
- Desempate por acur. balanceada: DA6=0.8668, DA3=0.8519 -> DA6.

**Escolha pela regra: DA6**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| DA0 − DA6 | -0.0309 | [-0.0418; -0.0211] | nao |
| DA1 − DA6 | -0.0116 | [-0.0208; -0.0028] | nao |
| DA2 − DA6 | -0.0340 | [-0.0459; -0.0241] | nao |
| DA3 − DA6 | -0.0082 | [-0.0176; +0.0004] | sim |
| DA4 − DA6 | -0.0097 | [-0.0193; -0.0004] | nao |
| DA5 − DA6 | -0.0147 | [-0.0265; -0.0046] | nao |

## Em relacao a referencia (DA0)

| configuracao | diferenca F1 macro | IC 95% | supera a referencia (IC > 0) |
|---|---|---|---|
| DA1 | 0.0193 | [+0.0099; +0.0292] | sim |
| DA2 | -0.0031 | [-0.0132; +0.0068] | nao |
| DA3 | 0.0227 | [+0.0122; +0.0325] | sim |
| DA4 | 0.0211 | [+0.0110; +0.0323] | sim |
| DA5 | 0.0162 | [+0.0050; +0.0276] | sim |
| DA6 | 0.0309 | [+0.0211; +0.0418] | sim |

![F1 macro com IC 95%](f1_macro_ic.png)
