# Comparacao: fase3_teste
Gerado em 2026-11-08T13:50:05 · particao: **TESTE** (7858 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

> Resultados de TESTE: so devem ser lidos depois do congelamento do protocolo.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8308 | [0.8176; 0.8399] | 0.8285 | 0.8487 | 0.8399 | 0.8285 | 0.8486 | 0.8245 | 50 | 48 | 1.0 |
| L3 | fase3_L3_focal | ConvNeXt-Tiny | 0.0003 | 42 | 0.8254 | [0.8119; 0.8364] | 0.8233 | 0.8430 | 0.8355 | 0.8233 | 0.8428 | 0.8182 | 50 | 45 | 1.0 |
| L2 | fase3_L2_weighted_ce | ConvNeXt-Tiny | 0.0003 | 42 | 0.8034 | [0.7903; 0.8145] | 0.7992 | 0.8193 | 0.8181 | 0.7992 | 0.8194 | 0.8237 | 23 | 13 | 58.4 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: L1 (0.8308).
- L3: diferenca -0.0054 [-0.0149; +0.0037] inclui zero -> empate tecnico.
- Desempate por acur. balanceada: L1=0.8285, L3=0.8233 -> L1.

**Escolha pela regra: L1**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| L2 − L1 | -0.0274 | [-0.0385; -0.0169] | nao |
| L3 − L1 | -0.0054 | [-0.0149; +0.0037] | sim |

## Em relacao a referencia (L1)

| configuracao | diferenca F1 macro | IC 95% | supera a referencia (IC > 0) |
|---|---|---|---|
| L2 | -0.0274 | [-0.0385; -0.0169] | nao |
| L3 | -0.0054 | [-0.0149; +0.0037] | nao |

![F1 macro com IC 95%](f1_macro_ic.png)
