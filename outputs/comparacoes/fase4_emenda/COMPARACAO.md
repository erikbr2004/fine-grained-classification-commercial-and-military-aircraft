# Comparacao: fase4_emenda
Gerado em 2026-11-12T08:23:09 · particao: **validacao** (7860 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| INTEGRADO | fase2_DA6_emenda | ConvNeXt-Tiny | 0.0003 | 42 | 0.8701 | [0.8585; 0.8789] | 0.8724 | 0.8817 | 0.8735 | 0.8724 | 0.8814 | 0.8643 | 50 | 42 | 1.0 |
| REF | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8331 | [0.8195; 0.8431] | 0.8319 | 0.8506 | 0.8397 | 0.8319 | 0.8502 | 0.8239 | 50 | 48 | 1.0 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: INTEGRADO (0.8701).
- Nenhum empate tecnico: decisao pelo criterio primario.

**Escolha pela regra: INTEGRADO**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| REF − INTEGRADO | -0.0370 | [-0.0476; -0.0266] | nao |

## Em relacao a referencia (REF)

| configuracao | diferenca F1 macro | IC 95% | supera a referencia (IC > 0) |
|---|---|---|---|
| INTEGRADO | 0.0370 | [+0.0266; +0.0476] | sim |

![F1 macro com IC 95%](f1_macro_ic.png)
