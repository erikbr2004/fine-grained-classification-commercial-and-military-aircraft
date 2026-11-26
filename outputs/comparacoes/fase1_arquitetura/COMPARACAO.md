# Comparacao: fase1_arquitetura
Gerado em 2026-11-07T00:30:02 · particao: **validacao** (7860 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ConvNeXt | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8331 | [0.8195; 0.8431] | 0.8319 | 0.8506 | 0.8397 | 0.8319 | 0.8502 | 0.8239 | 50 | 48 | 1.0 |
| DINOv3 | fase1_lr1e-04 | DINOv3 ViT-S+/16 | 0.0001 | 42 | 0.8032 | [0.7877; 0.8135] | 0.8016 | 0.8307 | 0.8114 | 0.8016 | 0.8310 | 0.7629 | 50 | 48 | 1.0 |
| ResNet50 | fase1_lr1e-04 | ResNet-50 | 0.0001 | 42 | 0.7957 | [0.7799; 0.8065] | 0.7925 | 0.8172 | 0.8075 | 0.7925 | 0.8165 | 0.7856 | 50 | 49 | 1.0 |
| MobileNetV4 | fase1_lr1e-04 | MobileNetV4-Conv-Medium | 0.0001 | 42 | 0.7493 | [0.7325; 0.7608] | 0.7481 | 0.7789 | 0.7565 | 0.7481 | 0.7777 | 0.7186 | 50 | 48 | 1.0 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: ConvNeXt (0.8331).
- Nenhum empate tecnico: decisao pelo criterio primario.

**Escolha pela regra: ConvNeXt**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| ResNet50 − ConvNeXt | -0.0375 | [-0.0503; -0.0255] | nao |
| MobileNetV4 − ConvNeXt | -0.0838 | [-0.0973; -0.0719] | nao |
| DINOv3 − ConvNeXt | -0.0300 | [-0.0430; -0.0182] | nao |

![F1 macro com IC 95%](f1_macro_ic.png)
