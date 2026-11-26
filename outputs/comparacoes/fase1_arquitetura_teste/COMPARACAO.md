# Comparacao: fase1_arquitetura_teste
Gerado em 2026-11-08T13:49:56 · particao: **TESTE** (7858 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

> Resultados de TESTE: so devem ser lidos depois do congelamento do protocolo.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ConvNeXt | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8308 | [0.8176; 0.8399] | 0.8285 | 0.8487 | 0.8399 | 0.8285 | 0.8486 | 0.8245 | 50 | 48 | 1.0 |
| DINOv3 | fase1_lr1e-04 | DINOv3 ViT-S+/16 | 0.0001 | 42 | 0.7926 | [0.7770; 0.8040] | 0.7893 | 0.8222 | 0.8047 | 0.7893 | 0.8217 | 0.7636 | 50 | 48 | 1.0 |
| ResNet50 | fase1_lr1e-04 | ResNet-50 | 0.0001 | 42 | 0.7869 | [0.7728; 0.7980] | 0.7868 | 0.8108 | 0.7952 | 0.7868 | 0.8092 | 0.7845 | 50 | 49 | 1.0 |
| MobileNetV4 | fase1_lr1e-04 | MobileNetV4-Conv-Medium | 0.0001 | 42 | 0.7537 | [0.7380; 0.7653] | 0.7512 | 0.7786 | 0.7625 | 0.7512 | 0.7778 | 0.7539 | 50 | 48 | 1.0 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: ConvNeXt (0.8308).
- Nenhum empate tecnico: decisao pelo criterio primario.

**Escolha pela regra: ConvNeXt**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| ResNet50 − ConvNeXt | -0.0439 | [-0.0553; -0.0321] | nao |
| MobileNetV4 − ConvNeXt | -0.0771 | [-0.0903; -0.0653] | nao |
| DINOv3 − ConvNeXt | -0.0382 | [-0.0518; -0.0257] | nao |

![F1 macro com IC 95%](f1_macro_ic.png)
