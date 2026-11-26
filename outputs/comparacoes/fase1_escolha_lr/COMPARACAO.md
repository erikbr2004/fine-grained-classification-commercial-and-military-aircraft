# Comparacao: fase1_escolha_lr
Gerado em 2026-11-06T23:01:14 · particao: **validacao** (7860 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CNX_3e-04 | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8331 | [0.8195; 0.8431] | 0.8319 | 0.8506 | 0.8397 | 0.8319 | 0.8502 | 0.8239 | 50 | 48 | 1.0 |
| DINO_3e-04 | fase1_lr3e-04 | DINOv3 ViT-S+/16 | 0.0003 | 42 | 0.8051 | [0.7907; 0.8158] | 0.8050 | 0.8319 | 0.8107 | 0.8050 | 0.8317 | 0.7538 | 50 | 50 | 1.0 |
| DINO_1e-04 | fase1_lr1e-04 | DINOv3 ViT-S+/16 | 0.0001 | 42 | 0.8032 | [0.7877; 0.8135] | 0.8016 | 0.8307 | 0.8114 | 0.8016 | 0.8310 | 0.7629 | 50 | 48 | 1.0 |
| R50_3e-04 | fase1_lr3e-04 | ResNet-50 | 0.0003 | 42 | 0.7989 | [0.7844; 0.8089] | 0.7941 | 0.8230 | 0.8128 | 0.7941 | 0.8221 | 0.7637 | 50 | 45 | 1.0 |
| CNX_1e-03 | fase1_lr1e-03 | ConvNeXt-Tiny | 0.001 | 42 | 0.7969 | [0.7810; 0.8072] | 0.7981 | 0.8214 | 0.8042 | 0.7981 | 0.8207 | 0.7836 | 50 | 49 | 1.0 |
| R50_1e-04 | fase1_lr1e-04 | ResNet-50 | 0.0001 | 42 | 0.7957 | [0.7799; 0.8065] | 0.7925 | 0.8172 | 0.8075 | 0.7925 | 0.8165 | 0.7856 | 50 | 49 | 1.0 |
| CNX_1e-04 | fase1_lr1e-04 | ConvNeXt-Tiny | 0.0001 | 42 | 0.7903 | [0.7751; 0.8008] | 0.7910 | 0.8153 | 0.7998 | 0.7910 | 0.8155 | 0.7586 | 46 | 36 | 2.6 |
| R50_1e-03 | fase1_lr1e-03 | ResNet-50 | 0.001 | 42 | 0.7588 | [0.7432; 0.7703] | 0.7586 | 0.7875 | 0.7672 | 0.7586 | 0.7870 | 0.7251 | 50 | 47 | 1.0 |
| MNV4_1e-04 | fase1_lr1e-04 | MobileNetV4-Conv-Medium | 0.0001 | 42 | 0.7493 | [0.7325; 0.7608] | 0.7481 | 0.7789 | 0.7565 | 0.7481 | 0.7777 | 0.7186 | 50 | 48 | 1.0 |
| MNV4_3e-04 | fase1_lr3e-04 | MobileNetV4-Conv-Medium | 0.0003 | 42 | 0.7410 | [0.7241; 0.7535] | 0.7422 | 0.7726 | 0.7505 | 0.7422 | 0.7714 | 0.7115 | 50 | 50 | 1.0 |
| CNX_3e-05 | fase1_lr3e-05 | ConvNeXt-Tiny | 3e-05 | 42 | 0.7347 | [0.7183; 0.7460] | 0.7377 | 0.7715 | 0.7417 | 0.7377 | 0.7709 | 0.6957 | 41 | 31 | 9.0 |
| R50_3e-05 | fase1_lr3e-05 | ResNet-50 | 3e-05 | 42 | 0.7296 | [0.7138; 0.7416] | 0.7298 | 0.7615 | 0.7369 | 0.7298 | 0.7612 | 0.6997 | 46 | 36 | 2.6 |
| DINO_1e-03 | fase1_lr1e-03 | DINOv3 ViT-S+/16 | 0.001 | 42 | 0.7126 | [0.6966; 0.7235] | 0.7141 | 0.7500 | 0.7216 | 0.7141 | 0.7481 | 0.6684 | 50 | 47 | 1.0 |
| MNV4_1e-03 | fase1_lr1e-03 | MobileNetV4-Conv-Medium | 0.001 | 42 | 0.6893 | [0.6712; 0.7012] | 0.6880 | 0.7266 | 0.7029 | 0.6880 | 0.7251 | 0.6573 | 50 | 46 | 1.0 |
| DINO_3e-05 | fase1_lr3e-05 | DINOv3 ViT-S+/16 | 3e-05 | 42 | 0.6837 | [0.6664; 0.6943] | 0.6796 | 0.7299 | 0.6997 | 0.6796 | 0.7296 | 0.6357 | 50 | 43 | 1.0 |
| MNV4_3e-05 | fase1_lr3e-05 | MobileNetV4-Conv-Medium | 3e-05 | 42 | 0.6768 | [0.6582; 0.6897] | 0.6718 | 0.7190 | 0.6941 | 0.6718 | 0.7161 | 0.6336 | 46 | 36 | 2.6 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Escolha do learning rate (maior F1 macro; diferencas < 0.005 -> menor learning rate)

| modelo | experimento | lr | F1 macro (val) | diferenca para o melhor | escolhido |
|---|---|---|---|---|---|
| ResNet-50 | fase1_lr3e-05 | 3e-05 | 0.7296 | -0.0693 |  |
| ResNet-50 | fase1_lr1e-04 | 0.0001 | 0.7957 | -0.0032 | **sim** |
| ResNet-50 | fase1_lr3e-04 | 0.0003 | 0.7989 | 0.0000 |  |
| ResNet-50 | fase1_lr1e-03 | 0.001 | 0.7588 | -0.0401 |  |
| ConvNeXt-Tiny | fase1_lr3e-05 | 3e-05 | 0.7347 | -0.0985 |  |
| ConvNeXt-Tiny | fase1_lr1e-04 | 0.0001 | 0.7903 | -0.0429 |  |
| ConvNeXt-Tiny | fase1_lr3e-04 | 0.0003 | 0.8331 | 0.0000 | **sim** |
| ConvNeXt-Tiny | fase1_lr1e-03 | 0.001 | 0.7969 | -0.0363 |  |
| MobileNetV4-Conv-Medium | fase1_lr3e-05 | 3e-05 | 0.6768 | -0.0725 |  |
| MobileNetV4-Conv-Medium | fase1_lr1e-04 | 0.0001 | 0.7493 | 0.0000 | **sim** |
| MobileNetV4-Conv-Medium | fase1_lr3e-04 | 0.0003 | 0.7410 | -0.0083 |  |
| MobileNetV4-Conv-Medium | fase1_lr1e-03 | 0.001 | 0.6893 | -0.0600 |  |
| DINOv3 ViT-S+/16 | fase1_lr3e-05 | 3e-05 | 0.6837 | -0.1214 |  |
| DINOv3 ViT-S+/16 | fase1_lr1e-04 | 0.0001 | 0.8032 | -0.0020 | **sim** |
| DINOv3 ViT-S+/16 | fase1_lr3e-04 | 0.0003 | 0.8051 | 0.0000 |  |
| DINOv3 ViT-S+/16 | fase1_lr1e-03 | 0.001 | 0.7126 | -0.0925 |  |

![F1 macro com IC 95%](f1_macro_ic.png)
