# Comparacao: final_teste
Gerado em 2026-11-08T13:48:29 · particao: **TESTE** (7858 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

> Resultados de TESTE: so devem ser lidos depois do congelamento do protocolo.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OTIM@43 | final_otimizado_seed43 | ConvNeXt-Tiny | 0.0003 | 43 | 0.8663 | [0.8536; 0.8758] | 0.8645 | 0.8792 | 0.8743 | 0.8645 | 0.8788 | 0.8620 | 50 | 49 | 1.0 |
| OTIM@44 | final_otimizado_seed44 | ConvNeXt-Tiny | 0.0003 | 44 | 0.8651 | [0.8532; 0.8742] | 0.8655 | 0.8808 | 0.8703 | 0.8655 | 0.8803 | 0.8519 | 50 | 49 | 1.0 |
| OTIM@42 | fase2_DA6 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8617 | [0.8504; 0.8714] | 0.8668 | 0.8778 | 0.8644 | 0.8668 | 0.8784 | 0.8391 | 50 | 42 | 1.0 |
| REF@42 | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8308 | [0.8176; 0.8399] | 0.8285 | 0.8487 | 0.8399 | 0.8285 | 0.8486 | 0.8245 | 50 | 48 | 1.0 |
| REF@43 | final_referencia_seed43 | ConvNeXt-Tiny | 0.0003 | 43 | 0.8174 | [0.8039; 0.8275] | 0.8154 | 0.8361 | 0.8275 | 0.8154 | 0.8357 | 0.8075 | 50 | 41 | 1.0 |
| REF@44 | final_referencia_seed44 | ConvNeXt-Tiny | 0.0003 | 44 | 0.8007 | [0.7867; 0.8124] | 0.8013 | 0.8198 | 0.8119 | 0.8013 | 0.8193 | 0.8040 | 36 | 26 | 19.6 |
| BASE@43 | final_baseline_seed43 | ResNet-50 | 0.0001 | 43 | 0.7907 | [0.7766; 0.8015] | 0.7896 | 0.8137 | 0.7984 | 0.7896 | 0.8130 | 0.7701 | 50 | 46 | 1.0 |
| BASE@44 | final_baseline_seed44 | ResNet-50 | 0.0001 | 44 | 0.7875 | [0.7730; 0.7978] | 0.7830 | 0.8080 | 0.7991 | 0.7830 | 0.8072 | 0.7847 | 50 | 46 | 1.0 |
| BASE@42 | fase1_lr1e-04 | ResNet-50 | 0.0001 | 42 | 0.7869 | [0.7728; 0.7980] | 0.7868 | 0.8108 | 0.7952 | 0.7868 | 0.8092 | 0.7845 | 50 | 49 | 1.0 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Media e desvio padrao entre sementes (nomes CONFIGURACAO@SEMENTE)

| configuracao | sementes | n | F1 macro media | F1 macro dp | acur. balanceada media | acur. balanceada dp | acuracia media | acuracia dp | F1 minoritarias media | F1 minoritarias dp |
|---|---|---|---|---|---|---|---|---|---|---|
| OTIM | 43, 44, 42 | 3 | 0.8644 | 0.0024 | 0.8656 | 0.0012 | 0.8793 | 0.0015 | 0.8510 | 0.0115 |
| REF | 42, 43, 44 | 3 | 0.8163 | 0.0151 | 0.8151 | 0.0136 | 0.8349 | 0.0145 | 0.8120 | 0.0110 |
| BASE | 43, 44, 42 | 3 | 0.7884 | 0.0020 | 0.7865 | 0.0033 | 0.8108 | 0.0029 | 0.7798 | 0.0084 |

O desvio padrao entre sementes mede a variacao do treino; os IC acima medem a variacao da amostra de imagens.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: OTIM@43 (0.8663).
- OTIM@42: diferenca -0.0046 [-0.0134; +0.0050] inclui zero -> empate tecnico.
- OTIM@44: diferenca -0.0012 [-0.0095; +0.0079] inclui zero -> empate tecnico.
- Desempate por acur. balanceada: OTIM@43=0.8645, OTIM@42=0.8668, OTIM@44=0.8655 -> OTIM@42.

**Escolha pela regra: OTIM@42**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| BASE@42 − OTIM@42 | -0.0748 | [-0.0874; -0.0633] | nao |
| BASE@43 − OTIM@42 | -0.0711 | [-0.0842; -0.0588] | nao |
| BASE@44 − OTIM@42 | -0.0742 | [-0.0872; -0.0633] | nao |
| REF@42 − OTIM@42 | -0.0309 | [-0.0418; -0.0211] | nao |
| REF@43 − OTIM@42 | -0.0443 | [-0.0555; -0.0339] | nao |
| REF@44 − OTIM@42 | -0.0610 | [-0.0725; -0.0498] | nao |
| OTIM@43 − OTIM@42 | 0.0046 | [-0.0050; +0.0134] | sim |
| OTIM@44 − OTIM@42 | 0.0034 | [-0.0056; +0.0118] | sim |

![F1 macro com IC 95%](f1_macro_ic.png)
