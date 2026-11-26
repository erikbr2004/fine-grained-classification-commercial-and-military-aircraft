# Comparacao: final_teste_emenda
Gerado em 2026-11-12T09:05:43 · particao: **TESTE** (7858 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

> Resultados de TESTE: so devem ser lidos depois do congelamento do protocolo.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OTIM@42 | fase2_DA6_emenda | ConvNeXt-Tiny | 0.0003 | 42 | 0.8674 | [0.8553; 0.8770] | 0.8682 | 0.8802 | 0.8720 | 0.8682 | 0.8803 | 0.8659 | 50 | 42 | 1.0 |
| OTIM@44 | final_otimizado_emenda_seed44 | ConvNeXt-Tiny | 0.0003 | 44 | 0.8658 | [0.8538; 0.8753] | 0.8678 | 0.8814 | 0.8695 | 0.8678 | 0.8814 | 0.8491 | 50 | 49 | 1.0 |
| OTIM@43 | final_otimizado_emenda_seed43 | ConvNeXt-Tiny | 0.0003 | 43 | 0.8603 | [0.8480; 0.8695] | 0.8601 | 0.8755 | 0.8674 | 0.8601 | 0.8752 | 0.8497 | 50 | 49 | 1.0 |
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
| OTIM | 42, 44, 43 | 3 | 0.8645 | 0.0037 | 0.8654 | 0.0046 | 0.8791 | 0.0031 | 0.8549 | 0.0095 |
| REF | 42, 43, 44 | 3 | 0.8163 | 0.0151 | 0.8151 | 0.0136 | 0.8349 | 0.0145 | 0.8120 | 0.0110 |
| BASE | 43, 44, 42 | 3 | 0.7884 | 0.0020 | 0.7865 | 0.0033 | 0.8108 | 0.0029 | 0.7798 | 0.0084 |

O desvio padrao entre sementes mede a variacao do treino; os IC acima medem a variacao da amostra de imagens.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: OTIM@42 (0.8674).
- OTIM@43: diferenca -0.0072 [-0.0173; +0.0011] inclui zero -> empate tecnico.
- OTIM@44: diferenca -0.0017 [-0.0120; +0.0084] inclui zero -> empate tecnico.
- Desempate por acur. balanceada: OTIM@42=0.8682, OTIM@43=0.8601, OTIM@44=0.8678 -> OTIM@42.

**Escolha pela regra: OTIM@42**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| BASE@42 − OTIM@42 | -0.0805 | [-0.0922; -0.0689] | nao |
| BASE@43 − OTIM@42 | -0.0768 | [-0.0887; -0.0663] | nao |
| BASE@44 − OTIM@42 | -0.0799 | [-0.0927; -0.0692] | nao |
| REF@42 − OTIM@42 | -0.0366 | [-0.0475; -0.0263] | nao |
| REF@43 − OTIM@42 | -0.0500 | [-0.0617; -0.0395] | nao |
| REF@44 − OTIM@42 | -0.0667 | [-0.0785; -0.0557] | nao |
| OTIM@43 − OTIM@42 | -0.0072 | [-0.0173; +0.0011] | sim |
| OTIM@44 − OTIM@42 | -0.0017 | [-0.0120; +0.0084] | sim |

![F1 macro com IC 95%](f1_macro_ic.png)
