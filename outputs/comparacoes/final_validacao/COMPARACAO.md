# Comparacao: final_validacao
Gerado em 2026-11-08T13:13:19 · particao: **validacao** (7860 imagens, 77 classes) · bootstrap percentil, 1000 reamostras, unidade=group, nivel=0.95.

## Metricas

| nome | experimento | modelo | lr | semente | F1 macro | IC 95% | acur. balanceada | acuracia | precisao macro | recall macro | F1 ponderado | F1 minoritarias | epocas | melhor epoca | LR na parada (% max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OTIM@42 | fase2_DA6 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8644 | [0.8513; 0.8739] | 0.8685 | 0.8796 | 0.8658 | 0.8685 | 0.8794 | 0.8506 | 50 | 42 | 1.0 |
| OTIM@44 | final_otimizado_seed44 | ConvNeXt-Tiny | 0.0003 | 44 | 0.8633 | [0.8514; 0.8728] | 0.8653 | 0.8780 | 0.8668 | 0.8653 | 0.8776 | 0.8477 | 50 | 49 | 1.0 |
| OTIM@43 | final_otimizado_seed43 | ConvNeXt-Tiny | 0.0003 | 43 | 0.8626 | [0.8502; 0.8713] | 0.8632 | 0.8777 | 0.8672 | 0.8632 | 0.8775 | 0.8460 | 50 | 49 | 1.0 |
| REF@42 | fase1_lr3e-04 | ConvNeXt-Tiny | 0.0003 | 42 | 0.8331 | [0.8195; 0.8431] | 0.8319 | 0.8506 | 0.8397 | 0.8319 | 0.8502 | 0.8239 | 50 | 48 | 1.0 |
| REF@43 | final_referencia_seed43 | ConvNeXt-Tiny | 0.0003 | 43 | 0.8267 | [0.8130; 0.8373] | 0.8271 | 0.8441 | 0.8343 | 0.8271 | 0.8440 | 0.8197 | 50 | 41 | 1.0 |
| REF@44 | final_referencia_seed44 | ConvNeXt-Tiny | 0.0003 | 44 | 0.8095 | [0.7955; 0.8196] | 0.8091 | 0.8254 | 0.8214 | 0.8091 | 0.8250 | 0.8077 | 36 | 26 | 19.6 |
| BASE@42 | fase1_lr1e-04 | ResNet-50 | 0.0001 | 42 | 0.7957 | [0.7799; 0.8065] | 0.7925 | 0.8172 | 0.8075 | 0.7925 | 0.8165 | 0.7856 | 50 | 49 | 1.0 |
| BASE@43 | final_baseline_seed43 | ResNet-50 | 0.0001 | 43 | 0.7883 | [0.7732; 0.7990] | 0.7901 | 0.8149 | 0.7951 | 0.7901 | 0.8142 | 0.7506 | 50 | 46 | 1.0 |
| BASE@44 | final_baseline_seed44 | ResNet-50 | 0.0001 | 44 | 0.7866 | [0.7716; 0.7979] | 0.7870 | 0.8136 | 0.7936 | 0.7870 | 0.8133 | 0.7542 | 50 | 46 | 1.0 |

Classes minoritarias (as 19 com menos imagens): B21, KIZILELMA, KAAN, TB001, KJ600, An225, An22, KF21, Z19, YF23, AKINCI, WZ7, Ka27, XB70, An72, C390, Mi28, An124, E7.

## Media e desvio padrao entre sementes (nomes CONFIGURACAO@SEMENTE)

| configuracao | sementes | n | F1 macro media | F1 macro dp | acur. balanceada media | acur. balanceada dp | acuracia media | acuracia dp | F1 minoritarias media | F1 minoritarias dp |
|---|---|---|---|---|---|---|---|---|---|---|
| OTIM | 42, 44, 43 | 3 | 0.8634 | 0.0009 | 0.8657 | 0.0027 | 0.8785 | 0.0010 | 0.8481 | 0.0024 |
| REF | 42, 43, 44 | 3 | 0.8231 | 0.0122 | 0.8227 | 0.0120 | 0.8401 | 0.0131 | 0.8171 | 0.0084 |
| BASE | 42, 43, 44 | 3 | 0.7902 | 0.0048 | 0.7899 | 0.0027 | 0.8152 | 0.0018 | 0.7635 | 0.0193 |

O desvio padrao entre sementes mede a variacao do treino; os IC acima medem a variacao da amostra de imagens.

## Aplicacao do criterio pre-registrado

- Maior F1 macro: OTIM@42 (0.8644).
- OTIM@43: diferenca -0.0018 [-0.0106; +0.0068] inclui zero -> empate tecnico.
- OTIM@44: diferenca -0.0011 [-0.0103; +0.0080] inclui zero -> empate tecnico.
- Desempate por acur. balanceada: OTIM@42=0.8685, OTIM@43=0.8632, OTIM@44=0.8653 -> OTIM@42.

**Escolha pela regra: OTIM@42**

### Diferencas pareadas em relacao ao escolhido

| comparacao | diferenca F1 macro | IC 95% | IC inclui 0 |
|---|---|---|---|
| BASE@42 − OTIM@42 | -0.0687 | [-0.0825; -0.0572] | nao |
| BASE@43 − OTIM@42 | -0.0761 | [-0.0894; -0.0657] | nao |
| BASE@44 − OTIM@42 | -0.0778 | [-0.0920; -0.0661] | nao |
| REF@42 − OTIM@42 | -0.0312 | [-0.0420; -0.0192] | nao |
| REF@43 − OTIM@42 | -0.0376 | [-0.0488; -0.0265] | nao |
| REF@44 − OTIM@42 | -0.0549 | [-0.0668; -0.0438] | nao |
| OTIM@43 − OTIM@42 | -0.0018 | [-0.0106; +0.0068] | sim |
| OTIM@44 − OTIM@42 | -0.0011 | [-0.0103; +0.0080] | sim |

![F1 macro com IC 95%](f1_macro_ic.png)
