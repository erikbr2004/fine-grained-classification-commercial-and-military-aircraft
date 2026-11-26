# Validação × teste — todas as fases

Gerado em 2026-11-08 a partir das comparações em `outputs/comparacoes/`:
validação — `fase1_arquitetura`, `fase2_com_DA6`, `fase3`, `final_validacao`;
teste — `fase1_arquitetura_teste`, `fase2_teste`, `fase3_teste`, `final_teste`.
Atualizado em 2026-11-12 com a emenda de 11/11/2026 (última seção): validação — `fase2_emenda_com_DA6`,
`final_validacao_emenda`; teste — `fase2_emenda_teste`, `final_teste_emenda`.

- Os mesmos treinos nas duas partições: validação com 7.860 imagens e teste com 7.858 imagens (77 classes).
- IC 95%: bootstrap percentil por grupos (1000 reamostras).
- O teste foi revelado depois do congelamento do protocolo (`outputs/PROTOCOLO_CONGELADO_20261108_131522.json`;
  registro em `outputs/REVELACOES_TESTE.jsonl`) e não orientou nenhuma escolha. Nas comparações de teste das
  Fases 1–3, os números são descritivos.
- **As seções "Fase 2" e "Comparação final" a seguir são do 1º congelamento** (DA4 = MixUp, DA5 = CutMix,
  DA6 = DA1 + DA3) e ficam como registro. A emenda, decidida depois da revelação do teste do 1º congelamento, trocou
  o DA4 (Random Erasing do timm) e o DA5 (GBGM) e refez o DA6 e o modelo otimizado; os resultados dela, revelados
  depois do 2º congelamento, estão na última seção. As Fases 1 e 3 e os modelos REF e BASE são os mesmos nas duas
  rodadas.

## Fase 1 — arquitetura (diferença em relação ao ConvNeXt)

| Arquitetura (lr) | F1 val | F1 teste | Δ val [IC 95%] | Δ teste [IC 95%] | Posição val → teste |
|---|---|---|---|---|---|
| ConvNeXt-Tiny (3e-4) | 0,8331 | 0,8308 | — | — | 1º → 1º |
| DINOv3 ViT-S+/16 (1e-4) | 0,8032 | 0,7926 | −0,0300 [−0,0430; −0,0182] | −0,0382 [−0,0518; −0,0257] | 2º → 2º |
| ResNet-50 (1e-4) | 0,7957 | 0,7869 | −0,0375 [−0,0503; −0,0255] | −0,0439 [−0,0553; −0,0321] | 3º → 3º |
| MobileNetV4-Conv-Medium (1e-4) | 0,7493 | 0,7537 | −0,0838 [−0,0973; −0,0719] | −0,0771 [−0,0903; −0,0653] | 4º → 4º |

## Fase 2 — augmentation (diferença em relação ao DA0)

| Configuração | F1 val | F1 teste | Δ val [IC 95%] | Δ teste [IC 95%] | Supera o DA0? (val / teste) |
|---|---|---|---|---|---|
| DA6 (DA1 + DA3) | 0,8644 | 0,8617 | +0,0312 [+0,0192; +0,0420] | +0,0309 [+0,0211; +0,0418] | sim / sim |
| DA4 (MixUp) | 0,8521 | 0,8520 | +0,0190 [+0,0081; +0,0299] | +0,0211 [+0,0110; +0,0323] | sim / sim |
| DA3 (Random Erasing) | 0,8512 | 0,8535 | +0,0180 [+0,0074; +0,0280] | +0,0227 [+0,0122; +0,0325] | sim / sim |
| DA1 (geométrica) | 0,8471 | 0,8501 | +0,0139 [+0,0027; +0,0240] | +0,0193 [+0,0099; +0,0292] | sim / sim |
| DA5 (CutMix) | 0,8441 | 0,8470 | +0,0110 [−0,0003; +0,0218] | +0,0162 [+0,0050; +0,0276] | **não / sim** |
| DA0 (referência) | 0,8331 | 0,8308 | — | — | — |
| DA2 (fotométrica) | 0,8264 | 0,8277 | −0,0068 [−0,0172; +0,0036] | −0,0031 [−0,0132; +0,0068] | não / não |

## Fase 3 — perda (diferença em relação à Cross-Entropy)

| Perda | F1 val | F1 teste | Δ val [IC 95%] | Δ teste [IC 95%] | Conclusão (val / teste) |
|---|---|---|---|---|---|
| L1 Cross-Entropy | 0,8331 | 0,8308 | — | — | referência |
| L3 Focal (γ = 2) | 0,8310 | 0,8254 | −0,0021 [−0,0124; +0,0072] | −0,0054 [−0,0149; +0,0037] | empate / empate |
| L2 CE ponderada | 0,8001 | 0,8034 | −0,0331 [−0,0449; −0,0229] | −0,0274 [−0,0385; −0,0169] | pior / pior |

## Comparação final — 3 sementes (42, 43, 44), média ± desvio padrão

| Configuração | F1 val | F1 teste | Acur. balanceada (teste) | F1 minoritárias (teste) |
|---|---|---|---|---|
| OTIM: ConvNeXt + DA1 + DA3 + CE | 0,8634 ± 0,0009 | **0,8644 ± 0,0024** | 0,8656 ± 0,0012 | 0,8510 ± 0,0115 |
| REF: ConvNeXt + DA0 + CE | 0,8231 ± 0,0122 | 0,8163 ± 0,0151 | 0,8151 ± 0,0136 | 0,8120 ± 0,0110 |
| BASE: ResNet-50 + DA0 + CE | 0,7902 ± 0,0048 | 0,7884 ± 0,0020 | 0,7865 ± 0,0033 | 0,7798 ± 0,0084 |

| Diferença na mesma semente | Val (42 / 43 / 44) | Teste (42 / 43 / 44) |
|---|---|---|
| OTIM − REF | +0,031 / +0,036 / +0,054 | +0,031 / +0,049 / +0,064 |
| REF − BASE | +0,038 / +0,039 / +0,023 | +0,044 / +0,027 / +0,013 |
| OTIM − BASE | +0,069 / +0,074 / +0,077 | +0,075 / +0,076 / +0,078 |

No teste, as 9 diferenças na mesma semente têm IC 95% acima de zero (a mais apertada: REF@44 − BASE@44,
[+0,0008; +0,0268]).

## Observações

1. **As escolhas congeladas se confirmam no teste.** O ConvNeXt continua a melhor arquitetura; o DA6 continua a
   melhor augmentation, com ganho praticamente idêntico sobre o DA0 (+0,031 nas duas partições); a Cross-Entropy
   continua à frente (empate com a focal e CE ponderada pior). Na comparação final, OTIM > REF > BASE, com ganhos
   médios no teste de +0,048 (OTIM − REF), +0,028 (REF − BASE) e +0,076 (OTIM − BASE).
2. **As ordens se mantêm.** Fases 1 e 3: mesma ordem nas duas partições. Fase 2: só DA3 e DA4 trocam de posição; eles
   já estavam empatados na validação (o DA3 ganhou no desempate) e, no teste, o DA3 fica à frente.
3. **Duas conclusões mudam, sem afetar nenhuma escolha.**
   - DA5 (CutMix): no limite na validação (IC começando em −0,0003); no teste, supera o DA0. Não mudaria o DA6, pois
     no teste o DA3 e o DA4 continuam acima do DA5.
   - DA6 × DA3: na validação, o DA6 superava o DA3 (+0,013, IC acima de zero); no teste, +0,0082 [−0,0004; +0,0176],
     empate técnico. O ganho do DA6 sobre o DA0 é robusto; o ganho extra de juntar o DA1 ao DA3 é incerto (uma
     semente só).
4. **A validação não foi otimista.** A diferença teste − validação de cada treino ficou entre −0,0105 e +0,0044. Para
   a configuração escolhida (OTIM), a média no teste (0,8644) ficou até um pouco acima da validação (0,8634).
5. **Estabilidade entre sementes.** O OTIM é a configuração mais estável (DP 0,0024 no teste); o REF, a menos estável
   (0,0151), em parte pela parada antecipada do REF@44 (época 36, regra pré-registrada).
6. **Classes minoritárias (19 menores).** O OTIM mantém a vantagem no teste (0,851 contra 0,812 do REF e 0,780 do
   BASE), mas essa métrica varia bastante entre sementes (DA6 da semente 42: 0,839 no teste; sementes 43 e 44: 0,862
   e 0,852). A CE ponderada não melhorou o F1 das minoritárias em nenhuma partição (teste: 0,824 contra 0,825 da CE).

## Emenda de 11/11/2026 — 2º congelamento

Congelamento: `outputs/PROTOCOLO_CONGELADO_20261112_084600.json` (12/11/2026, 08:46; 40 treinos registrados).
Depois dele, foram revelados só os 5 treinos da emenda: `fase2_DA4_retimm`, `fase2_DA5_gbgm`, `fase2_DA6_emenda`,
`final_otimizado_emenda_seed43` e `final_otimizado_emenda_seed44`. O OTIM@42 da emenda é o `fase2_DA6_emenda`
(mesma configuração do `fase4_integrado_emenda`). As tabelas das Fases 1 e 3 acima continuam valendo.

### Fase 2 da emenda — augmentation (diferença em relação ao DA0)

| Configuração | F1 val | F1 teste | Δ val [IC 95%] | Δ teste [IC 95%] | Supera o DA0? (val / teste) |
|---|---|---|---|---|---|
| DA6 (DA1 + DA4) | 0,8701 | 0,8674 | +0,0370 [+0,0266; +0,0476] | +0,0366 [+0,0263; +0,0475] | sim / sim |
| DA4 (Random Erasing do timm, 1–3 blocos) | 0,8537 | 0,8537 | +0,0206 [+0,0098; +0,0313] | +0,0229 [+0,0132; +0,0329] | sim / sim |
| DA3 (Random Erasing, 1 bloco) | 0,8512 | 0,8535 | +0,0180 [+0,0074; +0,0280] | +0,0227 [+0,0122; +0,0325] | sim / sim |
| DA1 (geométrica) | 0,8471 | 0,8501 | +0,0139 [+0,0027; +0,0240] | +0,0193 [+0,0099; +0,0292] | sim / sim |
| DA0 (referência) | 0,8331 | 0,8308 | — | — | — |
| DA2 (fotométrica) | 0,8264 | 0,8277 | −0,0068 [−0,0172; +0,0036] | −0,0031 [−0,0132; +0,0068] | não / não |
| DA5 (GBGM) | 0,8132 | 0,8045 | −0,0200 [−0,0313; −0,0099] | −0,0264 [−0,0380; −0,0166] | não (pior) / não (pior) |

| Diferença | Val [IC 95%] | Teste [IC 95%] |
|---|---|---|
| DA6 − DA3 | +0,0189 [+0,0093; +0,0285] | +0,0139 [+0,0049; +0,0240] |
| DA6 − DA4 | +0,0164 [+0,0066; +0,0264] | +0,0137 [+0,0047; +0,0241] |
| DA4 − DA3 | +0,0025 [−0,0067; +0,0119] | +0,0002 [−0,0082; +0,0096] |

### Comparação final da emenda — 3 sementes (42, 43, 44), média ± desvio padrão

| Configuração | F1 val | F1 teste | Acur. balanceada (teste) | F1 minoritárias (teste) |
|---|---|---|---|---|
| OTIM: ConvNeXt + DA1 + DA4 + CE | 0,8690 ± 0,0011 | **0,8645 ± 0,0037** | 0,8654 ± 0,0046 | 0,8549 ± 0,0095 |
| REF: ConvNeXt + DA0 + CE | 0,8231 ± 0,0122 | 0,8163 ± 0,0151 | 0,8151 ± 0,0136 | 0,8120 ± 0,0110 |
| BASE: ResNet-50 + DA0 + CE | 0,7902 ± 0,0048 | 0,7884 ± 0,0020 | 0,7865 ± 0,0033 | 0,7798 ± 0,0084 |
| OTIM do 1º congelamento (registro): ConvNeXt + DA1 + DA3 + CE | 0,8634 ± 0,0009 | 0,8644 ± 0,0024 | 0,8656 ± 0,0012 | 0,8510 ± 0,0115 |

| Diferença na mesma semente | Val (42 / 43 / 44) | Teste (42 / 43 / 44) |
|---|---|---|
| OTIM − REF | +0,037 / +0,042 / +0,058 | +0,037 / +0,043 / +0,065 |
| REF − BASE | +0,037 / +0,038 / +0,023 | +0,044 / +0,027 / +0,013 |
| OTIM − BASE | +0,074 / +0,081 / +0,081 | +0,081 / +0,070 / +0,078 |

No teste, as 9 diferenças na mesma semente têm IC 95% acima de zero (a mais apertada continua sendo
REF@44 − BASE@44, [+0,0008; +0,0268]), assim como os 18 pares OTIM × REF/BASE (o menor: OTIM@43 − REF@42,
+0,0294 [+0,0195; +0,0394]). As três sementes do OTIM empatam entre si nas duas partições.

### Observações da emenda

1. **As conclusões da Fase 2 da emenda se repetem no teste.** DA1, DA3, DA4 e DA6 superam o DA0 nas duas partições;
   o DA2 não, e o GBGM (DA5) fica abaixo do DA0 nas duas. O DA3 e o DA4 empatam nas duas (oclusão em um bloco e em
   vários blocos se equivalem na F1 macro), e o DA4 vence o desempate pela acurácia balanceada também no teste
   (0,8528 × 0,8519): aplicada no teste, a regra do DA6 daria o mesmo [DA1, DA4].
2. **O DA6 da emenda supera, no teste, as duas oclusões isoladas** (DA3 e DA4, ICs acima de zero). O DA6 do 1º
   congelamento empatava com o DA3 no teste (+0,0082 [−0,0004; +0,0176]).
3. **Comparação final: OTIM > REF > BASE**, com ganhos médios no teste de +0,048 (OTIM − REF), +0,028 (REF − BASE)
   e +0,076 (OTIM − BASE), os mesmos do 1º congelamento.
4. **A emenda não mudou o desempenho do modelo final no teste.** O OTIM da emenda (0,8645 ± 0,0037) empata com o do
   1º congelamento (0,8644 ± 0,0024). A vantagem na validação (+0,0056 na média; +0,0057, +0,0064 e +0,0046 por
   semente) não se repetiu no teste (+0,0001 na média; +0,0057, −0,0060 e +0,0006), em diferenças pontuais. Para a
   configuração escolhida, a validação foi um pouco otimista desta vez (0,8690 → 0,8645, contra 0,8634 → 0,8644 no
   1º congelamento), o que é coerente com o viés de seleção: o DA4 entrou no DA6 por desempate na própria validação.
5. **Teste − validação por treino:** nos 5 treinos da emenda, entre −0,0087 e 0,0000, dentro da faixa do 1º
   congelamento (−0,0105 a +0,0044).
6. **Classes minoritárias (19 menores):** o OTIM da emenda tem 0,855 ± 0,010 no teste (REF 0,812; BASE 0,780; OTIM
   do 1º congelamento 0,851 ± 0,011), com variação entre sementes (0,866 / 0,850 / 0,849).
