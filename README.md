# aircraft-comparison

Classificação de aeronaves em uma **única tarefa multiclasse com 77 rótulos mutuamente exclusivos**: os 76 modelos
militares (subpastas de `MilitaryUnified/`) e a classe `comercial` (todas as imagens de `Comercial/`). Cada imagem
recebe uma única previsão entre as 77 classes; não há etapa "comercial × militar".

Este README descreve o **protocolo experimental revisado** (`protocolo_experimental_tcc_erik.html`, 03/11/2026) com
as decisões tomadas na revisão: **holdout 70/15/15 estratificado por classe** (em vez dos sete folds),
MobileNetV4-Conv-**Medium** (no lugar da Large; seção 15), DINOv3 **ViT-S+/16**, uma execução por configuração nas Fases 1–4 e três sementes
na comparação final. A fase exploratória anterior (validação cruzada) continua reproduzível (seção 16).

> As imagens originais **nunca** são copiadas, movidas, renomeadas ou alteradas. Treino e avaliação leem os
> arquivos pelos caminhos absolutos gravados nos manifests. O projeto grava apenas código, configurações,
> manifests, caches (hashes), checkpoints, logs, tabelas e gráficos (um teste confere isso por SHA-256).

| Etapa | O que é feito | Treinos |
|---|---|---|
| 0. Dados | partição holdout, verificações, auditoria, gráficos de distribuição | – |
| 1. Arquitetura | 4 arquiteturas × grade de 4 learning rates, DA0 + Cross-Entropy; escolha do lr por arquitetura e da arquitetura | 16 |
| Benchmark | latência P50/P95, throughput e memória (GPU e CPU) — critério de desempate | – |
| 2. Augmentation | DA1…DA5 contra DA0; DA6 (combinação) se a regra permitir | 5 + 0–1 |
| 3. Perda | L2 (Weighted CE) e L3 (Focal) contra L1 (CE) | 2 |
| 4. Integração | arquitetura + melhor augmentation + melhor perda | 0–1 |
| Comparação final | baseline ResNet-50, arquitetura escolhida e modelo otimizado com as sementes 43 e 44 (a 42 já existe) | 6 |
| Congelamento | `freeze` registra as escolhas; só então `reveal-test` avalia o **teste** | – |

Total: **29–31 treinos**. Tempo por época nesta GPU (lote 128, com leitura das imagens e validação):
ResNet-50 ~1,1 min e ConvNeXt-Tiny ~2,1 min (medidos na Fase 1), MobileNetV4-Conv-Medium ~2,4 min e DINOv3 ~1 min
(estimados). Com 40–50 épocas por treino, a Fase 1 leva ~18–20 h; as demais etapas, ~12–28 h conforme a arquitetura
escolhida.

---

## 1. Estrutura

```
aircraft-comparison/
├── config.yaml                  # configuracao BASE do protocolo (dados, divisao, receita, modelos, avaliacao, benchmark)
├── experiments/                 # um YAML por configuracao; cada um herda do config.yaml (extends) e muda so o necessario
│   ├── fase1_lr{3e-05,1e-04,3e-04,1e-03}.yaml
│   ├── fase2_DA{1..6}.yaml, fase3_L2_weighted_ce.yaml, fase3_L3_focal.yaml, fase4_integrado.yaml
│   ├── final_{baseline,referencia,otimizado}_seed{43,44}.yaml
│   ├── fase2_DA6_emenda.yaml, fase4_integrado_emenda.yaml   # emenda de 11/11/2026 (DA6 = [DA1, DA4])
│   ├── final_otimizado_emenda_seed{43,44}.yaml
│   └── legado/config_exploratoria.yaml   # configuracao da fase exploratoria (validacao cruzada)
├── scripts/plot_distribuicao_classes.py  # graficos da distribuicao das classes em treino/validacao/teste
├── scripts/plot_augmentacoes.py   # exemplos visuais de DA0-DA6 numa imagem escolhida (figura para o documento)
├── aircmp/                      # codigo-fonte (python -m aircmp <comando>)
│   ├── cli.py                   # linha de comando
│   ├── config.py                # carga, heranca (extends), presets DA, validacao e hash da configuracao
│   ├── data_index.py            # varredura, SHA-256, verificacao das imagens, foto-fonte, dHash, grupos, conflitos
│   ├── split.py                 # particao holdout por grupos com metas por classe + verificacoes
│   ├── audit.py                 # auditoria do conjunto (classes, grupos, tamanhos e proporcoes das imagens)
│   ├── datasets.py              # Dataset por manifest, letterbox, augmentations, pesos de classe
│   ├── gbgm.py                  # GBGM (DA5): mascara guiada pelo conteudo (Algoritmo 1 de Xia et al., 2025)
│   ├── models.py                # modelos timm + ficha do checkpoint (origem, licenca, hash dos pesos)
│   ├── train.py                 # loop de treino, perdas (CE/WCE/Focal), MixUp/CutMix, early stopping, retomada
│   ├── runner.py                # treino com teste oculto, freeze e reveal-test
│   ├── compare.py               # comparacoes com as regras pre-registradas (IC por bootstrap de grupos)
│   ├── benchmark.py             # latencia, throughput e memoria de inferencia
│   ├── evaluate.py / metrics.py / plots.py / report.py
│   └── folds.py / aggregate.py  # (legado) validacao cruzada da fase exploratoria
├── tests/                       # pytest
├── manifests/holdout_70-15-15_seed42_6ef92851/   # particao do protocolo (gerada; nunca resorteada)
├── outputs/                     # resultados (gerados)
└── cache/                       # hashes SHA-256, dHash e tamanhos das imagens (gerados)
```

## 2. Instalação (Windows, Python 3.12, GPU AMD)

O PyTorch para GPU AMD no Windows vem das wheels oficiais da AMD (ROCm 7.2.1), disponíveis apenas para
Python 3.12. Na GPU, o ROCm aparece no PyTorch como dispositivo `cuda`. O MIOpen compila kernels em tempo de
execução e precisa dos cabeçalhos C++ do **Visual Studio** (Build Tools com "Desenvolvimento para desktop com C++").

```bash
py -3.12 -m venv .venv
```
```bash
.venv/Scripts/python.exe -m pip install -r requirements-rocm-windows.txt
```
```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
```
```bash
.venv/Scripts/python.exe -m aircmp env
```

Os pesos pré-treinados são baixados do Hugging Face (organização `timm`) na primeira execução e ficam no cache
do Hugging Face (~260 MB para as três redes ainda não usadas na fase exploratória). Versões verificadas:
Python 3.12.10, torch 2.9.1+rocm7.2.1, torchvision 0.24.1+rocm7.2.1, timm 1.0.30, scikit-learn 1.9.1,
pandas 3.0.6, numpy 2.5.3 (lista completa em `requirements-lock.txt`; por execução, em
`outputs/<exp>/runs/environment_*.json`).

## 3. Dados, agrupamento e partição holdout

### 3.1 Grupos indivisíveis (antes da divisão)

Cada imagem pertence a um **grupo** que vai inteiro para treino, validação **ou** teste. Grupos = componentes
conexas de:

1. **Duplicatas exatas** — mesmo SHA-256 do conteúdo, qualquer que seja o nome do arquivo:
   6.867 conjuntos com 13.738 arquivos; **nenhum** com rótulos conflitantes (política `exclude`, definida antes).
2. **Mesma foto-fonte** — arquivos `<md5>_<k>.jpg` são recortes da mesma foto: 6.560 fotos geraram vários recortes
   e 2.202 geraram recortes de classes diferentes (fotos com mais de uma aeronave).
3. **Quase-duplicatas** — dHash de 64 bits com distância de Hamming ≤ 4 (mesma foto redimensionada/recomprimida):
   8.725 pares, dos quais 341 não estavam agrupados por hash ou foto-fonte e 12 têm rótulos diferentes.

Resultado: 52.381 imagens válidas (nenhuma corrompida), 45.510 conteúdos únicos, **28.199 grupos** (11.092 com
mais de um arquivo; o maior tem 159). A maior classe é `comercial` (6.538 imagens) e a menor `B21` (163): razão 40.

### 3.2 Divisão 70/15/15 estratificada por classe

Meta por classe: 70% treino, 15% validação e 15% teste (uma classe com 100 imagens → 70/15/15). Como grupos não
podem ser partidos, a alocação é **gulosa com metas por classe**: os grupos são processados do maior para o menor
(empates em ordem aleatória com semente 42) e cada um vai para a partição que mais reduz o erro quadrático relativo
entre as contagens e as metas das classes do grupo. Um protótipo com `StratifiedGroupKFold` (20 folds agrupados
em 14/3/3) deixava classes com até 11,7 p.p. de desvio (TB2: 63/27/10%); a alocação por metas chega a 0,37 p.p.

| | Treino | Validação | Teste |
|---|---|---|---|
| Imagens | 36.663 (69,99%) | 7.860 (15,01%) | 7.858 (15,00%) |
| Por classe | 69,8–70,1% | 14,7–15,3% | 14,6–15,2% |

Pior desvio de uma classe: 0,37 p.p. (KIZILELMA). As menores classes (B21, KIZILELMA, KAAN) têm ~24–28 imagens de
validação e de teste. A semente da divisão (`split.seed`) é independente da semente de treino: as sementes 43 e
44 da comparação final usam **a mesma partição**.

### 3.3 Verificações automáticas

`verify_holdout` roda ao criar a partição, em `verify-split` e em `tests/test_real_manifests.py`: imagens válidas
com partição e excluídas sem; caminhos absolutos únicos e existentes; 77 classes; cada **grupo, hash e foto-fonte em
uma única partição**; partições **disjuntas por caminho, por hash e por grupo**; `train/val/test.csv` iguais ao
índice; as 77 classes em treino, validação e teste; quase-duplicatas na mesma partição (0 pares cruzando);
proporções gerais (±0,5 p.p.) e por classe (tolerância de máx(3 imagens; 1% da classe)). As mesmas invariantes são
testadas num dataset sintético com cópias renomeadas, recortes da mesma foto e um conflito de rótulo, e um teste
confirma que uma partição adulterada (uma cópia movida para outra partição) é **reprovada**.

### 3.4 Manifests, auditoria e gráficos

`manifests/holdout_70-15-15_seed42_<assinatura>/` (a assinatura muda se proporções, semente ou políticas de
duplicatas mudarem; `make-split` reutiliza a pasta existente e **recusa continuar** se o conjunto de imagens mudou):

- `dataset_index.csv` — todas as imagens: caminho absoluto, rótulo, índice da classe, SHA-256, foto-fonte, grupo,
  status e **partição**; `train.csv`, `val.csv`, `test.csv` — os índices de cada partição (seção 7 do protocolo).
- `classes.json`, `meta.json` (método, semente, **fingerprint**), `verification.json`, `split_counts_by_class.csv`,
  `class_sizes.csv`, `duplicates_report.json`, `near_duplicate_pairs.csv`, `near_duplicates_audit.json`.
- `auditoria/` (`audit`): tabela por classe (imagens, grupos, tamanhos), `resumo.json` e histogramas de tamanho e
  proporção. Achados: 54% das imagens militares são mais de 2× mais largas que altas; 30% têm o lado menor abaixo
  de 112 px e 52% abaixo de 224 px — contra **0%** das comerciais abaixo de 224 px (possível atalho; seção 15).
- `figuras/` (`scripts/plot_distribuicao_classes.py`): contagens empilhadas por classe, proporção de cada classe com
  as metas de 70% e 85% e um painel por partição (`--formatos png pdf svg`, `--ordem total|alfabetica`).

## 4. Pré-processamento e augmentation (Fase 2)

**Pré-processamento determinístico (treino, validação e teste):** *letterbox* — o lado maior vai para 224 px
(bicúbico), mantendo a proporção, e o quadrado 224×224 é completado com a cor média da normalização
(ImageNet: RGB 124/116/104, que vira ~0 após a normalização). Nada da aeronave é cortado. Normalização com a
média/desvio do checkpoint (ImageNet nos quatro). Na fase exploratória o letterbox rendeu +9,5 p.p. de F1 macro
no ConvNeXt-Tiny em relação ao recorte central.

| Config. | Definição (fixada antes da avaliação, em `augment_preset_library` do `config.yaml`) |
|---|---|
| **DA0** | referência: **nenhuma** transformação aleatória; o treino usa exatamente o pipeline da avaliação |
| **DA1** geométrico | flip horizontal (p = 0,5; nunca vertical); rotação uniforme de até ±10° (preenchimento na cor média); zoom e translação sem cortar: lado maior = 224·u, u ~ U(0,75; 1,0), em posição aleatória do quadrado |
| **DA2** fotométrico | brilho, contraste e saturação ±0,2; matiz ±0,02 (`ColorJitter`) |
| **DA3** oclusão | Random Erasing, p = 0,25, área 2–33%, proporção 0,3–3,3, valores aleatórios |
| **DA4** oclusão em vários blocos *(emenda de 11/11/2026)* | Random Erasing do timm (`timm.data.random_erasing.RandomErasing`): p = 0,25, ruído por pixel, área total 2–33% dividida entre 1 a 3 retângulos (número sorteado por imagem), proporção 0,3–3,3 — os mesmos valores do DA3. Experimento `fase2_DA4_retimm`. Substitui o MixUp (α = 0,2), que saiu do estudo (seção 15) |
| **DA5** oclusão guiada pelo conteúdo *(emenda de 11/11/2026)* | GBGM — *Granular Ball Guided Masking* (Xia et al., 2025, arXiv:2512.21011), Algoritmo 1 do artigo implementado em `aircmp/gbgm.py` (sem código oficial; convenções na seção 15): em toda imagem de treino, apaga as regiões mais homogêneas da foto em blocos de 32 → 16 px (~14% da foto em média), com a cor média. Experimento `fase2_DA5_gbgm`. Substitui o CutMix (α = 1,0), que saiu do estudo |
| **DA6** | melhor entre DA1/DA2 **+** melhor entre DA3/DA4/DA5, cada um só se superar o DA0 (seção 8); se só um grupo tiver vencedor, o DA6 não é rodado |

Ordem no treino: GBGM (DA5, só na foto) → letterbox (com zoom/translação no DA1) → flip → rotação → fotométrico →
tensor/normalização → Random Erasing do torchvision (DA3) → Random Erasing do timm (DA4). A rotação pode cortar
alguns pixels dos cantos quando a imagem ocupa toda a largura do quadrado. TrivialAugment, a degradação sintética da
fase exploratória e o MixUp/CutMix (código mantido, fora do estudo desde a emenda) ficam desligados.
Um preset é aplicado com `augment_presets: [DA1]`; chaves passadas em `--set` têm prioridade sobre o preset.

Figura de exemplo para o documento (`scripts/plot_augmentacoes.py`): aplica à imagem escolhida o pipeline de treino
de DA1–DA6 (o DA6 segue `protocol.selected_augment_presets`), com a entrada sem aumento (DA0) na 1ª coluna e
sorteios reprodutíveis (`--semente`) nas demais; só na figura, as oclusões aleatórias usam probabilidade 1. Gera
`outputs/figuras/augmentacoes/<classe>_<imagem>/` com a grade em PNG/PDF, cada imagem 224 × 224 em `individuais/` e
uma sugestão de legenda em `LEGENDA.txt`.
```bash
.venv/Scripts/python.exe scripts/plot_augmentacoes.py --imagem "<caminho da imagem>" --amostras 4 --semente 0
```

## 5. Funções de perda (Fase 3)

Amostragem natural (sem sampler balanceado) e sem label smoothing em todas as fases.

- **L1 — Cross-Entropy.**
- **L2 — Weighted Cross-Entropy:** w_c ∝ 1/n_c, com n_c contado **só no treino**, normalizado para média 1 sobre as
  amostras de treino (equivale a w_c = N / (77·n_c)); média ponderada pela soma dos pesos dos alvos (como no
  PyTorch). Os pesos usados ficam em `class_weights.csv` do treino.
- **L3 — Focal Loss** (Lin et al., 2017): FL = −Σ_c q_c (1 − p_c)^γ log p_c com **γ = 2** e **sem α** (sem
  ponderação por classe). Com γ = 0 é idêntica à Cross-Entropy (testado), e as contas são feitas em fp32.

## 6. Receita de treino (igual para todas as arquiteturas)

- **Fine-tuning completo**: nenhuma camada congelada; a cabeça original é substituída por uma camada de 77 saídas
  (inicialização padrão do timm) e treinada com o mesmo learning rate do backbone (sem taxas por camada).
- **AdamW** (β = 0,9/0,999), weight decay 0,05 nos pesos e **0** em bias e normalizações (dois grupos de
  parâmetros, mesmo lr); **cosine** por iteração, **1 época de warm-up** linear e lr mínimo = 1% do máximo.
- Learning rate **por arquitetura**, escolhido no piloto da Fase 1 (grade 3e-5, 1e-4, 3e-4, 1e-3).
- Lote 128; até **50 épocas**; **early stopping** pela F1 macro da validação com paciência **10** e
  `min_delta` 0,001; o checkpoint avaliado é o de **melhor F1 macro de validação** (`best.pt`).
- Clip de gradiente 5,0; drop path 0,1; entrada 224×224.
- Precisão mista: fp16 + GradScaler na ResNet-50 e no ConvNeXt-Tiny; **bf16** na MobileNetV4 e no ViT.
  Na MobileNetV4 (Large e Medium), em fp16 (ROCm/MIOpen) os gradientes saem NaN em **todos** os passos: o
  GradScaler descarta cada atualização e a rede não aprende (Medium: 40 de 40 passos descartados no teste com
  pesos pré-treinados, imagens reais e lote 128). Em bf16 ela treina normalmente (verificado). No ViT, o bf16 dá a faixa numérica do fp32 à atenção (na fase exploratória a atenção do YOLO26
  estourou em fp16). Pesos-mestre em fp32. Os passos descartados pelo GradScaler são contados por época
  (`amp_skipped_steps` no histórico), e o treino **aborta** com uma mensagem clara se a escala cair abaixo de 1
  (gradientes não finitos em todos os passos).
- Sementes: treino 42 (comparação final: 43 e 44); a ordem dos lotes e as augmentations são ressemeadas por época,
  então a sequência de amostras é a mesma entre arquiteturas e entre uma execução e sua retomada.

## 7. Arquiteturas e checkpoints (Fase 1)

| | ResNet-50 | ConvNeXt-Tiny | MobileNetV4-Conv-Medium | DINOv3 ViT-S+/16 |
|---|---|---|---|---|
| Checkpoint timm | `resnet50.tv2_in1k` | `convnext_tiny.fb_in1k` | `mobilenetv4_conv_medium.e500_r224_in1k` | `vit_small_plus_patch16_dinov3.lvd1689m` |
| Pré-treino | ImageNet-1k supervisionado (receita V2 do torchvision) | ImageNet-1k supervisionado | ImageNet-1k supervisionado (500 épocas) | LVD-1689M autossupervisionado (DINOv3), sem rótulos |
| Licença dos pesos | BSD-3-Clause | Apache-2.0 | Apache-2.0 | DINOv3 License |
| Resolução nativa | 176 (treino) / 224 (teste) | 224 | 224 | 256 |
| Parâmetros (77 classes) | 23,7 M | 27,9 M | 8,5 M | 28,7 M |
| Custo (GMACs, 224 px) | 4,1 | 4,5 | 0,83 | 6,1 |
| Pooling | média global | média global | média global | token CLS |
| Precisão mista | fp16 | fp16 | bf16 (fp16 gera gradientes NaN) | bf16 |
| Papel | baseline do estudo (também concorre na Fase 1) | candidata | candidata | candidata |

Referências: He et al. 2016 (arXiv:1512.03385); Liu et al. 2022 (arXiv:2201.03545); Qin et al. 2024
(arXiv:2404.10518); Siméoni et al. 2025, *DINOv3* (arXiv:2508.10104).

Cada treino grava `checkpoint_card.json`: nome timm, tag, repositório no Hugging Face, licença, resolução,
interpolação, média/desvio esperados, pooling, drop path e o **SHA-256 e a revisão do arquivo de pesos** usado.

## 8. Regras de decisão pré-registradas (somente validação)

Aplicadas pelo comando `compare` (relatório em `outputs/comparacoes/<saida>/COMPARACAO.md`):

1. **Métrica primária:** F1 macro na validação.
2. **Resultados próximos:** o IC 95% da diferença pareada em relação ao melhor (bootstrap de **grupos**, 1.000
   reamostras, as mesmas para todos os treinos) **inclui zero** → empate técnico.
3. **Desempates, nesta ordem:** acurácia balanceada → F1 macro nas **19 classes com menos imagens** (quartil
   inferior) → eficiência: latência **P95** do pipeline completo com lote 1 (`--benchmark`).
4. **Learning rate (Fase 1, `--regra lr`):** por arquitetura, o de maior F1 macro; se outro lr ficar a menos de
   **0,005** (0,5 ponto) do melhor, escolhe-se o **menor** lr. O treino vencedor já é o resultado da arquitetura
   na Fase 1 (não há treino extra).
5. **"Supera a referência"** (Fases 2 e 3, `--referencia`): o IC 95% da diferença para a referência fica todo
   acima de zero. A referência DA0 = L1 é o treino da arquitetura escolhida na Fase 1.
6. **Fase 4:** a combinação integrada é comparada com a referência e com os resultados individuais; se não
   reproduzir os ganhos, investigar a interação em vez de assumir aditividade (seção 6 do protocolo).

As escolhas são registradas no `config.yaml` (`protocol.selected_model`, `models.<modelo>.lr`,
`protocol.selected_augment_presets`, `protocol.selected_loss`) e congeladas por `freeze`.

## 9. Teste oculto: congelamento e revelação

- `evaluation.test_policy: sealed` — o treino **não faz nenhuma inferência no teste**: só há `predictions_val.csv`
  e métricas `val_*`. `compare --particao test` recusa treinos ainda não revelados, e o `REPORT.md` mostra o teste
  como "oculto".
- `freeze --nota "..."` grava `outputs/PROTOCOLO_CONGELADO_<data>.json` com as escolhas (`protocol`), a versão do
  código e todos os treinos concluídos (hash da configuração, fingerprint da partição, F1 macro de validação).
  Exige `protocol.selected_model` preenchido.
- `reveal-test` (só depois de `freeze`) avalia **uma vez** o teste de cada treino ainda oculto: reconstrói o modelo
  a partir de `run_config.yaml` + `best.pt`, confere o fingerprint da partição, grava `predictions_test.csv`,
  `metrics.json` e figuras, marca `TEST_REVEALED.json` e acrescenta uma linha em
  `outputs/REVELACOES_TESTE.jsonl` (data, arquivo de congelamento, treino, F1 macro). Rodar de novo não reavalia
  nada. `--experimentos` limita a revelação a alguns experimentos.

## 10. Benchmark de inferência (seção 9 do protocolo)

`benchmark` mede, para cada modelo, na **GPU** (precisão do treino: fp16/bf16) e na **CPU** (fp32):

- latência com lote 1 do **forward puro** (50 de aquecimento + 500 medições na GPU; 100 na CPU);
- latência com lote 1 do **pipeline completo** — ler o arquivo do disco, decodificar, letterbox, normalizar,
  transferir, forward, softmax e argmax — em 500 imagens fixas da **validação** (200 na CPU), após 20 de aquecimento;
- **P50, P95** e média; **throughput** com lote 1, 32 e 128 (CPU: 1 e 32);
- pico de VRAM na inferência, RAM do processo, parâmetros, tamanho dos pesos e do checkpoint;
- CPU, GPU, RAM, sistema operacional, drivers de vídeo, versões do PyTorch/ROCm.

Meta de engenharia: **P95 ≤ 100 ms** por imagem em fluxo sequencial (10 classificações/s). Sem `--experimento`,
usa os pesos pré-treinados (o tempo não depende dos valores dos pesos); com `--experimento X`, usa os `best.pt` de X.

**CPU e camadas lineares.** O PyTorch instalado (ROCm 7.2.1 para Windows) não tem MKL: as camadas `Linear` caíam
no OpenBLAS da build (~30 GFLOP/s, contra ~630 GFLOP/s do oneDNN usado nas convoluções), que ainda disputava os
núcleos com as threads do OpenMP. Nos benchmarks de 06/11/2026 isso deixou o ConvNeXt-Tiny com ~980 ms e o DINOv3
com ~500 ms por imagem na CPU — problema da instalação, não dos modelos. Desde 07/11/2026, durante a medição na
CPU, `F.linear` é calculada como convolução 1×1 pelo oneDNN: a mesma conta, e a maior diferença nos logits entre os
dois caminhos fica registrada (`cpu_linear_max_abs_diff`, ~1e-7). Medido assim (forward, lote 1): ResNet-50
~15 ms, ConvNeXt-Tiny ~33 ms, MobileNetV4-Medium ~19 ms e DINOv3 ~70 ms. Os números de CPU do ConvNeXt e do DINOv3
nos benchmarks anteriores a essa data não são válidos; os de GPU não foram afetados.

## 11. Passo a passo

Todos os comandos rodam na pasta do projeto. `--config` escolhe o YAML do experimento; `--set chave=valor`
sobrescreve qualquer chave; `--models` restringe as arquiteturas. **Para retomar** um treino interrompido, repita
exatamente o mesmo comando (seção 14). Nos exemplos, `<m>` é a arquitetura escolhida e `<lr>` o learning rate
escolhido (como no nome do YAML, p.ex. `1e-04`).

**Etapa 0 — dados (já executada; reexecutar não resorteia).**
```bash
.venv/Scripts/python.exe -m aircmp make-split
```
```bash
.venv/Scripts/python.exe -m aircmp verify-split
```
```bash
.venv/Scripts/python.exe -m aircmp audit
```
```bash
.venv/Scripts/python.exe scripts/plot_distribuicao_classes.py --formatos png pdf
```
```bash
.venv/Scripts/python.exe -m pytest
```

**Fase 1 — piloto de learning rate (16 treinos; cada YAML treina as 4 arquiteturas).**
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/fase1_lr3e-05.yaml
```
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/fase1_lr1e-04.yaml
```
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/fase1_lr3e-04.yaml
```
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/fase1_lr1e-03.yaml
```
```bash
.venv/Scripts/python.exe -m aircmp compare --regra lr --saida fase1_escolha_lr --runs R50_3e-05=fase1_lr3e-05:resnet50 R50_1e-04=fase1_lr1e-04:resnet50 R50_3e-04=fase1_lr3e-04:resnet50 R50_1e-03=fase1_lr1e-03:resnet50 CNX_3e-05=fase1_lr3e-05:convnext_tiny CNX_1e-04=fase1_lr1e-04:convnext_tiny CNX_3e-04=fase1_lr3e-04:convnext_tiny CNX_1e-03=fase1_lr1e-03:convnext_tiny MNV4_3e-05=fase1_lr3e-05:mobilenetv4_conv_medium MNV4_1e-04=fase1_lr1e-04:mobilenetv4_conv_medium MNV4_3e-04=fase1_lr3e-04:mobilenetv4_conv_medium MNV4_1e-03=fase1_lr1e-03:mobilenetv4_conv_medium DINO_3e-05=fase1_lr3e-05:dinov3_vits16plus DINO_1e-04=fase1_lr1e-04:dinov3_vits16plus DINO_3e-04=fase1_lr3e-04:dinov3_vits16plus DINO_1e-03=fase1_lr1e-03:dinov3_vits16plus
```
Preencha `models.<modelo>.lr` no `config.yaml` com o lr escolhido de cada arquitetura (ver `escolha_lr.csv`).
Depois, benchmark e escolha da arquitetura (com o lr escolhido de cada uma):
```bash
.venv/Scripts/python.exe -m aircmp benchmark
```
```bash
.venv/Scripts/python.exe -m aircmp compare --saida fase1_arquitetura --benchmark outputs/benchmark/<data>/benchmark.json --runs ResNet50=fase1_lr<lr>:resnet50 ConvNeXt=fase1_lr<lr>:convnext_tiny MobileNetV4=fase1_lr<lr>:mobilenetv4_conv_medium DINOv3=fase1_lr<lr>:dinov3_vits16plus
```
Preencha `protocol.selected_model` no `config.yaml`. A partir daqui os YAMLs usam essa arquitetura e o seu lr
(sem isso eles se recusam a rodar).

**Fase 2 — augmentation (5 treinos + DA6 se aplicável).**
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/fase2_DA1.yaml
```
(idem `fase2_DA2.yaml` … `fase2_DA5.yaml`)
```bash
.venv/Scripts/python.exe -m aircmp compare --saida fase2 --referencia DA0 --runs DA0=fase1_lr<lr>:<m> DA1=fase2_DA1:<m> DA2=fase2_DA2:<m> DA3=fase2_DA3:<m> DA4=fase2_DA4_retimm:<m> DA5=fase2_DA5_gbgm:<m>
```
Desde a emenda de 11/11/2026 (seção 15), o `fase2_DA4.yaml` grava em `fase2_DA4_retimm` e o `fase2_DA5.yaml` em
`fase2_DA5_gbgm`; as pastas `fase2_DA4` (MixUp) e `fase2_DA5` (CutMix) guardam os treinos antigos, que não entram
nas comparações novas. Na emenda, a comparação da Fase 2 é refeita com
`--saida fase2_emenda` e, se a regra do DA6 mudar, o DA6 e as etapas seguintes são refeitos com outros nomes de
experimento; qualquer teste novo exige um novo `freeze` e `reveal-test --experimentos <só os novos>`.
Se a regra indicar um DA6, troque os dois marcadores `PREENCHER_...` de `experiments/fase2_DA6.yaml` pelos presets
(p.ex. `augment_presets: [DA1, DA3]`), treine-o e repita o `compare` incluindo `DA6=fase2_DA6:<m>`
(`--saida fase2_com_DA6`). Registre `protocol.selected_augment_presets`.

**Emenda de 11/11/2026:** na `fase2_emenda`, a regra passou a dar DA6 = [DA1, DA4] (seção 15). O DA6 da emenda é o
experimento `fase2_DA6_emenda` (`experiments/fase2_DA6_emenda.yaml`, já preenchido); o `fase2_DA6` ([DA1, DA3]) fica
como registro do 1º congelamento e não entra na comparação nova:
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/fase2_DA6_emenda.yaml
```
```bash
.venv/Scripts/python.exe -m aircmp compare --saida fase2_emenda_com_DA6 --referencia DA0 --runs DA0=fase1_lr3e-04:convnext_tiny DA1=fase2_DA1:convnext_tiny DA2=fase2_DA2:convnext_tiny DA3=fase2_DA3:convnext_tiny DA4=fase2_DA4_retimm:convnext_tiny DA5=fase2_DA5_gbgm:convnext_tiny DA6=fase2_DA6_emenda:convnext_tiny
```
O DA6 da emenda venceu a Fase 2 (F1 macro 0,8701; todos os ICs excluem zero), e `protocol.selected_augment_presets`
passou a [DA1, DA4]. Com a Cross-Entropy, o `fase4_integrado_emenda.yaml` coincide com o `fase2_DA6_emenda` (mesmo
hash) e não é treinado: o OTIM@42 da emenda é o próprio `fase2_DA6_emenda`. Treinos finais do modelo otimizado da
emenda (BASE e REF não mudam):
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/final_otimizado_emenda_seed43.yaml
```
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/final_otimizado_emenda_seed44.yaml
```
```bash
.venv/Scripts/python.exe -m aircmp compare --saida final_validacao_emenda --runs BASE@42=fase1_lr1e-04:resnet50 BASE@43=final_baseline_seed43:resnet50 BASE@44=final_baseline_seed44:resnet50 REF@42=fase1_lr3e-04:convnext_tiny REF@43=final_referencia_seed43:convnext_tiny REF@44=final_referencia_seed44:convnext_tiny OTIM@42=fase2_DA6_emenda:convnext_tiny OTIM@43=final_otimizado_emenda_seed43:convnext_tiny OTIM@44=final_otimizado_emenda_seed44:convnext_tiny
```
Opcional, como na 1ª rodada (sem treino):
```bash
.venv/Scripts/python.exe -m aircmp compare --saida fase4_emenda --referencia REF --runs REF=fase1_lr3e-04:convnext_tiny INTEGRADO=fase2_DA6_emenda:convnext_tiny
```
Em seguida vieram o 2º congelamento (12/11/2026, 08:46: `outputs/PROTOCOLO_CONGELADO_20261112_084600.json`, 40
treinos registrados) e a revelação só dos 5 treinos da emenda (`fase2_DA4_retimm`, `fase2_DA5_gbgm`,
`fase2_DA6_emenda`, `final_otimizado_emenda_seed43`, `final_otimizado_emenda_seed44`); o `quick_check_protocolo`
continua oculto. Atenção: `--experimentos` sem nenhum nome revela **todos** os treinos ocultos.
```bash
.venv/Scripts/python.exe -m aircmp freeze --nota "2o congelamento - emenda pos-hoc de 11/11/2026, decidida depois da revelacao do teste do 1o congelamento: DA4 = Random Erasing do timm (fase2_DA4_retimm); DA5 = GBGM (fase2_DA5_gbgm); DA6 refeito pela regra na validacao = [DA1, DA4] (fase2_DA6_emenda); otimizado final = fase2_DA6_emenda + final_otimizado_emenda_seed43/44. Arquitetura convnext_tiny e perda ce mantidas; BASE e REF inalterados."
```
```bash
.venv/Scripts/python.exe -m aircmp reveal-test --experimentos fase2_DA4_retimm fase2_DA5_gbgm fase2_DA6_emenda final_otimizado_emenda_seed43 final_otimizado_emenda_seed44
```
Comparações no teste da emenda (resumo em `outputs/comparacoes/validacao_x_teste.md`, seção da emenda):
```bash
.venv/Scripts/python.exe -m aircmp compare --particao test --saida fase2_emenda_teste --referencia DA0 --runs DA0=fase1_lr3e-04:convnext_tiny DA1=fase2_DA1:convnext_tiny DA2=fase2_DA2:convnext_tiny DA3=fase2_DA3:convnext_tiny DA4=fase2_DA4_retimm:convnext_tiny DA5=fase2_DA5_gbgm:convnext_tiny DA6=fase2_DA6_emenda:convnext_tiny
```
```bash
.venv/Scripts/python.exe -m aircmp compare --particao test --saida final_teste_emenda --runs BASE@42=fase1_lr1e-04:resnet50 BASE@43=final_baseline_seed43:resnet50 BASE@44=final_baseline_seed44:resnet50 REF@42=fase1_lr3e-04:convnext_tiny REF@43=final_referencia_seed43:convnext_tiny REF@44=final_referencia_seed44:convnext_tiny OTIM@42=fase2_DA6_emenda:convnext_tiny OTIM@43=final_otimizado_emenda_seed43:convnext_tiny OTIM@44=final_otimizado_emenda_seed44:convnext_tiny
```

**Fase 3 — perda (2 treinos).**
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/fase3_L2_weighted_ce.yaml
```
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/fase3_L3_focal.yaml
```
```bash
.venv/Scripts/python.exe -m aircmp compare --saida fase3 --referencia L1 --runs L1=fase1_lr<lr>:<m> L2=fase3_L2_weighted_ce:<m> L3=fase3_L3_focal:<m>
```
Registre `protocol.selected_loss`.

**Fase 4 — integração.** Substitua os marcadores de `experiments/fase4_integrado.yaml` (presets da Fase 2 e
`loss: {type: ...}` da Fase 3). Se a melhor perda for a Cross-Entropy, o integrado coincide com o melhor treino da
Fase 2 e não precisa ser rodado (o YAML ainda deve ser preenchido, porque os treinos finais herdam dele).
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/fase4_integrado.yaml
```
```bash
.venv/Scripts/python.exe -m aircmp compare --saida fase4 --referencia REF --runs REF=fase1_lr<lr>:<m> DA=fase2_<DA>:<m> PERDA=fase3_<L>:<m> INTEGRADO=fase4_integrado:<m>
```

**Comparação final — sementes 43 e 44 (6 treinos).** O baseline exige `models.resnet50.lr` preenchido. Se a
arquitetura escolhida for a própria ResNet-50, os treinos `final_referencia_*` repetem os `final_baseline_*`.
```bash
.venv/Scripts/python.exe -m aircmp train --config experiments/final_baseline_seed43.yaml
```
(idem `final_baseline_seed44`, `final_referencia_seed43`, `final_referencia_seed44`, `final_otimizado_seed43`,
`final_otimizado_seed44`). Nomes `CONFIGURACAO@SEMENTE` geram também a média ± desvio padrão entre sementes:
```bash
.venv/Scripts/python.exe -m aircmp compare --saida final_validacao --runs BASE@42=fase1_lr<lr_r50>:resnet50 BASE@43=final_baseline_seed43:resnet50 BASE@44=final_baseline_seed44:resnet50 REF@42=fase1_lr<lr>:<m> REF@43=final_referencia_seed43:<m> REF@44=final_referencia_seed44:<m> OTIM@42=fase4_integrado:<m> OTIM@43=final_otimizado_seed43:<m> OTIM@44=final_otimizado_seed44:<m>
```

**Congelamento e teste.**
```bash
.venv/Scripts/python.exe -m aircmp freeze --nota "Fase 1: <m>, lr <lr>; Fase 2: <presets>; Fase 3: <perda>; Fase 4: <decisao>"
```
```bash
.venv/Scripts/python.exe -m aircmp reveal-test
```
```bash
.venv/Scripts/python.exe -m aircmp compare --particao test --saida final_teste --runs <os mesmos 9 treinos da comparacao final>
```
Relatório de um experimento (validação; teste depois de revelado):
```bash
.venv/Scripts/python.exe -m aircmp report --config experiments/fase1_lr1e-04.yaml
```

| Outros comandos | |
|---|---|
| `check-data` | valida caminhos e conta imagens/classes |
| `near-duplicates` | refaz a auditoria de quase-duplicatas da partição |
| `train --quick` | verificação curta do fluxo (16/4/4 imagens por classe, 2 épocas; experimento `quick_check_protocolo`) |
| `report --quick` | relatório da verificação curta |
| `env` | versões e hardware |

## 12. Saídas

```
outputs/
├── <experimento>/
│   ├── REPORT.md                       # dados/particao, configuracao, validacao com IC, custo, fichas, teste (se revelado)
│   ├── runs/                           # config efetiva, ambiente (bibliotecas + hardware) e code_<data>_<hash>.zip
│   ├── logs/
│   └── <modelo>/holdout/
│       ├── run_info.json, run_config.yaml   # configuracao completa do treino, hash, fingerprint, versao do codigo
│       ├── checkpoint_card.json              # origem, licenca e SHA-256 dos pesos pre-treinados
│       ├── history.{csv,png}, training_state.json, run_summary.json (tempo, epocas, memoria, latencia rapida)
│       ├── predictions_val.csv               # caminho original, verdadeiro, previsto, confianca, top-5, 77 probabilidades
│       ├── val_metrics.json, val_per_class_metrics.csv, val_confusion_{counts,normalized}.{csv,png},
│       │   val_top_confusions.csv, val_military_pair_confusions.csv, val_error_analysis.json
│       ├── class_weights.csv                 # so na Weighted CE
│       ├── checkpoints/best.pt
│       └── (depois de reveal-test) predictions_test.csv, metrics.json, per_class_metrics.csv, confusion_*,
│           pr_curves.png, roc_curves.png, TEST_REVEALED.json
├── comparacoes/<saida>/                # COMPARACAO.md, comparacao.{csv,json}, f1_macro_ic.png,
│                                       # escolha_lr.csv (regra lr), media_entre_sementes.csv (nomes X@semente)
├── benchmark/<data>/                   # benchmark.{json,csv}, BENCHMARK.md
├── PROTOCOLO_CONGELADO_<data>.json
└── REVELACOES_TESTE.jsonl
```
