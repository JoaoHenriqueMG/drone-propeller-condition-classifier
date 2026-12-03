# Drone Propeller Condition Classifier

**Análise de sinais de vibração de drones e classificação de condições de hélices nos domínios do tempo e da frequência**

Projeto desenvolvido para a disciplina de **Sinais e Sistemas (CIN0020)**, do Centro de Informática da Universidade Federal de Pernambuco (CIn/UFPE), no semestre 2026.2.

**Equipe:** João Henrique Moraes Guedes (jhmg), Pedro Inácio Alves dos Santos (pias) e Rodrigo Florenço dos Santos (rfs6).

[Relatório técnico final (PDF)](segunda_entrega/relatorio/relatorio_segunda_entrega.pdf) · [Fonte LaTeX](segunda_entrega/relatorio/main.tex) · [Métricas](segunda_entrega/resultados/metricas.csv) · [Previsões por gravação](segunda_entrega/resultados/previsoes_por_gravacao.csv) · [Dataset](https://data.mendeley.com/datasets/xkvfjmm8zg/1)

## 1. Sobre o projeto

O projeto investiga se a intensidade e a distribuição em frequência das vibrações mecânicas de drones permitem distinguir hélices saudáveis e defeituosas em ensaios de bancada. Para isso, utiliza técnicas de processamento digital de sinais e classificação supervisionada sobre o conjunto **DronePropB — Ground Testing Dataset for Commercial Drones with Defective Propellers**.

O trabalho foi desenvolvido em duas etapas complementares, ambas concluídas:

- **Primeira entrega — Análise de sinais:** seleção e preparação dos registros, janelamento, extração de características temporais e espectrais, comparação entre os domínios, resolução espectral, aliasing e investigação da influência da duração das janelas.
- **Segunda entrega — Classificação:** ampliação da base, controle de duplicatas, treinamento e avaliação de três representações de atributos com XGBoost, comparação de desempenho por gravação e investigação da generalização entre dias de coleta.

O modelo adotado ao final é o **XGBoost binário espectral (`B_espectro`)**, que obteve 89,4% de acurácia e 75,2% de acurácia balanceada nas divisões por gravação. O desempenho diminui substancialmente quando dias inteiros de aquisição são retirados do treinamento, o que limita sua aplicação a novas condições de coleta.

## 2. Estrutura do repositório

```text
drone-propeller-condition-classifier/
├── DronePropB Ground Testing Dataset/   # Dados originais em .mat
├── src/                                # Scripts da primeira entrega
├── resultados/                         # Saídas dos scripts da primeira entrega
├── notebook/
│   ├── *.ipynb                         # Análise integrada da primeira entrega
│   └── resultados_notebook/            # Saídas do notebook, quando executado aqui
├── segunda_entrega/
│   ├── executar.py                     # Fluxo integrado de classificação
│   ├── requirements.txt               # Dependências com versões utilizadas
│   ├── dados/                          # Inventário, divisões, atributos e referência
│   ├── src/                            # Extração, avaliação, figuras e inferência
│   ├── resultados/                     # Métricas, previsões, votos e tabelas
│   ├── figuras/                        # Figuras da segunda entrega
│   ├── modelos/                        # Modelos reajustados e configuração
│   └── relatorio/                      # Relatório final e fonte LaTeX
├── .gitignore
├── README.md                           # Documentação geral das duas entregas
└── Relatório Parcial - Análise de Sinais de Vibração... 
```

### 2.1. Primeira entrega

Os scripts de `src/` implementam as etapas de processamento separadamente, facilitando depuração, verificação dos cálculos e reaproveitamento de funções.

| Script | Responsabilidade |
|---|---|
| `inspecionar_dados.py` | Inspeção dos arquivos e parâmetros de aquisição. |
| `janelar_sinais.py` | Divisão dos registros em janelas. |
| `extrair_caracteristicas_temporais.py` | Cálculo das medidas temporais. |
| `calcular_fft_janelas.py` | Cálculo da FFT. |
| `extrair_caracteristicas_espectrais.py` | Extração de atributos espectrais. |
| `plotar_*.py` | Geração de visualizações. |
| `analisar_resolucao_espectral.py` | Estudo da duração das janelas e da resolução. |
| `analisar_aliasing.py` | Estudo da redução da frequência de amostragem. |

A pasta `resultados/` da raiz armazena janelas, índices, características, espectros, CSVs e gráficos produzidos pelo fluxo modular.

O notebook de `notebook/` integra as operações em uma sequência comentada, com fundamentação teórica, validações, tabelas, gráficos e interpretações. Ele recalcula a análise diretamente dos arquivos `.mat`, **sem depender dos CSVs intermediários de `src/`**. Suas saídas são exportadas separadamente em `resultados_notebook/`.

### 2.2. Segunda entrega

Os caminhos abaixo são relativos à raiz do repositório.

| Caminho | Conteúdo |
|---|---|
| [`segunda_entrega/dados/inventario_DronePropB.csv`](segunda_entrega/dados/inventario_DronePropB.csv) | Inventário dos 111 arquivos, metadados, duração, verificação do tempo, hash e inclusão. |
| [`segunda_entrega/dados/seis_divisoes_DronePropB.csv`](segunda_entrega/dados/seis_divisoes_DronePropB.csv) | IDs, rótulos e seis divisões de treino/teste dos 99 registros. |
| [`segunda_entrega/dados/janelas_500ms.csv.gz`](segunda_entrega/dados/janelas_500ms.csv.gz) | 9.480 janelas, com ID, intervalo temporal (fim exclusivo), classe e 24 descritores, incluindo potência média. |
| [`segunda_entrega/dados/referencia_historica_B.csv`](segunda_entrega/dados/referencia_historica_B.csv) | Escores e decisões históricos de B, usados apenas para conferência após o treino. |
| `segunda_entrega/src/sinais.py` e `extrair.py` | Leitura de ZIP/pasta, validação e extração de características. |
| `segunda_entrega/src/avaliar.py` e `prever.py` | Treinamento, avaliação, agregação e inferência. |
| `segunda_entrega/src/figuras.py` e `comparar_janelas.py` | Visualizações, tabelas e estudo exploratório de duração. |
| [`segunda_entrega/resultados/`](segunda_entrega/resultados/) | Métricas gerais e por rodada, controle por data, escores, votos e resultados de sinais. |
| [`segunda_entrega/figuras/`](segunda_entrega/figuras/) | Figuras em PNG, incluindo o painel de matrizes de confusão. |
| [`segunda_entrega/modelos/`](segunda_entrega/modelos/) | Três modelos reajustados nos 99 registros e configuração da ordem das entradas. |
| [`segunda_entrega/relatorio/`](segunda_entrega/relatorio/) | PDF final e fonte LaTeX. |

## 3. Dados e preparação dos sinais

Os dados provêm de arquivos MATLAB (`.mat`). O canal utilizado nas duas entregas é o do acelerômetro piezoelétrico externo (`AccData.Vib_Data`), com frequência de amostragem obtida de `AccData.samplingRate`. Outros sensores, como a IMU, não são combinados diretamente com esse canal. Como sua calibração e orientação física não estão confirmadas, as amplitudes são expressas na unidade nativa do sensor (u) e as potências em u².

### 3.1. Recorte da primeira entrega

Foram escolhidos quatro registros de mesma velocidade nominal (`SP3`) e configuração (`C1`), com severidade `SV3` nos defeitos.

| Condição | Arquivo |
|---|---|
| F0 — Saudável | `F0_SV0_SP3_C1_R1.mat` |
| F1 — Defeito | `F1_SV3_SP3_C1.mat` |
| F2 — Defeito | `F2_SV3_SP3_C1.mat` |
| F3 — Defeito | `F3_SV3_SP3_C1.mat` |

Os códigos `SP`, `SV`, `C` e `R` representam velocidade nominal, severidade, configuração e repetição. A interpretação física detalhada deve ser consultada na documentação original do dataset.

### 3.2. Ampliação para a segunda entrega

Dos 111 arquivos originais, foram excluídos três ensaios `SP0/C4` e nove duplicatas integrais do canal piezoelétrico entre registros saudáveis C1/C2, identificadas por SHA-256. Manteve-se C1 em cada par duplicado, antes de dividir os dados em treino e teste.

| Condição | Severidade | Gravações | Janelas de 0,5 s |
|---|---|---:|---:|
| F0 | SV0 | 18 | 1.920 |
| F1 | SV1–SV3 | 27 | 2.520 |
| F2 | SV1–SV3 | 27 | 2.520 |
| F3 | SV1–SV3 | 27 | 2.520 |
| **Total** | | **99** | **9.480** |

A classe-alvo é binária: saudável (F0) ou defeituosa (F1, F2 e F3).

### 3.3. Parâmetros de aquisição e janelamento

| Parâmetro | Análise descritiva | Classificação |
|---|---:|---:|
| Frequência de amostragem | 10.000 Hz | 10.000 Hz |
| Duração dos registros | 60 s | 20 ou 60 s |
| Amostras por registro | 600.000 | 200.000 ou 600.000 |
| Duração da janela principal | 1 s | 0,5 s |
| Amostras por janela | 10.000 | 5.000 |
| Espaçamento dos bins da FFT | 1 Hz | 2 Hz |
| Número de registros | 4 | 99 |
| Total de janelas | 240 | 9.480 |

As janelas são contíguas e sem sobreposição. A identificação do registro e o intervalo de cada janela são preservados para rastreabilidade e correspondência entre os domínios.

## 4. Análise de sinais — primeira entrega

### 4.1. Domínio do tempo

São calculadas média, RMS, potência média, desvio padrão, pico absoluto, pico a pico e fator de crista. As medidas temporais utilizam o sinal bruto.

Para uma janela de $N$ amostras:

$$
\mathrm{RMS}=\sqrt{\frac{1}{N}\sum_{n=0}^{N-1}x[n]^2},\qquad
P=\frac{1}{N}\sum_{n=0}^{N-1}x[n]^2
$$

$$
P=\mathrm{RMS}^2,\qquad \mathrm{RMS}^2=\sigma^2+\mu^2
$$

$$
\mathrm{CF}=\frac{\max_n|x[n]|}{\mathrm{RMS}}
$$

A potência é redundante em relação ao RMS; o desvio padrão é quase redundante quando a média é próxima de zero. Já o fator de crista descreve a intensidade relativa dos picos.

### 4.2. Domínio da frequência

A média da janela é retirada antes da FFT principal, calculada com janela retangular. A DFT do sinal centrado $x_c[n]=x[n]-\mu$ é dada por:

$$
X[k]=\sum_{n=0}^{N-1}x_c[n]e^{-j2\pi kn/N},\qquad f_k=\frac{kf_s}{N}
$$

O espectro unilateral utiliza amplitude $2|X[k]|/N$ e potência $2|X[k]/N|^2$ nos bins internos, sem duplicação das componentes DC e Nyquist. A normalização da potência é conferida pela identidade de Parseval, cuja soma espectral corresponde à variância do sinal centrado.

As principais características espectrais são frequência e amplitude dominantes, potência em bandas, centroide e entropia espectral normalizada. O centroide indica a posição média da distribuição de potência; a entropia indica sua dispersão relativa.

| Banda | Intervalo |
|---|---|
| B1 | [0, 200) Hz |
| B2 | [200, 600) Hz |
| B3 | [600, 5.000] Hz |

Também são analisados espectros de magnitude, espectrogramas e distribuições das características por janela.

### 4.3. Resolução espectral e aliasing

O espaçamento dos bins depende da duração da janela:

$$
\Delta f=\frac{f_s}{N}=\frac{1}{T}
$$

| Duração | Espaçamento dos bins |
|---|---:|
| 0,1 s | 10 Hz |
| 0,5 s | 2 Hz |
| 1 s | 1 Hz |
| 2 s | 0,5 Hz |

Janelas maiores oferecem uma grade mais fina, mas reduzem a localização temporal. O limite de Nyquist original é 5.000 Hz.

O experimento de aliasing reduz a amostragem de 10.000 para 500 Hz, com novo limite de Nyquist de 250 Hz. Comparam-se o descarte direto de amostras e a redução com filtro passa-baixas anti-aliasing (`scipy.signal.resample_poly`). Uma componente de 380 Hz pode aparecer em 120 Hz sem filtragem adequada. O erro espectral (RMSE) na banda útil diminui com a filtragem prévia.

### 4.4. Comparação dos domínios e investigação adicional

As características são pareadas pelo arquivo e índice da janela. Além da análise principal de 1 s, investigam-se RMS, centroide e entropia para janelas de 0,1, 0,5, 1 e 2 s, utilizando medidas de dispersão e AUC descritiva. Nesse estudo, os atributos espectrais são obtidos por periodograma com janela de Hann, diferentemente da FFT retangular principal.

A AUC descritiva mede a separação entre janelas dos registros selecionados, **não a capacidade de generalização de um classificador**. As 240 janelas correspondem a quatro aquisições, e não a 240 ensaios independentes.

### 4.5. Principais resultados da análise de sinais

Médias das características nas 60 janelas de cada registro SP3/C1:

| Característica | F0 | F1 | F2 | F3 |
|---|---:|---:|---:|---:|
| RMS (u) | 0,29382 | 0,48794 | 0,20921 | 0,19549 |
| Frequência dominante (Hz) | 133,62 | 131,58 | 377,02 | 301,57 |
| Centroide (Hz) | 297,12 | 308,79 | 431,29 | 406,34 |
| Entropia normalizada | 0,37139 | 0,38775 | 0,48688 | 0,49350 |
| Fator de crista | 3,40021 | 3,37795 | 4,02170 | 4,23043 |

F1 eleva o RMS, enquanto F2 e F3 o reduzem em relação à referência saudável. F2 e F3 também apresentam centroides e entropias maiores, com cerca de 81,5% e 69,8% da potência oscilatória concentrada em B2, respectivamente. O defeito não implica aumento uniforme da intensidade vibratória.

Na investigação adicional, janelas maiores geralmente estabilizam RMS e centroide, mas nem sempre melhoram a separação por entropia. O recorte descritivo permite identificar informações complementares nos dois domínios; a análise das 99 gravações mostra maior sobreposição entre as classes.

## 5. Classificação — segunda entrega

### 5.1. Representações dos sinais

As três representações utilizam exatamente as mesmas janelas e o mesmo algoritmo de classificação. Apenas os atributos de entrada variam.

| Modelo | Atributos | Descrição |
|---|---:|---|
| A — Temporal | 8 | Média, RMS, desvio padrão, pico absoluto, pico a pico, fator de crista, assimetria e excesso de curtose. |
| B — Espectral | 15 | Frequência e amplitude dominantes, centroide, entropia, largura e planicidade espectrais, três potências por banda, duas frações de banda e quatro frações de sub-banda. |
| C — Combinado | 23 | Concatenação dos atributos de A e B referentes à mesma janela. |

A potência média permanece na tabela de extração para consulta, mas não integra as entradas do classificador, por ser determinada pelo RMS. A FFT principal usa sinal centrado e janela retangular. As quatro frações de sub-banda usam janela de Hann e a potência entre 600 e 5.000 Hz como denominador, nos intervalos [600, 1000), [1000, 1500), [1500, 2000) e [2000, 3000) Hz.

A ordem exata das entradas dos modelos está em [`segunda_entrega/modelos/configuracao.json`](segunda_entrega/modelos/configuracao.json). Os metadados de data, velocidade, configuração e duração, assim como os identificadores, são reservados ao controle das divisões, não utilizados como preditores.

### 5.2. Treinamento e avaliação

Utiliza-se o XGBoost com objetivo logístico binário, 100 árvores, profundidade máxima 3 e taxa de aprendizado 0,1. Os parâmetros, as partições e a regra de decisão são mantidos nos três modelos.

O protocolo consiste em duas repetições de três partições por gravação, totalizando seis rodadas:

| Conjunto por rodada | F0 | F1 | F2 | F3 | Total |
|---|---:|---:|---:|---:|---:|
| Treino | 12 | 18 | 18 | 18 | 66 |
| Teste | 6 | 9 | 9 | 9 | 33 |

Todas as janelas de uma mesma gravação permanecem juntas, evitando vazamento entre segmentos do mesmo ensaio. Cada gravação integra o teste uma vez por repetição. Nas seis rodadas, são obtidas 198 decisões de teste por modelo (36 avaliações saudáveis e 162 defeituosas).

### 5.3. Decisão por gravação

1. O classificador estima a probabilidade de defeito de cada janela de 0,5 s.
2. Oito janelas sucessivas formam um bloco de 4 s; calcula-se a média de seus escores.
3. O bloco vota em defeito quando a média é maior ou igual a 0,5.
4. A maioria dos blocos determina a classe da gravação: pelo menos três de cinco blocos (20 s) ou oito de quinze (60 s).

A mediana dos escores dos blocos é usada como escore contínuo para a ROC-AUC. Cada gravação tem o mesmo peso na avaliação final, embora registros de 60 s contribuam com mais janelas no treinamento.

### 5.4. Escolha da duração das janelas

O modelo espectral foi avaliado exploratoriamente com diferentes durações, mantendo a votação em blocos de 4 s.

| Duração da janela | 0,1 s | 0,25 s | 0,5 s | 1 s | 2 s |
|---|---:|---:|---:|---:|---:|
| Acurácia balanceada | 69,9% | 72,7% | **75,2%** | 74,5% | 70,1% |

Adotou-se 0,5 s nos três modelos por obter o maior valor observado. Como a escolha e a comparação final utilizam as mesmas divisões, o resultado não é uma avaliação independente da seleção da duração.

## 6. Resultados da classificação

### 6.1. Comparação por gravação

As métricas a seguir utilizam somente as 198 decisões de teste das seis rodadas de cada modelo. A classe positiva é defeito.

| Representação | Acurácia | Precisão | Recall | F1 de defeito | Especificidade | Ac. balanceada | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| A — Temporal | 79,8% | 81,8% | 96,9% | 88,7% | 2,8% | 49,8% | 0,653 |
| **B — Espectral** | **89,4%** | **90,3%** | **97,5%** | **93,8%** | **52,8%** | **75,2%** | 0,843 |
| C — Combinado | 87,9% | 89,2% | 96,9% | 92,9% | 47,2% | 72,1% | **0,851** |

![Matrizes de confusão dos modelos A, B e C, com contagens e porcentagens por classe real](segunda_entrega/figuras/matrizes_confusao.png)

A acurácia balanceada corresponde à média entre recall de defeito e especificidade (reconhecimento dos saudáveis). É especialmente relevante porque 81 dos 99 registros são defeituosos: prever sempre defeito resultaria em 81,8% de acurácia, mas apenas 50% de acurácia balanceada.

O modelo temporal produziu 35 falsos alarmes e perdeu cinco defeitos. O espectral reduziu esses números para 17 e quatro; o combinado produziu 19 e cinco. Embora C apresente a maior ROC-AUC, B obteve a maior acurácia balanceada e a melhor acurácia com o limiar adotado, sendo escolhido para inferência.

### 6.2. Generalização entre dias de coleta

As divisões principais separam gravações, mas permitem que sessões de aquisição apareçam tanto no treino quanto no teste. Todos os registros defeituosos da base selecionada são de setembro, enquanto a maioria dos saudáveis é de novembro.

Para investigar a transferência entre coletas, retirou-se do treino um dia inteiro de setembro por vez. Os resultados são apresentados como acertos/total por classe:

| Modelo | 25/09/2024: F0 | 25/09/2024: defeitos | 29/09/2024: F0 | 29/09/2024: defeitos |
|---|---:|---:|---:|---:|
| A — Temporal | 2/3 | 3/54 | 2/3 | 14/27 |
| B — Espectral | 2/3 | 0/54 | 1/3 | 18/27 |
| C — Combinado | 2/3 | 4/54 | 1/3 | 16/27 |

Nesse controle, B detectou somente 18 dos 81 defeitos (22,2%) e reconheceu três dos seis saudáveis. Como dia, configuração e duração variam conjuntamente, não é possível isolar suas contribuições com esse protocolo. O desempenho nas divisões por gravação não garante generalização para novos dias ou condições de operação.

## 7. Como executar o projeto

### 7.1. Ambiente e dados

Recomenda-se Python 3.12, com ambiente virtual. Na **raiz do repositório**:

```bash
python -m venv .venv
```

Ativação no Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

No Linux ou macOS:

```bash
source .venv/bin/activate
```

Para reproduzir as análises a partir dos sinais originais, utilize os arquivos já presentes em `DronePropB Ground Testing Dataset/` ou baixe a [versão 1 completa do DronePropB no Mendeley Data](https://data.mendeley.com/datasets/xkvfjmm8zg/1), que contém os 111 arquivos MATLAB. Os fluxos integrados aceitam tanto a pasta descompactada quanto o ZIP.

A classificação também pode ser reproduzida diretamente a partir da tabela de atributos distribuída com a segunda entrega, sem download dos sinais originais.

### 7.2. Primeira entrega — notebook integrado

Na raiz do repositório, com o ambiente ativo, instale as bibliotecas do notebook:

```bash
python -m pip install numpy pandas scipy matplotlib ipython jupyterlab
jupyter lab
```

Abra o arquivo `.ipynb` da primeira entrega em `notebook/` e execute todas as células em sequência (**Run All**).

O notebook procura o dataset em locais predefinidos, incluindo o diretório de trabalho e seu diretório pai. Caso necessário, substitua `None` em `CAMINHO_DATASET` pelo caminho absoluto da pasta ou do ZIP:

```python
CAMINHO_DATASET = r"C:\Projetos\drone-propeller-condition-classifier\DronePropB Ground Testing Dataset"
```

A saída é definida por `SAIDA = Path("resultados_notebook")`, relativa ao diretório de trabalho do notebook. Essa pasta pode ser criada na raiz ou em `notebook/`, dependendo do local de execução.

Para executar os scripts de `src/` separadamente, confira as dependências e os caminhos de entrada e saída de cada arquivo. O fluxo conceitual segue a ordem: inspeção → janelamento → análise temporal e FFT → extração de características → comparação e visualização. Algumas etapas dependem de arquivos intermediários gerados pelas anteriores. Para reprodução integral da primeira entrega, recomenda-se o notebook.

### 7.3. Segunda entrega — reprodução com atributos distribuídos

Com o ambiente virtual ativo, entre em `segunda_entrega/` (partindo da raiz):

```bash
cd segunda_entrega
python -m pip install -r requirements.txt
python executar.py
```

O comando retreina A, B e C nas seis divisões e nos dois controles por data, confere B contra os escores históricos, recalcula métricas e votos, regenera as distribuições e matrizes de confusão e reajusta os três modelos nos 99 registros. Não é necessário baixar os sinais originais para esse caminho.

### 7.4. Segunda entrega — reprodução a partir dos sinais originais

Ainda em `segunda_entrega/`, execute:

```bash
python executar.py --dados "../DronePropB Ground Testing Dataset" --comparar-janelas
```

Ou, caso utilize o ZIP original:

```bash
python executar.py --dados "/caminho/DronePropB.zip" --comparar-janelas
```

Esse fluxo confere os hashes, extrai as janelas do piezoelétrico, executa a classificação e refaz os gráficos. O argumento opcional `--comparar-janelas` acrescenta a reprodução do estudo exploratório de duração de 0,1 a 2 s.

### 7.5. Aplicar o modelo adotado a uma gravação

Dentro de `segunda_entrega/`, com as dependências instaladas:

```bash
python src/prever.py "/caminho/gravacao.mat"
```

O comando retorna a classe, a mediana dos escores por bloco, o número de blocos que votaram em defeito e o total de blocos. O formato de entrada segue o dataset: gravações de 20 ou 60 s, `AccData.Vib_Data` e frequência de amostragem de 10.000 Hz.

O modelo utilizado é `modelos/B_espectro_99.json`, reajustado nos 99 registros para inferência. As métricas publicadas são provenientes dos ajustes e testes por rodada, não desse modelo reajustado. A inferência em novas gravações deve considerar as limitações de generalização apresentadas na Seção 6.2.

## 8. Arquivos de saída e reprodutibilidade

### 8.1. Resultados da primeira entrega

Os arquivos gerados pelo notebook são organizados por prefixos em `resultados_notebook/`:

| Prefixo | Conteúdo e exemplos |
|---|---|
| `01_` | Metadados e índices: `01_metadados.csv`, `01_indice_janelas.csv`. |
| `02_` | Análise temporal: `02_caracteristicas_temporais.csv`, `02_resumo_temporal.csv`, `02_sinais_tempo.png`, `02_boxplots_temporais.png`. |
| `03_` | Análise espectral: `03_caracteristicas_espectrais.csv`, `03_resumo_espectral.csv`, `03_espectros_comparacao.png`, `03_espectrogramas.png`, `03_resolucao_espectral.csv`, `03_aliasing_rmse.csv`. |
| `04_` | Comparação dos domínios: `04_caracteristicas_combinadas.csv`, `04_resumo_dominios.csv`, `04_comparacao_dominios.png`. |
| `05_` | Investigação adicional: `05_janelas_investigacao.csv`, `05_resumo_investigacao.csv`, `05_separacao_descritiva.csv`. |

Essas saídas representam resultados recalculados no fluxo integrado, não uma cópia exata da pasta `resultados/` da raiz, que preserva os artefatos individuais dos scripts.

### 8.2. Resultados da segunda entrega

Os arquivos de métricas, previsões, votos e tabelas estão em [`segunda_entrega/resultados/`](segunda_entrega/resultados/). As figuras e os modelos reajustados estão em `segunda_entrega/figuras/` e `segunda_entrega/modelos/`, respectivamente.

Para carregar a tabela de janelas a partir da raiz:

```python
import pandas as pd

janelas = pd.read_csv("segunda_entrega/dados/janelas_500ms.csv.gz")
```

Os CSVs utilizam vírgula como separador de campos e ponto decimal.

### 8.3. Validações

A primeira entrega verifica a consistência dos metadados, a correspondência das janelas com os sinais originais, as identidades entre RMS, potência, média e desvio padrão, a normalização da FFT por Parseval, as potências em bandas e o pareamento entre os domínios.

A segunda entrega mantém o inventário com hashes, os identificadores de gravação, as divisões de treino/teste, a configuração dos atributos e as previsões por rodada. Os resultados de B são conferidos contra a referência histórica após o treinamento. As métricas podem ser reconstruídas a partir dos rótulos, das classes preditas e dos escores por gravação.

### 8.4. Relatórios acadêmicos

O relatório parcial na raiz documenta a primeira entrega. O [relatório técnico final](segunda_entrega/relatorio/relatorio_segunda_entrega.pdf) consolida a análise de sinais, a classificação e a discussão dos resultados.

Para recompilar a fonte LaTeX do relatório final com pdfLaTeX, a partir da raiz:

```bash
cd segunda_entrega/relatorio
pdflatex main.tex
pdflatex main.tex
```

No Overleaf, utilize o ZIP de fontes disponibilizado junto do relatório, preservando `main.tex` e a pasta de figuras nas posições esperadas.

## 9. Conclusões e limitações

- A presença de defeito não implica aumento uniforme do RMS. As características temporais e espectrais descrevem aspectos complementares do sinal.
- Resolução espectral, janelamento, frequência de amostragem e filtragem anti-aliasing influenciam diretamente a representação das vibrações.
- A separação observada em quatro ensaios não se mantém integralmente na base ampliada. O modelo espectral oferece o melhor equilíbrio entre reconhecimento de saudáveis e detecção de defeitos no protocolo principal.
- A ausência de calibração confirmada limita a interpretação física das amplitudes; sem RPM confirmado, os picos não devem ser atribuídos a rotações ou harmônicos específicos.
- O desbalanceamento das classes e a associação entre condição da hélice e data de coleta limitam a interpretação das métricas. O controle por dia indica que o modelo ainda não é validado para novas condições de aquisição.

Como continuidade, recomenda-se realizar coletas de hélices saudáveis e defeituosas sob as mesmas condições em diferentes dias e avaliar os modelos em sessões independentes, inclusive para validar a escolha da duração da janela. O sistema constitui uma investigação acadêmica, não uma solução de diagnóstico operacional já validada.

## 10. Referências

- UNIVERSIDADE FEDERAL DE PERNAMBUCO. *Projeto de CIN0020 – Sinais e Sistemas: análise de sinais de vibração de drones e classificação de condições das hélices*. Centro de Informática, 2026. Documento de orientação da disciplina.
- ISMAIL, M. A. A.; ELSHAAR, M. E.; ABDALLA, A.; QUAN, Q. *DronePropB: Ground Testing Dataset for Commercial Drones with Defective Propellers*. Mendeley Data, v1, 2024. [Dataset](https://data.mendeley.com/datasets/xkvfjmm8zg/1) · [DOI: 10.17632/xkvfjmm8zg.1](https://doi.org/10.17632/xkvfjmm8zg.1).
- CHEN, T.; GUESTRIN, C. *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2016, p. 785–794. [DOI: 10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785).

Os dados originais do DronePropB são distribuídos sob licença CC BY 4.0. A tabela de janelas da segunda entrega é derivada desses sinais por seleção de registros, janelamento e extração de características.
