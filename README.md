# Drone Propeller Condition Classifier

**Análise de sinais de vibração de drones nos domínios do tempo e da frequência**

Projeto desenvolvido para a disciplina de **Sinais e Sistemas (CIN0020)**, do Centro de Informática da Universidade Federal de Pernambuco (UFPE), no período letivo 2026.2.

## 1. Sobre o projeto

Este projeto investiga como alterações nas condições de hélices de drones se manifestam nos sinais de vibração produzidos durante sua operação.

A proposta consiste em aplicar técnicas de processamento digital de sinais para caracterizar vibrações mecânicas, identificar diferenças entre registros de hélices saudáveis e defeituosas e avaliar a contribuição de características extraídas nos domínios do tempo e da frequência.

A análise utiliza o **DronePropB — Ground Testing Dataset for Commercial Drones with Defective Propellers**, disponibilizado no Mendeley Data.

O projeto foi organizado em duas etapas acadêmicas:

- **Primeira entrega — Análise de sinais:** preparação dos registros, extração de características temporais e espectrais, visualizações, estudo da resolução espectral, demonstração de aliasing e investigação adicional.
- **Segunda entrega — Classificação:** utilização das características extraídas em modelos supervisionados, com comparação entre atributos temporais, espectrais e combinados, avaliação em registros independentes e análise de desempenho.

**Estado atual:** a implementação documentada neste repositório concentra-se na primeira entrega. O treinamento e a avaliação de classificadores constituem uma etapa posterior.

## 2. Objetivos

O objetivo geral é analisar quantitativamente sinais de vibração e investigar quais informações podem ser úteis para caracterizar diferentes condições de hélices.

Os objetivos específicos são:

1. Selecionar registros de vibração comparáveis.
2. Verificar os parâmetros de aquisição e preparar os sinais.
3. Dividir os registros em janelas temporais para análise.
4. Extrair medidas estatísticas no domínio do tempo.
5. Aplicar a Transformada Discreta de Fourier por meio da FFT.
6. Extrair medidas relacionadas à distribuição espectral de energia.
7. Investigar resolução espectral, frequência de amostragem e aliasing.
8. Comparar a contribuição e a redundância das características obtidas.
9. Avaliar como a duração das janelas afeta a análise.
10. Preparar uma base metodológica reprodutível para a futura etapa de classificação.

## 3. Estrutura do repositório

A organização atual separa os dados experimentais, os scripts de processamento, o notebook consolidado, os resultados intermediários e o relatório acadêmico.

```text
drone-propeller-condition-classifier/
│
├── DronePropB Ground Testing Dataset/
│   └── ...                      # Arquivos .mat do dataset
│
├── notebook/
│   ├── *.ipynb                 # Análise integrada da primeira entrega
│   └── *.csv                   # Resumos e resultados exportados
│
├── resultados/
│   └── ...                     # CSVs, janelas, espectros e gráficos
│
├── src/
│   └── *.py                    # Scripts Python de processamento
│
├── .gitignore
├── README.md
└── Relatório Parcial - Análise de Sinais de Vibração...
```

A pasta `resultados_notebook/` também pode ser criada durante a execução do notebook. Sua localização depende do diretório de trabalho configurado no ambiente Jupyter.

### 3.1. `DronePropB Ground Testing Dataset/`

Contém os dados de vibração utilizados nas análises.

Os registros são armazenados em arquivos MATLAB (`.mat`) e incluem informações de aquisição e diferentes medições dos sensores do experimento.

O canal principal utilizado neste trabalho é:

```python
AccData.Vib_Data
```

A frequência de amostragem é obtida diretamente dos metadados associados ao registro:

```python
AccData.samplingRate
```

Os sinais selecionados possuem frequência de amostragem de **10.000 Hz** e duração de **60 segundos**.

O conjunto também disponibiliza informações de outros sensores, como IMU, que não foram combinadas diretamente com o canal principal desta primeira análise.

### 3.2. `src/` — Scripts de processamento

Contém a implementação modular do processamento de sinais.

A organização em scripts permite executar, verificar e modificar individualmente cada operação. Entre as funcionalidades desenvolvidas estão:

| Script ou grupo de scripts | Responsabilidade |
|---|---|
| `inspecionar_dados.py` | Inspecionar arquivos e parâmetros de aquisição. |
| `janelar_sinais.py` | Dividir registros em janelas temporais. |
| `extrair_caracteristicas_temporais.py` | Calcular características estatísticas temporais. |
| `calcular_fft_janelas.py` | Calcular a FFT das janelas. |
| `extrair_caracteristicas_espectrais.py` | Extrair atributos no domínio da frequência. |
| `plotar_*.py` | Gerar visualizações dos sinais e resultados. |
| `analisar_resolucao_espectral.py` | Investigar a relação entre duração da janela e resolução espectral. |
| `analisar_aliasing.py` | Analisar os efeitos da redução da frequência de amostragem. |

O fluxo modular parte dos registros originais e produz arquivos intermediários que podem ser utilizados pelas etapas seguintes.

Essa abordagem é útil para depuração, validação isolada dos cálculos, experimentação e reaproveitamento de funções.

As análises de comparação entre domínios e de influência do tamanho da janela também foram desenvolvidas na revisão do projeto e incorporadas ao notebook consolidado.

### 3.3. `resultados/` — Resultados dos scripts

Armazena os artefatos produzidos pelos scripts de `src/`.

Seu conteúdo inclui, conforme a etapa executada:

- Janelas extraídas dos sinais.
- Índices e informações de rastreabilidade.
- Características temporais e espectrais.
- Espectros de frequência e dados intermediários.
- Tabelas de resultados em CSV.
- Gráficos em PNG.
- Resultados dos experimentos de resolução espectral e aliasing.

Essa pasta preserva os resultados individuais do fluxo de processamento.

Ela é especialmente útil quando se deseja investigar uma janela específica, conferir um cálculo ou examinar dados que não são apresentados diretamente no relatório final.

### 3.4. `notebook/` — Análise integrada

Contém o notebook Jupyter da primeira entrega e resultados associados.

O notebook foi desenvolvido a partir das funcionalidades existentes nos scripts da equipe, incorporando correções metodológicas, validações matemáticas e análises complementares.

Diferentemente do fluxo de scripts, o notebook reúne o processamento em uma sequência organizada, contendo:

- Explicações teóricas em Markdown.
- Configuração dos parâmetros experimentais.
- Leitura e validação dos dados.
- Funções de processamento.
- Equações e definições das características.
- Tabelas de resultados.
- Visualizações dos sinais.
- Comparações entre condições.
- Discussão dos resultados e suas limitações.

O notebook recalcula as características diretamente a partir dos arquivos `.mat`. Portanto, **não depende dos CSVs intermediários produzidos pelos scripts de `src/`** para realizar sua análise principal.

Os arquivos CSV existentes na pasta `notebook/` podem ser utilizados para consultar resultados previamente exportados sem necessariamente reexecutar todo o processamento.

### 3.5. Relatório parcial

O documento localizado na raiz do repositório apresenta formalmente a metodologia, os experimentos, os gráficos selecionados, a discussão dos resultados e as conclusões da primeira entrega.

O relatório foi elaborado em LaTeX e organizado de acordo com os requisitos da disciplina.

Enquanto os códigos permitem reproduzir os cálculos, o relatório concentra a fundamentação científica e a interpretação dos resultados mais relevantes.

---

## 4. Diferenças entre `src/` e `notebook/`

Embora utilizem a mesma base experimental e compartilhem os fundamentos matemáticos, os dois formatos possuem objetivos diferentes.

| Característica | `src/` | `notebook/` |
|---|---|---|
| Organização | Diversos scripts especializados | Fluxo integrado em um notebook |
| Execução | Etapas executadas separadamente | Células executadas sequencialmente |
| Entrada | Dados originais e, em algumas etapas, arquivos intermediários | Arquivos `.mat` originais |
| Saída | CSVs, espectros, gráficos e outros artefatos individuais | Tabelas, gráficos e resumos consolidados |
| Foco | Modularidade e processamento | Reprodutibilidade e apresentação da análise |
| Explicações | Principalmente no código | Código, equações e interpretações em Markdown |
| Depuração | Facilita testar etapas isoladamente | Facilita acompanhar o fluxo completo |
| Aplicação | Desenvolvimento e manutenção das rotinas | Documentação e demonstração da primeira entrega |

### Os resultados devem ser iguais?

**Sim, quando são utilizados os mesmos registros, parâmetros e métodos de cálculo.**

O notebook preserva as principais convenções utilizadas pela equipe, incluindo o janelamento de 1 segundo, a FFT retangular principal e a divisão do espectro em três bandas.

Os resultados temporais e espectrais principais foram recalculados e conferidos com as tabelas anteriormente produzidas.

Diferenças residuais podem ocorrer devido ao arredondamento numérico ou à precisão de exportação dos arquivos CSV.

Entretanto, algumas análises complementares utilizam metodologias específicas, como o emprego da janela de Hann. Nesses casos, diferenças nos valores de características espectrais são esperadas e não representam necessariamente erros.

### Por que manter os dois formatos?

Os scripts e o notebook são complementares.

Os scripts permitem trabalhar diretamente sobre operações individuais e preservar resultados intermediários detalhados. O notebook torna a análise completa mais acessível, documentada e reproduzível.

Assim, o notebook **não substitui integralmente a pasta `src/`**, e a pasta `resultados/` não deve ser confundida com as saídas consolidadas do notebook.

---

## 5. Metodologia experimental

### 5.1. Seleção dos registros

A análise principal considera quatro condições experimentais com a mesma configuração nominal `SP3` e `C1`.

| Condição | Arquivo |
|---|---|
| Saudável (F0) | `F0_SV0_SP3_C1_R1.mat` |
| Defeito F1 | `F1_SV3_SP3_C1.mat` |
| Defeito F2 | `F2_SV3_SP3_C1.mat` |
| Defeito F3 | `F3_SV3_SP3_C1.mat` |

Os códigos F0, F1, F2 e F3 são utilizados para identificar as condições. SV3 corresponde ao nível de severidade selecionado nos registros defeituosos.

A interpretação física detalhada de todos os códigos experimentais deve ser verificada na documentação original do dataset.

### 5.2. Preparação dos sinais

Cada arquivo selecionado possui:

| Parâmetro | Valor |
|---|---|
| Frequência de amostragem | 10.000 Hz |
| Duração | 60 s |
| Amostras por registro | 600.000 |
| Janela principal | 1 s |
| Amostras por janela | 10.000 |
| Janelas por registro | 60 |
| Total de registros selecionados | 4 |
| Total de janelas | 240 |

As janelas principais são contíguas e não possuem sobreposição.

Os índices das janelas e os arquivos de origem são mantidos para permitir a correspondência entre as análises temporais e espectrais.

### 5.3. Análise no domínio do tempo

Para cada janela, são extraídas sete características principais:

| Característica | Interpretação |
|---|---|
| Média | Componente média do sinal |
| RMS | Intensidade quadrática média da vibração |
| Potência média | Média dos valores quadráticos |
| Desvio padrão | Dispersão das amostras em torno da média |
| Pico absoluto | Maior amplitude em módulo |
| Pico a pico | Diferença entre o maior e o menor valor |
| Fator de crista | Relação entre pico absoluto e RMS |

Para um sinal discreto com \(N\) amostras:

**Valor RMS**

\[
x_{\mathrm{RMS}}=\sqrt{\frac{1}{N}\sum_{n=0}^{N-1}x[n]^2}
\]

**Potência média**

\[
P=\frac{1}{N}\sum_{n=0}^{N-1}x[n]^2
\]

Consequentemente:

\[
P=x_{\mathrm{RMS}}^2
\]

Essa relação evidencia uma redundância matemática entre duas características frequentemente utilizadas em análise de vibrações.

### 5.4. Análise no domínio da frequência

A análise espectral utiliza a Transformada Discreta de Fourier, calculada pela FFT.

A DFT é definida por:

\[
X[k]=\sum_{n=0}^{N-1}x[n]e^{-j2\pi kn/N}
\]

Na análise principal, a componente média é removida antes do cálculo da FFT, utilizando-se uma janela retangular.

São extraídas características como:

- Frequência dominante.
- Magnitude dominante.
- Potência em bandas.
- Centroide espectral.
- Entropia espectral normalizada.

As bandas de frequência utilizadas são:

| Banda | Intervalo |
|---|---|
| B1 | 0 a 200 Hz |
| B2 | 200 a 600 Hz |
| B3 | 600 a 5.000 Hz |

O centroide espectral caracteriza a posição média da distribuição de potência em frequência, enquanto a entropia espectral normalizada descreve a dispersão relativa dessa distribuição.

Também são explorados espectros de magnitude e representações tempo-frequência.

### 5.5. Resolução espectral

A resolução da grade de frequências está relacionada à duração da janela:

\[
\Delta f=\frac{f_s}{N}=\frac{1}{T}
\]

Para uma taxa de 10.000 Hz:

| Duração | Resolução |
|---|---|
| 0,1 s | 10 Hz |
| 0,5 s | 2 Hz |
| 1 s | 1 Hz |
| 2 s | 0,5 Hz |

Janelas maiores produzem uma grade de frequências mais fina, mas também representam intervalos temporais mais longos.

### 5.6. Aliasing

O fenômeno de aliasing é investigado por meio da redução da frequência de amostragem de 10.000 Hz para 500 Hz.

A nova frequência de Nyquist passa a ser:

\[
f_N=\frac{500}{2}=250\ \text{Hz}
\]

São comparadas duas estratégias:

1. Redução da amostragem sem filtragem adequada.
2. Redução com filtragem passa-baixas anti-aliasing.

A segunda estratégia utiliza `scipy.signal.resample_poly`.

O experimento evidencia como componentes acima da nova frequência de Nyquist podem contaminar o espectro observado quando não existe filtragem adequada antes da redução.

### 5.7. Comparação entre os domínios

As características temporais e espectrais são reunidas por registro e índice de janela.

A análise investiga tanto informações complementares quanto redundâncias.

Entre as verificações matemáticas realizadas estão:

\[
P=x_{\mathrm{RMS}}^2
\]

\[
x_{\mathrm{RMS}}^2=\sigma^2+\mu^2
\]

Também é realizada uma verificação da identidade de Parseval, relacionando a potência do sinal centrado à soma das potências de seus componentes espectrais.

### 5.8. Investigação adicional: duração das janelas

Além das análises principais, investigou-se como o comprimento das janelas afeta a estabilidade e a separação das características.

Foram utilizadas as durações:

- 0,1 segundo;
- 0,5 segundo;
- 1 segundo;
- 2 segundos.

As características analisadas incluem RMS, centroide e entropia espectral.

A investigação considera medidas de dispersão e separação descritiva, incluindo AUC.

**Importante:** a AUC calculada sobre janelas dos registros selecionados não constitui uma avaliação de generalização nem representa a acurácia de um modelo de classificação.

Nessa investigação, utiliza-se periodograma com janela de Hann. Seus resultados devem ser interpretados considerando essa diferença em relação à FFT retangular principal.

---

## 6. Resultados principais

A tabela a seguir apresenta médias das características obtidas nas 60 janelas de cada registro, considerando a configuração SP3/C1 selecionada.

| Característica | Saudável | F1 | F2 | F3 |
|---|---:|---:|---:|---:|
| RMS | 0,29382 | 0,48794 | 0,20921 | 0,19549 |
| Centroide (Hz) | 297,12 | 308,79 | 431,29 | 406,34 |
| Entropia normalizada | 0,37139 | 0,38775 | 0,48688 | 0,49350 |
| Fator de crista | 3,40021 | 3,37795 | 4,02170 | 4,23043 |

### Interpretação

O comportamento da amplitude não é uniforme entre os defeitos.

O registro F1 apresenta RMS superior ao saudável, enquanto F2 e F3 apresentam valores inferiores.

Por outro lado, F2 e F3 possuem centroides e entropias espectrais maiores, indicando uma distribuição de potência relativamente deslocada para frequências mais elevadas e mais dispersa.

Esses resultados sugerem que **características temporais e espectrais fornecem informações complementares** para descrever as condições investigadas.

As conclusões são válidas para os registros analisados e não devem ser generalizadas automaticamente para diferentes velocidades, configurações ou aquisições independentes.

---

## 7. Como executar o projeto

### 7.1. Pré-requisitos

Recomenda-se utilizar Python 3 com as seguintes bibliotecas para o notebook:

- NumPy
- Pandas
- SciPy
- Matplotlib
- IPython
- JupyterLab ou Jupyter Notebook

A instalação pode ser realizada por:

```bash
python -m pip install numpy pandas scipy matplotlib ipython jupyterlab
```

Outras dependências eventualmente utilizadas por scripts específicos devem ser verificadas nos respectivos arquivos de `src/`.

### 7.2. Criar um ambiente virtual

Na raiz do repositório:

```bash
python -m venv .venv
```

No Windows:

```powershell
.venv\Scripts\activate
```

No Linux ou macOS:

```bash
source .venv/bin/activate
```

Depois, instale as dependências.

### 7.3. Executar o notebook

Inicie o Jupyter:

```bash
jupyter lab
```

Abra o arquivo `.ipynb` da primeira entrega localizado na pasta `notebook/`.

Execute as células em sequência, utilizando a opção **Run All**.

O notebook procura automaticamente o dataset em locais predefinidos, incluindo o diretório de trabalho atual e seu diretório pai.

Caso a localização automática não encontre os arquivos, configure na célula inicial:

```python
CAMINHO_DATASET = None
```

Substituindo `None` pelo caminho absoluto da pasta ou do ZIP que contém os registros `.mat`, por exemplo:

```python
CAMINHO_DATASET = r"C:\Projetos\drone-propeller-condition-classifier\DronePropB Ground Testing Dataset"
```

O notebook também aceita o caminho de um arquivo ZIP contendo os registros.

A saída é configurada por:

```python
SAIDA = Path("resultados_notebook")
```

Assim, os gráficos e CSVs serão exportados para uma pasta chamada `resultados_notebook` **relativa ao diretório de trabalho da execução**.

Se o Jupyter for iniciado na raiz do repositório, essa pasta será criada na raiz. Se o diretório de trabalho estiver configurado como `notebook/`, ela será criada dentro de `notebook/`.

### 7.4. Executar scripts de `src/`

Os scripts permitem processar as etapas de forma individual, partindo da inspeção dos arquivos até a extração de características e geração dos gráficos.

A sequência conceitual do processamento é:

```text
Arquivos .mat
     |
     v
Inspeção e validação
     |
     v
Janelamento dos sinais
     |
     +---------------------+
     |                     |
     v                     v
Análise temporal       FFT / Análise espectral
     |                     |
     v                     v
Características         Características
temporais               espectrais
     |                     |
     +----------+----------+
                |
                v
     Comparação e visualização
                |
                v
       Resultados e relatório
```

Ao executar scripts separadamente, verifique os caminhos de entrada e saída definidos em cada arquivo. Algumas etapas podem depender de CSVs gerados por etapas anteriores.

Para reproduzir integralmente a primeira entrega em uma única execução, recomenda-se utilizar o notebook.

---

## 8. Organização dos arquivos gerados pelo notebook

O notebook exporta os resultados de acordo com a etapa da análise.

| Prefixo | Conteúdo |
|---|---|
| `01_` | Metadados, registros e índices das janelas |
| `02_` | Características e gráficos temporais |
| `03_` | Características, espectros e experimentos espectrais |
| `04_` | Comparação entre os domínios |
| `05_` | Investigação adicional sobre duração das janelas |

Entre os arquivos gerados estão:

```text
resultados_notebook/
├── 01_indice_janelas.csv
├── 01_metadados.csv
│
├── 02_caracteristicas_temporais.csv
├── 02_resumo_temporal.csv
├── 02_sinais_tempo.png
├── 02_boxplots_temporais.png
│
├── 03_caracteristicas_espectrais.csv
├── 03_resumo_espectral.csv
├── 03_espectros_comparacao.png
├── 03_espectrogramas.png
├── 03_resolucao_espectral.csv
├── 03_aliasing_rmse.csv
│
├── 04_caracteristicas_combinadas.csv
├── 04_resumo_dominios.csv
├── 04_comparacao_dominios.png
│
├── 05_janelas_investigacao.csv
├── 05_resumo_investigacao.csv
├── 05_separacao_descritiva.csv
└── ...
```

Esses arquivos representam resultados recalculados no fluxo integrado.

Por isso, a pasta `resultados_notebook/` não é uma cópia exata de `resultados/`. Parte do conteúdo é equivalente, enquanto outra parte corresponde a análises adicionais e tabelas consolidadas.

---

## 9. Validação e reprodutibilidade

Na revisão da primeira entrega, os cálculos do notebook foram comparados com os resultados dos scripts existentes e com os arquivos MATLAB originais.

As verificações incluíram:

1. Correspondência das janelas com os sinais originais.
2. Consistência dos metadados de amostragem.
3. Igualdade numérica entre potência média e RMS ao quadrado.
4. Relação entre RMS, média e desvio padrão.
5. Normalização da FFT e consistência com Parseval.
6. Correspondência entre características temporais e espectrais da mesma janela.
7. Consistência das potências distribuídas nas bandas.
8. Reexecução dos experimentos complementares.

As principais características temporais e espectrais foram reproduzidas com diferenças limitadas à precisão numérica e ao arredondamento dos arquivos exportados.

### Limitações metodológicas

O recorte principal contém apenas uma aquisição original para cada condição selecionada.

Embora sejam produzidas 240 janelas, isso não significa que existam 240 experimentos independentes. As janelas provenientes do mesmo registro podem apresentar dependência temporal.

Portanto, os resultados desta primeira entrega são predominantemente descritivos.

Também devem ser consideradas a necessidade de confirmação da unidade física do canal de vibração e a interpretação detalhada das configurações experimentais do dataset.

---

## 10. Próximas etapas

O projeto prevê a continuidade para a classificação supervisionada de condições de hélices.

Essa etapa deverá considerar:

- Ampliação da seleção de registros.
- Identificação e controle de possíveis dados duplicados.
- Definição da variável-alvo de classificação.
- Separação entre treinamento e teste por aquisições completas.
- Prevenção de vazamento de dados entre janelas do mesmo registro.
- Comparação entre características temporais, espectrais e combinadas.
- Treinamento de classificadores sob condições equivalentes.
- Avaliação por acurácia, precisão, revocação, F1-score e matrizes de confusão.
- Discussão da capacidade de generalização para registros não utilizados no treinamento.

Essas atividades representam a continuidade planejada e não devem ser confundidas com resultados já obtidos na primeira entrega.

---

## 11. Referências

**Universidade Federal de Pernambuco.** Projeto de Sinais e Sistemas — CIN0020, semestre 2026.2. Documento de orientação da disciplina.

**DronePropB — Ground Testing Dataset for Commercial Drones with Defective Propellers.** Mendeley Data, versão 1.

- [Acessar o dataset no Mendeley Data](https://data.mendeley.com/datasets/xkvfjmm8zg/1)
- [DOI: 10.17632/xkvfjmm8zg.1](https://doi.org/10.17632/xkvfjmm8zg.1)

---

**Universidade Federal de Pernambuco — Centro de Informática**  
**CIN0020 — Sinais e Sistemas | 2026.2**

