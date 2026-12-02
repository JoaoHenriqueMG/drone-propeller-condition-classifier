# Detecção de defeitos em hélices pela vibração

Segunda entrega de Sinais e Sistemas (CIN0020), CIn/UFPE, 2026.2. A pergunta é se os dados de vibração do acelerômetro externo distinguem hélices saudáveis de defeituosas em bancada. O modelo adotado é o **XGBoost binário espectral original**, identificado por `B_espectro`. As outras duas representações usam o mesmo algoritmo, as mesmas divisões e a mesma regra de decisão.

[Relatório técnico em PDF](relatorio/relatorio_segunda_entrega.pdf) · [Fonte LaTeX](relatorio/main.tex) · [Métricas](resultados/metricas.csv) · [Previsões por gravação](resultados/previsoes_por_gravacao.csv)

## Resultados por gravação

As seis rodadas produzem duas decisões externas por gravação. Há 36 avaliações F0 e 162 avaliações F1/F2/F3. A classe positiva é defeito.

| Representação | Atributos | Acurácia | Precisão | Recall | F1 de defeito | Especificidade | Ac. balanceada | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A. Tempo | 8 | 79,8% | 81,8% | 96,9% | 88,7% | 2,8% | 49,8% | 0,653 |
| **B. Espectro** | **15** | **89,4%** | **90,3%** | **97,5%** | **93,8%** | **52,8%** | **75,2%** | **0,843** |
| C. Tempo e espectro | 23 | 87,9% | 89,2% | 96,9% | 92,9% | 47,2% | 72,1% | 0,851 |

![Matrizes de confusão dos três modelos, com contagens e porcentagens por classe real](figuras/matrizes_confusao.png)

Com apenas o tempo houve 35 falsos alarmes e cinco defeitos perdidos. O espectro reduziu esses números para 17 e quatro. A combinação produziu 19 e cinco. Nas divisões principais, as sessões de aquisição podem aparecer em ambos os lados, sempre com gravações diferentes. Ao retirar um dia inteiro de cada vez, B detectou 0/54 defeitos em 25 de setembro e 18/27 em 29 de setembro. Isso limita o alcance da conclusão sobre novas coletas.

## Executar

Use Python 3.12 em um ambiente virtual. A partir de **qualquer sistema**, entre nesta pasta (a que contém `executar.py`) e execute o primeiro comando. Para ativar o ambiente, use `source .venv/bin/activate` no Linux/macOS ou `.venv\Scripts\Activate.ps1` no PowerShell do Windows.

```bash
python -m venv .venv
```

Com o ambiente ativo, instale as versões utilizadas e rode o benchmark com as características distribuídas no pacote.

```bash
python -m pip install -r requirements.txt
python executar.py
```

Esse caminho retreina A, B e C nas seis divisões e nos dois controles por data. Ele confere B contra os escores históricos por gravação, recalcula métricas e votos, regenera as distribuições e as matrizes, e reajusta três modelos nos 99 registros. O comando funciona com os arquivos incluídos e dispensa o download dos sinais.

### Começar pelos sinais originais

Baixe a versão 1 da base na página do projeto, usando a opção de download do conjunto completo. O ZIP de origem contém 111 arquivos MATLAB. O script aceita o ZIP ou a pasta descompactada. [DronePropB v1 no Mendeley Data](https://data.mendeley.com/datasets/xkvfjmm8zg/1)

```bash
python executar.py --dados "/caminho/DronePropB.zip" --comparar-janelas
```

O comando confere os hashes, extrai as janelas do piezo, executa a classificação, refaz todos os gráficos e reproduz a comparação histórica de 0,1 a 2 s. O argumento `--comparar-janelas` acrescenta apenas o estudo exploratório de duração. Para usar os dados já presentes no repositório da primeira entrega, a partir da pasta desta entrega, o comando equivalente é:

```bash
python executar.py --dados "../DronePropB Ground Testing Dataset" --comparar-janelas
```

### Aplicar o modelo adotado

```bash
python src/prever.py "/caminho/gravacao.mat"
```

O comando retorna a classe, a mediana dos escores por bloco, quantos blocos votaram em defeito e o número total de blocos. O formato reproduz os registros de 20 ou 60 s com `AccData.Vib_Data` e `samplingRate=10000`. O arquivo usado para inferência é `modelos/B_espectro_99.json`, reajustado em todos os registros. As métricas publicadas vêm dos ajustes por rodada.

## Organização

| Caminho | Conteúdo |
|---|---|
| `dados/inventario_DronePropB.csv` | 111 arquivos, metadados, duração, verificação do tempo, hash e decisão de inclusão. |
| `dados/seis_divisoes_DronePropB.csv` | Os 99 IDs únicos usados, os rótulos e as seis colunas de treino/teste. |
| `dados/janelas_500ms.csv.gz` | Tabela com 9.480 linhas, uma por janela. Inclui ID, intervalo de tempo com fim exclusivo, classe e 24 descritores calculados, incluindo potência média. |
| `dados/referencia_historica_B.csv` | Escores e decisões históricos do protocolo espectral nas seis rodadas e nos dois dias retidos. Usado apenas na conferência após o treino. |
| `src/sinais.py`, `src/extrair.py` | Leitura de ZIP/pasta, verificação e extração temporal e espectral. |
| `src/avaliar.py`, `src/prever.py` | Treino, agregação e avaliação dos três modelos; inferência com B. |
| `src/figuras.py`, `src/comparar_janelas.py` | Gráficos e tabelas da análise de sinais, mais reprodução do estudo de duração. |
| `resultados/` | Métricas gerais e por rodada, controle por data, escores e votos dos blocos, tabelas de sinais e estudo de duração. |
| `figuras/` | Seis figuras em PNG usadas no relatório, incluindo as três matrizes no mesmo painel comparativo. |
| `modelos/` | Três modelos reajustados e configuração JSON com a ordem exata das entradas. |
| `relatorio/` | PDF final e fonte LaTeX. |

Para ler a tabela de janelas no Python, use `pandas.read_csv("dados/janelas_500ms.csv.gz")`. As colunas de entrada de A, B e C estão em `modelos/configuracao.json`. Os CSVs usam vírgula para separar campos e ponto decimal.

## Dos ensaios às previsões

1. **Seleção.** Excluímos três SP0/C4 e nove duplicatas integrais dos saudáveis C1/C2. Restam 18 F0 e 27 de cada F1, F2 e F3. O canal é o piezoelétrico principal. A unidade e a orientação física do canal não constam dos campos da aquisição. Usamos unidades nativas.
2. **Tempo e espectro.** Cada janela contígua tem 5.000 amostras. A potência média continua na tabela para consulta e satisfaz potência = RMS². O modelo A usa os outros oito descritores temporais. Em B, a FFT principal usa sinal centrado e janela retangular. Quatro sub-bandas usam Hann e a potência total acima de 600 Hz como denominador. C concatena as entradas de A e B.
3. **Treino.** O XGBoost usa 100 árvores de profundidade 3, taxa de aprendizado 0,1 e objetivo logístico binário. As divisões são duas repetições de três folds por gravação. Cada teste contém dois F0 e três de cada tipo de defeito por velocidade. Todas as janelas de cada gravação seguem juntas.
4. **Decisão.** Calculamos a média dos escores de oito janelas em cada bloco de 4 s. O bloco vota em defeito a partir de 0,5. A maioria dos 5 ou 15 blocos define a saída do registro. A ROC-AUC usa a mediana dos escores dos blocos, antes de aplicar o limiar.
5. **Interpretação.** A primeira entrega descreveu quatro ensaios SP3/C1 com janelas de 1 s. Neles, F1 elevou o RMS, enquanto F2 e F3 o reduziram e elevaram o centroide. A análise ampliada mostra sobreposição entre amplitudes. O relatório apresenta os mesmos achados junto às matrizes e ao controle por data. A janela de 0,5 s surgiu da comparação exploratória histórica nas mesmas divisões. Repetir essas divisões não cria um teste independente da escolha.

## Publicação e LaTeX

O ZIP desta entrega contém a pasta `segunda_entrega/`. Ela pode ser adicionada à raiz do repositório da equipe, ao lado de `src/` e `notebook/` da primeira entrega. No README principal, o link relativo para esta documentação é `[Segunda entrega](segunda_entrega/README.md)`.

O PDF foi compilado com pdfLaTeX. Para recompilar no repositório, execute `pdflatex main.tex` duas vezes dentro de `relatorio/`. Para o Overleaf, importe o ZIP de fontes disponibilizado junto do relatório. Ele contém `main.tex` e a pasta `figuras/` nas posições esperadas.

## Fonte dos dados

Ismail, Mohamed AA; Elshaar, Mohssen E.; Abdalla, Ayman; Quan, Quan. *DronePropB: Ground Testing Dataset for Commercial Drones with Defective Propellers*. Mendeley Data, v1, 2024. Licença dos dados originais: CC BY 4.0. A tabela de janelas é derivada desses sinais por seleção de registros, janelamento e extração de características. [DOI 10.17632/xkvfjmm8zg.1](https://doi.org/10.17632/xkvfjmm8zg.1)
