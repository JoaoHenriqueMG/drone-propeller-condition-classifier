
from pathlib import Path
import numpy as np
import pandas as pd

# Pasta contendo as janelas
PASTA_JANELAS = Path("resultados/janelas")

# Arquivo de identificação das janelas
CAMINHO_INDICE = PASTA_JANELAS / "indice_janelas.csv"

# Arquivo CSV de saída
CAMINHO_SAIDA = Path(
    "resultados/caracteristicas_temporais.csv"
)

# Ler o índice das 240 janelas
indice = pd.read_csv(CAMINHO_INDICE)

resultados = []

for _, registro in indice.iterrows():

    # Localizar a janela correspondente
    # O índice anterior pode ter sido produzido no Windows. A pasta
    # física sempre é reconstruída a partir da origem, caso necessário.
    caminho = Path(str(registro["caminho_janela"]).replace("\\", "/"))
    if not caminho.is_file():
        caminho = (
            PASTA_JANELAS
            / Path(registro["arquivo_origem"]).stem
            / registro["arquivo_janela"]
        )
    if not caminho.is_file():
        raise FileNotFoundError(f"Janela não encontrada: {caminho}")

    # Ler as amostras da janela
    df_janela = pd.read_csv(caminho)

    x = df_janela["aceleracao"].to_numpy(dtype=float)

    # Verificar os dados
    if len(x) != int(registro["n_amostras"]):
        raise ValueError(f"Tamanho incorreto: {caminho}")

    if not np.all(np.isfinite(x)):
        raise ValueError(f"Valores inválidos: {caminho}")

    if len(x) == 0:
        raise ValueError(f"Janela vazia: {caminho}")

    # =====================================
    # 1. CARACTERÍSTICAS OBRIGATÓRIAS
    # =====================================

    # Média
    media = np.mean(x)

    # Potência média
    potencia_media = np.mean(x**2)

    # RMS
    rms = np.sqrt(potencia_media)

    # Desvio padrão populacional
    desvio_padrao = np.std(x, ddof=0)

    # Pico absoluto
    pico_absoluto = np.max(np.abs(x))

    # Amplitude pico a pico
    pico_a_pico = np.max(x) - np.min(x)

    # Fator de crista
    fator_crista = (
        pico_absoluto / rms if rms > 0 else np.nan
    )

    # =====================================
    # 2. CARACTERÍSTICAS ADICIONAIS
    # =====================================

    # Centralizar o sinal para calcular
    # os momentos estatísticos
    x_centrado = x - media

    if desvio_padrao > 0:

        # Assimetria: terceiro momento padronizado
        assimetria = (
            np.mean(x_centrado**3) / desvio_padrao**3
        )

        # Curtose excedente:
        # quarto momento padronizado menos 3
        curtose = (
            np.mean(x_centrado**4) / desvio_padrao**4
        ) - 3

    else:
        # Não definidas quando a variância é zero
        assimetria = np.nan
        curtose = np.nan

    # =====================================
    # 3. ARMAZENAR OS RESULTADOS
    # =====================================

    resultados.append({
        "condicao": registro["condicao"],
        "arquivo_origem": registro["arquivo_origem"],
        "arquivo_janela": registro["arquivo_janela"],
        "numero_janela": registro["numero_janela"],
        "inicio_s": registro["inicio_s"],
        "fim_s": registro["fim_s"],
        "fs_hz": registro["fs_hz"],
        "n_amostras": len(x),

        "media": media,
        "RMS": rms,
        "potencia_media": potencia_media,
        "desvio_padrao": desvio_padrao,
        "pico_absoluto": pico_absoluto,
        "pico_a_pico": pico_a_pico,
        "fator_crista": fator_crista,
        "assimetria": assimetria,
        "curtose_excesso": curtose
    })

# =====================================
# 4. GERAR CSV FINAL
# =====================================

df_resultados = pd.DataFrame(resultados)

CAMINHO_SAIDA.parent.mkdir(
    parents=True,
    exist_ok=True
)

df_resultados.to_csv(
    CAMINHO_SAIDA,
    index=False
)

# =====================================
# 5. EXIBIR RESUMO
# =====================================

print("\nEXTRAÇÃO CONCLUÍDA")

print("Total de janelas:", len(df_resultados))

print("\nJanelas por condição:")
print(df_resultados.groupby("condicao").size())

print("\nPrimeiras linhas:")
print(df_resultados.head().to_string(index=False))

print("\nValores inválidos por característica:")
print(df_resultados.isna().sum())

print("\nArquivo salvo em:")
print(CAMINHO_SAIDA)
