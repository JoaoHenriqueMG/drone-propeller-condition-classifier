
from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================

PASTA_ESPECTROS = Path("resultados/espectros")
PASTA_SAIDA = Path("resultados")

INDICE = PASTA_ESPECTROS / "indice_espectros.csv"

SAIDA_CARACTERISTICAS = (
    PASTA_SAIDA / "caracteristicas_espectrais.csv"
)

SAIDA_RESUMO = (
    PASTA_SAIDA / "resumo_espectral_por_registro.csv"
)

FS_ESPERADA = 10000.0
N_ESPERADO = 10000

# Bandas escolhidas (Hz)
BANDAS = {
    "b1": (0, 200),
    "b2": (200, 600),
    "b3": (600, 5000)
}

# ==========================================
# 2. FUNÇÃO DE EXTRAÇÃO
# ==========================================

def extrair_caracteristicas(f, magnitude, potencia):

    # Excluir a componente DC das medidas globais
    # pois ela foi removida no cálculo da FFT
    mascara = f > 0

    f_validas = f[mascara]
    mag_validas = magnitude[mascara]
    pot_validas = potencia[mascara]

    potencia_total = np.sum(pot_validas)

    if potencia_total <= 0:
        raise ValueError("Espectro sem potência variável.")

    # ======================================
    # FREQUÊNCIA E MAGNITUDE DOMINANTES
    # ======================================

    indice_pico = np.argmax(mag_validas)

    freq_dominante = f_validas[indice_pico]
    mag_dominante = mag_validas[indice_pico]

    # ======================================
    # POTÊNCIA NAS TRÊS BANDAS
    # ======================================

    potencias_bandas = {}

    for nome, (inicio, fim) in BANDAS.items():

        if nome == "b3":
            mascara_banda = (
                (f > inicio) | np.isclose(f, inicio)
            ) & (f <= fim)
        else:
            mascara_banda = (
                (f >= inicio) & (f < fim)
            )

        potencias_bandas[nome] = np.sum(
            potencia[mascara_banda]
        )

    b1 = potencias_bandas["b1"]
    b2 = potencias_bandas["b2"]
    b3 = potencias_bandas["b3"]

    # Fração da potência total
    frac_b1 = b1 / potencia_total
    frac_b2 = b2 / potencia_total
    frac_b3 = b3 / potencia_total

    # Conferir se as bandas cobrem toda a
    # potência das componentes positivas
    if not np.isclose(
        b1 + b2 + b3,
        potencia_total,
        rtol=1e-8,
        atol=1e-12
    ):
        raise ValueError("Potência das bandas inconsistente.")

    # ======================================
    # CENTROIDE ESPECTRAL
    # ======================================

    centroide = (
        np.sum(f_validas * pot_validas)
        / potencia_total
    )

    # ======================================
    # ENTROPIA ESPECTRAL NORMALIZADA
    # ======================================

    probabilidades = pot_validas / potencia_total

    # Evitar log(0)
    p_nao_nulas = probabilidades[
        probabilidades > 0
    ]

    entropia = -np.sum(
        p_nao_nulas * np.log(p_nao_nulas)
    )

    entropia /= np.log(len(probabilidades))

    # ======================================
    # LARGURA DE BANDA ESPECTRAL
    # ======================================

    largura_banda = np.sqrt(
        np.sum(
            ((f_validas - centroide)**2)
            * pot_validas
        ) / potencia_total
    )

    # ======================================
    # PLANICIDADE ESPECTRAL
    # ======================================

    # Piso numérico para evitar log(0)
    piso = max(
        np.max(pot_validas) * 1e-12,
        np.finfo(float).tiny
    )

    media_geometrica = np.exp(
        np.mean(
            np.log(np.maximum(pot_validas, piso))
        )
    )

    media_aritmetica = np.mean(pot_validas)

    planicidade = (
        media_geometrica / media_aritmetica
    )

    return {
        "freq_dominante_hz": freq_dominante,
        "mag_dominante": mag_dominante,

        "potencia_b1": b1,
        "potencia_b2": b2,
        "potencia_b3": b3,

        "fracao_b1": frac_b1,
        "fracao_b2": frac_b2,
        "fracao_b3": frac_b3,

        "centroide_hz": centroide,
        "entropia_espectral": entropia,

        "largura_banda_hz": largura_banda,
        "planicidade_espectral": planicidade
    }


# ==========================================
# 3. LER ÍNDICE DOS ESPECTROS
# ==========================================

df_indice = pd.read_csv(INDICE)

resultados = []

for _, registro in df_indice.iterrows():

    # Localizar FFT já calculada
    caminho_fft = Path(registro["caminho_fft"])

    if not caminho_fft.is_file():
        caminho_fft = (
            PASTA_ESPECTROS
            / Path(registro["arquivo_origem"]).stem
            / registro["arquivo_fft"]
        )

    if not caminho_fft.is_file():
        raise FileNotFoundError(caminho_fft)

    # Ler espectro
    df_fft = pd.read_csv(caminho_fft)

    frequencias = df_fft[
        "frequencia_hz"
    ].to_numpy(dtype=float)

    magnitude = df_fft[
        "magnitude_unilateral"
    ].to_numpy(dtype=float)

    potencia = df_fft[
        "potencia_por_bin"
    ].to_numpy(dtype=float)

    # ======================================
    # 4. VALIDAR ESPECTRO
    # ======================================

    fs = float(registro["fs_hz"])
    N = int(registro["n_amostras"])

    if not np.isclose(fs, FS_ESPERADA):
        raise ValueError("Taxa de amostragem incorreta.")

    if N != N_ESPERADO:
        raise ValueError("Número de amostras incorreto.")

    if len(frequencias) != N // 2 + 1:
        raise ValueError("Tamanho do espectro incorreto.")

    if not np.all(np.isfinite(
        np.column_stack(
            [frequencias, magnitude, potencia]
        )
    )):
        raise ValueError("Valores inválidos no espectro.")

    if np.any(potencia < 0):
        raise ValueError("Potência negativa no espectro.")

    if not np.allclose(
        frequencias,
        np.fft.rfftfreq(N, d=1/fs)
    ):
        raise ValueError("Eixo de frequências incorreto.")

    # ======================================
    # 5. EXTRAIR CARACTERÍSTICAS
    # ======================================

    features = extrair_caracteristicas(
        frequencias,
        magnitude,
        potencia
    )

    resultados.append({
        "condicao": registro["condicao"],
        "arquivo_origem": registro["arquivo_origem"],
        "arquivo_janela": registro["arquivo_janela"],
        "numero_janela": registro["numero_janela"],
        "inicio_s": registro["inicio_s"],
        "fim_s": registro["fim_s"],
        "fs_hz": fs,
        "n_amostras": N,
        "delta_f_hz": fs / N,
        **features
    })

# ==========================================
# 6. SALVAR TODAS AS JANELAS
# ==========================================

df_resultados = pd.DataFrame(resultados)

df_resultados.to_csv(
    SAIDA_CARACTERISTICAS,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 7. RESUMO POR REGISTRO
# ==========================================

resumo = (
    df_resultados
    .groupby(["condicao", "arquivo_origem"], as_index=False)
    .agg(
        n_janelas=("numero_janela", "size"),

        freq_dom_mediana=("freq_dominante_hz", "median"),
        magnitude_media=("mag_dominante", "mean"),

        potencia_b1_media=("potencia_b1", "mean"),
        potencia_b2_media=("potencia_b2", "mean"),
        potencia_b3_media=("potencia_b3", "mean"),

        fracao_b1_media=("fracao_b1", "mean"),
        fracao_b2_media=("fracao_b2", "mean"),
        fracao_b3_media=("fracao_b3", "mean"),

        centroide_medio=("centroide_hz", "mean"),
        entropia_media=("entropia_espectral", "mean"),

        largura_banda_media=("largura_banda_hz", "mean"),
        planicidade_media=("planicidade_espectral", "mean")
    )
)

resumo.to_csv(
    SAIDA_RESUMO,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 8. EXIBIR RESULTADOS
# ==========================================

print("\nEXTRAÇÃO ESPECTRAL CONCLUÍDA")
print("Total de janelas:", len(df_resultados))

print("\nJanelas por condição:")
print(df_resultados.groupby("condicao").size())

print("\nPrimeiras linhas:")
print(df_resultados.head().to_string(index=False))

print("\nRESUMO POR REGISTRO:")
print(resumo.round(5).to_string(index=False))

print("\nArquivos salvos:")
print(SAIDA_CARACTERISTICAS)
print(SAIDA_RESUMO)
