from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================

PASTA_JANELAS = Path("resultados/janelas")
PASTA_FFT = Path("resultados/espectros")
PASTA_GRAFICOS = Path("resultados/figuras_fft")

PASTA_FFT.mkdir(parents=True, exist_ok=True)
PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)

INDICE = PASTA_JANELAS / "indice_janelas.csv"

FS_ESPERADA = 10000
DURACAO_JANELA = 1.0

# Janela escolhida apenas para os gráficos
JANELA_EXEMPLO = 15

ORDEM_CONDICOES = ["Saudavel", "F1", "F2", "F3"]

# ==========================================
# 2. FUNÇÃO PARA CALCULAR A FFT
# ==========================================

def calcular_fft(x, fs):

    N = len(x)

    # Remover componente média
    x_centrado = x - np.mean(x)

    # Calcular FFT unilateral
    X = np.fft.rfft(x_centrado)

    # Construir eixo de frequências
    frequencias = np.fft.rfftfreq(N, d=1/fs)

    # Normalização da magnitude unilateral
    magnitude = np.abs(X) / N

    if N % 2 == 0:
        magnitude[1:-1] *= 2
    else:
        magnitude[1:] *= 2

    # Potência média por componente de frequência
    potencia_bin = (np.abs(X) / N)**2

    if N % 2 == 0:
        potencia_bin[1:-1] *= 2
    else:
        potencia_bin[1:] *= 2

    # Verificação usando Parseval
    potencia_tempo = np.mean(x_centrado**2)
    potencia_frequencia = np.sum(potencia_bin)

    if not np.isclose(
        potencia_tempo,
        potencia_frequencia,
        rtol=1e-9,
        atol=1e-12
    ):
        raise ValueError("Erro na verificação de Parseval")

    return frequencias, X, magnitude, potencia_bin


# ==========================================
# 3. LER O ÍNDICE DAS JANELAS
# ==========================================

df_indice = pd.read_csv(INDICE)

registros_espectros = []
espectros_exemplo = {}

for _, registro in df_indice.iterrows():

    condicao = registro["condicao"]
    arquivo_origem = registro["arquivo_origem"]
    nome_janela = registro["arquivo_janela"]
    numero_janela = int(registro["numero_janela"])

    fs = float(registro["fs_hz"])

    # Localizar CSV da janela
    caminho_janela = Path(registro["caminho_janela"])

    if not caminho_janela.is_file():
        caminho_janela = (
            PASTA_JANELAS
            / Path(arquivo_origem).stem
            / nome_janela
        )

    # Ler amostras do domínio do tempo
    df_janela = pd.read_csv(caminho_janela)

    x = df_janela["aceleracao"].to_numpy(dtype=float)

    # ======================================
    # 4. CONFERIR A JANELA
    # ======================================

    if not np.isclose(fs, FS_ESPERADA):
        raise ValueError(f"Taxa inesperada: {nome_janela}")

    N_esperado = int(round(fs * DURACAO_JANELA))

    if len(x) != N_esperado:
        raise ValueError(f"Tamanho incorreto: {nome_janela}")

    if not np.isfinite(x).all():
        raise ValueError(f"Valores inválidos: {nome_janela}")

    # ======================================
    # 5. CALCULAR FFT
    # ======================================

    frequencias, X, magnitude, potencia = calcular_fft(
        x, fs
    )

    # ======================================
    # 6. SALVAR ESPECTRO EM CSV
    # ======================================

    # Pasta específica do registro de origem
    pasta_registro = (
        PASTA_FFT / Path(arquivo_origem).stem
    )

    pasta_registro.mkdir(
        parents=True, exist_ok=True
    )

    nome_fft = f"{Path(nome_janela).stem}_fft.csv"
    caminho_fft = pasta_registro / nome_fft

    df_fft = pd.DataFrame({
        "frequencia_hz": frequencias,
        "fft_real": X.real,
        "fft_imaginaria": X.imag,
        "magnitude_unilateral": magnitude,
        "potencia_por_bin": potencia
    })

    df_fft.to_csv(
        caminho_fft,
        index=False,
        float_format="%.12g"
    )

    # ======================================
    # 7. PRESERVAR ORIGEM DO ESPECTRO
    # ======================================

    registros_espectros.append({
        "condicao": condicao,
        "arquivo_origem": arquivo_origem,
        "arquivo_janela": nome_janela,
        "arquivo_fft": nome_fft,
        "caminho_fft": str(caminho_fft),
        "numero_janela": numero_janela,
        "inicio_s": registro["inicio_s"],
        "fim_s": registro["fim_s"],
        "fs_hz": fs,
        "n_amostras": len(x),
        "delta_f_hz": fs / len(x),
        "nyquist_hz": fs / 2,
        "media_removida": True,
        "normalizacao": "magnitude unilateral / N"
    })

    # Guardar apenas uma janela para os gráficos
    if numero_janela == JANELA_EXEMPLO:
        espectros_exemplo[condicao] = (
            frequencias, magnitude
        )

# ==========================================
# 8. SALVAR ÍNDICE GERAL
# ==========================================

df_espectros = pd.DataFrame(registros_espectros)

df_espectros.to_csv(
    PASTA_FFT / "indice_espectros.csv",
    index=False
)

print("\nFFT CONCLUÍDA")
print("Espectros gerados:", len(df_espectros))

print("\nEspectros por condição:")
print(df_espectros.groupby("condicao").size())

print("\nFrequência de amostragem:", FS_ESPERADA, "Hz")
print("Duração da janela:", DURACAO_JANELA, "s")
print("Resolução nominal:", 1 / DURACAO_JANELA, "Hz")
print("Nyquist:", FS_ESPERADA / 2, "Hz")


# ==========================================
# 9. PLOTAR ESPECTROS DE EXEMPLO
# ==========================================

for limite, nome_saida in [
    (5000, "01_espectros_completos.png"),
    (1000, "02_espectros_zoom_1000hz.png")
]:

    fig, axes = plt.subplots(
        4, 1,
        figsize=(13, 10),
        sharex=True,
        sharey=True,
        constrained_layout=True
    )

    for ax, condicao in zip(
        axes, ORDEM_CONDICOES
    ):

        f, mag = espectros_exemplo[condicao]

        mascara = f <= limite

        ax.plot(
            f[mascara],
            mag[mascara],
            linewidth=0.9
        )

        ax.set_title(condicao)
        ax.set_ylabel("Magnitude (U)")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, limite)

    axes[-1].set_xlabel("Frequência (Hz)")

    fig.suptitle(
        f"FFT — Janela {JANELA_EXEMPLO:03d}",
        fontsize=14
    )

    fig.savefig(
        PASTA_GRAFICOS / nome_saida,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 10. COMPARAR AS QUATRO CONDIÇÕES
# ==========================================

fig, ax = plt.subplots(figsize=(13, 5))

for condicao in ORDEM_CONDICOES:

    f, mag = espectros_exemplo[condicao]

    mascara = f <= 1000

    ax.plot(
        f[mascara],
        mag[mascara],
        linewidth=1,
        alpha=0.8,
        label=condicao
    )

ax.set_title(
    f"Comparação espectral — Janela {JANELA_EXEMPLO:03d}"
)

ax.set_xlabel("Frequência (Hz)")
ax.set_ylabel("Magnitude (U)")
ax.set_xlim(0, 1000)
ax.grid(True, alpha=0.3)
ax.legend()

fig.savefig(
    PASTA_GRAFICOS / "03_comparacao_espectral.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nTodos os espectros e gráficos foram salvos.")
