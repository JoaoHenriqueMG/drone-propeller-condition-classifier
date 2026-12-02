
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import find_peaks

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================

PASTA_DADOS = Path(
    "DronePropB Ground Testing Dataset"
)

PASTA_SAIDA = Path("resultados/resolucao_espectral")
PASTA_GRAFICOS = PASTA_SAIDA / "graficos"
PASTA_ESPECTROS = PASTA_SAIDA / "espectros"

PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)
PASTA_ESPECTROS.mkdir(parents=True, exist_ok=True)

arquivos = {
    "Saudavel": "F0_SV0_SP3_C1_R1.mat",
    "F1": "F1_SV3_SP3_C1.mat",
    "F2": "F2_SV3_SP3_C1.mat",
    "F3": "F3_SV3_SP3_C1.mat"
}

FS_ESPERADA = 10000.0

INICIO = 14.0
DURACOES = [0.5, 2.0]

# Faixa ampliada para comparação dos picos
FREQ_MAX_GRAFICO = 650

# ==========================================
# 2. FUNÇÃO PARA CARREGAR O REGISTRO
# ==========================================

def carregar_sinal(nome):
    dados = loadmat(
        PASTA_DADOS / nome,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["AccData"]
    )

    acc = dados["AccData"]

    sinal = np.asarray(
        acc.Vib_Data, dtype=float
    ).ravel()

    fs = float(acc.samplingRate)

    if not np.isclose(fs, FS_ESPERADA):
        raise ValueError("Frequência de amostragem inesperada")

    if not np.all(np.isfinite(sinal)):
        raise ValueError("Sinal contém amostras inválidas")

    return sinal, fs


# ==========================================
# 3. FUNÇÃO PARA CALCULAR FFT
# ==========================================

def calcular_fft(x, fs):

    N = len(x)

    # Remover média
    x = x - np.mean(x)

    # FFT para sinal real
    X = np.fft.rfft(x)

    # Eixo das frequências
    f = np.fft.rfftfreq(N, d=1/fs)

    # Magnitude unilateral normalizada
    magnitude = np.abs(X) / N

    if N % 2 == 0:
        magnitude[1:-1] *= 2
    else:
        magnitude[1:] *= 2

    delta_f = fs / N

    return f, magnitude, delta_f


# ==========================================
# 4. IDENTIFICAR PICOS PRINCIPAIS
# ==========================================

def identificar_picos(f, magnitude, delta_f):

    # Analisar a faixa que será mostrada
    mascara = (f > 0) & (f <= FREQ_MAX_GRAFICO)

    freq = f[mascara]
    mag = magnitude[mascara]

    # Máximos locais com destaque mínimo
    distancia = max(1, int(round(8 / delta_f)))

    picos, _ = find_peaks(
        mag,
        prominence=0.03 * np.max(mag),
        distance=distancia
    )

    # Ordenar por magnitude
    picos = sorted(
        picos,
        key=lambda i: mag[i],
        reverse=True
    )

    return [
        (freq[i], mag[i])
        for i in picos[:5]
    ]


# ==========================================
# 5. PROCESSAR OS QUATRO REGISTROS
# ==========================================

resumo = []
tabela_picos = []

for condicao, arquivo in arquivos.items():

    sinal, fs = carregar_sinal(arquivo)

    resultados_duracoes = []

    for duracao in DURACOES:

        N = int(round(duracao * fs))
        indice_inicio = int(round(INICIO * fs))
        indice_fim = indice_inicio + N

        # Extrair trecho do registro original
        trecho = sinal[indice_inicio:indice_fim]

        if len(trecho) != N:
            raise ValueError("Trecho incompleto")

        # Calcular FFT
        f, magnitude, delta_f = calcular_fft(
            trecho, fs
        )

        resultados_duracoes.append({
            "duracao": duracao,
            "f": f,
            "magnitude": magnitude,
            "delta_f": delta_f
        })

        # Salvar o espectro completo
        df_fft = pd.DataFrame({
            "frequencia_hz": f,
            "magnitude_unilateral": magnitude
        })

        nome_csv = (
            f"{Path(arquivo).stem}_"
            f"duracao_{duracao:.1f}s.csv"
        )

        df_fft.to_csv(
            PASTA_ESPECTROS / nome_csv,
            index=False
        )

        # Identificar picos mais intensos
        picos = identificar_picos(
            f, magnitude, delta_f
        )

        for ordem, (freq_pico, mag_pico) in enumerate(
            picos, start=1
        ):
            tabela_picos.append({
                "condicao": condicao,
                "arquivo_origem": arquivo,
                "duracao_s": duracao,
                "ordem_pico": ordem,
                "frequencia_hz": freq_pico,
                "magnitude": mag_pico
            })

        # Informações do experimento
        resumo.append({
            "condicao": condicao,
            "arquivo_origem": arquivo,
            "inicio_s": INICIO,
            "fim_s": INICIO + duracao,
            "duracao_s": duracao,
            "fs_hz": fs,
            "n_amostras": N,
            "delta_f_hz": delta_f,
            "nyquist_hz": fs / 2
        })

    # ======================================
    # 6. GRÁFICOS COMPARATIVOS
    # ======================================

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5),
        sharex=True,
        sharey=True,
        constrained_layout=True
    )

    for ax, resultado in zip(
        axes, resultados_duracoes
    ):

        f = resultado["f"]
        mag = resultado["magnitude"]
        T = resultado["duracao"]
        delta_f = resultado["delta_f"]

        ax.plot(f, mag, linewidth=1)

        ax.set_xlim(0, FREQ_MAX_GRAFICO)

        ax.set_title(
            f"T = {T} s | Δf = {delta_f:g} Hz"
        )

        ax.set_xlabel("Frequência (Hz)")
        ax.set_ylabel("Magnitude (U)")

        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"Resolução espectral — {condicao}",
        fontsize=14
    )

    fig.savefig(
        PASTA_GRAFICOS /
        f"resolucao_{condicao}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"{condicao}: comparação salva")


# ==========================================
# 7. SALVAR AS TABELAS
# ==========================================

df_resumo = pd.DataFrame(resumo)
df_picos = pd.DataFrame(tabela_picos)

df_resumo.to_csv(
    PASTA_SAIDA / "resumo_resolucao.csv",
    index=False,
    encoding="utf-8-sig"
)

df_picos.to_csv(
    PASTA_SAIDA / "principais_picos.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 8. EXIBIR RESULTADOS
# ==========================================

print("\nEXPERIMENTO CONCLUÍDO")

print("\nRESUMO DA RESOLUÇÃO")
print(df_resumo.to_string(index=False))

print("\nPRINCIPAIS PICOS")
print(df_picos.to_string(index=False))

print("\nArquivos salvos em:")
print(PASTA_SAIDA.resolve())
