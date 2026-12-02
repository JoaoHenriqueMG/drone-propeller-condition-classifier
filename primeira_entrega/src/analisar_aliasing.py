
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import resample_poly

# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================

PASTA_DADOS = Path(
    "DronePropB Ground Testing Dataset"
)

PASTA_SAIDA = Path("resultados/aliasing")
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

FS_ORIGINAL = 10000
FATOR_REDUCAO = 20
FS_NOVA = FS_ORIGINAL // FATOR_REDUCAO

INICIO = 14.0
DURACAO = 2.0

# ==========================================
# 2. CALCULAR ESPECTRO
# ==========================================

def calcular_espectro(x, fs):

    x = np.asarray(x, dtype=float).ravel()

    # Remover componente média
    x = x - np.mean(x)

    N = len(x)

    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(N, d=1/fs)

    # Magnitude unilateral normalizada
    magnitude = np.abs(X) / N

    if N % 2 == 0:
        magnitude[1:-1] *= 2
    else:
        magnitude[1:] *= 2

    return f, magnitude


# ==========================================
# 3. REDUZIR A TAXA DE AMOSTRAGEM
# ==========================================

def reduzir_sinal(x):

    # Sem filtro:
    # manter apenas uma amostra a cada 20
    sem_filtro = x[::FATOR_REDUCAO]

    # Com filtro antialiasing:
    # filtrar antes de reduzir
    com_filtro = resample_poly(
        x,
        up=1,
        down=FATOR_REDUCAO,
        window=("kaiser", 8.6)
    )

    return sem_filtro, com_filtro


# ==========================================
# 4. FREQUÊNCIA APARENTE DO ALIAS
# ==========================================

def frequencia_alias(f, fs):

    # Frequência rebatida para [0, fs/2]
    return abs((f + fs/2) % fs - fs/2)


# ==========================================
# 5. ANALISAR E SALVAR RESULTADOS
# ==========================================

def analisar_sinal(x, condicao, arquivo_origem):

    x_sem, x_com = reduzir_sinal(x)

    # Espectro original
    f_original, mag_original = calcular_espectro(
        x, FS_ORIGINAL
    )

    # Espectro reduzido sem filtro
    f_sem, mag_sem = calcular_espectro(
        x_sem, FS_NOVA
    )

    # Espectro reduzido com filtro
    f_com, mag_com = calcular_espectro(
        x_com, FS_NOVA
    )

    # ======================================
    # SALVAR ESPECTRO ORIGINAL
    # ======================================

    df_original = pd.DataFrame({
        "frequencia_hz": f_original,
        "magnitude_original": mag_original
    })

    df_original.to_csv(
        PASTA_ESPECTROS /
        f"{condicao}_original.csv",
        index=False
    )

    # ======================================
    # COMPARAR NA MESMA FAIXA (0 A 250 Hz)
    # ======================================

    mascara = f_original <= FS_NOVA / 2

    f_referencia = f_original[mascara]
    mag_referencia = mag_original[mascara]

    if not (
        np.allclose(f_referencia, f_sem)
        and np.allclose(f_sem, f_com)
    ):
        raise ValueError(
            "Eixos de frequência incompatíveis."
        )

    diferenca_sem = np.abs(
        mag_sem - mag_referencia
    )

    diferenca_com = np.abs(
        mag_com - mag_referencia
    )

    df_comparacao = pd.DataFrame({
        "frequencia_hz": f_referencia,
        "magnitude_original": mag_referencia,
        "magnitude_sem_filtro": mag_sem,
        "magnitude_com_filtro": mag_com,
        "diferenca_sem_filtro": diferenca_sem,
        "diferenca_com_filtro": diferenca_com
    })

    df_comparacao.to_csv(
        PASTA_ESPECTROS /
        f"{condicao}_comparacao.csv",
        index=False
    )

    # ======================================
    # GERAR GRÁFICOS
    # ======================================

    fig, axes = plt.subplots(
        3, 1,
        figsize=(13, 10),
        constrained_layout=True
    )

    # Gráfico 1: espectro original
    axes[0].plot(
        f_original,
        mag_original,
        linewidth=0.9
    )

    axes[0].axvline(
        FS_NOVA/2,
        color="red",
        linestyle="--",
        label="Novo Nyquist = 250 Hz"
    )

    axes[0].set_xlim(0, 1000)
    axes[0].set_title(
        "Espectro original — fs = 10000 Hz"
    )
    axes[0].legend()

    # Gráfico 2: comparar espectros
    axes[1].plot(
        f_referencia,
        mag_referencia,
        label="Original (referência)"
    )

    axes[1].plot(
        f_sem,
        mag_sem,
        label="Reduzido sem filtro",
        alpha=0.8
    )

    axes[1].plot(
        f_com,
        mag_com,
        label="Reduzido com antialiasing",
        linestyle="--"
    )

    axes[1].set_xlim(0, FS_NOVA/2)
    axes[1].set_title(
        "Comparação espectral — 0 a 250 Hz"
    )
    axes[1].legend()

    # Gráfico 3: diferenças em relação ao original
    axes[2].plot(
        f_referencia,
        diferenca_sem,
        label="Diferença sem filtro"
    )

    axes[2].plot(
        f_referencia,
        diferenca_com,
        label="Diferença com filtro"
    )

    axes[2].set_xlim(0, FS_NOVA/2)
    axes[2].set_title(
        "Diferença absoluta de magnitude"
    )
    axes[2].legend()

    for ax in axes:
        ax.set_xlabel("Frequência (Hz)")
        ax.set_ylabel("Magnitude (U)")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"Efeito do aliasing — {condicao}",
        fontsize=14
    )

    fig.savefig(
        PASTA_GRAFICOS /
        f"aliasing_{condicao}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Comparação adicional na banda passante (até 200 Hz),
    # evitando atribuir ao filtro erro esperado na região de transição.
    faixa_passante = f_referencia <= 200
    rmse_sem = float(np.sqrt(np.mean(diferenca_sem**2)))
    rmse_com = float(np.sqrt(np.mean(diferenca_com**2)))
    rmse_sem_passante = float(np.sqrt(np.mean(diferenca_sem[faixa_passante]**2)))
    rmse_com_passante = float(np.sqrt(np.mean(diferenca_com[faixa_passante]**2)))

    # ======================================
    # RESUMO DO EXPERIMENTO
    # =====================================

    return {
        "condicao": condicao,
        "arquivo_origem": arquivo_origem,
        "inicio_s": INICIO,
        "fim_s": INICIO + DURACAO,
        "duracao_s": DURACAO,
        "fs_original_hz": FS_ORIGINAL,
        "fs_nova_hz": FS_NOVA,
        "fator_reducao": FATOR_REDUCAO,
        "nyquist_original_hz": FS_ORIGINAL/2,
        "nyquist_novo_hz": FS_NOVA/2,
        "amostras_original": len(x),
        "amostras_reduzido": len(x_sem),
        "delta_f_original": FS_ORIGINAL/len(x),
        "delta_f_reduzido": FS_NOVA/len(x_sem),
        "diferenca_media_sem_filtro": np.mean(diferenca_sem),
        "diferenca_media_com_filtro": np.mean(diferenca_com),
        "rmse_sem_filtro": rmse_sem,
        "rmse_com_filtro": rmse_com,
        "rmse_passante_sem_filtro": rmse_sem_passante,
        "rmse_passante_com_filtro": rmse_com_passante
    }


# ==========================================
# 6. PROCESSAR OS QUATRO REGISTROS
# ==========================================

resultados = []

for condicao, nome_arquivo in arquivos.items():

    dados = loadmat(
        PASTA_DADOS / nome_arquivo,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["AccData"]
    )

    acc = dados["AccData"]

    fs = float(acc.samplingRate)

    if not np.isclose(fs, FS_ORIGINAL):
        raise ValueError(
            f"Taxa inesperada: {nome_arquivo}"
        )

    sinal = np.asarray(
        acc.Vib_Data, dtype=float
    ).ravel()

    inicio_idx = int(round(INICIO * fs))
    fim_idx = int(round((INICIO + DURACAO) * fs))

    trecho = sinal[inicio_idx:fim_idx]

    N_esperado = int(round(DURACAO * fs))

    if len(trecho) != N_esperado:
        raise ValueError("Trecho incompleto")

    if not np.all(np.isfinite(trecho)):
        raise ValueError("Trecho contém valores inválidos")

    resultado = analisar_sinal(
        trecho,
        condicao,
        nome_arquivo
    )

    resultados.append(resultado)

    print(f"{condicao}: análise concluída")


# ==========================================
# 7. SALVAR TABELA-RESUMO
# ==========================================

df_resultados = pd.DataFrame(resultados)

df_resultados.to_csv(
    PASTA_SAIDA / "resumo_aliasing.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 8. EXEMPLO SINTÉTICO CONTROLADO
# ==========================================

# Duas componentes conhecidas:
# 100 Hz, que está abaixo de Nyquist
# 380 Hz, que está acima de Nyquist novo

t = np.arange(
    int(DURACAO * FS_ORIGINAL)
) / FS_ORIGINAL

sinal_sintetico = (
    np.sin(2*np.pi*100*t)
    + 0.8*np.sin(2*np.pi*380*t)
)

analisar_sinal(
    sinal_sintetico,
    "Exemplo_sintetico",
    "sinal_100Hz_380Hz"
)

print("\nEXPERIMENTO DE ALIASING CONCLUÍDO")

print("Taxa original:", FS_ORIGINAL, "Hz")
print("Nova taxa:", FS_NOVA, "Hz")
print("Novo Nyquist:", FS_NOVA/2, "Hz")

print(
    "Alias teórico de 380 Hz:",
    frequencia_alias(380, FS_NOVA),
    "Hz"
)

print("\nRESUMO:")
print(df_resultados.to_string(index=False))

print("\nResultados salvos em:")
print(PASTA_SAIDA.resolve())
