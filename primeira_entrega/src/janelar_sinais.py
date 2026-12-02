
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

# Pasta dos arquivos MATLAB
PASTA_DADOS = Path("DronePropB Ground Testing Dataset")

# Pasta onde as janelas serão armazenadas
PASTA_SAIDA = Path("resultados/janelas")
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

# Registros selecionados
arquivos = {
    "Saudavel": "F0_SV0_SP3_C1_R1.mat",
    "F1": "F1_SV3_SP3_C1.mat",
    "F2": "F2_SV3_SP3_C1.mat",
    "F3": "F3_SV3_SP3_C1.mat"
}

# Parâmetros do janelamento
DURACAO_JANELA = 1  # segundo
FS_ESPERADA = 10000  # Hz

# Lista com as informações de origem de cada janela
indice_janelas = []

for condicao, nome_arquivo in arquivos.items():

    # Carregar somente AccData
    dados = loadmat(
        PASTA_DADOS / nome_arquivo,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["AccData"]
    )

    acc = dados["AccData"]

    sinal = np.asarray(
        acc.Vib_Data, dtype=float
    ).ravel()

    tempo = np.asarray(
        acc.t, dtype=float
    ).ravel()

    fs = float(acc.samplingRate)

    # Verificações antes do janelamento
    if not np.isclose(fs, FS_ESPERADA):
        raise ValueError(f"Taxa inesperada: {nome_arquivo}")

    if len(sinal) != len(tempo):
        raise ValueError(f"Tempo incompatível: {nome_arquivo}")

    if not np.all(np.isfinite(sinal)):
        raise ValueError(f"Amostras inválidas: {nome_arquivo}")

    if not np.all(np.isfinite(tempo)):
        raise ValueError(f"Tempo inválido: {nome_arquivo}")

    if not np.allclose(
        np.diff(tempo), 1/fs, rtol=1e-3, atol=1e-8
    ):
        raise ValueError(f"Passo temporal inválido: {nome_arquivo}")

    # Quantidade de amostras por janela
    N = int(round(fs * DURACAO_JANELA))

    # Quantidade de janelas completas
    total_janelas = len(sinal) // N

    if total_janelas != 60 or len(sinal) % N != 0:
        raise ValueError(f"Duração inesperada: {nome_arquivo}")

    # Criar uma pasta para este registro
    origem = Path(nome_arquivo).stem
    pasta_registro = PASTA_SAIDA / origem
    pasta_registro.mkdir(parents=True, exist_ok=True)

    # Dividir o sinal em janelas
    for i in range(total_janelas):

        inicio = i * N
        fim = inicio + N

        sinal_janela = sinal[inicio:fim]
        tempo_janela = tempo[inicio:fim]

        # Nome da janela
        nome_janela = f"{origem}_janela_{i+1:03d}.csv"

        caminho_janela = pasta_registro / nome_janela

        # Salvar as 10.000 amostras da janela
        df_janela = pd.DataFrame({
            "tempo_s": tempo_janela,
            "aceleracao": sinal_janela
        })

        df_janela.to_csv(caminho_janela, index=False)

        # Guardar informações de rastreabilidade
        indice_janelas.append({
            "condicao": condicao,
            "arquivo_origem": nome_arquivo,
            "arquivo_janela": nome_janela,
            "caminho_janela": str(caminho_janela),
            "numero_janela": i + 1,
            "inicio_s": inicio / fs,
            "fim_s": fim / fs,
            "fs_hz": fs,
            "n_amostras": len(sinal_janela)
        })

    print(f"{condicao}: {total_janelas} janelas salvas")

# Salvar o índice geral
df_indice = pd.DataFrame(indice_janelas)

df_indice.to_csv(
    PASTA_SAIDA / "indice_janelas.csv",
    index=False
)

print("\nJANELAMENTO CONCLUÍDO")
print("Total de janelas:", len(df_indice))
print("Duração de cada janela:", DURACAO_JANELA, "s")
print("Taxa de amostragem:", FS_ESPERADA, "Hz")
print("Amostras por janela:", N)
