
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import csv
from pathlib import Path

# Pasta que contém os arquivos .mat
PASTA = Path("DronePropB Ground Testing Dataset")

arquivos = {
    "Saudável": "F0_SV0_SP3_C1_R1.mat",
    "Defeito F1": "F1_SV3_SP3_C1.mat",
    "Defeito F2": "F2_SV3_SP3_C1.mat",
    "Defeito F3": "F3_SV3_SP3_C1.mat"
}

sinais_validos = {}

for condicao, nome in arquivos.items():

    print(f"\n{'=' * 50}")
    print(f"Condição: {condicao}")
    print(f"Arquivo: {nome}")

    caminho = PASTA / nome

    if not caminho.is_file():
        print("ERRO: arquivo não encontrado.")
        continue

    # 1. Carregar os dados do acelerômetro
    dados = loadmat(
        caminho,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["AccData"]
    )

    acc = dados["AccData"]

    sinal = np.asarray(acc.Vib_Data, dtype=float).ravel()
    tempo = np.asarray(acc.t, dtype=float).ravel()
    fs = float(acc.samplingRate)

    # 2. Informações gerais
    n = len(sinal)

    print("\nINFORMAÇÕES GERAIS")
    print("Amostras:", n)
    print("Frequência de amostragem:", fs, "Hz")
    print("Duração nominal:", n / fs, "s")
    print("Tempo inicial:", tempo[0])
    print("Tempo final:", tempo[-1])
    print("Campos disponíveis:", acc._fieldnames)

    # 3. Verificar valores inválidos
    nan = np.isnan(sinal).sum()
    inf = np.isinf(sinal).sum()

    print("\nVALIDADE DAS AMOSTRAS")
    print("Valores NaN:", nan)
    print("Valores infinitos:", inf)

    amostras_validas = (nan == 0 and inf == 0)

    # 4. Verificar consistência temporal
    print("\nCONSISTÊNCIA TEMPORAL")

    mesmo_tamanho = len(sinal) == len(tempo)

    tempo_finito = np.all(np.isfinite(tempo))

    if len(tempo) > 1 and tempo_finito:
        dt = np.diff(tempo)

        tempo_crescente = np.all(dt > 0)

        passo_consistente = np.allclose(
            dt, 1 / fs,
            rtol=1e-3,
            atol=1e-8
        )
    else:
        tempo_crescente = False
        passo_consistente = False

    print("Sinal e tempo têm mesmo tamanho:", mesmo_tamanho)
    print("Tempo crescente:", tempo_crescente)
    print("Passo temporal consistente:", passo_consistente)

    # 5. Resultado da inspeção
    valido = (
        amostras_validas
        and mesmo_tamanho
        and tempo_crescente
        and passo_consistente
    )

    print("\nRESULTADO:")
    if valido:
        print("PASSOU nas verificações numéricas.")
        sinais_validos[condicao] = (tempo, sinal, fs)
    else:
        print("REPROVADO: investigar antes de analisar.")

# 6. Visualizar a aquisição completa
fig, axes = plt.subplots(
    4, 1,
    figsize=(12, 10),
    sharex=True,
    constrained_layout=True
)

for ax, (condicao, valores) in zip(
    axes, sinais_validos.items()
):
    tempo, sinal, fs = valores

    # Divisão em blocos de 0,25 s apenas
    # para visualizar a faixa das oscilações
    tamanho = int(round(0.25 * fs))
    n_blocos = len(sinal) // tamanho

    blocos = sinal[:n_blocos * tamanho].reshape(
        n_blocos, tamanho
    )

    t = tempo[:n_blocos * tamanho:tamanho]

    minimo = blocos.min(axis=1)
    maximo = blocos.max(axis=1)

    ax.fill_between(
        t, minimo, maximo, alpha=0.5
    )

    ax.set_title(condicao)
    ax.set_ylabel("Aceleração (unidade a confirmar)")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Tempo (s)")
fig.suptitle("Inspeção das aquisições completas")

plt.show()

# Criar a pasta de resultados, caso não exista
PASTA_SAIDA = Path("resultados")
PASTA_SAIDA.mkdir(exist_ok=True)

resultados = []

for condicao, nome in arquivos.items():

    if condicao not in sinais_validos:
        resultados.append({
            "condicao": condicao,
            "arquivo": nome,
            "status": "Reprovado ou não encontrado"
        })
        continue

    tempo, sinal, fs = sinais_validos[condicao]

    dt = np.diff(tempo)

    resultados.append({
        "condicao": condicao,
        "arquivo": nome,
        "n_amostras": len(sinal),
        "fs_hz": fs,
        "duracao_s": len(sinal) / fs,
        "tempo_inicial_s": tempo[0],
        "tempo_final_s": tempo[-1],
        "valores_nan": int(np.isnan(sinal).sum()),
        "valores_inf": int(np.isinf(sinal).sum()),
        "mesmo_tamanho": len(sinal) == len(tempo),
        "tempo_crescente": bool(np.all(dt > 0)),
        "passo_consistente": bool(np.allclose(
            dt, 1/fs, rtol=1e-3, atol=1e-8
        )),
        "status": "Aprovado"
    })

# Salvar como CSV
caminho_saida = PASTA_SAIDA / "inspecao_dados.csv"

campos = [
    "condicao", "arquivo", "n_amostras", "fs_hz",
    "duracao_s", "tempo_inicial_s", "tempo_final_s",
    "valores_nan", "valores_inf", "mesmo_tamanho",
    "tempo_crescente", "passo_consistente", "status"
]

with open(caminho_saida, "w", newline="", encoding="utf-8-sig") as f:
    escritor = csv.DictWriter(f, fieldnames=campos)
    escritor.writeheader()
    escritor.writerows(resultados)

print(f"\nInspeção salva em: {caminho_saida}")