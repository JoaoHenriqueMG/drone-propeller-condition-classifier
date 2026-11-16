from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

# =========================
# CONFIGURAÇÕES
# =========================

PASTA_DADOS = Path("DronePropB Ground Testing Dataset")
PASTA_SAIDA = Path("resultados/figuras_tempo")
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

arquivos = {
    "Saudável": "F0_SV0_SP3_C1_R1.mat",
    "Defeito F1": "F1_SV3_SP3_C1.mat",
    "Defeito F2": "F2_SV3_SP3_C1.mat",
    "Defeito F3": "F3_SV3_SP3_C1.mat"
}

FS_ESPERADA = 10000.0  # Hz
DURACAO_CORTE = 0.2    # segundos
SEMENTE = 42           # para tornar o corte aleatório reprodutível

# =========================
# FUNÇÃO PARA CARREGAR
# =========================

def carregar_accdata(caminho_mat):
    dados = loadmat(
        caminho_mat,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["AccData"]
    )

    acc = dados["AccData"]

    sinal = np.asarray(acc.Vib_Data, dtype=float).ravel()
    tempo = np.asarray(acc.t, dtype=float).ravel()
    fs = float(acc.samplingRate)

    if len(sinal) != len(tempo):
        raise ValueError(f"Incompatibilidade entre sinal e tempo em {caminho_mat.name}")

    if not np.all(np.isfinite(sinal)):
        raise ValueError(f"Sinal com valores inválidos em {caminho_mat.name}")

    if not np.all(np.isfinite(tempo)):
        raise ValueError(f"Tempo com valores inválidos em {caminho_mat.name}")

    if not np.isclose(fs, FS_ESPERADA):
        raise ValueError(
            f"Frequência inesperada em {caminho_mat.name}: {fs} Hz"
        )

    return tempo, sinal, fs


# =========================
# CARREGAR OS 4 SINAIS
# =========================

dados_sinais = {}

for condicao, nome_arquivo in arquivos.items():
    caminho = PASTA_DADOS / nome_arquivo
    tempo, sinal, fs = carregar_accdata(caminho)

    dados_sinais[condicao] = {
        "arquivo": nome_arquivo,
        "tempo": tempo,
        "sinal": sinal,
        "fs": fs
    }

print("Arquivos carregados com sucesso.")

# =========================
# DEFINIR CORTE ALEATÓRIO
# =========================

# todos têm 60 s, mas vamos usar o menor tempo final por segurança
tempo_final_comum = min(info["tempo"][-1] for info in dados_sinais.values())

rng = np.random.default_rng(SEMENTE)
inicio_corte = rng.uniform(0, tempo_final_comum - DURACAO_CORTE)
fim_corte = inicio_corte + DURACAO_CORTE

print(f"\nCorte aleatório escolhido:")
print(f"Início = {inicio_corte:.6f} s")
print(f"Fim    = {fim_corte:.6f} s")
print(f"Duração = {DURACAO_CORTE:.3f} s")

# salvar info do corte em TXT
with open(PASTA_SAIDA / "intervalo_corte.txt", "w", encoding="utf-8") as f:
    f.write("Intervalo de corte utilizado em todos os gráficos ampliados\n")
    f.write(f"Início: {inicio_corte:.6f} s\n")
    f.write(f"Fim: {fim_corte:.6f} s\n")
    f.write(f"Duração: {DURACAO_CORTE:.6f} s\n")
    f.write(f"Semente aleatória: {SEMENTE}\n")


# =========================
# FIGURA 1: 4 SINAIS COMPLETOS
# =========================

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, constrained_layout=True)

for ax, (condicao, info) in zip(axes, dados_sinais.items()):
    ax.plot(info["tempo"], info["sinal"], linewidth=0.7)
    ax.set_title(f"{condicao} — {info['arquivo']}")
    ax.set_ylabel("Aceleração (unidade a confirmar)")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Tempo (s)")
fig.suptitle("Sinais de aceleração no domínio do tempo — 60 s completos", fontsize=14)

caminho_fig = PASTA_SAIDA / "01_todos_sinais_completos.png"
fig.savefig(caminho_fig, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Salvo: {caminho_fig}")


# =========================
# FIGURA 2: 4 SINAIS NO MESMO CORTE
# =========================

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, constrained_layout=True)

for ax, (condicao, info) in zip(axes, dados_sinais.items()):
    tempo = info["tempo"]
    sinal = info["sinal"]

    mask = (tempo >= inicio_corte) & (tempo <= fim_corte)

    ax.plot(tempo[mask], sinal[mask], linewidth=1.0)
    ax.set_title(f"{condicao} — {info['arquivo']}")
    ax.set_ylabel("Aceleração (unidade a confirmar)")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Tempo (s)")
fig.suptitle(
    f"Sinais de aceleração no domínio do tempo — corte comum de {DURACAO_CORTE:.1f} s",
    fontsize=14
)

caminho_fig = PASTA_SAIDA / "02_todos_sinais_corte_comum.png"
fig.savefig(caminho_fig, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Salvo: {caminho_fig}")


# =========================
# COMPARAÇÕES SAUDÁVEL X DEFEITUOSA
# =========================

saudavel = dados_sinais["Saudável"]

comparacoes = [
    ("Defeito F1", "03_comparacao_saudavel_vs_F1_completo.png", "06_comparacao_saudavel_vs_F1_corte.png"),
    ("Defeito F2", "04_comparacao_saudavel_vs_F2_completo.png", "07_comparacao_saudavel_vs_F2_corte.png"),
    ("Defeito F3", "05_comparacao_saudavel_vs_F3_completo.png", "08_comparacao_saudavel_vs_F3_corte.png"),
]

for defeito_nome, nome_fig_completo, nome_fig_corte in comparacoes:
    defeituoso = dados_sinais[defeito_nome]

    # -------- Figura completa --------
    fig = plt.figure(figsize=(14, 5))
    plt.plot(
        saudavel["tempo"],
        saudavel["sinal"],
        linewidth=0.7,
        label=f"Saudável — {saudavel['arquivo']}"
    )
    plt.plot(
        defeituoso["tempo"],
        defeituoso["sinal"],
        linewidth=0.7,
        label=f"{defeito_nome} — {defeituoso['arquivo']}"
    )

    plt.title(f"Comparação no domínio do tempo — Saudável × {defeito_nome} (60 s)")
    plt.xlabel("Tempo (s)")
    plt.ylabel("Aceleração (unidade a confirmar)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    caminho_fig = PASTA_SAIDA / nome_fig_completo
    plt.savefig(caminho_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Salvo: {caminho_fig}")

    # -------- Figura com corte --------
    fig = plt.figure(figsize=(14, 5))

    mask_s = (saudavel["tempo"] >= inicio_corte) & (saudavel["tempo"] <= fim_corte)
    mask_d = (defeituoso["tempo"] >= inicio_corte) & (defeituoso["tempo"] <= fim_corte)

    plt.plot(
        saudavel["tempo"][mask_s],
        saudavel["sinal"][mask_s],
        linewidth=1.0,
        label=f"Saudável — {saudavel['arquivo']}"
    )
    plt.plot(
        defeituoso["tempo"][mask_d],
        defeituoso["sinal"][mask_d],
        linewidth=1.0,
        label=f"{defeito_nome} — {defeituoso['arquivo']}"
    )

    plt.title(
        f"Comparação no domínio do tempo — Saudável × {defeito_nome} "
        f"(corte de {inicio_corte:.3f} s a {fim_corte:.3f} s)"
    )
    plt.xlabel("Tempo (s)")
    plt.ylabel("Aceleração (unidade a confirmar)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    caminho_fig = PASTA_SAIDA / nome_fig_corte
    plt.savefig(caminho_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Salvo: {caminho_fig}")

print("\nTodas as imagens foram salvas com sucesso.")