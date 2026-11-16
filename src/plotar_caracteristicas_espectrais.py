from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# 1. CONFIGURAÇÕES
# =========================================================

ARQ_ENTRADA = Path("resultados/caracteristicas_espectrais.csv")

PASTA_TABELAS = Path("resultados/tabelas_espectrais")
PASTA_FIGURAS = Path("resultados/figuras_espectrais")

PASTA_TABELAS.mkdir(parents=True, exist_ok=True)
PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)

ORDEM_CONDICOES = ["Saudavel", "F1", "F2", "F3"]

FEATURES = {
    "freq_dominante_hz": {
        "titulo": "Frequência dominante",
        "ylabel": "Hz",
        "arquivo": "freq_dominante"
    },
    "mag_dominante": {
        "titulo": "Magnitude dominante",
        "ylabel": "Magnitude (U)",
        "arquivo": "mag_dominante"
    },
    "centroide_hz": {
        "titulo": "Centroide espectral",
        "ylabel": "Hz",
        "arquivo": "centroide"
    },
    "entropia_espectral": {
        "titulo": "Entropia espectral",
        "ylabel": "Entropia normalizada",
        "arquivo": "entropia"
    },
    "largura_banda_hz": {
        "titulo": "Largura de banda espectral",
        "ylabel": "Hz",
        "arquivo": "largura_banda"
    },
    "planicidade_espectral": {
        "titulo": "Planicidade espectral",
        "ylabel": "Planicidade",
        "arquivo": "planicidade"
    }
}

BANDAS_ABS = ["potencia_b1", "potencia_b2", "potencia_b3"]
BANDAS_REL = ["fracao_b1", "fracao_b2", "fracao_b3"]
ROTULOS_BANDAS = ["B1 (0–200 Hz)", "B2 (200–600 Hz)", "B3 (600–5000 Hz)"]

# =========================================================
# 2. LEITURA E ORGANIZAÇÃO
# =========================================================

df = pd.read_csv(ARQ_ENTRADA)

# Garantir ordem das condições
df["condicao"] = pd.Categorical(
    df["condicao"],
    categories=ORDEM_CONDICOES,
    ordered=True
)

df = df.sort_values(["condicao", "numero_janela"]).reset_index(drop=True)

# Salvar cópia ordenada
df.to_csv(
    PASTA_TABELAS / "caracteristicas_espectrais_ordenadas.csv",
    index=False,
    encoding="utf-8-sig"
)

# =========================================================
# 3. TABELAS-RESUMO
# =========================================================

colunas_resumo = [
    "freq_dominante_hz",
    "mag_dominante",
    "potencia_b1",
    "potencia_b2",
    "potencia_b3",
    "fracao_b1",
    "fracao_b2",
    "fracao_b3",
    "centroide_hz",
    "entropia_espectral",
    "largura_banda_hz",
    "planicidade_espectral"
]

resumo_condicao = (
    df.groupby("condicao")[colunas_resumo]
      .agg(["mean", "std", "median", "min", "max"])
)

resumo_condicao.to_csv(
    PASTA_TABELAS / "resumo_espectral_por_condicao.csv",
    encoding="utf-8-sig"
)

potencia_bandas = (
    df.groupby("condicao")[BANDAS_ABS + BANDAS_REL]
      .agg(["mean", "std", "median", "min", "max"])
)

potencia_bandas.to_csv(
    PASTA_TABELAS / "potencia_bandas_por_condicao.csv",
    encoding="utf-8-sig"
)

# Também criar um resumo "achatado" mais fácil de ler
resumo_flat = (
    df.groupby("condicao")[colunas_resumo]
      .agg(["mean", "std", "median"])
)

resumo_flat.columns = [
    f"{col}_{estat}" for col, estat in resumo_flat.columns
]
resumo_flat = resumo_flat.reset_index()

resumo_flat.to_csv(
    PASTA_TABELAS / "resumo_espectral_por_condicao_flat.csv",
    index=False,
    encoding="utf-8-sig"
)

# =========================================================
# 4. FUNÇÕES AUXILIARES DE PLOT
# =========================================================

def dados_por_condicao(df, coluna):
    return [
        df[df["condicao"] == cond][coluna].dropna().to_numpy()
        for cond in ORDEM_CONDICOES
    ]

def salvar_boxplot(coluna, meta):
    fig, ax = plt.subplots(figsize=(10, 5))

    dados = dados_por_condicao(df, coluna)

    ax.boxplot(
        dados,
        tick_labels=ORDEM_CONDICOES,
        showmeans=True
    )

    ax.set_title(f"{meta['titulo']} — Boxplot")
    ax.set_xlabel("Condição")
    ax.set_ylabel(meta["ylabel"])
    ax.grid(True, alpha=0.3)

    fig.savefig(
        PASTA_FIGURAS / f"boxplot_{meta['arquivo']}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

def salvar_violin(coluna, meta):
    fig, ax = plt.subplots(figsize=(10, 5))

    dados = dados_por_condicao(df, coluna)

    partes = ax.violinplot(
        dados,
        showmeans=True,
        showmedians=True
    )

    ax.set_xticks(np.arange(1, len(ORDEM_CONDICOES) + 1))
    ax.set_xticklabels(ORDEM_CONDICOES)
    ax.set_title(f"{meta['titulo']} — Violin plot")
    ax.set_xlabel("Condição")
    ax.set_ylabel(meta["ylabel"])
    ax.grid(True, alpha=0.3)

    fig.savefig(
        PASTA_FIGURAS / f"violin_{meta['arquivo']}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

def salvar_evolucao(coluna, meta):
    fig, ax = plt.subplots(figsize=(12, 5))

    for cond in ORDEM_CONDICOES:
        trecho = df[df["condicao"] == cond].sort_values("numero_janela")
        ax.plot(
            trecho["numero_janela"],
            trecho[coluna],
            marker="o",
            linewidth=1,
            markersize=3,
            label=cond
        )

    ax.set_title(f"Evolução por janela — {meta['titulo']}")
    ax.set_xlabel("Número da janela")
    ax.set_ylabel(meta["ylabel"])
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.savefig(
        PASTA_FIGURAS / f"evolucao_{meta['arquivo']}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

# =========================================================
# 5. GRÁFICOS DAS CARACTERÍSTICAS PRINCIPAIS
# =========================================================

for coluna, meta in FEATURES.items():
    salvar_boxplot(coluna, meta)
    salvar_violin(coluna, meta)
    salvar_evolucao(coluna, meta)

# =========================================================
# 6. POTÊNCIA NAS BANDAS — BOXPLOTS
# =========================================================

# Potência absoluta
fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)

for ax, coluna, rotulo in zip(axes, BANDAS_ABS, ROTULOS_BANDAS):
    dados = dados_por_condicao(df, coluna)

    ax.boxplot(
        dados,
        tick_labels=ORDEM_CONDICOES,
        showmeans=True
    )
    ax.set_title(rotulo)
    ax.set_xlabel("Condição")
    ax.set_ylabel("Potência (U²)")
    ax.grid(True, alpha=0.3)

fig.suptitle("Potência absoluta por banda — Boxplots", fontsize=14)
fig.savefig(
    PASTA_FIGURAS / "boxplot_potencia_absoluta_bandas.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# Fração de potência
fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)

for ax, coluna, rotulo in zip(axes, BANDAS_REL, ROTULOS_BANDAS):
    dados = dados_por_condicao(df, coluna)

    ax.boxplot(
        dados,
        tick_labels=ORDEM_CONDICOES,
        showmeans=True
    )
    ax.set_title(rotulo)
    ax.set_xlabel("Condição")
    ax.set_ylabel("Fração da potência total")
    ax.grid(True, alpha=0.3)

fig.suptitle("Fração de potência por banda — Boxplots", fontsize=14)
fig.savefig(
    PASTA_FIGURAS / "boxplot_fracao_bandas.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# =========================================================
# 7. BARRAS AGRUPADAS E EMPILHADAS PARA AS BANDAS
# =========================================================

medias = (
    df.groupby("condicao")[BANDAS_ABS + BANDAS_REL]
      .mean()
      .reindex(ORDEM_CONDICOES)
)

# Barras agrupadas — potência absoluta média
x = np.arange(len(ORDEM_CONDICOES))
largura = 0.25

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(x - largura, medias["potencia_b1"], width=largura, label=ROTULOS_BANDAS[0])
ax.bar(x,           medias["potencia_b2"], width=largura, label=ROTULOS_BANDAS[1])
ax.bar(x + largura, medias["potencia_b3"], width=largura, label=ROTULOS_BANDAS[2])

ax.set_title("Potência absoluta média por banda")
ax.set_xlabel("Condição")
ax.set_ylabel("Potência média (U²)")
ax.set_xticks(x)
ax.set_xticklabels(ORDEM_CONDICOES)
ax.grid(True, axis="y", alpha=0.3)
ax.legend()

fig.savefig(
    PASTA_FIGURAS / "barras_potencia_absoluta_media_bandas.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# Barras empilhadas — frações médias
fig, ax = plt.subplots(figsize=(10, 5))

b1 = medias["fracao_b1"].to_numpy()
b2 = medias["fracao_b2"].to_numpy()
b3 = medias["fracao_b3"].to_numpy()

ax.bar(ORDEM_CONDICOES, b1, label=ROTULOS_BANDAS[0])
ax.bar(ORDEM_CONDICOES, b2, bottom=b1, label=ROTULOS_BANDAS[1])
ax.bar(ORDEM_CONDICOES, b3, bottom=b1 + b2, label=ROTULOS_BANDAS[2])

ax.set_title("Distribuição média relativa da potência por banda")
ax.set_xlabel("Condição")
ax.set_ylabel("Fração da potência total")
ax.set_ylim(0, 1.0)
ax.grid(True, axis="y", alpha=0.3)
ax.legend()

fig.savefig(
    PASTA_FIGURAS / "barras_empilhadas_fracao_bandas.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# =========================================================
# 8. EVOLUÇÃO DAS BANDAS AO LONGO DAS 60 JANELAS
# =========================================================

# Frações
fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True, constrained_layout=True)

for ax, coluna, rotulo in zip(axes, BANDAS_REL, ROTULOS_BANDAS):
    for cond in ORDEM_CONDICOES:
        trecho = df[df["condicao"] == cond].sort_values("numero_janela")
        ax.plot(
            trecho["numero_janela"],
            trecho[coluna],
            marker="o",
            linewidth=1,
            markersize=3,
            label=cond
        )
    ax.set_title(f"Evolução da fração de potência — {rotulo}")
    ax.set_ylabel("Fração")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Número da janela")
axes[0].legend()

fig.savefig(
    PASTA_FIGURAS / "evolucao_fracao_bandas.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# Potência absoluta
fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True, constrained_layout=True)

for ax, coluna, rotulo in zip(axes, BANDAS_ABS, ROTULOS_BANDAS):
    for cond in ORDEM_CONDICOES:
        trecho = df[df["condicao"] == cond].sort_values("numero_janela")
        ax.plot(
            trecho["numero_janela"],
            trecho[coluna],
            marker="o",
            linewidth=1,
            markersize=3,
            label=cond
        )
    ax.set_title(f"Evolução da potência absoluta — {rotulo}")
    ax.set_ylabel("Potência (U²)")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Número da janela")
axes[0].legend()

fig.savefig(
    PASTA_FIGURAS / "evolucao_potencia_absoluta_bandas.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# =========================================================
# 9. DISPERSÃO: FREQ DOMINANTE x MAGNITUDE DOMINANTE
# =========================================================

fig, ax = plt.subplots(figsize=(10, 6))

for cond in ORDEM_CONDICOES:
    trecho = df[df["condicao"] == cond]
    ax.scatter(
        trecho["freq_dominante_hz"],
        trecho["mag_dominante"],
        alpha=0.6,
        label=cond
    )

ax.set_title("Dispersão — Frequência dominante × Magnitude dominante")
ax.set_xlabel("Frequência dominante (Hz)")
ax.set_ylabel("Magnitude dominante (U)")
ax.grid(True, alpha=0.3)
ax.legend()

fig.savefig(
    PASTA_FIGURAS / "dispersao_freq_vs_magnitude.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# =========================================================
# 10. PAINEL-RESUMO COM AS MÉDIAS
# =========================================================

painel_cols = [
    "freq_dominante_hz",
    "mag_dominante",
    "centroide_hz",
    "entropia_espectral",
    "largura_banda_hz",
    "planicidade_espectral",
    "fracao_b1",
    "fracao_b2",
    "fracao_b3"
]

medias_painel = (
    df.groupby("condicao")[painel_cols]
      .mean()
      .reindex(ORDEM_CONDICOES)
)

fig, axes = plt.subplots(3, 3, figsize=(15, 12), constrained_layout=True)
axes = axes.ravel()

for ax, coluna in zip(axes, painel_cols):
    ax.bar(ORDEM_CONDICOES, medias_painel[coluna])
    ax.set_title(coluna)
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=15)

fig.suptitle("Painel-resumo das médias espectrais por condição", fontsize=16)
fig.savefig(
    PASTA_FIGURAS / "painel_resumo_medias_espectrais.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# =========================================================
# 11. SAÍDAS NO TERMINAL
# =========================================================

print("\nTABELAS SALVAS EM:")
print(PASTA_TABELAS.resolve())

print("\nFIGURAS SALVAS EM:")
print(PASTA_FIGURAS.resolve())

print("\nResumo espectral por condição (médias):")
print(
    df.groupby("condicao")[colunas_resumo]
      .mean()
      .reindex(ORDEM_CONDICOES)
      .round(6)
      .to_string()
)