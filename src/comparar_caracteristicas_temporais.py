
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========================================
# 1. CONFIGURAÇÕES
# ========================================

ARQUIVO = Path("resultados/caracteristicas_temporais.csv")

PASTA_SAIDA = Path("resultados/analise_temporal")
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

ORDEM = ["Saudavel", "F1", "F2", "F3"]
ROTULOS = ["Saudável", "F1", "F2", "F3"]

# U = unidade de aceleração a confirmar
UNIDADE = "U"

caracteristicas_principais = {
    "RMS": ("RMS", UNIDADE),
    "desvio_padrao": ("Desvio padrão", UNIDADE),
    "pico_absoluto": ("Pico absoluto", UNIDADE),
    "fator_crista": ("Fator de crista", "adimensional")
}

caracteristicas_extras = {
    "assimetria": ("Assimetria", "adimensional"),
    "curtose_excesso": ("Curtose excedente", "adimensional")
}

caracteristicas_obrigatorias = [
    "media",
    "RMS",
    "potencia_media",
    "desvio_padrao",
    "pico_absoluto",
    "pico_a_pico",
    "fator_crista"
]

# ========================================
# 2. CARREGAR E VALIDAR A TABELA
# ========================================

df = pd.read_csv(ARQUIVO)

df["condicao"] = df["condicao"].replace({
    "Saudável": "Saudavel"
})

extras = [
    c for c in caracteristicas_extras
    if c in df.columns
]

todas = caracteristicas_obrigatorias + extras

necessarias = [
    "condicao",
    "arquivo_origem",
    "numero_janela",
    "inicio_s"
] + todas

faltando = set(necessarias) - set(df.columns)

if faltando:
    raise ValueError(f"Colunas ausentes: {faltando}")

df = df[df["condicao"].isin(ORDEM)].copy()

for coluna in todas:
    df[coluna] = pd.to_numeric(
        df[coluna], errors="raise"
    )

if not np.isfinite(df[todas].to_numpy()).all():
    raise ValueError("Há características inválidas no CSV.")

if df.duplicated(
    ["arquivo_origem", "numero_janela"]
).any():
    raise ValueError("Há janelas duplicadas no CSV.")

contagem = (
    df.groupby("condicao")
    .size()
    .reindex(ORDEM, fill_value=0)
)

print("\nQUANTIDADE DE JANELAS POR CONDIÇÃO")
print(contagem)

if not (contagem == 60).all():
    raise ValueError(
        "Esperávamos 60 janelas por condição."
    )

# Cores consistentes entre as figuras
cores = plt.rcParams["axes.prop_cycle"].by_key()["color"][:4]


def dados_por_condicao(coluna):
    return [
        df.loc[df["condicao"] == c, coluna].to_numpy()
        for c in ORDEM
    ]


def salvar_figura(fig, nome):
    caminho = PASTA_SAIDA / nome

    fig.savefig(
        caminho,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)
    print("Figura salva:", caminho)


def configurar_eixo(ax, titulo, unidade):
    ax.set_title(titulo)
    ax.set_ylabel(unidade)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(ROTULOS)
    ax.grid(axis="y", alpha=0.25)


# ========================================
# 3. TABELAS DE RESULTADOS
# ========================================

# Tabela com a média de cada característica
tabela_medias = (
    df.groupby("condicao")[todas]
    .mean()
    .reindex(ORDEM)
)

print("\nMÉDIA DAS CARACTERÍSTICAS POR CONDIÇÃO")
print(tabela_medias.round(6).to_string())

tabela_medias.to_csv(
    PASTA_SAIDA / "tabela_medias.csv",
    encoding="utf-8-sig"
)

# Tabela estatística mais completa
resumo = (
    df.groupby("condicao")[todas]
    .agg(["mean", "median", "std", "min", "max"])
    .reindex(ORDEM)
)

resumo.columns = [
    f"{coluna}_{estatistica}"
    for coluna, estatistica in resumo.columns
]

resumo.insert(0, "n_janelas", contagem)

resumo.to_csv(
    PASTA_SAIDA / "resumo_estatistico.csv",
    encoding="utf-8-sig"
)

# ========================================
# 4. BOXPLOTS
# ========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9),
    constrained_layout=True
)

rng = np.random.default_rng(42)

for ax, (coluna, (titulo, unidade)) in zip(
    axes.flat,
    caracteristicas_principais.items()
):

    valores = dados_por_condicao(coluna)

    box = ax.boxplot(
        valores,
        patch_artist=True,
        showmeans=True
    )

    for caixa, cor in zip(box["boxes"], cores):
        caixa.set_facecolor(cor)
        caixa.set_alpha(0.25)

    # Mostrar também as janelas individuais
    for pos, (v, cor) in enumerate(
        zip(valores, cores), start=1
    ):
        deslocamento = rng.normal(0, 0.035, len(v))

        ax.scatter(
            pos + deslocamento,
            v,
            s=9,
            alpha=0.35,
            color=cor
        )

    configurar_eixo(ax, titulo, unidade)

fig.suptitle(
    "Características temporais — Boxplots",
    fontsize=15
)

salvar_figura(fig, "01_boxplots.png")


# ========================================
# 5. GRÁFICOS DE VIOLINO
# ========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9),
    constrained_layout=True
)

for ax, (coluna, (titulo, unidade)) in zip(
    axes.flat,
    caracteristicas_principais.items()
):

    valores = dados_por_condicao(coluna)

    violin = ax.violinplot(
        valores,
        positions=[1, 2, 3, 4],
        showmedians=True,
        showextrema=True
    )

    for corpo, cor in zip(violin["bodies"], cores):
        corpo.set_facecolor(cor)
        corpo.set_alpha(0.45)

    configurar_eixo(ax, titulo, unidade)

fig.suptitle(
    "Características temporais — Violinos",
    fontsize=15
)

salvar_figura(fig, "02_violinos.png")


# ========================================
# 6. HISTOGRAMAS COMPARATIVOS
# ========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9),
    constrained_layout=True
)

for ax, (coluna, (titulo, unidade)) in zip(
    axes.flat,
    caracteristicas_principais.items()
):

    # Mesmas divisões do histograma para todos
    bins = np.histogram_bin_edges(
        df[coluna].to_numpy(),
        bins=20
    )

    for condicao, rotulo, cor in zip(
        ORDEM, ROTULOS, cores
    ):

        valores = df.loc[
            df["condicao"] == condicao,
            coluna
        ]

        ax.hist(
            valores,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            color=cor,
            label=rotulo
        )

    ax.set_title(titulo)
    ax.set_xlabel(unidade)
    ax.set_ylabel("Densidade")
    ax.legend()
    ax.grid(alpha=0.25)

fig.suptitle(
    "Distribuição das características temporais",
    fontsize=15
)

salvar_figura(fig, "03_histogramas.png")


# ========================================
# 7. EVOLUÇÃO AO LONGO DOS 60 SEGUNDOS
# ========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9),
    constrained_layout=True
)

for ax, (coluna, (titulo, unidade)) in zip(
    axes.flat,
    caracteristicas_principais.items()
):

    for condicao, rotulo, cor in zip(
        ORDEM, ROTULOS, cores
    ):

        dados = (
            df[df["condicao"] == condicao]
            .sort_values("numero_janela")
        )

        ax.plot(
            dados["inicio_s"],
            dados[coluna],
            label=rotulo,
            color=cor,
            linewidth=1.2
        )

    ax.set_title(titulo)
    ax.set_xlabel("Início da janela (s)")
    ax.set_ylabel(unidade)
    ax.grid(alpha=0.25)
    ax.legend()

fig.suptitle(
    "Evolução das características ao longo da aquisição",
    fontsize=15
)

salvar_figura(fig, "04_evolucao_temporal.png")


# ========================================
# 8. ASSIMETRIA E CURTOSE
# ========================================

if len(extras) == 2:

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
        constrained_layout=True
    )

    for ax, (coluna, (titulo, unidade)) in zip(
        axes,
        caracteristicas_extras.items()
    ):

        valores = dados_por_condicao(coluna)

        violin = ax.violinplot(
            valores,
            showmedians=True,
            showextrema=True
        )

        for corpo, cor in zip(violin["bodies"], cores):
            corpo.set_facecolor(cor)
            corpo.set_alpha(0.45)

        ax.axhline(
            0,
            linestyle="--",
            color="gray",
            alpha=0.6
        )

        configurar_eixo(ax, titulo, unidade)

    fig.suptitle(
        "Características adicionais — Assimetria e Curtose",
        fontsize=14
    )

    salvar_figura(
        fig,
        "05_assimetria_curtose.png"
    )


print("\nANÁLISE TEMPORAL CONCLUÍDA")
print("Total de janelas:", len(df))
print("Resultados salvos em:", PASTA_SAIDA)
