"""Gera as figuras e suas tabelas a partir das janelas e dos sinais brutos."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, periodogram, resample_poly
from scipy.special import xlogy

from sinais import (BANDAS, DADOS, ESPECTRO, FIGURAS, FS, RESULTADOS, TEMPO,
                    abrir_base, espectrais, fft_unilateral, temporais)

IDS = ["F0_SV0_SP3_C1_R1"] + [f"F{i}_SV3_SP3_C1" for i in (1, 2, 3)]
CLASSES = ["F0", "F1", "F2", "F3"]
CORES = ["#176B72", "#B84F2E", "#5453A0", "#886B1E"]
plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.labelcolor":"#293a48", "axes.edgecolor":"#8c9aa2", "axes.titlelocation":"left",
                     "axes.titleweight":"semibold", "figure.constrained_layout.use":True,
                     "axes.axisbelow":True, "legend.frameon":False, "savefig.facecolor":"white"})


def salvar(fig, nome):
    fig.savefig(FIGURAS/f"{nome}.png", dpi=205, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)


def distribuicoes(reg, colunas, titulos, nome, ncols):
    nrows = (len(colunas)+ncols-1)//ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(9, 2.55*nrows), squeeze=False)
    rng = np.random.default_rng(42)
    for ax, col, titulo in zip(axs.flat, colunas, titulos):
        grupos = [reg.loc[reg.F.eq(c), col].to_numpy() for c in CLASSES]
        bp = ax.boxplot(grupos, patch_artist=True, showfliers=False, widths=0.52,
                        medianprops={"color":"#202832","linewidth":1.5})
        for i, (vals, cor, box) in enumerate(zip(grupos, CORES, bp["boxes"]), 1):
            box.set_facecolor(cor)
            box.set_alpha(0.22)
            ax.scatter(i+rng.uniform(-.12, .12, len(vals)), vals, s=9, alpha=.65, c=cor)
        ax.set_xticks(range(1,5), CLASSES)
        ax.set_title(titulo, fontsize=10)
        ax.grid(axis="y", alpha=.22)
        if col in BANDAS:
            ax.set_yscale("log")
    for ax in list(axs.flat)[len(colunas):]:
        ax.set_visible(False)
    salvar(fig, nome)


def resumo_e_matrizes():
    j = pd.read_csv(DADOS/"janelas_500ms.csv.gz")
    reg = j.groupby(["F","id_registro"], as_index=False)[TEMPO+ESPECTRO].median()
    reg.to_csv(RESULTADOS/"medianas_por_gravacao.csv", index=False)
    reg.groupby("F")[TEMPO+ESPECTRO].median().T.to_csv(RESULTADOS/"medianas_por_condicao.csv")
    distribuicoes(reg, ["rms", "desvio_padrao", "pico_absoluto", "fator_crista"],
                  ["RMS (u.n.)", "Desvio padrão (u.n.)", "Pico absoluto (u.n.)", "Fator de crista"],
                  "distribuicoes_tempo", 4)
    distribuicoes(reg, ["freq_dominante_Hz", "centroide_Hz", "entropia_normalizada", *BANDAS],
                  ["Frequência dominante (Hz)","Centroide (Hz)","Entropia normalizada",
                   "0–200 Hz (u.n.²)","200–600 Hz (u.n.²)","600–5.000 Hz (u.n.²)"],
                  "distribuicoes_espectro", 3)
    m = pd.read_csv(RESULTADOS/"metricas.csv").set_index("modelo")
    fig, axs = plt.subplots(1, 3, figsize=(9, 3.05))
    for ax, (nome, row), titulo in zip(axs, m.iterrows(), ["A · Tempo", "B · Espectro", "C · Ambos"]):
        cm = row[["VN","FP","FN","VP"]].to_numpy(int).reshape(2,2)
        frac = cm/cm.sum(axis=1, keepdims=True)
        ax.imshow(frac, vmin=0, vmax=1, cmap="Blues")
        for (y, x), n in np.ndenumerate(cm):
            cor = "white" if frac[y, x] > .54 else "#132333"
            ax.text(x, y-.07, str(n), va="center", ha="center", fontsize=19, weight="bold", color=cor)
            ax.text(x, y+.21, f"{100*frac[y,x]:.1f}%".replace(".",","), va="center", ha="center",
                    fontsize=9, color=cor)
        ax.set_xticks([0,1], ["Saudável", "Defeito"])
        ax.set_yticks([0,1], ["Saudável", "Defeito"])
        ax.set_title(titulo)
        ax.set_xlabel("Predição")
    axs[0].set_ylabel("Condição real")
    salvar(fig, "matrizes_confusao")


def exemplos(ondas):
    tempo = np.arange(500)/FS
    fig, axs = plt.subplots(2, 2, figsize=(9, 4.35), sharex="row", sharey="row")
    picos = []
    for i in (0,1):
        x = ondas[i][5*FS:5*FS+5000]
        f, a, _ = fft_unilateral(x)
        axs[0,i].plot(1000*tempo, x[:len(tempo)], color=CORES[i], lw=.8)
        axs[0,i].set_title(["F0 · saudável", "F1 · defeito, severidade SV3"][i])
        axs[0,i].set_xlabel("Tempo a partir de 5 s (ms)")
        axs[1,i].plot(f, a, color=CORES[i], lw=.9)
        pk = find_peaks(a)[0]
        p = pk[np.argsort(-a[pk])][:3]
        for k in p[:2]:
            axs[1,i].annotate(f"{f[k]:.0f} Hz", (f[k],a[k]), xytext=(4,3), textcoords="offset points", fontsize=8)
        picos.extend({"id_registro":IDS[i], "frequencia_Hz":f[k], "amplitude":a[k]} for k in p)
        axs[1,i].set(xlim=(0,650), ylim=(0,.50), xlabel="Frequência (Hz)")
    axs[0,0].set_ylabel("Vibração (u.n.)")
    axs[1,0].set_ylabel("Amplitude (u.n.)")
    salvar(fig, "tempo_espectro_par")
    pd.DataFrame(picos).to_csv(RESULTADOS/"picos_exemplos.csv", index=False)


def resolucao_aliasing(ondas):
    inicio = 5*FS
    fig, axs = plt.subplots(1,2,figsize=(9.2,3.25))
    for n, cor in [(1000, CORES[0]), (5000, CORES[2])]:
        f, a, _ = fft_unilateral(ondas[2][inicio:inicio+n])
        m = (f>=343)&(f<=414)
        axs[0].plot(f[m], a[m], marker="o", ms=3, color=cor,
                    label=f"{n/FS:.1f} s, Δf = {FS/n:.0f} Hz".replace(".",","))
    axs[0].set(title="Resolução no registro F2", xlabel="Frequência (Hz)", ylabel="Amplitude (u.n.)")
    axs[0].legend(fontsize=8)
    # Filtrar o registro inteiro antes do recorte reduz efeitos de borda no trecho ilustrado.
    xb = ondas[1]
    dec = xb[::20]
    filtrado = resample_poly(xb, 1, 20)
    original = fft_unilateral(xb[inicio:inicio+5000])
    medidas = {}
    for nome, sig, cor in [("Sem filtro",dec,CORES[1]), ("Com filtro",filtrado,CORES[0])]:
        f, a, _ = fft_unilateral(sig[2500:2750], 500)
        axs[1].plot(f,a, label=nome, lw=1.3, color=cor)
        medidas[nome] = a[np.argmin(abs(f-120))]
    axs[1].axvline(120, color="#52616a", ls=":", lw=1)
    axs[1].set(title="Aliasing no registro F1", xlim=(104,143), xlabel="Frequência a 500 Hz (Hz)",
               ylabel="Amplitude (u.n.)")
    axs[1].legend(fontsize=8)
    salvar(fig, "resolucao_aliasing")
    medidas["original_em_380_Hz"] = original[1][original[0]==380][0]
    medidas["original_em_120_Hz"] = original[1][original[0]==120][0]
    pd.DataFrame([medidas]).to_csv(RESULTADOS/"aliasing_em_120Hz.csv", index=False)


def primeira_etapa(ondas):
    resumo, estabilidade = [], []
    for rid, x in zip(IDS, ondas):
        frames = x.reshape(-1, FS)
        linha = dict(zip(TEMPO, temporais(frames).mean(axis=0)))
        linha.update(dict(zip(ESPECTRO, espectrais(frames).astype(float).mean(axis=0))))
        resumo.append({"id_registro": rid, **linha})
        for t in [.1,.5,1.,2.]:
            j = x.reshape(-1, int(FS*t))
            f, psd = periodogram(j, fs=FS, window="hann", axis=1, detrend="constant")
            e = psd[:,1:]
            p = e/e.sum(axis=1, keepdims=True)
            for col, vals in {"RMS":np.sqrt((j*j).mean(axis=1)), "Centroide":p@f[1:],
                              "Entropia":-xlogy(p,p).sum(axis=1)/np.log(len(f)-1)}.items():
                q1, med, q3 = np.quantile(vals, [.25,.5,.75])
                estabilidade.append(dict(F=rid[:2], duracao_s=t, caracteristica=col, mediana=med,
                                         iqr=q3-q1, iqr_relativo=(q3-q1)/med))
    pd.DataFrame(resumo).to_csv(RESULTADOS/"primeira_etapa_4_registros_1s.csv", index=False)
    est = pd.DataFrame(estabilidade)
    est.to_csv(RESULTADOS/"estabilidade_duracao.csv", index=False)
    fig, axs = plt.subplots(1,3, figsize=(9.2,2.8), sharex=True)
    for ax, col in zip(axs, ["RMS","Centroide","Entropia"]):
        for classe, cor in zip(CLASSES, CORES):
            v = est[est.F.eq(classe)&est.caracteristica.eq(col)]
            ax.plot(range(4), v.iqr_relativo*100, label=classe, color=cor, marker="o", lw=1.4, ms=4)
        ax.set_title(col, fontsize=10)
        ax.set_xticks(range(4), ["0,1","0,5","1","2"])
        ax.set_xlabel("Duração da janela (s)")
        ax.grid(axis="y", alpha=.22)
    axs[0].set_ylabel("IQR / mediana (%)")
    axs[-1].legend(ncol=2, fontsize=8)
    salvar(fig, "estabilidade_janelas")


def gerar(bruto=None):
    FIGURAS.mkdir(exist_ok=True)
    RESULTADOS.mkdir(exist_ok=True)
    resumo_e_matrizes()
    if bruto:
        with abrir_base(bruto) as (_, ler):
            ondas = [ler(rid)["Vib_Data"] for rid in IDS]
        exemplos(ondas)
        resolucao_aliasing(ondas)
        primeira_etapa(ondas)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip_bruto", nargs="?")
    gerar(p.parse_args().zip_bruto)
