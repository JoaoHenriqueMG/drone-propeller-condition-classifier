"""Leitura dos .mat e representação de janelas do piezoelétrico de DronePropB."""
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.signal.windows import hann
from scipy.special import xlogy

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "dados"
RESULTADOS = RAIZ / "resultados"
FIGURAS = RAIZ / "figuras"
FS = 10_000
N_JANELA = 5_000
TEMPO = ["media", "rms", "potencia_media", "desvio_padrao", "pico_absoluto", "pico_a_pico",
         "fator_crista", "assimetria", "curtose_excesso"]
BANDAS = ["pot_0_200_Hz", "pot_200_600_Hz", "pot_600_5000_Hz"]
SUB_BANDAS = [(600, 1000), (1000, 1500), (1500, 2000), (2000, 3000)]
ESPECTRO = ["freq_dominante_Hz", "amplitude_dominante", "centroide_Hz", "entropia_normalizada",
            "largura_espectral_Hz", "planicidade", *BANDAS, "fracao_0_200_Hz", "fracao_200_600_Hz",
            *[f"fracao_alta_{a}_{b}" for a, b in SUB_BANDAS]]
TEMPO_MODELO = [nome for nome in TEMPO if nome != "potencia_media"]
DOMINIOS = {"A_tempo": TEMPO_MODELO, "B_espectro": ESPECTRO, "C_ambos": TEMPO_MODELO + ESPECTRO}


def ler_mat(origem):
    return loadmat(origem, variable_names=["AccData"], simplify_cells=True)["AccData"]


@contextmanager
def abrir_base(origem):
    """Expõe a mesma leitura por ID para o ZIP v1 e para a pasta descompactada."""
    raiz = Path(origem)
    if raiz.is_dir():
        caminhos = list(raiz.rglob("*.mat"))
        nomes = {p.stem: p for p in caminhos}
        if len(nomes) != len(caminhos):
            raise ValueError("Há arquivos .mat com o mesmo nome na pasta")
        yield nomes, lambda rid: ler_mat(nomes[rid])
    else:
        with ZipFile(raiz) as z:
            caminhos = [p for p in z.namelist() if p.lower().endswith(".mat")]
            nomes = {Path(p).stem: p for p in caminhos}
            if len(nomes) != len(caminhos):
                raise ValueError("Há arquivos .mat com o mesmo nome no ZIP")
            yield nomes, lambda rid: ler_mat(BytesIO(z.read(nomes[rid])))


def fft_unilateral(janelas, fs=FS):
    """Amplitude de pico e potência por bin da componente alternada."""
    n = janelas.shape[-1]
    f = np.fft.rfftfreq(n, d=1/fs)
    centrado = janelas - janelas.mean(axis=-1, keepdims=True)
    mag = np.abs(np.fft.rfft(centrado, axis=-1))
    pesos = np.ones(len(f))
    pesos[1:(n + 1)//2] = 2
    return f, mag * pesos / n, mag**2 * pesos / n**2


def espectrais(x):
    f, amp, energia = fft_unilateral(x)
    e = energia[:, 1:]
    total = e.sum(axis=1, keepdims=True)
    centrado = x - x.mean(axis=1, keepdims=True)
    if (total <= 0).any() or not np.allclose(total[:, 0], centrado.var(axis=1)):
        raise ValueError("Verifique a potência da janela e a identidade de Parseval")
    p = e / total
    dom = 1 + np.argmax(amp[:, 1:], axis=1)
    centro = (p*f[1:]).sum(axis=1)
    entropia = -xlogy(p, p).sum(axis=1)/np.log(len(f)-1)
    largura = np.sqrt((p*(f[1:]-centro[:, None])**2).sum(axis=1))
    piso = np.maximum(e.max(axis=1, keepdims=True)*1e-12, np.finfo(float).tiny)
    plano = np.exp(np.log(np.maximum(e, piso)).mean(axis=1))/e.mean(axis=1)
    bandas = [energia[:, m].sum(axis=1) for m in [(f>0)&(f<200), (f>=200)&(f<600), f>=600]]
    # Convenção histórica: normalização das quatro frações pela potência de 600 Hz a Nyquist.
    mag_hann = np.abs(np.fft.rfft(centrado*hann(x.shape[1], sym=False), axis=1))
    pesos = np.ones(len(f))
    pesos[1:-1] = 2  # N_JANELA é par
    alta = mag_hann**2 * pesos
    soma_alta = alta[:, f>=600].sum(axis=1)
    if (soma_alta <= 0).any():
        raise ValueError("Fração de alta frequência indefinida")
    sub = [alta[:, (f>=a)&(f<b)].sum(axis=1)/soma_alta for a, b in SUB_BANDAS]
    valores = np.column_stack([f[dom], amp[np.arange(len(x)), dom], centro, entropia, largura, plano,
                               *bandas, bandas[0]/total[:, 0], bandas[1]/total[:, 0], *sub])
    return valores.astype(np.float32)


def temporais(x):
    media = x.mean(axis=1)
    centrado = x - media[:, None]
    desvio = centrado.std(axis=1)
    if (desvio == 0).any():
        raise ValueError("Janela constante")
    potencia = (x**2).mean(axis=1)
    rms = np.sqrt(potencia)
    pico = np.abs(x).max(axis=1)
    z = centrado/desvio[:, None]
    return np.column_stack([media, rms, potencia, desvio, pico, np.ptp(x, axis=1),
                            pico/rms, (z**3).mean(axis=1), (z**4).mean(axis=1)-3])
