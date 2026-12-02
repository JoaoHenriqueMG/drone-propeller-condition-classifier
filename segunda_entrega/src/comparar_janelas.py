"""Reproduz a comparação histórica que motivou o uso de 0,5 s no modelo espectral."""
import argparse

import numpy as np
import pandas as pd
import xgboost as xgb

from avaliar import ajustar, resumir
from sinais import DADOS, FS, RESULTADOS, abrir_base, espectrais


def comparar(origem):
    reg = pd.read_csv(DADOS/"seis_divisoes_DronePropB.csv")
    etiquetas = reg.F.ne("F0").to_numpy(int)
    duracoes_ms = [100, 250, 500, 1000, 2000]
    features = {ms: [] for ms in duracoes_ms}
    with abrir_base(origem) as (_, ler):
        for rid in reg.id_registro:
            x = ler(rid)["Vib_Data"]
            for ms in duracoes_ms:
                features[ms].append(espectrais(x.reshape(-1, FS*ms//1000)))
    linhas = []
    for ms, registros in features.items():
        for k in range(1, 7):
            teste = reg[f"rodada_{k}"].eq("teste").to_numpy()
            ids_treino = np.flatnonzero(~teste)
            x = np.concatenate([registros[i] for i in ids_treino])
            y = np.repeat(etiquetas[ids_treino], [len(registros[i]) for i in ids_treino])
            m = ajustar(x, y)
            for i in np.flatnonzero(teste):
                prob = m.predict(xgb.DMatrix(registros[i], nthread=1)).astype(float)
                blocos = prob.reshape(-1, 4000//ms).mean(axis=1)
                escore = np.median(blocos)
                linhas.append(dict(janela_ms=ms, rodada=k, id_registro=reg.at[i,"id_registro"],
                                   real=etiquetas[i], escore=escore, predito=int(escore>=.5)))
    d = pd.DataFrame(linhas)
    RESULTADOS.mkdir(exist_ok=True)
    d.to_csv(RESULTADOS/"previsoes_duracao.csv.gz", index=False)
    d.groupby("janela_ms").apply(resumir, include_groups=False).to_csv(RESULTADOS/"comparacao_duracao.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dados", help="ZIP original ou pasta descompactada")
    comparar(p.parse_args().dados)
