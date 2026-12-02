"""Aplica o modelo B reajustado a uma gravação no formato do experimento."""
import argparse
import json

import numpy as np
import xgboost as xgb

from sinais import FS, N_JANELA, RAIZ, espectrais, ler_mat


def prever(caminho):
    a = ler_mat(caminho)
    x = np.asarray(a["Vib_Data"])
    if a["samplingRate"] != FS or x.ndim != 1 or len(x) not in (20*FS, 60*FS) or not np.isfinite(x).all():
        raise ValueError("Esperada uma gravação AccData de 20 ou 60 s, finita, a 10 kHz")
    modelo = xgb.Booster()
    modelo.load_model(str(RAIZ/"modelos"/"B_espectro_99.json"))
    prob = modelo.predict(xgb.DMatrix(espectrais(x.reshape(-1, N_JANELA)), nthread=1)).astype(float)
    blocos = prob.reshape(-1, 8).mean(axis=1)
    votos = int((blocos >= .5).sum())
    return {"classe": "defeito" if votos > len(blocos)/2 else "saudável",
            "escore": float(np.median(blocos)), "votos_defeito": votos, "blocos": len(blocos)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arquivo_mat")
    print(json.dumps(prever(p.parse_args().arquivo_mat), ensure_ascii=False, indent=2))
