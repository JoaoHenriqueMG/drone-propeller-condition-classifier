"""Confere o inventário histórico do piezo e extrai toda a duração das gravações elegíveis."""
import argparse
from hashlib import sha256

import numpy as np
import pandas as pd

from sinais import DADOS, ESPECTRO, FS, N_JANELA, TEMPO, abrir_base, espectrais, temporais


def extrair(zip_bruto):
    inventario = pd.read_csv(DADOS/"inventario_DronePropB.csv").set_index("id_registro")
    plano = pd.read_csv(DADOS/"seis_divisoes_DronePropB.csv").set_index("id_registro")
    tabelas = {}
    hashes = set()
    with abrir_base(zip_bruto) as (arquivos, ler):
        if set(arquivos) != set(inventario.index):
            raise ValueError("O conjunto de arquivos diverge do inventário DronePropB v1")
        for rid, reg in inventario.iterrows():
            a = ler(rid)
            x = np.asarray(a["Vib_Data"])
            resumo = sha256(np.ascontiguousarray(x, dtype="<f8")).hexdigest()
            if resumo != reg.sha256_AccData_Vib_Data_float64_little_endian:
                raise ValueError(f"Sinal diferente do inventário em {rid}")
            if rid not in plano.index:
                continue
            if (x.ndim != 1 or not np.isfinite(x).all() or a["samplingRate"] != FS or
                len(x) != FS*plano.at[rid, "n_janelas_1s"] or resumo in hashes or
                not np.allclose(a["t"], np.arange(len(x))/FS, rtol=0, atol=1e-10)):
                raise ValueError(f"Falha na conferência de aquisição em {rid}")
            hashes.add(resumo)
            janelas = x.reshape(-1, N_JANELA)
            t = pd.DataFrame(temporais(janelas), columns=TEMPO)
            s = pd.DataFrame(espectrais(janelas), columns=ESPECTRO)
            indices = np.arange(len(janelas))
            meta = pd.DataFrame({"id_janela": [f"{rid}_J{i+1:03d}" for i in indices],
                                 "id_registro": rid, "inicio_s": indices/2, "fim_s": (indices+1)/2,
                                 "F": reg.F, "rotulo_defeito": int(reg.F != "F0")})
            tabelas[rid] = pd.concat([meta, t, s], axis=1)
    todos = pd.concat([tabelas[rid] for rid in plano.index], ignore_index=True)
    if (len(todos) != 9480 or not todos.id_janela.is_unique or
        not np.isfinite(todos[TEMPO + ESPECTRO]).all().all()):
        raise ValueError("Tabela de características inconsistente")
    todos.to_csv(DADOS/"janelas_500ms.csv.gz", index=False, float_format="%.17g")
    print(f"{len(tabelas)} gravações e {len(todos)} janelas extraídas.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_bruto", help="ZIP original ou pasta com os 111 arquivos .mat")
    extrair(parser.parse_args().zip_bruto)
