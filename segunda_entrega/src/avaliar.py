"""Treina três XGBoost fixos nas partições históricas e decide por gravação."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
import xgboost as xgb

from sinais import DADOS, DOMINIOS, RAIZ, RESULTADOS

PARAMETROS = dict(booster="gbtree", objective="binary:logistic", eval_metric="logloss",
                  max_depth=3, eta=0.1, min_child_weight=1, reg_lambda=1,
                  subsample=1, colsample_bytree=1, base_score=0.5,
                  tree_method="hist", max_bin=256, nthread=1, seed=42)
ARVORES = 100


def ajustar(x, y):
    return xgb.train(PARAMETROS, xgb.DMatrix(x, label=y, nthread=1), num_boost_round=ARVORES)


def resumir(g):
    vn, fp, fn, vp = confusion_matrix(g.real, g.predito, labels=[0, 1]).ravel()
    recall = vp/(vp+fn)
    especificidade = vn/(vn+fp)
    return pd.Series(dict(avaliacoes=len(g), VN=vn, FP=fp, FN=fn, VP=vp,
                          acuracia=(vn+vp)/len(g), precisao=vp/(vp+fp) if vp+fp else 0,
                          recall=recall, F1=f1_score(g.real, g.predito, zero_division=0),
                          especificidade=especificidade, acuracia_balanceada=(recall+especificidade)/2,
                          F1_macro=f1_score(g.real, g.predito, average="macro"),
                          ROC_AUC=roc_auc_score(g.real, g.escore)))


def conferir_referencia(previsoes):
    chaves = ["rodada", "id_registro"]
    atual = previsoes.query("modelo == 'B_espectro'")
    anterior = pd.read_csv(DADOS/"referencia_historica_B.csv")
    d = anterior.merge(atual, on=chaves, how="outer", validate="one_to_one",
                       suffixes=("_anterior", "_atual"), indicator=True)
    if (not d._merge.eq("both").all() or not d.real_anterior.eq(d.real_atual).all() or
        not d.predito_anterior.eq(d.predito_atual).all() or
        not np.allclose(d.escore_anterior, d.escore_atual, rtol=0, atol=1e-7)):
        raise ValueError("A execução espectral divergiu da referência histórica. Verifique dados e ambiente.")
    print("Referência B conferida nos seis testes por gravação e nos dois testes por data.")


def executar():
    RESULTADOS.mkdir(exist_ok=True)
    modelos = RAIZ/"modelos"
    modelos.mkdir(exist_ok=True)
    reg = pd.read_csv(DADOS/"seis_divisoes_DronePropB.csv").set_index("id_registro")
    j = pd.read_csv(DADOS/"janelas_500ms.csv.gz", float_precision="round_trip")
    ordem = dict(zip(reg.index, range(len(reg))))
    j = j.sort_values(["id_registro", "inicio_s"], key=lambda s: s.map(ordem) if s.name=="id_registro" else s)
    if set(j.id_registro) != set(reg.index) or not j.id_janela.is_unique:
        raise ValueError("IDs de gravações/janelas inconsistentes")
    if not (j.groupby("id_registro").size().reindex(reg.index) == 2*reg.n_janelas_1s).all():
        raise ValueError("Número inesperado de janelas por gravação")
    plano = {f"cv{k}": reg[f"rodada_{k}"].eq("teste") for k in range(1, 7)}
    for dia in ["2024-09-25", "2024-09-29"]:
        plano[dia] = reg.data_AccData.eq(dia)
    previsoes, locais = [], []
    for modelo, nomes in DOMINIOS.items():
        x = j[nomes].to_numpy(np.float32)
        y = j.rotulo_defeito.to_numpy()
        for rodada, retidos in plano.items():
            teste = j.id_registro.isin(reg.index[retidos]).to_numpy()
            treino_ids, teste_ids = set(j.loc[~teste, "id_registro"]), set(j.loc[teste, "id_registro"])
            assert treino_ids.isdisjoint(teste_ids)
            if rodada.startswith("cv"):
                assert (len(treino_ids), len(teste_ids)) == (66, 33)
            clf = ajustar(x[~teste], y[~teste])
            externo = j.loc[teste, ["id_registro", "inicio_s", "rotulo_defeito"]].copy()
            externo["prob"] = clf.predict(xgb.DMatrix(x[teste], nthread=1)).astype(float)
            for rid, gravacao in externo.groupby("id_registro", sort=False):
                assert np.array_equal(gravacao.inicio_s, np.arange(len(gravacao))/2)
                blocos = gravacao.prob.to_numpy().reshape(-1, 8).mean(axis=1)
                votos = blocos >= 0.5
                assert len(blocos) in (5, 15)
                escore = float(np.median(blocos))
                chave = dict(modelo=modelo, rodada=rodada, id_registro=rid)
                previsoes.append({**chave, "real":int(gravacao.rotulo_defeito.iloc[0]),
                                  "escore":escore, "predito":int(votos.sum() > len(votos)/2)})
                locais.extend({**chave, "inicio_s":i*4, "fim_s":(i+1)*4, "media_prob":v,
                               "voto":int(votos[i])} for i, v in enumerate(blocos))
        ajustar(x, y).save_model(str(modelos/f"{modelo}_99.json"))
    d = pd.DataFrame(previsoes)
    conferir_referencia(d)
    cv = d[d.rodada.str.startswith("cv")].copy()
    cv["repeticao"] = 1+(cv.rodada.str[2:].astype(int)-1)//3
    assert cv.groupby(["modelo", "id_registro", "repeticao"]).size().eq(1).all()
    assert cv.groupby("modelo").size().eq(198).all()
    dia = d[~d.rodada.str.startswith("cv")]
    d.to_csv(RESULTADOS/"previsoes_por_gravacao.csv", index=False)
    pd.DataFrame(locais).to_csv(RESULTADOS/"votos_por_bloco.csv.gz", index=False)
    for nome, grupo, chaves in [("metricas", cv, ["modelo"]), ("metricas_por_rodada", cv, ["modelo","rodada"]),
                                 ("metricas_por_dia_retido", dia, ["modelo", "rodada"]),
                                 ("metricas_dias_retidos", dia, ["modelo"])]:
        tab = grupo.groupby(chaves).apply(resumir, include_groups=False)
        tab = tab.astype({c:int for c in ["avaliacoes","VN","FP","FN","VP"]})
        tab.to_csv(RESULTADOS/f"{nome}.csv")
        if nome == "metricas":
            print(tab.round(4).to_string())
    info = {"xgboost":xgb.__version__, "parametros":PARAMETROS, "num_boost_round":ARVORES,
            "atributos_em_ordem":DOMINIOS, "modelo_adotado":"B_espectro",
            "taxa_hz":10000, "janela_s":0.5, "bloco_s":4, "limiar":0.5}
    (modelos/"configuracao.json").write_text(json.dumps(info, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    executar()
