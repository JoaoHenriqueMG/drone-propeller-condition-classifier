"""Investigação adicional (1ª entrega): efeito da duração das janelas.

Mantém SP3/C1 e compara F0, F1, F2 e F3 (SV3 nos registros defeituosos).
As métricas de separação são DESCRITIVAS para um registro por condição.
Não são métricas de generalização ou de aprendizado de máquina.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import periodogram
from scipy.stats import rankdata

RAIZ = Path(__file__).resolve().parent.parent
PASTA_DADOS = RAIZ / 'DronePropB Ground Testing Dataset'
PASTA_SAIDA = RAIZ / 'resultados' / 'investigacao_janelas'
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
ARQUIVOS = {
    'Saudavel': 'F0_SV0_SP3_C1_R1.mat',
    'F1': 'F1_SV3_SP3_C1.mat',
    'F2': 'F2_SV3_SP3_C1.mat',
    'F3': 'F3_SV3_SP3_C1.mat',
}
DURACOES = [0.1, 0.5, 1., 2.]
FEATURES = ['RMS','centroide_hz','entropia_espectral']

def extrair_janelas(sinal, fs, duracao):
    n = int(round(fs * duracao))
    if n < 2:
        raise ValueError('Janela muito curta')
    resultados = []
    for inicio in range(0, len(sinal)-n+1, n):
        x = sinal[inicio:inicio+n]
        rms = float(np.sqrt(np.mean(x**2)))
        f, psd = periodogram(x,fs=fs,window='hann',detrend='constant',scaling='density')
        energia = psd * (fs/n)
        total = energia.sum()
        if total <= 0:
            cen, ent = np.nan, np.nan
        else:
            cen = float(np.dot(f,energia)/total)
            p = energia/total
            validos = p[p>0]
            ent = float(-np.sum(validos*np.log(validos))/np.log(len(p)))
        resultados.append({'inicio_s': inicio/fs, 'RMS':rms,
                           'centroide_hz':cen,'entropia_espectral':ent})
    return resultados

def auc_descritiva(healthy, faulty):
    """Área sob ROC orientada para a melhor direção. Um só registro/classe."""
    n0,n1=len(healthy),len(faulty)
    r=rankdata(np.r_[healthy,faulty],method='average')
    u=r[n0:].sum()-n1*(n1+1)/2
    auc=u/(n0*n1)
    return float(max(auc,1-auc))

janelas=[]
for condicao, nome in ARQUIVOS.items():
    caminho=PASTA_DADOS/nome
    if not caminho.is_file():
        raise FileNotFoundError(f'Dados não encontrados: {caminho}. Consulte README.md.')
    mat=loadmat(caminho,squeeze_me=True,struct_as_record=False,variable_names=['AccData'])
    acc=mat['AccData']
    x=np.asarray(acc.Vib_Data,dtype=float).ravel()
    fs=float(acc.samplingRate)
    if not np.isfinite(x).all() or fs<=0:
        raise ValueError(f'Amostras inválidas em {nome}')
    for dur in DURACOES:
        vals=extrair_janelas(x,fs,dur)
        for linha in vals:
            janelas.append({'condicao':condicao,'arquivo_origem':nome,
                            'duracao_s':dur,'fs_hz':fs,'n_amostras':int(round(dur*fs)),**linha})

df=pd.DataFrame(janelas)
df.to_csv(PASTA_SAIDA/'caracteristicas_por_janela.csv',index=False)
resumo=[]
for (dur,cond),grp in df.groupby(['duracao_s','condicao']):
    for feat in FEATURES:
        valores=grp[feat]
        mean,std=float(valores.mean()),float(valores.std(ddof=1))
        resumo.append({'duracao_s':dur,'condicao':cond,'caracteristica':feat,
                        'n_janelas':len(valores),'media':mean,'mediana':float(valores.median()),
                        'desvio_padrao':std, 'cv_percentual':100*std/abs(mean) if mean else np.nan})
resumo=pd.DataFrame(resumo)
resumo.to_csv(PASTA_SAIDA/'resumo_janelas.csv',index=False)

separacao=[]
for dur in DURACOES:
    sub=df[df.duracao_s==dur]
    for cond in ['F1','F2','F3']:
        for feat in FEATURES:
            a=sub.loc[sub.condicao=='Saudavel',feat].dropna().to_numpy()
            b=sub.loc[sub.condicao==cond,feat].dropna().to_numpy()
            pooled=np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
            separacao.append({'duracao_s':dur,'defeito':cond,'caracteristica':feat,
               'auc_descritiva_orientada':auc_descritiva(a,b),
               'diferenca_padronizada_abs':abs(b.mean()-a.mean())/pooled if pooled>0 else np.nan})
separacao=pd.DataFrame(separacao)
separacao.to_csv(PASTA_SAIDA/'separacao_descritiva.csv',index=False)

colors=['#4c78a8','#f58518','#54a24b','#e45756']
fig,axes=plt.subplots(3,1,figsize=(14,12),constrained_layout=True)
for ax,feat in zip(axes,FEATURES):
    valores=[]; pos=[]
    for j,dur in enumerate(DURACOES):
        for k,cond in enumerate(ARQUIVOS):
            sub=df[(df.duracao_s==dur)&(df.condicao==cond)][feat].dropna().values
            valores.append(sub)
            pos.append(j*5+k)
    ret=ax.boxplot(valores,positions=pos,widths=.7,patch_artist=True,showmeans=True)
    for i,box in enumerate(ret['boxes']):
        box.set_facecolor(colors[i%4]);box.set_alpha(.5)
    ax.set_xticks([j*5+1.5 for j in range(4)], [f'{d:g} s' for d in DURACOES])
    ax.set_title(feat)
    ax.grid(axis='y',alpha=.3)
from matplotlib.patches import Patch
axes[0].legend(handles=[Patch(facecolor=c,alpha=.5,label=k) for c,k in zip(colors,ARQUIVOS)],ncol=4)
fig.suptitle('Influência da duração nas características — SP3, C1 (SV3 para F1/F2/F3)')
fig.savefig(PASTA_SAIDA/'boxplots_por_duracao.png',dpi=180)
plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
for ax,feat in zip(axes,FEATURES):
    for cond in ['F1','F2','F3']:
        sub=separacao[(separacao.defeito==cond)&(separacao.caracteristica==feat)]
        ax.plot(sub.duracao_s,sub.auc_descritiva_orientada,marker='o',label=cond)
    ax.set_title(feat);ax.set_xlabel('Duração (s)')
    ax.set_ylabel('AUC descritiva (não é validação)')
    ax.set_ylim(.45,1.02);ax.set_xticks(DURACOES);ax.grid(alpha=.3)
axes[0].legend()
fig.savefig(PASTA_SAIDA/'separacao_por_duracao.png',dpi=180)
plt.close(fig)
print('Investigação concluída. Janelas:',len(df))
print('Arquivos em',PASTA_SAIDA)
print(separacao.round(4).to_string(index=False))
