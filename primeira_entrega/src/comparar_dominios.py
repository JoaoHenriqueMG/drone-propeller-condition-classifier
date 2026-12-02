"""Primeira entrega: consistência e comparação entre o tempo e a frequência.

Execute na raiz do repositório, após gerar os dois CSVs de características.
Não treina modelos e não assume independência estatística entre janelas.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent.parent
OUT = RAIZ / 'resultados' / 'comparacao_dominios'
OUT.mkdir(parents=True, exist_ok=True)

colunas_chave = ['arquivo_origem', 'numero_janela']
t = pd.read_csv(RAIZ / 'resultados' / 'caracteristicas_temporais.csv')
f = pd.read_csv(RAIZ / 'resultados' / 'caracteristicas_espectrais.csv')

for nome, df in [('temporal', t), ('espectral', f)]:
    if df.duplicated(colunas_chave).any():
        raise ValueError(f'Janela duplicada na tabela {nome}')
    if df[colunas_chave].isna().any().any():
        raise ValueError(f'Identificação ausente na tabela {nome}')

colunas_espectrais = colunas_chave + [
    'condicao', 'inicio_s', 'fim_s', 'fs_hz', 'n_amostras',
    'freq_dominante_hz', 'mag_dominante', 'centroide_hz',
    'entropia_espectral', 'potencia_b1', 'potencia_b2', 'potencia_b3',
    'fracao_b1', 'fracao_b2', 'fracao_b3',
    'largura_banda_hz', 'planicidade_espectral'
]

df = t.merge(
    f[colunas_espectrais], on=colunas_chave,
    how='outer', indicator=True, validate='one_to_one',
    suffixes=('_tempo', '_freq')
)
if not (df['_merge'] == 'both').all():
    raise ValueError('Janelas sem correspondência entre os domínios.')
for nome in ['condicao', 'inicio_s', 'fim_s', 'fs_hz', 'n_amostras']:
    a, b = df[f'{nome}_tempo'], df[f'{nome}_freq']
    ok = (a == b).all() if nome == 'condicao' else np.allclose(a, b, rtol=1e-10, atol=1e-10)
    if not ok:
        raise ValueError(f'Metadados inconsistentes entre domínios: {nome}')

df = df.drop(columns=['_merge'] + [f'{c}_freq' for c in ['condicao','inicio_s','fim_s','fs_hz','n_amostras']])
df = df.rename(columns={f'{c}_tempo': c for c in ['condicao','inicio_s','fim_s','fs_hz','n_amostras']})

# Parseval: o cálculo espectral original subtrai a média e usa janela retangular.
# Portanto a soma das potências dos bins deve ser igual à variância populacional.
potencia_espectral = df[['potencia_b1', 'potencia_b2', 'potencia_b3']].sum(axis=1)
df['potencia_variavel_fft'] = potencia_espectral
df['erro_parseval'] = potencia_espectral - df['desvio_padrao']**2
df['erro_rms_identidade'] = df['RMS']**2 - (df['media']**2 + df['desvio_padrao']**2)
if not np.allclose(df['erro_parseval'], 0, rtol=0, atol=1e-9):
    raise ValueError('Erro de consistência entre a potência espectral e a variância.')
if not np.allclose(df['erro_rms_identidade'], 0, rtol=0, atol=1e-9):
    raise ValueError('Erro na identidade RMS² = média² + variância.')

cols = ['RMS','potencia_media','desvio_padrao','pico_absoluto','pico_a_pico','fator_crista',
        'freq_dominante_hz','mag_dominante','potencia_b1','potencia_b2','potencia_b3',
        'fracao_b1','fracao_b2','fracao_b3','centroide_hz','entropia_espectral',
        'largura_banda_hz','planicidade_espectral']
resumo = df.groupby(['condicao', 'arquivo_origem'],as_index=False)[cols].mean()

# Matriz de correlação apenas descritiva. 240 janelas não equivalem a 240 experimentos independentes.
corr = df[cols].corr(numeric_only=True)

df.to_csv(OUT/'caracteristicas_combinadas.csv', index=False)
resumo.to_csv(OUT/'resumo_por_registro.csv', index=False)
corr.to_csv(OUT/'correlacoes_descritivas.csv')

fig, axes = plt.subplots(1, 2, figsize=(12.5,5), constrained_layout=True)
conds = ['Saudavel','F1','F2','F3']
for cond in conds:
    grupo = df[df.condicao == cond]
    axes[0].scatter(grupo.RMS, grupo.centroide_hz, s=15, alpha=.55, label=cond)
    axes[1].scatter(grupo.RMS, grupo.entropia_espectral, s=15, alpha=.55, label=cond)
for ax in axes:
    ax.set_xlabel('RMS (U)')
    ax.grid(alpha=.25)
    ax.legend()
axes[0].set_ylabel('Centroide (Hz)')
axes[1].set_ylabel('Entropia espectral normalizada')
fig.suptitle('Características temporais e espectrais dos mesmos registros')
fig.savefig(OUT/'comparacao_rms_centroide_entropia.png', dpi=180)
plt.close(fig)
print('Comparação concluída:',len(df),'janelas,',resumo.shape[0],'registros')
print('Maior erro Parseval:',df.erro_parseval.abs().max())
print(resumo[['condicao','RMS','centroide_hz','entropia_espectral']].round(5).to_string(index=False))
print('Arquivos em:', OUT)
