import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import warnings
import streamlit.components.v1 as components
warnings.filterwarnings('ignore')

from siconfipy import get_fiscal, get_budget, get_annual_acc

# --- Configurações Iniciais ---
st.set_page_config(page_title="Análise Fiscal SICONFI", layout="wide")
sns.set_theme(style="whitegrid")
sns.set_palette("husl")

# --- Funções de Apoio (API do IBGE) ---
@st.cache_data(ttl=3600)
def get_estados():
    url = "https://servicodados.ibge.gov.br/api/v1/localidades/estados"
    try:
        resposta = requests.get(url, timeout=10)
        resposta.raise_for_status()
        estados = sorted(resposta.json(), key=lambda x: x['sigla'])
        return {e['sigla']: e['id'] for e in estados}
    except Exception as e:
        st.error(f"Erro ao buscar estados: {e}")
        return {}

@st.cache_data(ttl=3600)
def get_municipios(uf_id):
    url = f"https://servicodados.ibge.gov.br/api/v1/localidades/estados/{uf_id}/municipios"
    try:
        resposta = requests.get(url, timeout=10)
        resposta.raise_for_status()
        municipios = sorted(resposta.json(), key=lambda x: x['nome'])
        return {m['nome']: m['id'] for m in municipios}
    except Exception as e:
        st.error(f"Erro ao buscar municípios: {e}")
        return {}

# --- Funções de Cálculo CAPAG ---
def calcular_indicador_endividamento(rgf):
    """Indicador I: Dívida Consolidada Bruta / RCL (RGF Anexo 02, 3º quadrimestre)."""
    rgf_3q = rgf[rgf['periodo'] == 3].copy()
    
    divida_bruta = rgf_3q[
        (rgf_3q['anexo'].str.contains('Anexo 02', na=False, case=False)) &
        (rgf_3q['conta'].str.contains('DÍVIDA CONSOLIDADA', case=False, na=False)) &
        (~rgf_3q['conta'].str.contains('LÍQUIDA', case=False, na=False))
    ]
    
    rcl = rgf_3q[
        (rgf_3q['anexo'].str.contains('Anexo 0[26]', regex=True, na=False, case=False)) &
        (rgf_3q['conta'].str.contains('RECEITA CORRENTE LÍQUIDA', case=False, na=False)) &
        (~rgf_3q['conta'].str.contains('DESPESA COM PESSOAL', case=False, na=False))
    ]
    
    if not rcl.empty:
        rcl_prioritaria = rcl[rcl['conta'].str.contains('- RCL', case=False, na=False)]
        if not rcl_prioritaria.empty:
            rcl = rcl_prioritaria

    dc_agg = divida_bruta.groupby('exercicio')['valor'].max()
    rcl_agg = rcl.groupby('exercicio')['valor'].max()

    if not dc_agg.empty and not rcl_agg.empty:
        return (dc_agg / rcl_agg * 100).dropna()
    return pd.Series(dtype=float)

def calcular_indicador_poupanca(rgf, rreo):
    """
    Indicador II: Despesa Corrente / Receita Corrente Ajustada (DCA/RREO).
    Metodologia CAPAG: (Despesas Correntes / (Receitas Correntes - Deduções)).
    Nota: Como a DCA é complexa, usamos o RREO Anexo 01 como proxy para despesas correntes.
    """
    # 1. Receita Corrente Líquida (já extraída no Indicador I, mas vamos recalcular rapidamente)
    rgf_3q = rgf[rgf['periodo'] == 3].copy()
    rcl = rgf_3q[
        (rgf_3q['anexo'].str.contains('Anexo 0[26]', regex=True, na=False, case=False)) &
        (rgf_3q['conta'].str.contains('RECEITA CORRENTE LÍQUIDA', case=False, na=False)) &
        (~rgf_3q['conta'].str.contains('DESPESA COM PESSOAL', case=False, na=False))
    ]
    rcl_agg = rcl.groupby('exercicio')['valor'].max()

    # 2. Despesas Correntes (Proxy via RREO Anexo 01 - Despesas Empenhadas ou Pagas)
    despesas_correntes = rreo[
        (rreo['anexo'].str.contains('Anexo 01', na=False, case=False)) &
        (rreo['conta'].str.contains('DESPESAS CORRENTES', case=False, na=False)) &
        (rreo['periodo'] == 6) # Fechamento do ano
    ]
    desp_corrente_agg = despesas_correntes.groupby('exercicio')['valor'].sum()

    # Calcular o percentual
    if not desp_corrente_agg.empty and not rcl_agg.empty:
        # Alinha os índices
        comum = desp_corrente_agg.index.intersection(rcl_agg.index)
        return (desp_corrente_agg.loc[comum] / rcl_agg.loc[comum] * 100).dropna()
    
    return pd.Series(dtype=float)

def classificar_capag(valor, indicador):
    """Retorna a nota (A, B ou C) conforme a faixa da CAPAG para cada indicador."""
    if indicador == 'endividamento':
        if valor < 60: return 'A'
        elif valor <= 100: return 'B'
        else: return 'C'
    elif indicador == 'poupanca':
        if valor < 85: return 'A'
        elif valor <= 95: return 'B'
        else: return 'C'
    return 'N/A'

def plotar_indicador(indicador, titulo, nome_indicador, limite_ab, limite_bc):
    """Gera um gráfico de barras genérico para os indicadores CAPAG."""
    if indicador is None or indicador.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    cores = []
    for valor in indicador.values:
        nota = classificar_capag(valor, nome_indicador)
        if nota == 'A': cores.append('#28a745')  # Verde
        elif nota == 'B': cores.append('#ffc107')  # Amarelo
        else: cores.append('#dc3545')  # Vermelho

    barras = ax.bar(indicador.index.astype(str), indicador.values, color=cores, edgecolor='black')

    ax.axhline(y=limite_ab, color='orange', linestyle='--', linewidth=1.5, label=f'Limite A/B ({limite_ab}%)')
    ax.axhline(y=limite_bc, color='red', linestyle='--', linewidth=1.5, label=f'Limite B/C ({limite_bc}%)')

    for barra, valor in zip(barras, indicador.values):
        nota = classificar_capag(valor, nome_indicador)
        ax.text(barra.get_x() + barra.get_width()/2, barra.get_height() + 1,
                f'{valor:.1f}% ({nota})', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_title(titulo, fontsize=12)
    ax.set_ylabel('Percentual (%)')
    ax.set_xlabel('Exercício')
    ax.legend(loc='upper right')
    ax.grid(True, axis='y', linestyle='--', alpha=0.7)
    ax.set_ylim(0, max(indicador.max() * 1.3, limite_bc + 20))
    
    plt.tight_layout()
    return fig

# --- Função Principal de Análise ---
@st.cache_resource(show_spinner=False)
def gerar_analise(cod_ibge):
    anos = [2019, 2020, 2021, 2022, 2023, 2024]
    
    try:
        rgf = get_fiscal(year=anos, period=[1, 2, 3], cod=cod_ibge)
        rreo = get_budget(year=anos, period=[1, 2, 3, 4, 5, 6], cod=cod_ibge)
        dca = get_annual_acc(year=anos, cod=cod_ibge)
    except Exception as e:
        return None, f"Erro na extração de dados do SICONFI: {e}", None, None

    # Limpeza básica do RGF
    rgf = rgf[~rgf['conta'].str.contains('TOTAL|SALDO', regex=True, na=False)]

    # --- Cálculos ---
    ind_endividamento = calcular_indicador_endividamento(rgf)
    ind_poupanca = calcular_indicador_poupanca(rgf, rreo)

    # (Gráficos de base continuam os mesmos)
    receitas = rreo[(rreo['anexo'].str.contains('Anexo 01', na=False)) &
                    (rreo['coluna'].str.contains('Até o Bimestre', na=False)) &
                    (rreo['periodo'] == 6) &
                    (rreo['conta'].str.contains(r'RECEITAS \(EXCETO INTRA-ORÇAMENTÁRIAS', regex=True, na=False))]
    despesas = rreo[(rreo['anexo'].str.contains('Anexo 01', na=False)) &
                    (rreo['coluna'].str.contains('DESPESAS PAGAS ATÉ O BIMESTRE', na=False)) &
                    (rreo['periodo'] == 6) &
                    (rreo['conta'].str.contains(r'DESPESAS \(EXCETO INTRA-ORÇAMENTÁRIAS', regex=True, na=False))]
    rec_agg = receitas.groupby('exercicio')['valor'].sum()
    desp_agg = despesas.groupby('exercicio')['valor'].sum()

    pessoal = rgf[(rgf['anexo'].str.contains('Anexo 06', na=False)) &
                  (rgf['coluna'].str.contains('VALOR', na=False)) &
                  (rgf['periodo'] == 3) &
                  (rgf['conta'].str.fullmatch('Despesa Total com Pessoal - DTP', case=True, na=False))]
    rcl_pessoal = rgf[(rgf['anexo'].str.contains('Anexo 06', na=False)) &
              (rgf['coluna'].str.contains('VALOR ATÉ O QUADRIMESTRE', case=False, na=False)) &
              (rgf['periodo'] == 3) &
              (rgf['conta'].str.fullmatch('Receita Corrente Líquida', case=True, na=False))]
    relacao_pessoal = (pessoal.groupby('exercicio')['valor'].sum() / rcl_pessoal.groupby('exercicio')['valor'].sum() * 100).dropna()

    ativo_circ = dca[dca['conta'].str.contains('Ativo Circulante', case=False, na=False)]
    passivo_circ = dca[dca['conta'].str.contains('Passivo Circulante', case=False, na=False)]
    liquidez = (ativo_circ.groupby('exercicio')['valor'].sum() / passivo_circ.groupby('exercicio')['valor'].sum()).dropna()

    ativo_total = dca[dca['cod_conta'].str.startswith('P1.0.0.0.0', na=False)]
    ativo_agg = ativo_total.groupby('exercicio')['valor'].sum()

    # --- Montagem da Figura Base (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Análise Fiscal - Código IBGE: {cod_ibge}', fontsize=16)

    ax = axes[0, 0]
    if not rec_agg.empty and not desp_agg.empty:
        ax.plot(rec_agg.index, rec_agg.values / 1e6, marker='o', label='Receitas')
        ax.plot(desp_agg.index, desp_agg.values / 1e6, marker='s', label='Despesas')
        ax.fill_between(rec_agg.index, rec_agg.values / 1e6, desp_agg.values / 1e6, 
                        where=(rec_agg.values > desp_agg.values), alpha=0.2, color='green', label='Superávit')
        ax.fill_between(rec_agg.index, rec_agg.values / 1e6, desp_agg.values / 1e6, 
                        where=(rec_agg.values <= desp_agg.values), alpha=0.2, color='red', label='Déficit')
        ax.set_title('Receitas vs Despesas (R$ Milhões)')
        ax.legend(fontsize='small')
    else: ax.text(0.5, 0.5, 'Dados indisponíveis', ha='center', va='center')

    ax = axes[0, 1]
    if not relacao_pessoal.empty:
        barras = ax.bar(relacao_pessoal.index.astype(str), relacao_pessoal.values, color='steelblue')
        ax.axhline(y=54, color='red', linestyle='--', linewidth=2, label='Limite LRF (54%)')
        for barra, valor in zip(barras, relacao_pessoal.values):
            if valor > 54: barra.set_color('red')
        ax.set_title('Despesa de Pessoal / RCL (%)')
        ax.legend()
    else: ax.text(0.5, 0.5, 'Dados indisponíveis', ha='center', va='center')

    ax = axes[1, 0]
    if not liquidez.empty:
        ax.plot(liquidez.index, liquidez.values, marker='o', color='darkgreen', linewidth=2)
        ax.axhline(y=1, color='red', linestyle='--', label='Limite de Solvência (1.0)')
        ax.set_title('Índice de Liquidez Corrente')
        ax.legend()
    else: ax.text(0.5, 0.5, 'Dados indisponíveis', ha='center', va='center')

    ax = axes[1, 1]
    if not ativo_agg.empty:
        ax.bar(ativo_agg.index.astype(str), ativo_agg.values / 1e6, color='teal')
        ax.set_title('Ativo Total (R$ Milhões)')
        ax.set_ylabel('R$ Milhões')
        ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    else:
        ax.text(0.5, 0.5, 'Dados indisponíveis', ha='center', va='center')
        ax.set_title('Ativo Total')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    return fig, None, ind_endividamento, ind_poupanca


# --- Interface do Usuário (Streamlit) ---
st.title("📊 Análise Fiscal de Municípios (SICONFI)")
st.markdown("Selecione o Estado e o Município para visualizar os indicadores fiscais calculados a partir dos dados do SICONFI.")

estados = get_estados()

if estados:
    uf_sigla = st.selectbox("1. Selecione o Estado (UF):", options=list(estados.keys()), index=None, placeholder="Escolha um Estado...")
    
    if uf_sigla:
        uf_id = estados[uf_sigla]
        municipios = get_municipios(uf_id)
        
        if municipios:
            municipio_nome = st.selectbox(f"2. Selecione o Município ({uf_sigla}):", options=list(municipios.keys()), index=None, placeholder="Escolha um Município...")
            
            if municipio_nome:
                cod_ibge = municipios[municipio_nome]
                
                status_container = st.empty()
                status_container.info(f"Gerando análise para **{municipio_nome}** (Código IBGE: {cod_ibge}). Aguarde...")
                
                components.html(
                    """
                    <script>
                    if (document.activeElement) { document.activeElement.blur(); }
                    window.parent.scrollTo({ top: 400, behavior: 'smooth' });
                    </script>
                    """,
                    height=0, width=0
                )
                
                with st.spinner('Extraindo dados e gerando gráficos...'):
                    fig, erro, ind_endividamento, ind_poupanca = gerar_analise(cod_ibge)
                
                if erro:
                    status_container.error(erro)
                elif fig:
                    status_container.success(f"✅ Análise concluída para **{municipio_nome}**!")
                    st.pyplot(fig)
                    plt.close(fig)
                
                # --- Exibição dos Indicadores CAPAG ---
                st.subheader("📈 Indicadores CAPAG (Tesouro Nacional)")
                col1, col2 = st.columns(2)
                
                with col1:
                    fig_end = plotar_indicador(
                        ind_endividamento, 
                        "Indicador I - Endividamento\nDívida Consolidada / RCL", 
                        "endividamento", 60, 100
                    )
                    if fig_end:
                        st.pyplot(fig_end)
                        plt.close(fig_end)
                    else:
                        st.info("ℹ️ **Dados indisponíveis:** O município ainda não enviou as informações de Dívida Consolidada (RGF Anexo 02) para o período.")
                
                with col2:
                    fig_poup = plotar_indicador(
                        ind_poupanca, 
                        "Indicador II - Poupança Corrente\nDespesa Corrente / Receita Corrente Ajustada", 
                        "poupanca", 85, 95
                    )
                    if fig_poup:
                        st.pyplot(fig_poup)
                        plt.close(fig_poup)
                    else:
                        st.info("ℹ️ **Dados indisponíveis:** O município ainda não enviou as informações de Despesas/Receitas Correntes para o período.")
                
                st.caption("""
                **Metodologia CAPAG:**
                *   **Indicador I (Endividamento):** Dívida Consolidada Bruta / RCL. Limites: A (<60%), B (60%-100%), C (>100%).
                *   **Indicador II (Poupança Corrente):** Despesa Corrente / Receita Corrente Ajustada. Limites: A (<85%), B (85%-95%), C (>95%).
                """)

                # Legenda geral
                st.caption("""
                **Sobre os indicadores base:**
                *   **Receitas vs Despesas:** Compara a arrecadação com as despesas pagas (execução orçamentária).
                *   **Despesa de Pessoal / RCL:** Mede o comprometimento da Receita Corrente Líquida com pessoal. O limite legal (LRF) é de 54% para municípios.
                *   **Liquidez Corrente:** Capacidade de pagar dívidas de curto prazo (Ativo Circulante / Passivo Circulante). Valores acima de 1 indicam solvência.
                *   **Ativo Total:** Posição patrimonial total do município ao final de cada exercício.
                """)
else:
    st.error("Não foi possível carregar a lista de estados. Verifique sua conexão ou tente novamente mais tarde.")

# --- Rodapé ---
st.markdown("""
<style>
.footer {
    position: fixed;
    left: 0;
    bottom: 0;
    width: 100%;
    background-color: transparent;
    color: #6c757d;
    text-align: center;
    padding: 10px;
    font-size: 14px;
    z-index: 100;
}
.footer a {
    color: #007bff;
    text-decoration: none;
    font-weight: bold;
}
.footer a:hover {
    text-decoration: underline;
}
</style>
<div class="footer">
    Desenvolvido por <a href="https://ferreiraguilher.me" target="_blank">Guilherme Ferreira</a> | 
    <a href="https://github.com/guiajf" target="_blank">GitHub</a>
</div>
""", unsafe_allow_html=True)
