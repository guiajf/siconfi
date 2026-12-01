import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import warnings
warnings.filterwarnings('ignore')

from siconfipy import get_fiscal, get_budget, get_annual_acc

# --- Configurações Iniciais ---
st.set_page_config(page_title="Análise Fiscal SICONFI", layout="wide")
sns.set_theme(style="whitegrid")
sns.set_palette("husl")

# --- Funções de Apoio (API do IBGE) ---
@st.cache_data(ttl=3600) # Cache para evitar chamadas repetidas à API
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

# --- Função Principal de Análise ---
@st.cache_resource(show_spinner=False) # Cache para não reprocessar a cada interação
def gerar_analise(cod_ibge):
    anos = [2019, 2020, 2021, 2022, 2023, 2024]
    
    try:
        # Extração de Dados
        rgf = get_fiscal(year=anos, period=[1, 2, 3], cod=cod_ibge)
        rgf = rgf[~rgf['conta'].str.contains('TOTAL|SALDO', regex=True, na=False)]
        rreo = get_budget(year=anos, period=[1, 2, 3, 4, 5, 6], cod=cod_ibge)
        dca = get_annual_acc(year=anos, cod=cod_ibge)
    except Exception as e:
        return None, f"Erro na extração de dados do SICONFI: {e}"

    # --- Cálculos dos Indicadores ---
    
    # 1. Receitas vs Despesas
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

    # 2. Despesa de Pessoal vs RCL
    pessoal = rgf[(rgf['anexo'].str.contains('Anexo 06', na=False)) &
                  (rgf['coluna'].str.contains('VALOR', na=False)) &
                  (rgf['periodo'] == 3) &
                  (rgf['conta'].str.fullmatch('Despesa Total com Pessoal - DTP', case=True, na=False))]
    rcl = rgf[(rgf['anexo'].str.contains('Anexo 06', na=False)) &
              (rgf['coluna'].str.contains('VALOR ATÉ O QUADRIMESTRE', case=False, na=False)) &
              (rgf['periodo'] == 3) &
              (rgf['conta'].str.fullmatch('Receita Corrente Líquida', case=True, na=False))]
    relacao_pessoal = (pessoal.groupby('exercicio')['valor'].sum() / rcl.groupby('exercicio')['valor'].sum() * 100).dropna()

    # 3. Liquidez Corrente
    ativo_circ = dca[dca['conta'].str.contains('Ativo Circulante', case=False, na=False)]
    passivo_circ = dca[dca['conta'].str.contains('Passivo Circulante', case=False, na=False)]
    liquidez = (ativo_circ.groupby('exercicio')['valor'].sum() / passivo_circ.groupby('exercicio')['valor'].sum()).dropna()

    # --- Geração dos Gráficos ---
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
    
    # Filtro exato pelo código da conta totalizadora do Ativo
    # Isso garante que pegaremos apenas o 'Ativo' nível 1, sem somar suas ramificações.
    ativo_total = dca[dca['cod_conta'].str.startswith('P1.0.0.0.0', na=False)]
    
    # Verifica se encontrou os dados para não quebrar o app
    if not ativo_total.empty:
        # Como é uma conta totalizadora, pegamos o valor exato (ou somamos, caso haja duplicatas do mesmo dia)
        ativo_agg = ativo_total.groupby('exercicio')['valor'].sum()
        
        ax.bar(ativo_agg.index.astype(str), ativo_agg.values / 1e6, color='teal')
        ax.set_title('Ativo Total (R$ Milhões)')
        ax.set_ylabel('R$ Milhões')
        ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    else:
        ax.text(0.5, 0.5, 'Dados indisponíveis', ha='center', va='center')
        ax.set_title('Ativo Total')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    return fig, None

# --- Interface do Usuário (Streamlit) ---
import streamlit.components.v1 as components # Importação necessária para o ajuste de foco

st.title("📊 Análise Fiscal de Municípios (SICONFI)")
st.markdown("Selecione o Estado e o Município para visualizar os indicadores fiscais calculados a partir dos dados do SICONFI.")

# Seleção de Estado e Município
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
                
                # Cria um espaço reservado para a mensagem de status
                status_container = st.empty()
                status_container.info(f"Gerando análise para **{municipio_nome}** (Código IBGE: {cod_ibge}). Aguarde...")
                
                # JS para retirar o foco do selectbox (simula o TAB)
                components.html(
                    """
                    <script>
                    // Remove o foco do elemento ativo (o selectbox)
                    if (document.activeElement) {
                        document.activeElement.blur();
                    }
                    // Rola a tela para baixo suavemente para mostrar o gráfico
                    window.parent.scrollTo({ top: 400, behavior: 'smooth' });
                    </script>
                    """,
                    height=0,
                    width=0
                )
                
                with st.spinner('Extraindo dados e gerando gráficos...'):
                    fig, erro = gerar_analise(cod_ibge)
                
                if erro:
                    status_container.error(erro) # Substitui a mensagem de "Aguarde" pelo erro
                elif fig:
                    # Substitui a mensagem de "Aguarde" pela mensagem de sucesso
                    status_container.success(f"✅ Análise concluída para **{municipio_nome}**!")
                    
                    st.pyplot(fig)
                    st.caption("""
                    **Sobre os indicadores:**
                    *   **Receitas vs Despesas:** Compara a arrecadação com as despesas pagas (execução orçamentária).
                    *   **Despesa de Pessoal / RCL:** Mede o comprometimento da Receita Corrente Líquida com pessoal. O limite legal (LRF) é de 54% para municípios.
                    *   **Liquidez Corrente:** Capacidade de pagar dívidas de curto prazo (Ativo Circulante / Passivo Circulante). Valores acima de 1 indicam solvência.
                    *   **Ativo Total:** Posição patrimonial total do município ao final de cada exercício.
                    """)
else:
    st.error("Não foi possível carregar a lista de estados. Verifique sua conexão ou tente novamente mais tarde.")
