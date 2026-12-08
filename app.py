import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import seaborn as sns
import requests
import warnings
import streamlit.components.v1 as components
from datetime import date
warnings.filterwarnings('ignore')

from siconfipy import get_fiscal, get_budget, get_annual_acc

# --- Configurações Iniciais ---
st.set_page_config(page_title="Análise Fiscal SICONFI", layout="wide")
sns.set_theme(style="whitegrid", palette="husl")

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

# --- Definição dinâmica dos anos de análise ---
def calcular_anos_analise(ano_inicial=2019):
    """
    Retorna a lista de anos fiscais fechados a serem analisados.
    Regra (Manual de Análise Fiscal 2026, seção 2.1):
      - A análise usa relatórios publicados até 30/04 do ano corrente.
      - O último ano fiscal fechado é o ano anterior ao corrente,
        desde que a data atual seja >= 30/04. Caso contrário, recua um ano.
    """
    hoje = date.today()
    ano_corrente = hoje.year
    if (hoje.month, hoje.day) >= (4, 30):
        ultimo_fechado = ano_corrente - 1
    else:
        ultimo_fechado = ano_corrente - 2
    if ultimo_fechado < ano_inicial:
        ultimo_fechado = ano_inicial
    return list(range(ano_inicial, ultimo_fechado + 1))

# --- Formatter para valores em R$ ---
def format_brl(x, pos=None):
    if abs(x) >= 1e6:
        return f'R${x/1e6:,.1f}M'
    elif abs(x) >= 1e3:
        return f'R${x/1e3:,.0f}K'
    return f'R${x:,.0f}'

formatter_brl = FuncFormatter(format_brl)

# --- Funções de Extração Robustas ---
def extrair_conta(rgf_base, regex_conta, regex_coluna=None):
    """Extrai uma conta do RGF, tolerando variações de rótulo de coluna."""
    if regex_coluna is None:
        regex_coluna = r'VALOR|Valor|Saldo do exerc[ií]cio corrente|Até o 3º'
    sel = rgf_base[
        (rgf_base['conta'].astype(str).str.contains(regex_conta, case=False, na=False)) &
        (rgf_base['coluna'].astype(str).str.contains(regex_coluna, case=False, na=False))
    ]
    if sel.empty:
        sel = rgf_base[
            (rgf_base['conta'].astype(str).str.contains(regex_conta, case=False, na=False))
        ]
    if sel.empty:
        return pd.Series(dtype=float)
    return sel.groupby('exercicio')['valor'].max()

# --- Indicador I CAPAG: Endividamento (DC / RCL) ---
def calcular_indicador_endividamento(rgf):
    """
    Indicador I CAPAG (Portaria MF 1.583/2023, alterada pela 1.764/2024):
      DC Bruta / RCL × 100
    Limites: A (<60%), B (60%–100%), C (>100%).
    """
    rgf_3q = rgf[rgf['periodo'] == 3].copy()

    dc = rgf_3q[
        (rgf_3q['anexo'].astype(str).str.contains('Anexo 02', case=False, na=False)) &
        (rgf_3q['conta'].astype(str).str.fullmatch(
            r'DÍVIDA CONSOLIDADA\s*-\s*DC\s*\(I\)', case=False, na=False))
    ]
    if dc.empty:
        dc = rgf_3q[
            (rgf_3q['anexo'].astype(str).str.contains('Anexo 02', case=False, na=False)) &
            (rgf_3q['conta'].astype(str).str.contains(
                r'DÍVIDA CONSOLIDADA(?!\s*LÍQUIDA)', case=False, na=False))
        ]
    dc_agg = dc.groupby('exercicio')['valor'].max()

    rcl = rgf_3q[
        (rgf_3q['anexo'].astype(str).str.contains('Anexo 06', case=False, na=False)) &
        (rgf_3q['conta'].astype(str).str.fullmatch(
            r'Receita Corrente Líquida', case=False, na=False))
    ]
    if rcl.empty:
        rcl = rgf_3q[
            (rgf_3q['anexo'].astype(str).str.contains('Anexo 02', case=False, na=False)) &
            (rgf_3q['conta'].astype(str).str.contains(
                r'RECEITA CORRENTE LÍQUIDA', case=False, na=False))
        ]
    rcl_agg = rcl.groupby('exercicio')['valor'].max()

    anos = sorted(set(dc_agg.index) & set(rcl_agg.index))
    dc_agg = dc_agg.reindex(anos)
    rcl_agg = rcl_agg.reindex(anos)

    if dc_agg.empty or rcl_agg.empty:
        return pd.Series(dtype=float)
    return (dc_agg / rcl_agg.replace(0, np.nan) * 100).dropna()

# --- Indicador II CAPAG: Poupança Corrente ---
def calcular_indicador_poupanca(rgf, rreo):
    """
    Indicador II CAPAG:
      (Receitas Correntes − Despesas Correntes) / RCL × 100
    Limites: A (>15%), B (0%–15%), C (<0%).
    """
    rgf_3q = rgf[rgf['periodo'] == 3].copy()

    rcl = rgf_3q[
        (rgf_3q['anexo'].astype(str).str.contains('Anexo 06', case=False, na=False)) &
        (rgf_3q['conta'].astype(str).str.fullmatch(
            r'Receita Corrente Líquida', case=False, na=False))
    ]
    rcl_agg = rcl.groupby('exercicio')['valor'].max()

    rec_corr = rreo[
        (rreo['anexo'].astype(str).str.contains('Anexo 01', case=False, na=False)) &
        (rreo['coluna'].astype(str).str.contains('Até o Bimestre', case=False, na=False)) &
        (rreo['periodo'] == 6) &
        (rreo['conta'].astype(str).str.fullmatch(
            r'RECEITAS CORRENTES', case=False, na=False))
    ]
    rec_corr_agg = rec_corr.groupby('exercicio')['valor'].max()

    desp_corr = rreo[
        (rreo['anexo'].astype(str).str.contains('Anexo 01', case=False, na=False)) &
        (rreo['coluna'].astype(str).str.contains(
            r'DESPESAS EMPENHADAS ATÉ O BIMESTRE', case=False, na=False)) &
        (rreo['periodo'] == 6) &
        (rreo['conta'].astype(str).str.fullmatch(
            r'DESPESAS CORRENTES', case=False, na=False))
    ]
    desp_corr_agg = desp_corr.groupby('exercicio')['valor'].max()

    anos = sorted(set(rcl_agg.index) & set(rec_corr_agg.index) & set(desp_corr_agg.index))
    rcl_agg = rcl_agg.reindex(anos)
    rec_corr_agg = rec_corr_agg.reindex(anos)
    desp_corr_agg = desp_corr_agg.reindex(anos)

    if rcl_agg.empty or rec_corr_agg.empty or desp_corr_agg.empty:
        return pd.Series(dtype=float)
    return ((rec_corr_agg - desp_corr_agg) / rcl_agg.replace(0, np.nan) * 100).dropna()

# --- Classificação CAPAG ---
def classificar_capag(valor, indicador):
    if indicador == 'endividamento':
        if valor < 60: return 'A'
        elif valor <= 100: return 'B'
        else: return 'C'
    elif indicador == 'poupanca':
        if valor > 15: return 'A'
        elif valor >= 0: return 'B'
        else: return 'C'
    return 'N/A'

# --- Plot genérico de indicadores CAPAG ---
def plotar_indicador(indicador, titulo, nome_indicador, limite_ab, limite_bc):
    if indicador is None or indicador.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    cores = []
    for valor in indicador.values:
        nota = classificar_capag(valor, nome_indicador)
        cores.append({'A': '#28a745', 'B': '#ffc107', 'C': '#dc3545'}.get(nota, '#6c757d'))

    barras = ax.bar(indicador.index.astype(str), indicador.values,
                    color=cores, edgecolor='black')

    ax.axhline(y=limite_ab, color='orange', linestyle='--', linewidth=1.5,
               label=f'Limite A/B ({limite_ab}%)')
    ax.axhline(y=limite_bc, color='red', linestyle='--', linewidth=1.5,
               label=f'Limite B/C ({limite_bc}%)')

    for barra, valor in zip(barras, indicador.values):
        nota = classificar_capag(valor, nome_indicador)
        ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height() + 1,
                f'{valor:.1f}% ({nota})', ha='center', va='bottom',
                fontsize=9, fontweight='bold')

    ax.set_title(titulo, fontsize=12)
    ax.set_ylabel('Percentual (%)')
    ax.set_xlabel('Exercício')
    ax.legend(loc='upper right')
    ax.grid(True, axis='y', linestyle='--', alpha=0.7)
    ymin = min(0, float(indicador.min()))
    ymax = max(float(indicador.max()) * 1.3, limite_bc + 20)
    ax.set_ylim(ymin * 1.1 if ymin < 0 else 0, ymax)

    plt.tight_layout()
    return fig

# --- Função Principal de Análise ---
@st.cache_resource(show_spinner=False)
def gerar_analise(cod_ibge, anos):
    """
    Gera a análise fiscal para o código IBGE e a lista de anos fornecida.
    `anos` deve ser uma tupla (hashable) para o cache funcionar corretamente.
    """
    anos = list(anos)
    try:
        rgf = get_fiscal(year=anos, period=[1, 2, 3], cod=cod_ibge)
        rreo = get_budget(year=anos, period=[1, 2, 3, 4, 5, 6], cod=cod_ibge)
        dca = get_annual_acc(year=anos, cod=cod_ibge)
    except Exception as e:
        return None, f"Erro na extração de dados do SICONFI: {e}", None, None

    # --- Indicadores CAPAG ---
    ind_endividamento = calcular_indicador_endividamento(rgf)
    ind_poupanca = calcular_indicador_poupanca(rgf, rreo)

    # --- Gráfico base (2x2) ---
    receitas = rreo[
        (rreo['anexo'].astype(str).str.contains('Anexo 01', case=False, na=False)) &
        (rreo['coluna'].astype(str).str.contains('Até o Bimestre', case=False, na=False)) &
        (rreo['periodo'] == 6) &
        (rreo['conta'].astype(str).str.fullmatch(
            r'RECEITAS \(EXCETO INTRA-ORÇAMENTÁRIAS\)\s*\(I\)',
            case=False, na=False))
    ]
    rec_agg = receitas.groupby('exercicio')['valor'].max()

    despesas = rreo[
        (rreo['anexo'].astype(str).str.contains('Anexo 01', case=False, na=False)) &
        (rreo['coluna'].astype(str).str.contains(
            r'DESPESAS EMPENHADAS ATÉ O BIMESTRE', case=False, na=False)) &
        (rreo['periodo'] == 6) &
        (rreo['conta'].astype(str).str.fullmatch(
            r'DESPESAS \(EXCETO INTRA-ORÇAMENTÁRIAS\)\s*\(VIII\)',
            case=False, na=False))
    ]
    desp_agg = despesas.groupby('exercicio')['valor'].max()

    anos_comuns = sorted(set(rec_agg.index) | set(desp_agg.index))
    rec_agg = rec_agg.reindex(anos_comuns, fill_value=0)
    desp_agg = desp_agg.reindex(anos_comuns, fill_value=0)

    pessoal = rgf[
        (rgf['anexo'].astype(str).str.contains('Anexo 06', case=False, na=False)) &
        (rgf['coluna'].astype(str).str.contains('VALOR|Valor', case=False, na=False)) &
        (rgf['periodo'] == 3) &
        (rgf['conta'].astype(str).str.fullmatch(
            r'Despesa Total com Pessoal\s*-\s*DTP', case=False, na=False))
    ]
    rcl_pessoal = rgf[
        (rgf['anexo'].astype(str).str.contains('Anexo 06', case=False, na=False)) &
        (rgf['coluna'].astype(str).str.contains('VALOR|Valor', case=False, na=False)) &
        (rgf['periodo'] == 3) &
        (rgf['conta'].astype(str).str.fullmatch(
            r'Receita Corrente Líquida', case=False, na=False))
    ]
    relacao_pessoal = (
        pessoal.groupby('exercicio')['valor'].max() /
        rcl_pessoal.groupby('exercicio')['valor'].max() * 100
    ).dropna()

    ativo_circ = dca[dca['cod_conta'] == 'P1.1.0.0.0.00.00']
    passivo_circ = dca[dca['cod_conta'] == 'P2.1.0.0.0.00.00']
    liquidez = (
        ativo_circ.groupby('exercicio')['valor'].max() /
        passivo_circ.groupby('exercicio')['valor'].max()
    ).dropna()

    ativo_total = dca[dca['cod_conta'] == 'P1.0.0.0.0.00.00']
    ativo_agg = ativo_total.groupby('exercicio')['valor'].max()

    # --- Montagem da Figura Base (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    periodo_str = f'{anos[0]}–{anos[-1]}'
    fig.suptitle(
        f'Análise Fiscal - Código IBGE: {cod_ibge}\n'
        f'Período analisado: {periodo_str} (último ano fiscal fechado)',
        fontsize=14
    )

    # Receitas vs Despesas
    ax = axes[0, 0]
    if not rec_agg.empty and not desp_agg.empty:
        x = np.arange(len(rec_agg))
        ax.plot(x, rec_agg.values / 1e6, marker='o', label='Receitas')
        ax.plot(x, desp_agg.values / 1e6, marker='s', label='Despesas')
        ax.fill_between(x, rec_agg.values / 1e6, desp_agg.values / 1e6,
                        where=(rec_agg.values > desp_agg.values),
                        alpha=0.2, color='green', label='Superávit')
        ax.fill_between(x, rec_agg.values / 1e6, desp_agg.values / 1e6,
                        where=(rec_agg.values <= desp_agg.values),
                        alpha=0.2, color='red', label='Déficit')
        ax.set_xticks(x)
        ax.set_xticklabels([str(a) for a in rec_agg.index])
        ax.set_title('Receitas vs Despesas (R$ Milhões)')
        ax.set_ylabel('R$ Milhões')
        ax.legend(fontsize='small')
        ax.grid(True, linestyle='--', alpha=0.6)
    else:
        ax.text(0.5, 0.5, 'Dados indisponíveis', ha='center', va='center')
        ax.set_title('Receitas vs Despesas')

    # DTP / RCL
    ax = axes[0, 1]
    if not relacao_pessoal.empty:
        cores = ['#dc3545' if v > 54 else '#0072B2' for v in relacao_pessoal.values]
        barras = ax.bar(relacao_pessoal.index.astype(str),
                        relacao_pessoal.values, color=cores, edgecolor='black')
        ax.axhline(y=54, color='red', linestyle='--', linewidth=2, label='Limite LRF (54%)')
        for barra, valor in zip(barras, relacao_pessoal.values):
            ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height() + 0.5,
                    f'{valor:.1f}%', ha='center', va='bottom', fontsize=9)
        ax.set_title('Despesa de Pessoal / RCL (%)')
        ax.set_ylabel('Percentual (%)')
        ax.legend()
        ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    else:
        ax.text(0.5, 0.5, 'Dados indisponíveis', ha='center', va='center')
        ax.set_title('Despesa de Pessoal / RCL')

    # Liquidez Corrente
    ax = axes[1, 0]
    if not liquidez.empty:
        ax.plot(liquidez.index.astype(str), liquidez.values, marker='o',
                color='darkgreen', linewidth=2.5)
        ax.axhline(y=1, color='red', linestyle='--', label='Limite de Solvência (1.0)')
        for x, y in zip(liquidez.index.astype(str), liquidez.values):
            ax.annotate(f'{y:.2f}', (x, y), textcoords='offset points',
                        xytext=(0, 8), ha='center', fontsize=8)
        ax.set_title('Índice de Liquidez Corrente')
        ax.set_ylabel('AC / PC')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)
    else:
        ax.text(0.5, 0.5, 'Dados indisponíveis', ha='center', va='center')
        ax.set_title('Liquidez Corrente')

    # Ativo Total
    ax = axes[1, 1]
    if not ativo_agg.empty:
        ax.bar(ativo_agg.index.astype(str), ativo_agg.values / 1e6,
               color='teal', edgecolor='black')
        ax.set_title('Ativo Total (R$ Milhões)')
        ax.set_ylabel('R$ Milhões')
        ax.yaxis.set_major_formatter(formatter_brl)
        ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    else:
        ax.text(0.5, 0.5, 'Dados indisponíveis', ha='center', va='center')
        ax.set_title('Ativo Total')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    return fig, None, ind_endividamento, ind_poupanca


# --- Interface do Usuário (Streamlit) ---
st.title("📊 Análise Fiscal de Municípios (SICONFI)")
st.markdown("Selecione o Estado e o Município para visualizar os indicadores fiscais "
            "calculados a partir dos dados do SICONFI.")

estados = get_estados()

if estados:
    uf_sigla = st.selectbox("1. Selecione o Estado (UF):",
                            options=list(estados.keys()), index=None,
                            placeholder="Escolha um Estado...")

    if uf_sigla:
        uf_id = estados[uf_sigla]
        municipios = get_municipios(uf_id)

        if municipios:
            municipio_nome = st.selectbox(f"2. Selecione o Município ({uf_sigla}):",
                                          options=list(municipios.keys()), index=None,
                                          placeholder="Escolha um Município...")

            if municipio_nome:
                cod_ibge = municipios[municipio_nome]

                # --- Seletor de ano final ---
                anos_disponiveis = calcular_anos_analise(ano_inicial=2019)
                ano_final_escolhido = st.selectbox(
                    "3. Ano final da análise:",
                    options=anos_disponiveis,
                    index=len(anos_disponiveis) - 1,
                    help=(
                        "O último ano fiscal fechado é o ano anterior ao corrente, "
                        "desde que os relatórios já tenham sido publicados no Siconfi "
                        "(prazo: 30/04). Você pode escolher um ano anterior para "
                        "análises históricas."
                    )
                )
                anos = list(range(2019, ano_final_escolhido + 1))
                periodo_str = f'{anos[0]}–{anos[-1]}'

                status_container = st.empty()
                status_container.info(
                    f"Gerando análise para **{municipio_nome}** "
                    f"(Código IBGE: {cod_ibge}) — período **{periodo_str}**. Aguarde..."
                )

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
                    # `tuple(anos)` é hashable — necessário para o cache_resource
                    fig, erro, ind_endividamento, ind_poupanca = gerar_analise(
                        cod_ibge, tuple(anos)
                    )

                if erro:
                    status_container.error(erro)
                elif fig:
                    status_container.success(
                        f"✅ Análise concluída para **{municipio_nome}** "
                        f"(período: **{periodo_str}**)!"
                    )
                    st.pyplot(fig)
                    plt.close(fig)

                # --- Indicadores CAPAG ---
                st.subheader("📈 Indicadores CAPAG (Tesouro Nacional)")
                col1, col2 = st.columns(2)

                with col1:
                    fig_end = plotar_indicador(
                        ind_endividamento,
                        f"Indicador I - Endividamento\n"
                        f"Dívida Consolidada Bruta / RCL ({periodo_str})",
                        "endividamento", 60, 100
                    )
                    if fig_end:
                        st.pyplot(fig_end)
                        plt.close(fig_end)
                    else:
                        st.info(
                            "ℹ️ **Dados indisponíveis:** O município ainda não enviou "
                            "as informações de Dívida Consolidada (RGF Anexo 02) "
                            f"para o período {periodo_str}, ou o rótulo da conta "
                            "não foi encontrado."
                        )

                with col2:
                    fig_poup = plotar_indicador(
                        ind_poupanca,
                        f"Indicador II - Poupança Corrente\n"
                        f"(Rec. Correntes − Desp. Correntes) / RCL ({periodo_str})",
                        "poupanca", 15, 0
                    )
                    if fig_poup:
                        st.pyplot(fig_poup)
                        plt.close(fig_poup)
                    else:
                        st.info(
                            "ℹ️ **Dados indisponíveis:** O município ainda não enviou "
                            "as informações de Receitas/Despesas Correntes (RREO Anexo 01) "
                            f"para o período {periodo_str}."
                        )

                st.caption("""
                **Metodologia CAPAG (Portaria MF nº 1.583/2023, alterada pela 1.764/2024):**
                *   **Indicador I (Endividamento):** Dívida Consolidada Bruta / RCL.
                    Limites: **A** (<60%), **B** (60%–100%), **C** (>100%).
                *   **Indicador II (Poupança Corrente):** (Receitas Correntes − Despesas Correntes) / RCL.
                    Limites: **A** (>15%), **B** (0%–15%), **C** (<0%).
                """)

                st.caption("""
                **Sobre os indicadores base:**
                *   **Receitas vs Despesas:** Compara a arrecadação (Anexo 01, linha I)
                    com as despesas empenhadas (Anexo 01, linha VIII), ambas não
                    intra-orçamentárias.
                *   **Despesa de Pessoal / RCL:** Comprometimento da RCL com pessoal.
                    Limite LRF (art. 20, III, "b") para o Executivo municipal: **54%**.
                *   **Liquidez Corrente:** Ativo Circulante / Passivo Circulante (DCA,
                    cod_conta P1.1.0.0.0.00.00 e P2.1.0.0.0.00.00). Valores acima de 1
                    indicam solvência de curto prazo.
                *   **Ativo Total:** Posição patrimonial total (DCA, cod_conta
                    P1.0.0.0.0.00.00).
                """)
else:
    st.error("Não foi possível carregar a lista de estados. "
             "Verifique sua conexão ou tente novamente mais tarde.")

# --- Rodapé com Disclaimer ---
st.markdown("""
<style>
.footer {
    position: fixed;
    left: 0;
    bottom: 0;
    width: 100%;
    background-color: rgba(255, 255, 255, 0.95); /* Fundo leve para garantir legibilidade sobre o conteúdo */
    color: #6c757d;
    text-align: center;
    padding: 8px 10px;
    font-size: 13px;
    z-index: 100;
    border-top: 1px solid #e9ecef;
    line-height: 1.4;
}
/* Ajuste para modo escuro do Streamlit */
[data-theme="dark"] .footer {
    background-color: rgba(14, 17, 23, 0.95);
    border-top: 1px solid #262730;
}
.footer .disclaimer {
    font-size: 11px;
    color: #d39e00; /* Cor de aviso (amarelo/dourado) visível em claro e escuro */
    margin-bottom: 4px;
    display: block;
    font-weight: 500;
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
    <span class="disclaimer">
        ⚠️ <strong>Aviso Legal:</strong> Ferramenta de análise exploratória com fins educacionais e de pesquisa. 
        Não substitui auditoria contábil oficial, parecer técnico ou a consulta aos relatórios fiscais originais do ente.
    </span>
    <span>
        Desenvolvido por <a href="https://ferreiraguilher.me" target="_blank">Guilherme Ferreira</a> | 
        <a href="https://github.com/guiajf" target="_blank">GitHub</a>
    </span>
</div>
""", unsafe_allow_html=True)
