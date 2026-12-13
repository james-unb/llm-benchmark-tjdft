"""Dashboard Streamlit — Benchmark de LLMs nas provas do TJDFT.

Executar na raiz do repositório:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import charts as C  # noqa: E402
from core import data as D  # noqa: E402
from core import metrics as M  # noqa: E402
from core import modelos_info as INFO  # noqa: E402
from core import theme as T  # noqa: E402

st.set_page_config(page_title="Benchmark LLM · TJDFT", page_icon="⚖️", layout="wide")
st.markdown(T.CSS, unsafe_allow_html=True)
CFG = {"displaylogo": False, "responsive": True}


# ==================================================================== dados
def _assinatura() -> tuple:
    arqs = [D.QUESTOES_CSV, *sorted(D.RESULTADOS_DIR.glob("*/*.csv")), *sorted(D.RESULTADOS_DIR.glob("*/*.json"))]
    return tuple((str(p), p.stat().st_mtime_ns) for p in arqs if p.exists())


@st.cache_data(show_spinner="Carregando resultados…")
def carregar(_assin: tuple):
    b = D.carregar()
    return b.questoes, b.respostas, b.execucoes, b.familia, D.notas_qualidade(b)


QUESTOES, RESP, EXEC, FAMILIA, NOTAS = carregar(_assinatura())
EST = C.estilos(EXEC)
PROVAS = sorted(QUESTOES["id_prova"].unique(), key=D.chave_prova)
ROTULO = dict(zip(QUESTOES["id_prova"], QUESTOES["prova"]))
NUMEROS = {p: sorted(QUESTOES.loc[QUESTOES["id_prova"] == p, "Nquestao"].astype(int)) for p in PROVAS}
TIPOS_RAC = [t for t in ["Sem", "Com"] if t in set(EXEC["raciocinio"])]
SS = st.session_state


# ==================================================================== estado inicial
def _k_mod(execucao: str) -> str:
    return f"m_{execucao}"


def _k_prov(p: str) -> str:
    return f"p_{p}"


def _padrao() -> None:
    SS["f_rac"] = "Sem" if "Sem" in TIPOS_RAC else "Ambos"
    for e in EXEC["execucao"]:
        SS[_k_mod(e)] = True
    for p in PROVAS:
        SS[_k_prov(p)] = True
    # Os seletores de intervalo são recriados com nova chave (versão) para voltar ao padrão.
    SS["_v"] = SS.get("_v", 0) + 1
    SS["_vp"] = {p: 0 for p in PROVAS}


if "_iniciado" not in SS:
    _padrao()
    SS["_iniciado"] = True


def _marcar(chaves: list[str], chave_todos: str) -> None:
    for k in chaves:
        SS[k] = SS[chave_todos]


def _reset_intervalo(p: str) -> None:
    SS["_vp"][p] += 1


def lista(titulo: str, itens: list[tuple[str, str]], chave_todos: str, grupos: dict[str, str] | None = None,
          altura: int | None = None) -> None:
    """Segmentador estilo Power BI: lista de caixas de seleção com "Selecionar tudo"."""
    chaves = [k for k, _ in itens]
    SS[chave_todos] = bool(chaves) and all(SS.get(k, False) for k in chaves)
    st.markdown(f'<div class="side-label">{titulo}</div>', unsafe_allow_html=True)
    caixa = st.container(border=True, height=altura) if altura else st.container(border=True)
    with caixa:
        st.checkbox("Selecionar tudo", key=chave_todos, on_change=_marcar, args=(chaves, chave_todos))
        grupo_atual = None
        for k, rot in itens:
            if grupos and grupos.get(k) != grupo_atual:
                grupo_atual = grupos.get(k)
                st.markdown(f'<div class="slicer-group">{grupo_atual}</div>', unsafe_allow_html=True)
            st.checkbox(rot, key=k)


# ==================================================================== filtros (barra lateral)
with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">TJ</div><div><div class="brand-name">Benchmark LLM'
                '</div><div class="brand-sub">Provas do TJDFT</div></div></div>', unsafe_allow_html=True)

    st.markdown('<div class="side-label">Raciocínio</div>', unsafe_allow_html=True)
    rac = st.segmented_control("Raciocínio", ["Sem", "Com", "Ambos"], key="f_rac",
                               label_visibility="collapsed") or "Ambos"
    rac_sel = TIPOS_RAC if rac == "Ambos" else [rac]

    visiveis = EXEC[EXEC["raciocinio"].isin(rac_sel)]
    lista("Modelos", [(_k_mod(e), n) for e, n in zip(visiveis["execucao"], visiveis["nome"])], "all_mod",
          grupos={_k_mod(e): g for e, g in zip(visiveis["execucao"], visiveis["grupo"])},
          altura=360 if len(visiveis) > 10 else None)
    sel = [n for e, n in zip(visiveis["execucao"], visiveis["nome"]) if SS[_k_mod(e)]]

    lista("Provas", [(_k_prov(p), ROTULO[p]) for p in PROVAS], "all_prov")
    provas_sel = [p for p in PROVAS if SS[_k_prov(p)]]

    intervalos: dict[str, tuple[int, int]] = {p: (NUMEROS[p][0], NUMEROS[p][-1]) for p in provas_sel}
    recortado = False
    with st.expander("Filtro avançado: intervalo de questões"):
        st.caption("Recortes pequenos deixam a acurácia instável. Use com cautela.")
        for p in provas_sel:
            nums = NUMEROS[p]
            ini, fim = st.select_slider(f"Prova {ROTULO[p]}", options=nums, value=(nums[0], nums[-1]),
                                        key=f"rng_{p}_{SS['_v']}_{SS['_vp'][p]}")
            q = QUESTOES[(QUESTOES["id_prova"] == p) & QUESTOES["Nquestao"].between(ini, fim)]
            c1, c2 = st.columns([3, 1.2], vertical_alignment="center")
            c1.markdown(f'<div class="range-meta">Q{ini}–Q{fim} · {int(q["avaliavel"].sum())} válidas de '
                        f'{len(q)}</div>', unsafe_allow_html=True)
            c2.button("Tudo", key=f"rst_{p}", on_click=_reset_intervalo, args=(p,), width="stretch",
                      disabled=(ini, fim) == (nums[0], nums[-1]))
            intervalos[p] = (ini, fim)
            recortado |= (ini, fim) != (nums[0], nums[-1])
    if recortado:
        st.caption("⚠ Intervalo de questões ativo.")

    st.button("Restaurar filtros", on_click=_padrao, width="stretch")


# ==================================================================== recorte único
DF = M.filtrar(RESP, sel, intervalos)
RES = M.resumo(DF)
PP = M.por_prova(DF)
ORDEM_PROVAS = [ROTULO[p] for p in provas_sel]
NOMES = [n for n in EXEC["nome"] if n in sel]
ORDEM_RANK = RES["nome"].tolist() if not RES.empty else NOMES


def secao(num: str, titulo: str, nota: str = "") -> None:
    st.markdown(f'<div class="sec"><div class="sec-title"><span class="sec-num">{num}</span>{titulo}</div>'
                f'<div class="sec-note">{nota}</div></div>', unsafe_allow_html=True)


def vazio(txt: str) -> None:
    st.markdown(f'<div class="empty">{txt}</div>', unsafe_allow_html=True)


def grafico(fig) -> None:
    st.plotly_chart(fig, width="stretch", config=CFG)


def dot(nome: str) -> str:
    return f'<span class="dot" style="background:{EST[nome]["cor"]}"></span>'


def kpi(rot: str, val: str, pe: str = "", small: bool = False) -> str:
    return (f'<div class="kpi"><div class="kpi-label">{rot}</div><div class="kpi-value{" small" if small else ""}">'
            f'{val}</div><div class="kpi-foot">{pe}</div></div>')


# ---- cabeçalho
st.markdown('<div class="eyebrow">Benchmark de modelos de linguagem</div>'
            '<div class="page-title">Desempenho de LLMs nas provas do TJDFT</div>'
            f'<div class="page-sub">Modelos{" " + FAMILIA if FAMILIA else ""} avaliados com os resultados de '
            '<code>resultados/</code>.</div>', unsafe_allow_html=True)
chips = [f'<span class="chip"><b>{len(NOMES)}</b> modelos</span>',
         f'<span class="chip">Raciocínio: <b>{rac.lower()}</b></span>']
chips += [f'<span class="chip"><b>{ROTULO[p]}</b> · Q{intervalos[p][0]}–Q{intervalos[p][1]}</span>' for p in provas_sel]
st.markdown(f'<div class="chips">{"".join(chips)}</div>', unsafe_allow_html=True)

if DF.empty:
    vazio("Marque ao menos um modelo e uma prova.")
    st.stop()

QREC = DF.drop_duplicates(["id_prova", "Nquestao"])
n_val = int(QREC["avaliavel"].sum())

# ---- indicadores
if n_val:
    top = RES.iloc[0]
    melhor = kpi("Melhor modelo", f"{dot(top['nome'])}{top['nome']}",
                 f"{T.pct(top['acuracia'])} · IC 95% {T.pct(top['ic_inf'], 0)}–{T.pct(top['ic_sup'], 0)}", small=True)
    media = kpi("Acurácia média", T.pct(RES["acuracia"].mean()), f"média simples de {len(RES)} modelo(s)")
else:
    melhor = kpi("Melhor modelo", "n/d", "sem questões válidas")
    media = kpi("Acurácia média", "n/d", "sem questões válidas")
rapido = RES.dropna(subset=["tempo_mediano"]).sort_values("tempo_mediano")
st.markdown('<div class="kpis">' + melhor + media
            + kpi("Questões avaliadas", T.num(n_val), f"de {len(QREC)} no recorte · {len(QREC) - n_val} anuladas fora")
            + kpi("Provas", str(len(provas_sel)), " · ".join(ORDEM_PROVAS))
            + kpi("Tempo mediano", T.seg(DF["tempo_s"].median()),
                  f"mais rápido: {rapido.iloc[0]['nome']}" if len(rapido) else "")
            + "</div>", unsafe_allow_html=True)
if RES["avaliadas"].nunique() > 1:
    st.warning("Os modelos têm números diferentes de questões válidas no recorte.")


# ==================================================================== 01 · ranking + A × B
secao("01", "Ranking de acurácia", "todas as provas do recorte · IC 95% de Wilson")
c_rank, c_ab = st.columns([1.7, 1], gap="medium")
with c_rank:
    if n_val:
        grafico(C.ranking(RES, EST))
    else:
        vazio("O recorte só tem questões anuladas.")

with c_ab:
    st.markdown('<div class="panel-title">Comparação direta A × B</div>', unsafe_allow_html=True)
    if len(NOMES) < 2 or not n_val:
        vazio("Marque dois ou mais modelos.")
    else:
        a = st.selectbox("Modelo A", ORDEM_RANK, index=0, key=f"a_{'|'.join(ORDEM_RANK)}")
        b = st.selectbox("Modelo B", [m for m in ORDEM_RANK if m != a], index=0,
                         key=f"b_{'|'.join(ORDEM_RANK)}_{a}")
        cp = M.comparacao_pareada(DF, a, b)
        if cp:
            p = cp["p_valor"]
            ptxt = "p < 0,0001" if p < 1e-4 else f"p = {T.num(p, 4)}"
            st.markdown(f"""<div class="duel">
              <div class="kpi-label">Diferença de acurácia (A − B)</div>
              <div class="duel-big">{T.pp(cp['diferenca'])}</div>
              <div class="kpi-foot" style="margin-bottom:.4rem">{"Significativa" if p < 0.05 else "Não significativa"}
              a 5% · McNemar exato, {ptxt}</div>
              <div class="duel-row"><span>{dot(a)}{a}</span><b>{T.pct(cp['acc_a'])}</b></div>
              <div class="duel-row"><span>{dot(b)}{b}</span><b>{T.pct(cp['acc_b'])}</b></div>
              <div class="duel-row"><span>Questões pareadas</span><b>{cp['n']}</b></div>
              <div class="duel-row"><span>Só A acertou · só B acertou</span><b>{cp['so_a']} · {cp['so_b']}</b></div>
            </div>""", unsafe_allow_html=True)


# ==================================================================== 02 · desempenho por prova
secao("02", "Desempenho por prova", "acurácia calculada separadamente em cada prova")
if PP.empty:
    vazio("O recorte só tem questões anuladas.")
else:
    c1, c2 = st.columns([1.3, 1], gap="medium")
    with c1:
        grafico(C.evolucao(PP, ORDEM_PROVAS, EST, NOMES))
    with c2:
        tab = PP.pivot_table(index="nome", columns="prova", values="acuracia").reindex(columns=ORDEM_PROVAS)
        if len(ORDEM_PROVAS) > 1:
            tab["Amplitude"] = M.consistencia(PP).set_index("nome")["amplitude"]
        tab = tab.reindex([m for m in ORDEM_RANK if m in tab.index])
        tab.index.name = "Modelo"
        tab = tab.reset_index()
        sty = tab.style.format(lambda v: T.pct(v) if v == v else "n/d", subset=ORDEM_PROVAS)
        if "Amplitude" in tab:
            sty = sty.format(lambda v: T.pp(v).replace("+", ""), subset=["Amplitude"])
        st.dataframe(sty, width="stretch", hide_index=True, height=min(500, 35 * (len(tab) + 1) + 3),
                     column_config={c: st.column_config.Column(width="small") for c in tab.columns if c != "Modelo"})
        st.caption("Amplitude = maior − menor acurácia entre as provas (menor = mais estável).")


# ==================================================================== 03 · ranking por prova
secao("03", "Ranking por prova", "▶ para animar · controle deslizante para escolher a prova")
if PP.empty:
    vazio("O recorte só tem questões anuladas.")
else:
    grafico(C.corrida(PP, ORDEM_PROVAS, EST))


# ==================================================================== 04 · tamanho × acurácia
secao("04", "Tamanho × acurácia", "cada ponto é uma variante · traço = média do tamanho")
if RES.dropna(subset=["acuracia"]).empty:
    vazio("O recorte só tem questões anuladas.")
else:
    c1, c2 = st.columns([1.6, 1], gap="medium")
    with c1:
        grafico(C.tamanho_acuracia(RES, EST, C.ORDEM_GRUPOS(EXEC)))
    with c2:
        tam = (RES.dropna(subset=["acuracia"]).groupby("grupo")["acuracia"].agg(["mean", "min", "max", "size"])
               .reindex([g for g in C.ORDEM_GRUPOS(EXEC) if g in set(RES["grupo"])]))
        tam = tam.reset_index().rename(columns={"grupo": "Tamanho", "mean": "Média", "min": "Mín.", "max": "Máx.",
                                                 "size": "Variantes"})
        st.dataframe(tam.style.format({c: (lambda v: T.pct(v)) for c in ["Média", "Mín.", "Máx."]}),
                     width="stretch", hide_index=True)
        st.caption("Média simples das variantes de cada tamanho no recorte.")


# ==================================================================== 05 · exec. 1 × exec. 2
secao("05", "Variação entre execuções", "mesma configuração rodada duas vezes (pasta _v2)")
VAR = M.variacao_execucoes(DF, EXEC)
if VAR.empty:
    vazio("Marque as duas execuções de um mesmo modelo (exec. 1 e exec. 2) para comparar.")
else:
    cards = ""
    for _, r in VAR.iterrows():
        cards += kpi(r["Modelo"], f'{r["Respostas diferentes"]} de {r["Questões"]}',
                     f'respostas diferentes · acurácia {T.pct(r["Acurácia exec. 1"])} → {T.pct(r["Acurácia exec. 2"])}'
                     f' · só exec. 1 acertou: {r["Só exec. 1 acertou"]} · só exec. 2: {r["Só exec. 2 acertou"]}')
    st.markdown(f'<div class="kpis kpis-4">{cards}</div>', unsafe_allow_html=True)
    st.caption("Mesmas configurações (temperatura 0, seed 42), rodadas em máquinas diferentes. A diferença indica "
               "quanto o resultado pode variar só por repetir a execução.")


# ==================================================================== 06 · tempo
secao("06", "Tempo e eficiência", "máquinas diferentes por execução · tempos indicativos · sem dados de custo")
if DF["tempo_s"].notna().sum() == 0:
    vazio("Sem tempos registrados.")
else:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        grafico(C.tempo_acuracia(RES, EST))
    with c2:
        grafico(C.tempo_distribuicao(DF, EST, ORDEM_RANK))


# ==================================================================== 07 · tabela
secao("07", "Tabela de resultados", "clique no cabeçalho para ordenar")
visao = st.segmented_control("Visão", ["Agregado", "Por prova"], default="Agregado", key="tab_visao",
                             label_visibility="collapsed") or "Agregado"
if visao == "Agregado":
    t = RES.copy()
else:
    partes = []
    for p in provas_sel:
        sub = M.resumo(DF[DF["id_prova"] == p])
        if not sub.empty:
            partes.append(sub.assign(Prova=f"{ROTULO[p]} · Q{intervalos[p][0]}–{intervalos[p][1]}"))
    t = pd.concat(partes, ignore_index=True) if partes else RES.iloc[0:0]
t = t.rename(columns={"nome": "Modelo", "raciocinio": "Raciocínio", "avaliadas": "Válidas", "acertos": "Acertos",
                      "acuracia": "Acurácia", "erros": "Erros", "sem_letra": "Sem letra", "falhas": "Falhas",
                      "tempo_mediano": "Tempo (s)", "tokens_saida_med": "Tokens saída"})
t["IC 95%"] = [f"{T.pct(x)}–{T.pct(y)}" if x == x else "n/d" for x, y in zip(t["ic_inf"], t["ic_sup"])]
cols = ["Modelo", *(["Prova"] if visao == "Por prova" else []), "Raciocínio", "Válidas", "Acertos", "Acurácia",
        "IC 95%", "Erros", "Sem letra", "Falhas", "Tempo (s)", "Tokens saída"]
t = t[cols]
st.dataframe(t.style.format({"Acurácia": lambda v: T.pct(v) if v == v else "n/d",
                             "Tempo (s)": lambda v: T.num(v, 2) if v == v else "n/d",
                             "Tokens saída": lambda v: T.num(v) if v == v else "n/d"}),
             width="stretch", hide_index=True, height=min(640, 35 * (len(t) + 1) + 3))
st.caption("Sem letra e falhas contam como erro (regra do benchmark). Tempo e tokens: medianas.")
st.download_button("Baixar CSV", t.to_csv(index=False).encode("utf-8-sig"), "resultados.csv", "text/csv")


# ==================================================================== 08 · resumo dos modelos
secao("08", "Sobre os modelos selecionados", "informações públicas · fontes abaixo")
grupos_sel = [g for g in C.ORDEM_GRUPOS(EXEC) if g in set(EXEC.loc[EXEC["nome"].isin(NOMES), "grupo"])]
linhas = []
for g in grupos_sel:
    info = INFO.TAMANHOS.get(g, {})
    do_grupo = RES[RES["grupo"] == g].dropna(subset=["acuracia"])
    desempenho = ""
    if not do_grupo.empty:
        mel = do_grupo.iloc[0]
        desempenho = (f" Aqui: {len(do_grupo)} variante(s), de {T.pct(do_grupo['acuracia'].min())} a "
                      f"{T.pct(do_grupo['acuracia'].max())}; melhor: {mel['nome']}.")
    uso = info.get("uso") or "nenhum caso público encontrado."
    linhas.append(f'<div class="duel-row" style="display:block"><b>{dot(do_grupo["nome"].iat[0]) if len(do_grupo) else ""}'
                  f'{g}</b> — {info.get("descricao", "")}{desempenho}<br><span style="color:{T.INK_3}">Quem usa: '
                  f'{uso}</span></div>')
familia_txt = INFO.FAMILIA.get(FAMILIA or "", "")
st.markdown(f'<div class="duel">{"<p style=margin-top:0>" + familia_txt + "</p>" if familia_txt else ""}'
            f'{"".join(linhas)}</div>', unsafe_allow_html=True)
st.caption("Fontes: " + " · ".join(f"[{t}]({u})" for t, u in INFO.FONTES))


# ==================================================================== metodologia
with st.expander("Metodologia e notas sobre os dados"):
    st.markdown("""
- **Acurácia** = acertos ÷ questões válidas do recorte (gabarito A–E). Anuladas (X) ficam fora.
- **Sem letra válida** e **falha de inferência** contam como erro, como no benchmark original.
- **Por prova**: cada prova usa o próprio denominador. O geral é a razão global, não a média das provas.
- **IC 95%**: Wilson. **A × B**: McNemar exato nas mesmas questões.
- **Raciocínio**: campo `raciocinio` do `.progresso.json` (`desligado` = sem).
- **exec. 1 / exec. 2**: mesma configuração rodada duas vezes (pasta `_v2`).
- **Cor** = tamanho do modelo; **traço/marcador** = variante dentro do tamanho.
- Não há datas de lançamento, classificação por área do Direito nem dados de custo no repositório.
""")
    if NOTAS:
        st.markdown("**Notas sobre os dados**\n" + "\n".join(f"- {n}" for n in NOTAS))
    st.dataframe(EXEC[["nome", "execucao", "modelo", "raciocinio", "temperatura", "seed"]].rename(columns={
        "nome": "Modelo", "execucao": "Pasta", "modelo": "Identificador", "raciocinio": "Raciocínio",
        "temperatura": "Temp.", "seed": "Seed"}), width="stretch", hide_index=True)
