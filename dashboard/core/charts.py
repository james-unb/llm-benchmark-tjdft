"""Gráficos Plotly. Cor = tamanho do modelo; traço/marcador = variante dentro do tamanho."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from . import theme as T

ACASO = 0.20  # acerto esperado ao acaso (5 alternativas)
TRACOS = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
SIMBOLOS = ["circle", "square", "diamond", "triangle-up", "x", "star"]


def ORDEM_GRUPOS(execucoes: pd.DataFrame) -> list[str]:  # noqa: N802
    """Grupos de tamanho na ordem de exibição (menor para maior)."""
    return list(dict.fromkeys(execucoes["grupo"]))


def estilos(execucoes: pd.DataFrame) -> dict[str, dict]:
    """Cor por grupo de tamanho (ordem fixa) e traço/símbolo por variante, para TODAS as execuções."""
    grupos = list(dict.fromkeys(execucoes["grupo"]))
    cor = {g: T.SERIES[i % len(T.SERIES)] for i, g in enumerate(grupos)}
    out = {}
    for g, sub in execucoes.groupby("grupo", sort=False):
        for j, nome in enumerate(sub["nome"]):
            out[nome] = {"cor": cor[g], "traco": TRACOS[j % len(TRACOS)], "simbolo": SIMBOLOS[j % len(SIMBOLOS)],
                         "grupo": g}
    return out


def _base(fig: go.Figure, h: int, legenda: bool = True) -> go.Figure:
    fig.update_layout(
        height=h, margin=dict(l=8, r=16, t=16, b=8), paper_bgcolor=T.SURFACE, plot_bgcolor=T.SURFACE,
        font=dict(family=T.FONT, size=12.5, color=T.INK_2), separators=",.", showlegend=legenda,
        legend=dict(title=None, font=dict(size=12, color=T.INK_2)),
        hoverlabel=dict(bgcolor=T.SURFACE, bordercolor=T.BORDER, font=dict(family=T.FONT, color=T.INK)),
        modebar=dict(remove=["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"]),
    )
    fig.update_xaxes(showgrid=False, linecolor=T.BORDER, ticks="", zeroline=False, title_font=dict(color=T.INK_3))
    fig.update_yaxes(gridcolor=T.GRID, zeroline=False, linecolor=T.BORDER, ticks="", title_font=dict(color=T.INK_3))
    return fig


def _legenda_tamanho(fig: go.Figure, est: dict, nomes) -> None:
    """Legenda compacta: um item por tamanho de modelo."""
    vistos = []
    for n in nomes:
        g = est[n]["grupo"]
        if g not in vistos:
            vistos.append(g)
            fig.add_trace(go.Bar(x=[None], y=[None], name=g, marker_color=est[n]["cor"], showlegend=True,
                                 hoverinfo="skip"))
    fig.update_layout(legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, title=None))


# --------------------------------------------------------------------------
# 1a · Ranking geral
# --------------------------------------------------------------------------
def ranking(res: pd.DataFrame, est: dict) -> go.Figure:
    d = res.dropna(subset=["acuracia"]).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d["acuracia"], y=d["nome"], orientation="h", width=0.62, showlegend=False,
        marker=dict(color=[est[n]["cor"] for n in d["nome"]], cornerradius=3),
        customdata=d[["acertos", "avaliadas", "ic_inf", "ic_sup", "sem_letra"]].values,
        hovertemplate="<b>%{y}</b><br>%{x:.1%} · %{customdata[0]:.0f}/%{customdata[1]:.0f}"
                      "<br>IC 95%: %{customdata[2]:.1%}–%{customdata[3]:.1%}"
                      "<br>Sem letra válida: %{customdata[4]:.0f}<extra></extra>",
    ))
    for _, r in d.iterrows():
        fig.add_shape(type="line", x0=r["ic_inf"], x1=r["ic_sup"], y0=r["nome"], y1=r["nome"],
                      line=dict(color=T.INK, width=1.2))
        fig.add_annotation(x=r["ic_sup"], y=r["nome"], text=f"<b>{T.pct(r['acuracia'])}</b>", showarrow=False,
                           xanchor="left", xshift=6, font=dict(size=12, color=T.INK))
    fig.add_vline(ACASO, line=dict(color=T.INK_3, width=1, dash="dot"))
    _legenda_tamanho(fig, est, d["nome"][::-1])
    _base(fig, h=max(240, 30 * len(d) + 90))
    fig.update_xaxes(range=[0, 1], tickformat=".0%", showgrid=True, gridcolor=T.GRID, dtick=0.2)
    fig.update_yaxes(showgrid=False, tickfont=dict(color=T.INK))
    fig.update_layout(margin=dict(l=8, r=30, t=30, b=8))
    return fig


# --------------------------------------------------------------------------
# 1b · Ranking por prova (bar chart race)
# --------------------------------------------------------------------------
def corrida(pp: pd.DataFrame, ordem_provas: list[str], est: dict) -> go.Figure:
    provas = [p for p in ordem_provas if p in set(pp["prova"])]
    nomes = sorted(pp["nome"].unique())

    def quadro(prova: str):
        s = pp[pp["prova"] == prova].sort_values(["acuracia", "nome"], ascending=[True, False])
        barra = go.Bar(
            x=s["acuracia"], y=s["nome"], orientation="h", width=0.62,
            marker=dict(color=[est[n]["cor"] for n in s["nome"]], cornerradius=3),
            text=[T.pct(v) for v in s["acuracia"]], textposition="outside", cliponaxis=False,
            textfont=dict(size=12, color=T.INK),
            customdata=s[["acertos", "avaliadas"]].values,
            hovertemplate="<b>%{y}</b><br>" + prova + ": %{x:.1%} (%{customdata[0]:.0f}/%{customdata[1]:.0f})"
                          "<extra></extra>",
        )
        return barra, list(s["nome"])

    barra0, ordem0 = quadro(provas[0])
    frames = []
    for p in provas:
        b, ordem = quadro(p)
        frames.append(go.Frame(name=p, data=[b], layout=dict(
            yaxis=dict(categoryorder="array", categoryarray=ordem),
            annotations=[dict(text=f"<b>{p}</b>", x=0.98, y=0.04, xref="paper", yref="paper", showarrow=False,
                              xanchor="right", font=dict(size=34, color=T.GRID_STRONG))])))
    fig = go.Figure(data=[barra0], frames=frames)
    _base(fig, h=max(260, 30 * len(nomes) + 140), legenda=False)
    fig.update_layout(
        yaxis=dict(categoryorder="array", categoryarray=ordem0, showgrid=False, tickfont=dict(color=T.INK)),
        annotations=frames[0].layout.annotations,
        margin=dict(l=8, r=40, t=16, b=70),
        updatemenus=[dict(
            type="buttons", direction="left", x=0, y=-0.02, xanchor="left", yanchor="top", showactive=False,
            pad=dict(t=34), bgcolor=T.SURFACE, bordercolor=T.BORDER, font=dict(color=T.INK),
            buttons=[
                dict(label="▶ Reproduzir", method="animate",
                     args=[None, dict(frame=dict(duration=1600, redraw=True), transition=dict(duration=600),
                                      fromcurrent=True, mode="immediate")]),
                dict(label="❚❚", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
            ])],
        sliders=[dict(
            active=0, x=0.26, len=0.74, y=-0.02, yanchor="top", pad=dict(t=30), currentvalue=dict(visible=False),
            bgcolor=T.GRID, bordercolor=T.BORDER, activebgcolor=T.ACCENT, font=dict(color=T.INK_2),
            steps=[dict(label=p, method="animate",
                        args=[[p], dict(frame=dict(duration=0, redraw=True), transition=dict(duration=400),
                                        mode="immediate")]) for p in provas])],
    )
    fig.update_xaxes(range=[0, 1], tickformat=".0%", showgrid=True, gridcolor=T.GRID, dtick=0.2)
    fig.add_vline(ACASO, line=dict(color=T.INK_3, width=1, dash="dot"))
    return fig


# --------------------------------------------------------------------------
# 2 · Evolução por prova
# --------------------------------------------------------------------------
def evolucao(pp: pd.DataFrame, ordem_provas: list[str], est: dict, nomes: list[str]) -> go.Figure:
    fig = go.Figure()
    for n in nomes:
        s = pp[pp["nome"] == n].set_index("prova").reindex(ordem_provas).dropna(subset=["acuracia"])
        if s.empty:
            continue
        e = est[n]
        fig.add_trace(go.Scatter(
            x=s.index, y=s["acuracia"], name=n, mode="lines+markers",
            line=dict(color=e["cor"], width=2, dash=e["traco"]),
            marker=dict(size=8, symbol=e["simbolo"], line=dict(color=T.SURFACE, width=1.5)),
            customdata=s[["acertos", "avaliadas"]].values,
            hovertemplate=f"<b>{n}</b><br>%{{x}}: %{{y:.1%}} (%{{customdata[0]:.0f}}/%{{customdata[1]:.0f}})"
                          "<extra></extra>",
        ))
    fig.add_hline(ACASO, line=dict(color=T.INK_3, width=1, dash="dot"))
    _base(fig, h=460)
    fig.update_layout(legend=dict(orientation="v", x=1.01, y=1, yanchor="top", font=dict(size=11.5)))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=ordem_provas)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", dtick=0.2)
    return fig


# --------------------------------------------------------------------------
# Tempo × acurácia
# --------------------------------------------------------------------------
def tempo_acuracia(res: pd.DataFrame, est: dict) -> go.Figure:
    d = res.dropna(subset=["tempo_mediano", "acuracia"])
    fig = go.Figure()
    for _, r in d.iterrows():
        e = est[r["nome"]]
        fig.add_trace(go.Scatter(
            x=[r["tempo_mediano"]], y=[r["acuracia"]], name=r["nome"], mode="markers",
            marker=dict(size=12, color=e["cor"], symbol=e["simbolo"], line=dict(color=T.SURFACE, width=1.5)),
            hovertemplate=f"<b>{r['nome']}</b><br>{T.seg(r['tempo_mediano'])} por questão (mediana)"
                          f"<br>{T.pct(r['acuracia'])}<extra></extra>",
        ))
    fig.add_hline(ACASO, line=dict(color=T.INK_3, width=1, dash="dot"))
    _base(fig, h=440)
    fig.update_layout(legend=dict(orientation="v", x=1.01, y=1, yanchor="top", font=dict(size=11.5)))
    v = d["tempo_mediano"]
    marcas = [t for t in [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100] if v.min() / 1.5 <= t <= v.max() * 1.5]
    fig.update_xaxes(type="log", title="Segundos por questão (mediana, escala log)", showgrid=True,
                     gridcolor=T.GRID, tickvals=marcas, ticktext=[T.num(t, 1 if t < 1 else 0) for t in marcas])
    fig.update_yaxes(range=[0, 1], tickformat=".0%", dtick=0.2)
    return fig


def tempo_distribuicao(df: pd.DataFrame, est: dict, nomes: list[str]) -> go.Figure:
    """Distribuição do tempo por questão (boxplot horizontal, escala log)."""
    fig = go.Figure()
    for n in nomes[::-1]:
        s = df.loc[df["nome"] == n, "tempo_s"].dropna()
        if s.empty:
            continue
        c = est[n]["cor"]
        fig.add_trace(go.Box(x=s, name=n, orientation="h", marker=dict(color=c, size=3), line=dict(width=1.3, color=c),
                             fillcolor="rgba(0,0,0,0)", boxpoints="outliers", hoverinfo="x"))
    _base(fig, h=max(300, 26 * len(nomes) + 90), legenda=False)
    v = df["tempo_s"].dropna()
    v = v[v > 0]
    marcas = [t for t in [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200] if v.min() / 1.5 <= t <= v.max() * 1.5]
    fig.update_xaxes(type="log", title="Segundos por questão (escala log)", showgrid=True, gridcolor=T.GRID,
                     tickvals=marcas, ticktext=[T.num(t, 2 if t < 0.1 else (1 if t < 1 else 0)) for t in marcas])
    fig.update_yaxes(showgrid=False, tickfont=dict(color=T.INK, size=11.5))
    return fig


def tamanho_acuracia(res: pd.DataFrame, est: dict, ordem_grupos: list[str]) -> go.Figure:
    """Acurácia de cada variante por tamanho de modelo; linha pontilhada liga as médias de cada tamanho."""
    d = res.dropna(subset=["acuracia"])
    grupos = [g for g in ordem_grupos if g in set(d["grupo"])]
    pos = {g: i for i, g in enumerate(grupos)}
    fig = go.Figure()
    medias = d.groupby("grupo")["acuracia"].mean().reindex(grupos)
    fig.add_trace(go.Scatter(x=list(range(len(grupos))), y=medias.values, mode="lines+markers",
                             marker=dict(symbol="line-ew", size=26, line=dict(width=2, color=T.INK_3)),
                             line=dict(color=T.INK_3, width=1.2, dash="dot"),
                             customdata=[T.pct(v) for v in medias.values],
                             hovertemplate="Média do tamanho: %{customdata}<extra></extra>"))
    for g in grupos:
        sub = d[d["grupo"] == g].reset_index(drop=True)
        n = len(sub)
        for i, r in sub.iterrows():
            e = est[r["nome"]]
            fig.add_trace(go.Scatter(
                x=[pos[g] + (i - (n - 1) / 2) * 0.08], y=[r["acuracia"]], mode="markers",
                marker=dict(size=12, color=e["cor"], symbol=e["simbolo"], line=dict(color=T.SURFACE, width=1.5)),
                hovertemplate=f"<b>{r['nome']}</b><br>{T.pct(r['acuracia'])}<extra></extra>",
            ))
    fig.add_hline(ACASO, line=dict(color=T.INK_3, width=1, dash="dot"))
    _base(fig, h=400, legenda=False)
    fig.update_xaxes(tickvals=list(range(len(grupos))), ticktext=grupos, range=[-0.5, len(grupos) - 0.5],
                     title="Tamanho do modelo (menor → maior)", tickfont=dict(color=T.INK, size=13))
    fig.update_yaxes(range=[0, 1], tickformat=".0%", dtick=0.2, title="Acurácia")
    return fig
