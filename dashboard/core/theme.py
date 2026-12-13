"""Identidade visual: paleta, tipografia, formatação numérica e CSS."""
from __future__ import annotations

import math

# Superfícies e tinta
BG = "#f6f5f1"
SURFACE = "#ffffff"
BORDER = "#e6e4de"
INK = "#1b1b19"
INK_2 = "#56554f"
INK_3 = "#8a8983"
GRID = "#eeece7"
GRID_STRONG = "#dcdad3"   # marca d'água (ex.: ano na corrida de barras)
ACCENT = "#1f4f8b"        # azul-petróleo institucional (destaques e interações)
NEUTRAL = "#b9b7ae"       # gabarito / referência

# Paleta categórica validada (ordem fixa; a cor segue o modelo, nunca o ranking)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FONT = "Inter, 'Segoe UI', system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif"


# --------------------------------------------------------------------------
# Formatação pt-BR
# --------------------------------------------------------------------------
def _br(s: str) -> str:
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x, casas: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/d"
    return _br(f"{x * 100:.{casas}f}") + "%"


def pp(x, casas: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/d"
    return ("+" if x > 0 else "") + _br(f"{x * 100:.{casas}f}") + " p.p."


def num(x, casas: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/d"
    return _br(f"{x:,.{casas}f}")


def seg(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/d"
    return _br(f"{x:.1f}") + " s" if x < 100 else _br(f"{x:,.0f}") + " s"


CSS = f"""
<style>
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea {{ font-family: {FONT}; }}
.stApp {{ background: {BG}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
/* Esconde só o menu, o rodapé e o botão Deploy — o botão de reabrir a barra lateral precisa ficar visível */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"], [data-testid="stToolbarActions"] {{ display: none !important; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1480px; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
/* Largura extra só com a barra aberta; fechada, ela precisa poder encolher */
section[data-testid="stSidebar"][data-collapsed="false"] {{ min-width: 330px !important; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}
h1, h2, h3, h4 {{ color: {INK}; letter-spacing: -0.01em; }}

.brand {{ display:flex; align-items:center; gap:.55rem; margin-bottom:.2rem; }}
.brand-mark {{ width:26px; height:26px; border-radius:6px; background:{ACCENT}; color:#fff;
  display:flex; align-items:center; justify-content:center; font-weight:700; font-size:.78rem; }}
.brand-name {{ font-weight:650; color:{INK}; font-size:.98rem; line-height:1.1; }}
.brand-sub {{ color:{INK_3}; font-size:.74rem; }}
.side-label {{ text-transform:uppercase; letter-spacing:.08em; font-size:.68rem; color:{INK_3};
  font-weight:600; margin:1.1rem 0 .35rem; }}
.range-meta {{ font-size:.78rem; color:{INK_2}; margin:-.35rem 0 .2rem; }}

.eyebrow {{ text-transform:uppercase; letter-spacing:.09em; font-size:.72rem; color:{ACCENT}; font-weight:650; }}
.page-title {{ font-size:1.7rem; font-weight:680; color:{INK}; margin:.1rem 0 .25rem; letter-spacing:-.02em; }}
.page-sub {{ color:{INK_2}; font-size:.92rem; margin-bottom:.9rem; }}
.chips {{ display:flex; flex-wrap:wrap; gap:.35rem; margin:.2rem 0 1.1rem; }}
.chip {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:999px; padding:.18rem .62rem;
  font-size:.78rem; color:{INK_2}; white-space:nowrap; }}
.chip b {{ color:{INK}; font-weight:600; }}

.kpis {{ display:grid; grid-template-columns: repeat(5, minmax(0,1fr)); gap:.7rem; margin-bottom:1.2rem; }}
@media (max-width: 1100px) {{ .kpis {{ grid-template-columns: repeat(3, minmax(0,1fr)); }} }}
@media (max-width: 700px)  {{ .kpis {{ grid-template-columns: repeat(2, minmax(0,1fr)); }} }}
.kpis.kpis-4 {{ grid-template-columns: repeat(4, minmax(0,1fr)); }}
@media (max-width: 900px) {{ .kpis.kpis-4 {{ grid-template-columns: repeat(2, minmax(0,1fr)); }} }}
.kpi {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:10px; padding:.75rem .9rem .7rem; min-width:0; }}
.kpi-label {{ font-size:.72rem; text-transform:uppercase; letter-spacing:.07em; color:{INK_3}; font-weight:600; }}
.kpi-value {{ font-size:1.55rem; font-weight:680; color:{INK}; margin-top:.15rem; line-height:1.15;
  font-variant-numeric: tabular-nums; }}
.kpi-value.small {{ font-size:1.02rem; line-height:1.3; white-space:normal; }}
.kpi-foot {{ font-size:.76rem; color:{INK_2}; margin-top:.2rem; }}
.dot {{ display:inline-block; width:.62rem; height:.62rem; border-radius:50%; margin-right:.35rem; vertical-align:baseline; }}

.sec {{ display:flex; align-items:baseline; justify-content:space-between; gap:1rem;
  border-bottom:1px solid {BORDER}; padding-bottom:.35rem; margin:1.4rem 0 .7rem; }}
.sec-title {{ font-size:1.06rem; font-weight:650; color:{INK}; }}
.sec-num {{ color:{INK_3}; font-weight:600; margin-right:.45rem; font-variant-numeric: tabular-nums; }}
.sec-note {{ font-size:.78rem; color:{INK_3}; text-align:right; }}
.note {{ font-size:.8rem; color:{INK_2}; background:{SURFACE}; border-left:3px solid {ACCENT};
  padding:.5rem .75rem; border-radius:0 6px 6px 0; margin:.4rem 0 .8rem; }}
.empty {{ font-size:.86rem; color:{INK_2}; background:{SURFACE}; border:1px dashed {BORDER};
  padding:1rem; border-radius:8px; text-align:center; }}

.panel-title {{ font-size:.86rem; font-weight:650; color:{INK}; margin:.1rem 0 .5rem; }}
.slicer-group {{ font-size:.68rem; letter-spacing:.07em; text-transform:uppercase; color:{INK_3};
  font-weight:600; margin:.45rem 0 .1rem; }}
section[data-testid="stSidebar"] div[data-testid="stCheckbox"] {{ margin-bottom:-.55rem; }}
section[data-testid="stSidebar"] div[data-testid="stCheckbox"] label p {{ font-size:.88rem; color:{INK}; }}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"] {{ background:{SURFACE}; }}
.duel {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:10px; padding:.9rem 1rem; }}
.duel-row {{ display:flex; justify-content:space-between; align-items:baseline; padding:.28rem 0;
  border-bottom:1px solid {GRID}; font-size:.86rem; color:{INK_2}; }}
.duel-row:last-child {{ border-bottom:none; }}
.duel-row b {{ color:{INK}; font-variant-numeric: tabular-nums; }}
.duel-big {{ font-size:1.9rem; font-weight:700; color:{INK}; font-variant-numeric: tabular-nums; }}

div[data-testid="stPlotlyChart"] {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:10px;
  padding:.35rem .4rem .1rem; box-sizing:border-box; }}
/* Responsivo: colunas lado a lado quebram para baixo quando a largura não comporta o conteúdo */
div[data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; }}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{ min-width: min(100%, 320px); }}
section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap; }}
section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{ min-width: 0; }}
div[data-testid="stTabs"] button[role="tab"] p {{ font-size:.9rem; font-weight:560; }}
div[data-testid="stTabs"] [data-baseweb="tab-list"] {{ gap:1.2rem; border-bottom:1px solid {BORDER}; }}
span[data-baseweb="tag"] {{ background:#e9eef6 !important; color:{INK} !important; border-radius:5px !important; }}
span[data-baseweb="tag"] svg {{ fill:{INK_2} !important; }}
</style>
"""
