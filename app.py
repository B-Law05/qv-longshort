"""
Quantitative Value Long/Short Lab
---------------------------------
Streamlit app built on Gray & Carlisle's *Quantitative Value*.
Data: Yahoo Finance (built in Google Colab by data_builder.py, stored in /data).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import qv_backtest as qbt
import qv_engine as qv
import qv_portfolio as qpf

st.set_page_config(page_title="QV Long/Short Lab", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ACCENT, LONG_C, SHORT_C, NEUT_C = "#7C5CFF", "#22C55E", "#EF4444", "#64748B"
SIDE_COLORS = {"LONG": LONG_C, "SHORT": SHORT_C, "—": NEUT_C}

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px;}
.hero {background: linear-gradient(120deg, #1e1b4b 0%, #312e81 45%, #0f766e 100%);
       border-radius: 18px; padding: 22px 28px; margin-bottom: 14px;
       box-shadow: 0 8px 30px rgba(0,0,0,.35);}
.hero h1 {color: #fff; font-size: 2.0rem; margin: 0; letter-spacing: -.5px;}
.hero p {color: #c7d2fe; margin: 4px 0 0 0; font-size: .95rem;}
.kpi {background: #161B26; border: 1px solid #262d3d; border-radius: 14px;
      padding: 14px 16px; height: 100%;}
.kpi .lbl {color: #94a3b8; font-size: .75rem; text-transform: uppercase; letter-spacing: .6px;}
.kpi .val {color: #f1f5f9; font-size: 1.55rem; font-weight: 700; margin-top: 2px;}
.kpi .sub {color: #64748b; font-size: .78rem;}
.badge {display:inline-block; padding: 5px 12px; border-radius: 999px; font-weight: 700;
        font-size: .85rem; letter-spacing: .4px;}
.tile {border-radius: 12px; padding: 10px 12px; text-align: center; font-size: .8rem;
       font-weight: 600; border: 1px solid #262d3d;}
.pass {background: rgba(34,197,94,.14); color: #86efac;}
.fail {background: rgba(239,68,68,.14); color: #fca5a5;}
.na {background: rgba(100,116,139,.18); color: #cbd5e1;}
.section {font-size: 1.1rem; font-weight: 700; color: #e2e8f0; margin: 10px 0 2px 0;}
.caption {color: #94a3b8; font-size: .82rem;}
div[data-testid="stTabs"] button p {font-size: .95rem; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value, sub=""):
    col.markdown(f"<div class='kpi'><div class='lbl'>{label}</div>"
                 f"<div class='val'>{value}</div><div class='sub'>{sub}</div></div>",
                 unsafe_allow_html=True)


def style_fig(fig, h=420, legend=True):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family="Inter, sans-serif", size=12),
                      showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def fp(x, d=1):
    return "—" if x is None or pd.isna(x) else f"{x*100:.{d}f}%"


def fnum(x, d=2):
    return "—" if x is None or pd.isna(x) else f"{x:,.{d}f}"


def fmoney(x):
    if x is None or pd.isna(x):
        return "—"
    a = abs(x)
    for div, s in [(1e12, "T"), (1e9, "B"), (1e6, "M")]:
        if a >= div:
            return f"${x/div:,.1f}{s}"
    return f"${x:,.0f}"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading Yahoo Finance dataset …")
def load_data(data_dir: str):
    uni = pd.read_parquet(os.path.join(data_dir, "universe.parquet"))
    hist = pd.read_parquet(os.path.join(data_dir, "history.parquet"))
    prices = pd.read_parquet(os.path.join(data_dir, "prices.parquet"))
    prices.index = pd.to_datetime(prices.index)
    meta = {}
    mp = os.path.join(data_dir, "meta.json")
    if os.path.exists(mp):
        with open(mp) as f:
            meta = json.load(f)
    return uni, hist, prices, meta


@st.cache_data(show_spinner="Loading backtest history …")
def load_history(data_dir: str):
    pp, ph = os.path.join(data_dir, "panel.parquet"), os.path.join(data_dir, "prices_hist.parquet")
    panel = pd.read_parquet(pp) if os.path.exists(pp) else None
    adj = None
    if os.path.exists(ph):
        adj = pd.read_parquet(ph).astype("float64")
        adj.index = pd.to_datetime(adj.index)
    if panel is not None:
        panel["date"] = pd.to_datetime(panel["date"])
    return panel, adj


if not os.path.exists(os.path.join(DATA_DIR, "universe.parquet")):
    st.markdown("<div class='hero'><h1>QV Long/Short Lab</h1>"
                "<p>No dataset found yet.</p></div>", unsafe_allow_html=True)
    st.info("Run **QV_Builder.ipynb** in Google Colab to pull Yahoo Finance data, "
            "then push the `data/` folder to this GitHub repo. Streamlit Cloud redeploys automatically.")
    st.stop()

UNI, HIST, PRICES, META = load_data(DATA_DIR)
PANEL, ADJ = load_history(DATA_DIR)
if ADJ is not None and "^GSPC" not in ADJ:
    PANEL, ADJ = None, None


@st.cache_data(show_spinner=False)
def scored(fp_weight: float, sector_neutral: bool, sectors: tuple, cap_lo: float, cap_hi: float,
           qv_excl: bool, min_years: int):
    d = UNI.copy()
    if qv_excl:
        d = d[~d["sector"].isin(qv.QV_EXCLUDED_SECTORS)]
    if sectors:
        d = d[d["sector"].isin(sectors)]
    d = d[(d["market_cap"] >= cap_lo * 1e9) & (d["market_cap"] <= cap_hi * 1e9)]
    d = d[d["years_of_data"].fillna(0) >= min_years]
    d = qv.score_universe(d.set_index("ticker", drop=False).rename_axis(None), fp_weight=fp_weight,
                          sector_neutral=sector_neutral)
    return d


# ---------------------------------------------------------------------------
# Sidebar — presets + advanced controls
# ---------------------------------------------------------------------------
PRESETS = {
    "Book-faithful QV (Ch 11)": dict(v_metric="EBIT / TEV (QV pick)", v_cut=10, ex_pman=5, ex_acc=5,
                                     ex_pfd=5, min_fs=0, fp_w=50, tilt=0, neutral=False),
    "Magic Formula-style": dict(v_metric="EBIT / TEV (QV pick)", v_cut=30, ex_pman=0, ex_acc=0,
                                ex_pfd=0, min_fs=0, fp_w=100, tilt=0, neutral=False),
    "Deep value + Piotroski": dict(v_metric="Book-to-market (B/M)", v_cut=20, ex_pman=5, ex_acc=5,
                                   ex_pfd=10, min_fs=7, fp_w=20, tilt=0, neutral=False),
    "Quality compounder": dict(v_metric="Composite (all price ratios)", v_cut=40, ex_pman=10, ex_acc=10,
                               ex_pfd=10, min_fs=6, fp_w=80, tilt=10, neutral=False),
    "Sector-neutral QV": dict(v_metric="EBIT / TEV (QV pick)", v_cut=15, ex_pman=5, ex_acc=5,
                              ex_pfd=5, min_fs=0, fp_w=50, tilt=0, neutral=True),
}


def apply_preset():
    p = PRESETS.get(st.session_state.preset)
    if p:
        for k, v in p.items():
            st.session_state[k] = v


for k, v in PRESETS["Book-faithful QV (Ch 11)"].items():
    st.session_state.setdefault(k, v)

with st.sidebar:
    st.markdown("### ⚙️ Model controls")
    st.selectbox("Strategy preset", list(PRESETS), key="preset", on_change=apply_preset,
                 help="Loads a full set of slider values. Tweak anything afterwards.")

    with st.expander("🌐 Universe", expanded=True):
        all_secs = sorted(UNI["sector"].dropna().unique())
        qv_excl = st.toggle("Apply QV exclusions (financials, utilities, REITs)", value=True,
                            help="Gray & Carlisle drop these: their accounting breaks EBIT/TEV, ROC, accruals, PMAN and PFD.")
        secs = st.multiselect("Sectors", [s for s in all_secs if not (qv_excl and s in qv.QV_EXCLUDED_SECTORS)],
                              placeholder="All sectors")
        cap_max = float(np.ceil(UNI["market_cap"].max() / 1e9))
        cap_lo, cap_hi = st.slider("Market cap ($B)", 0.0, cap_max, (0.0, cap_max), step=1.0)
        min_years = st.slider("Min years of statements", 2, 4, 3)

    with st.expander("🛡️ Ch 2–4 · Avoid permanent loss", expanded=True):
        ex_pman = st.slider("Exclude top % PMAN (manipulation)", 0, 25, key="ex_pman")
        ex_acc = st.slider("Exclude top % COMBOACCRUAL", 0, 25, key="ex_acc")
        ex_pfd = st.slider("Exclude top % PFD (distress)", 0, 25, key="ex_pfd")
        min_fs = st.slider("Minimum FS score (0–10)", 0, 10, key="min_fs")

    with st.expander("💲 Ch 7–8 · Price", expanded=True):
        v_metric = st.selectbox("Value metric", list(qv.VALUE_METRICS), key="v_metric")
        v_cut = st.slider("Buy from the cheapest …%", 5, 60, key="v_cut", step=5)

    with st.expander("🏰 Ch 5–6, 9–10 · Quality & signals", expanded=False):
        fp_w = st.slider("Franchise power weight vs financial strength (%)", 0, 100, key="fp_w", step=5)
        tilt = st.slider("Signal tilt (buybacks, insiders, short interest) %", 0, 50, key="tilt", step=5)
        neutral = st.toggle("Rank within sector (sector-neutral)", key="neutral")

    with st.expander("📒 Book size & short model", expanded=False):
        n_long = st.slider("Number of longs", 5, 60, 25)
        n_short = st.slider("Number of shorts", 5, 60, 25)
        st.caption("Short-score weights")
        sw = {
            "expensive": st.slider("Expensive (low value pct)", 0, 100, 35),
            "low_quality": st.slider("Low quality", 0, 100, 25),
            "manipulation": st.slider("High PMAN", 0, 100, 15),
            "accruals": st.slider("High accruals", 0, 100, 10),
            "distress": st.slider("High PFD", 0, 100, 10),
            "signals": st.slider("Bad signals", 0, 100, 5),
        }
    st.caption(f"Data: {META.get('source', 'Yahoo Finance')} · built {META.get('built_utc', '?')}")

D = scored(fp_w / 100, neutral, tuple(secs), cap_lo, cap_hi, qv_excl, min_years)
if len(D) < 20:
    st.warning("Fewer than 20 companies match the universe filters — widen them in the sidebar.")
    st.stop()
D, FUNNEL = qv.run_qv_model(
    D, value_metric=qv.VALUE_METRICS[v_metric], excl_pman=ex_pman / 100,
    excl_accrual=ex_acc / 100, excl_pfd=ex_pfd / 100, value_cut=v_cut / 100,
    min_fs=min_fs, signal_tilt=tilt / 100, n_long=n_long, n_short=n_short, short_weights=sw)
LONGS, SHORTS = D[D.side == "LONG"].sort_values("long_score", ascending=False), \
    D[D.side == "SHORT"].sort_values("short_score", ascending=False)
LABEL = {t: f"{t} — {n}" for t, n in zip(UNI["ticker"], UNI["name"])}

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(f"""<div class='hero'><h1>📊 Quantitative Value · Long/Short Lab</h1>
<p>{len(UNI):,} NYSE mid & large caps from Yahoo Finance · every chapter of Gray & Carlisle's
<i>Quantitative Value</i> · {len(D):,} in today's universe · preset: {st.session_state.preset}</p></div>""",
            unsafe_allow_html=True)

tabs = st.tabs(["🧭 Dashboard", "📈 Long / Short book", "🧮 F-Score lab", "🏭 Sector & industry",
                "🔬 Company X-Ray", "⚔️ Head-to-head", "🧪 Backtest", "💼 Portfolio builder",
                "📚 Methodology"])

# ===========================================================================
# 1. Dashboard
# ===========================================================================
with tabs[0]:
    c = st.columns(6)
    kpi(c[0], "Universe", f"{len(D):,}", "after filters")
    kpi(c[1], "Pass forensic screens", f"{int(D.passes_screens.sum()):,}", "PMAN · accruals · PFD")
    kpi(c[2], "Long book", f"{len(LONGS)}", f"median EBIT/TEV {fp(LONGS.ebit_tev.median())}")
    kpi(c[3], "Short book", f"{len(SHORTS)}", f"median EBIT/TEV {fp(SHORTS.ebit_tev.median())}")
    kpi(c[4], "Long FS score", fnum(LONGS.fs_score.mean(), 1), f"shorts {fnum(SHORTS.fs_score.mean(), 1)}")
    spread = LONGS.ebit_tev.median() - SHORTS.ebit_tev.median()
    kpi(c[5], "Value spread", fp(spread), "long minus short EBIT/TEV")

    st.write("")
    a, b = st.columns([1, 1.6])
    with a:
        st.markdown("<div class='section'>Ch 11 checklist funnel</div>", unsafe_allow_html=True)
        fdf = pd.DataFrame(FUNNEL, columns=["Step", "Companies"])
        fig = go.Figure(go.Funnel(y=fdf.Step, x=fdf.Companies, textinfo="value",
                                  marker=dict(color=px.colors.sequential.Purpor[::-1][:len(fdf)] +
                                              [ACCENT] * max(0, len(fdf) - 7))))
        st.plotly_chart(style_fig(fig, 430, False), config={"displayModeBar": False})
    with b:
        st.markdown("<div class='section'>Value vs quality map</div>", unsafe_allow_html=True)
        vc = qv.VALUE_METRICS[v_metric]
        m = D.assign(value_pct=100 * qv._pct(D[vc]), quality_pct=100 * D.quality,
                     size=np.sqrt(D.market_cap.clip(lower=1)))
        fig = px.scatter(m, x="value_pct", y="quality_pct", color="side", size="size", size_max=22,
                         color_discrete_map=SIDE_COLORS, hover_name="name",
                         hover_data={"ticker": True, "sector": True, "size": False,
                                     "value_pct": ":.0f", "quality_pct": ":.0f"},
                         labels={"value_pct": "Cheapness percentile →", "quality_pct": "Quality percentile →"},
                         category_orders={"side": ["LONG", "SHORT", "—"]})
        fig.add_vline(x=100 - v_cut, line_dash="dot", line_color="#94a3b8",
                      annotation_text=f"cheapest {v_cut}%", annotation_position="top")
        fig.update_traces(marker=dict(line=dict(width=0)), opacity=.8)
        st.plotly_chart(style_fig(fig, 430))

    a, b = st.columns(2)
    with a:
        st.markdown("<div class='section'>Sector mix of the book</div>", unsafe_allow_html=True)
        mix = (pd.concat([LONGS.assign(Side="LONG"), SHORTS.assign(Side="SHORT")])
               .groupby(["sector", "Side"]).size().reset_index(name="n"))
        mix.loc[mix.Side == "SHORT", "n"] *= -1
        fig = px.bar(mix, y="sector", x="n", color="Side", orientation="h",
                     color_discrete_map=SIDE_COLORS, labels={"n": "← shorts | longs →", "sector": ""})
        st.plotly_chart(style_fig(fig, 380))
    with b:
        st.markdown("<div class='section'>Long vs short: median fundamentals</div>", unsafe_allow_html=True)
        rows = [("EBIT / TEV", "ebit_tev", fp), ("ROC (Magic Formula)", "roc", fp),
                ("Long-term ROA", "lt_roa", fp), ("FS score /10", "fs_score", lambda x: fnum(x, 1)),
                ("Piotroski /9", "piotroski", lambda x: fnum(x, 1)), ("PMAN", "pman", lambda x: fp(x, 2)),
                ("Scaled total accruals", "sta", fp), ("PFD (×10⁴)", "pfd", lambda x: fnum(x * 1e4, 2)),
                ("Altman Z", "altman_z", fnum), ("Net buyback yield", "net_buyback_yield", fp),
                ("12-1 momentum", "momentum_12_1", fp)]
        tbl = pd.DataFrame({"Metric": [r[0] for r in rows],
                            "Longs": [r[2](LONGS[r[1]].median()) for r in rows],
                            "Shorts": [r[2](SHORTS[r[1]].median()) for r in rows],
                            "Universe": [r[2](D[r[1]].median()) for r in rows]})
        st.dataframe(tbl, hide_index=True, height=420)

# ===========================================================================
# 2. Long / Short book
# ===========================================================================
BOOK_COLS = ["ticker", "name", "sector", "industry", "market_cap", "ebit_tev", "roc", "quality",
             "fs_score", "piotroski", "pman", "pfd", "comboaccrual", "net_buyback_yield", "reasons"]


def book_table(df, score_col):
    t = df[BOOK_COLS + [score_col]].copy()
    t["market_cap"] = t.market_cap / 1e9
    for ccol in ["ebit_tev", "roc", "net_buyback_yield", "pman"]:
        t[ccol] = t[ccol] * 100
    t["pfd"] = t["pfd"] * 1e4
    t["quality"] = t["quality"] * 100
    t["comboaccrual"] = t["comboaccrual"] * 100
    t[score_col] = t[score_col] * 100
    return t, {
        "ticker": st.column_config.TextColumn("Ticker", pinned=True),
        "name": "Company", "sector": "Sector", "industry": "Industry",
        "market_cap": st.column_config.NumberColumn("Mkt cap $B", format="%.1f"),
        "ebit_tev": st.column_config.NumberColumn("EBIT/TEV %", format="%.1f"),
        "roc": st.column_config.NumberColumn("ROC %", format="%.0f"),
        "quality": st.column_config.ProgressColumn("Quality pct", min_value=0, max_value=100, format="%.0f"),
        "fs_score": st.column_config.NumberColumn("FS /10", format="%d"),
        "piotroski": st.column_config.NumberColumn("F /9", format="%d"),
        "pman": st.column_config.NumberColumn("PMAN %", format="%.2f"),
        "pfd": st.column_config.NumberColumn("PFD ×10⁴", format="%.2f"),
        "comboaccrual": st.column_config.ProgressColumn("Accrual pct", min_value=0, max_value=100, format="%.0f"),
        "net_buyback_yield": st.column_config.NumberColumn("Buyback yld %", format="%.1f"),
        score_col: st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
        "reasons": st.column_config.TextColumn("Why", width="large"),
    }


with tabs[1]:
    l, r = st.columns(2)
    with l:
        st.markdown(f"<div class='section' style='color:{LONG_C}'>▲ LONG book · cheap + quality</div>",
                    unsafe_allow_html=True)
        t, cfg = book_table(LONGS, "long_score")
        st.dataframe(t, column_config=cfg, hide_index=True, height=560)
    with r:
        st.markdown(f"<div class='section' style='color:{SHORT_C}'>▼ SHORT book · expensive + red flags</div>",
                    unsafe_allow_html=True)
        t2, cfg2 = book_table(SHORTS, "short_score")
        st.dataframe(t2, column_config=cfg2, hide_index=True, height=560)

    book = pd.concat([LONGS.assign(side="LONG"), SHORTS.assign(side="SHORT")])
    st.download_button("⬇️ Download the book (CSV)", book[BOOK_COLS + ["side"]].to_csv(index=False),
                       "qv_long_short_book.csv", "text/csv")

    st.markdown("<div class='section'>Ch 11 · Problems with the Magic Formula — compare the books</div>",
                unsafe_allow_html=True)
    st.markdown("<div class='caption'>Magic Formula = rank(EBIT/TEV) + rank(ROC), no forensic or distress "
                "screens. QV = screen out manipulators and distressed firms, buy the cheapest, then rank by "
                "multi-year quality.</div>", unsafe_allow_html=True)
    mf = D.sort_values("mf_rank").head(n_long)
    overlap = len(set(mf.index) & set(LONGS.index))
    comp = pd.DataFrame({
        "Metric": ["EBIT / TEV", "ROC", "Long-term ROA", "FS score", "PMAN", "PFD ×10⁴",
                   "COMBOACCRUAL pct", "Margin stability"],
        "Magic Formula top": [fp(mf.ebit_tev.median()), fp(mf.roc.median()), fp(mf.lt_roa.median()),
                              fnum(mf.fs_score.mean(), 1), fp(mf.pman.median(), 2),
                              fnum(mf.pfd.median() * 1e4), fp(mf.comboaccrual.median(), 0),
                              fnum(mf.margin_stability.median(), 1)],
        "QV long book": [fp(LONGS.ebit_tev.median()), fp(LONGS.roc.median()), fp(LONGS.lt_roa.median()),
                         fnum(LONGS.fs_score.mean(), 1), fp(LONGS.pman.median(), 2),
                         fnum(LONGS.pfd.median() * 1e4), fp(LONGS.comboaccrual.median(), 0),
                         fnum(LONGS.margin_stability.median(), 1)],
    })
    a, b = st.columns([1.2, 1])
    a.dataframe(comp, hide_index=True)
    with b:
        fig = px.scatter(D, x="ebit_tev", y="roc", color=np.where(D.index.isin(mf.index), "Magic Formula top",
                         np.where(D.side == "LONG", "QV long", "Other")),
                         hover_name="name", log_y=False,
                         color_discrete_map={"Magic Formula top": "#F59E0B", "QV long": LONG_C, "Other": "#334155"},
                         labels={"ebit_tev": "EBIT / TEV", "roc": "Return on capital", "color": ""})
        fig.update_yaxes(range=[-0.5, min(3, D.roc.quantile(.98))], tickformat=".0%")
        fig.update_xaxes(range=[-0.1, D.ebit_tev.quantile(.99)], tickformat=".0%")
        st.plotly_chart(style_fig(fig, 340))
        st.caption(f"{overlap} of {n_long} QV longs are also in the Magic Formula top {n_long}.")

# ===========================================================================
# 3. F-Score lab
# ===========================================================================
SIG_LABEL = {
    "FS_ROA": "ROA > 0", "FS_FCFTA": "FCF/TA > 0", "FS_ACCRUAL": "FCF/TA > ROA",
    "FS_LEVER": "Leverage ↓", "FS_LIQUID": "Current ratio ↑", "FS_NEQISS": "No net issuance",
    "FS_dROA": "ROA ↑", "FS_dFCFTA": "FCF/TA ↑", "FS_dMARGIN": "Gross margin ↑", "FS_dTURN": "Asset turnover ↑",
    "P_ROA": "ROA > 0", "P_CFO": "CFO > 0", "P_dROA": "ROA ↑", "P_ACCRUAL": "CFO > NI",
    "P_dLEVER": "Leverage ↓", "P_dLIQUID": "Current ratio ↑", "P_EQ_OFFER": "No new shares",
    "P_dMARGIN": "Gross margin ↑", "P_dTURN": "Asset turnover ↑",
}

with tabs[2]:
    mode = st.radio("Score", ["QV financial strength (10 signals, Ch 6)", "Piotroski F-score (9 signals)"],
                    horizontal=True)
    is_qv = mode.startswith("QV")
    scol, sigs, mx = ("fs_score", qv.FS_SIGNALS, 10) if is_qv else ("piotroski", qv.PIOTROSKI_SIGNALS, 9)
    c = st.columns(4)
    kpi(c[0], "Average score", fnum(D[scol].mean(), 2), f"out of {mx}")
    kpi(c[1], f"High (≥ {mx-2})", f"{int((D[scol] >= mx - 2).sum())}", "strong & improving")
    kpi(c[2], "Low (≤ 2)", f"{int((D[scol] <= 2).sum())}", "weak & deteriorating")
    kpi(c[3], "Long book avg", fnum(LONGS[scol].mean(), 2), f"short book {fnum(SHORTS[scol].mean(), 2)}")

    a, b = st.columns(2)
    with a:
        st.markdown("<div class='section'>Distribution by book</div>", unsafe_allow_html=True)
        fig = px.histogram(D, x=scol, color="side", barmode="stack", nbins=mx + 1,
                           color_discrete_map=SIDE_COLORS, category_orders={"side": ["LONG", "SHORT", "—"]},
                           labels={scol: "Score"})
        fig.update_xaxes(dtick=1)
        st.plotly_chart(style_fig(fig, 360))
    with b:
        st.markdown("<div class='section'>Piotroski's insight: F-score inside value quintiles</div>",
                    unsafe_allow_html=True)
        q = D.assign(vq=pd.qcut(D["value_composite"].rank(method="first"), 5,
                                labels=["Q1 dearest", "Q2", "Q3", "Q4", "Q5 cheapest"]))
        g = q.groupby("vq", observed=True).agg(avg=(scol, "mean"), hi=(scol, lambda s: (s >= mx - 2).mean()))
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=g.index.astype(str), y=g["avg"], name="Avg score", marker_color=ACCENT)
        fig.add_scatter(x=g.index.astype(str), y=g["hi"], name="% high score", mode="lines+markers",
                        line=dict(color="#F59E0B", width=3), secondary_y=True)
        fig.update_yaxes(tickformat=".0%", secondary_y=True)
        st.plotly_chart(style_fig(fig, 360))

    st.markdown("<div class='section'>Signal pass rate by sector</div>", unsafe_allow_html=True)
    pr = D.groupby("sector")[sigs].mean().rename(columns=SIG_LABEL)
    fig = px.imshow(pr * 100, text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn",
                    zmin=0, zmax=100, labels=dict(color="% pass"))
    st.plotly_chart(style_fig(fig, 60 + 34 * len(pr), False))

    st.markdown("<div class='section'>Screen: cheap + financially strong</div>", unsafe_allow_html=True)
    lo_sc = st.slider("Minimum score", 0, mx, mx - 2, key="fscreen")
    scr = D[(D[scol] >= lo_sc) & (D.value_composite >= .8)].sort_values(scol, ascending=False)
    st.dataframe(scr[["ticker", "name", "sector", scol, "ebit_tev", "book_to_market", "pman", "side"]]
                 .assign(ebit_tev=lambda x: x.ebit_tev * 100, book_to_market=lambda x: x.book_to_market,
                         pman=lambda x: x.pman * 100),
                 column_config={"ebit_tev": st.column_config.NumberColumn("EBIT/TEV %", format="%.1f"),
                                "book_to_market": st.column_config.NumberColumn("B/M", format="%.2f"),
                                "pman": st.column_config.NumberColumn("PMAN %", format="%.2f")},
                 hide_index=True, height=320)

# ===========================================================================
# 4. Sector & industry
# ===========================================================================
METRICS = {
    "EBIT / TEV": ("ebit_tev", True, "%"), "EBITDA / TEV": ("ebitda_tev", True, "%"),
    "FCF / TEV": ("fcf_tev", True, "%"), "Earnings yield": ("earnings_yield", True, "%"),
    "Book-to-market": ("book_to_market", True, "x"), "ROC": ("roc", True, "%"),
    "Long-term ROA": ("lt_roa", True, "%"), "CFOA": ("cfoa", True, "%"),
    "Gross margin": ("gross_margin", True, "%"), "Margin stability": ("margin_stability", True, "x"),
    "FS score": ("fs_score", True, "x"), "Piotroski": ("piotroski", True, "x"),
    "PMAN": ("pman", False, "%"), "Scaled total accruals": ("sta", False, "%"),
    "SNOA": ("snoa", False, "%"), "PFD": ("pfd", False, "x"), "Altman Z": ("altman_z", True, "x"),
    "Debt / equity": ("debt_to_equity", False, "x"), "Net buyback yield": ("net_buyback_yield", True, "%"),
    "Short % float": ("short_pct_float", False, "%"), "12-1 momentum": ("momentum_12_1", True, "%"),
    "Quality pct": ("quality", True, "%"), "Value composite": ("value_composite", True, "%"),
}

with tabs[3]:
    st.markdown("<div class='section'>Sector scorecard (medians, colour = better/worse than other sectors)</div>",
                unsafe_allow_html=True)
    pick = st.multiselect("Metrics", list(METRICS), default=["EBIT / TEV", "ROC", "Long-term ROA", "FS score",
                                                            "PMAN", "Scaled total accruals", "Altman Z",
                                                            "Net buyback yield", "12-1 momentum"])
    if pick:
        med = D.groupby("sector")[[METRICS[p][0] for p in pick]].median()
        med.columns = pick
        z = (med - med.mean()) / med.std(ddof=0).replace(0, 1)
        for p_ in pick:
            if not METRICS[p_][1]:
                z[p_] = -z[p_]
        txt = med.copy().astype(object)
        for p_ in pick:
            txt[p_] = med[p_].map(lambda v, u=METRICS[p_][2]: fp(v) if u == "%" else fnum(v, 2))
        fig = go.Figure(go.Heatmap(z=z.values, x=pick, y=med.index, text=txt.values, texttemplate="%{text}",
                                   colorscale="RdYlGn", zmid=0, showscale=False))
        st.plotly_chart(style_fig(fig, 70 + 36 * len(med), False))

    a, b = st.columns([1, 1])
    with a:
        st.markdown("<div class='section'>Distribution by sector</div>", unsafe_allow_html=True)
        mname = st.selectbox("Metric", list(METRICS), index=0, key="box_m")
        col, hib, unit = METRICS[mname]
        lo_, hi_ = D[col].quantile([.02, .98])
        bx = D[(D[col] >= lo_) & (D[col] <= hi_)]
        fig = px.box(bx, x=col, y="sector", color="sector", points="outliers", hover_name="name",
                     labels={col: mname, "sector": ""})
        if unit == "%":
            fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style_fig(fig, 460, False))
    with b:
        st.markdown("<div class='section'>Market map (size = market cap, colour = score)</div>",
                    unsafe_allow_html=True)
        cmap = st.selectbox("Colour by", ["Quality pct", "Value composite", "FS score", "PMAN", "12-1 momentum"],
                            key="tm_c")
        ccol = METRICS[cmap][0]
        tm = D.dropna(subset=[ccol]).copy()
        tm["clr"] = qv._pct(tm[ccol]) if METRICS[cmap][1] else 1 - qv._pct(tm[ccol])
        fig = px.treemap(tm, path=[px.Constant("NYSE"), "sector", "industry", "ticker"], values="market_cap",
                         color="clr", color_continuous_scale="RdYlGn", range_color=(0, 1),
                         hover_data={"name": True, "clr": ":.2f"})
        fig.update_traces(root_color="#0E1117")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig, 460, False))

    st.markdown("<div class='section'>Industry drill-down & industry-relative value</div>", unsafe_allow_html=True)
    sec_pick = st.selectbox("Sector", sorted(D.sector.unique()), key="ind_sec")
    S = D[D.sector == sec_pick].copy()
    ind = S.groupby("industry").agg(companies=("ticker", "count"), mkt_cap_B=("market_cap", lambda x: x.sum() / 1e9),
                                    ebit_tev=("ebit_tev", "median"), roc=("roc", "median"),
                                    fs=("fs_score", "mean"), pman=("pman", "median"),
                                    longs=("side", lambda x: (x == "LONG").sum()),
                                    shorts=("side", lambda x: (x == "SHORT").sum())).sort_values("mkt_cap_B", ascending=False)
    a, b = st.columns([1.1, 1])
    a.dataframe(ind.assign(ebit_tev=ind.ebit_tev * 100, roc=ind.roc * 100, pman=ind.pman * 100),
                column_config={"mkt_cap_B": st.column_config.NumberColumn("Mkt cap $B", format="%.0f"),
                               "ebit_tev": st.column_config.NumberColumn("EBIT/TEV %", format="%.1f"),
                               "roc": st.column_config.NumberColumn("ROC %", format="%.0f"),
                               "fs": st.column_config.NumberColumn("FS avg", format="%.1f"),
                               "pman": st.column_config.NumberColumn("PMAN %", format="%.2f")}, height=340)
    S["ind_med"] = S.groupby("industry")["ebit_tev"].transform("median")
    S["ind_sd"] = S.groupby("industry")["ebit_tev"].transform("std")
    S["rel_value_z"] = (S.ebit_tev - S.ind_med) / S.ind_sd.replace(0, np.nan)
    with b:
        fig = px.scatter(S, x="ebit_tev", y="quality", color="industry", size=np.sqrt(S.market_cap),
                         hover_name="name", labels={"ebit_tev": "EBIT / TEV", "quality": "Quality pct"})
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(style_fig(fig, 340))
    st.caption("Cheapest vs their own industry (z-score of EBIT/TEV against industry peers):")
    rel = S.dropna(subset=["rel_value_z"]).sort_values("rel_value_z", ascending=False)
    st.dataframe(rel[["ticker", "name", "industry", "ebit_tev", "ind_med", "rel_value_z", "quality", "fs_score", "side"]]
                 .assign(ebit_tev=lambda x: x.ebit_tev * 100, ind_med=lambda x: x.ind_med * 100,
                         quality=lambda x: x.quality * 100),
                 column_config={"ebit_tev": st.column_config.NumberColumn("EBIT/TEV %", format="%.1f"),
                                "ind_med": st.column_config.NumberColumn("Industry median %", format="%.1f"),
                                "rel_value_z": st.column_config.NumberColumn("Rel. value z", format="%.2f"),
                                "quality": st.column_config.ProgressColumn("Quality", min_value=0, max_value=100,
                                                                           format="%.0f")},
                 hide_index=True, height=300)

# ===========================================================================
# 5. Company X-Ray
# ===========================================================================
BENEISH_MANIP = {"DSRI": 1.465, "GMI": 1.193, "AQI": 1.254, "SGI": 1.607, "DEPI": 1.077,
                 "SGAI": 1.041, "LVGI": 1.111, "TATA": 0.031}
BENEISH_NON = {"DSRI": 1.031, "GMI": 1.014, "AQI": 1.039, "SGI": 1.134, "DEPI": 1.001,
               "SGAI": 1.054, "LVGI": 1.037, "TATA": 0.018}
BADGE = {"LONG CANDIDATE": LONG_C, "SHORT CANDIDATE": SHORT_C, "AVOID": "#DC2626",
         "VALUE TRAP RISK": "#F59E0B", "QUALITY, PRICEY": "#38BDF8", "NEUTRAL": NEUT_C}


def polar_layout(fig, h):
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], showticklabels=False, gridcolor="#334155"),
                                 angularaxis=dict(gridcolor="#334155"), bgcolor="rgba(0,0,0,0)"))
    style_fig(fig, h)
    fig.update_layout(margin=dict(l=80, r=80, t=30, b=60),
                      legend=dict(orientation="h", yanchor="top", y=-0.08, x=0.5, xanchor="center"))
    return fig


def radar(fig, vals, name, color, fill=True):
    cats = list(qv.PILLARS)
    v = [float(np.nan_to_num(x, nan=50)) for x in vals]
    fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=cats + cats[:1], name=name,
                                  line=dict(color=color, width=2.5),
                                  fill="toself" if fill else None, opacity=.85))


def norm_prices(tickers):
    cols = [t for t in tickers if t in PRICES.columns]
    p = PRICES[cols + (["^GSPC"] if "^GSPC" in PRICES else [])].dropna(how="all").ffill()
    return p / p.bfill().iloc[0] * 100


with tabs[4]:
    opts = D.sort_values("market_cap", ascending=False).index.tolist()
    default_tk = LONGS.index[0] if len(LONGS) else opts[0]
    tk = st.selectbox("Company", opts, index=opts.index(default_tk), format_func=lambda t: LABEL.get(t, t),
                      key="xray")
    R = D.loc[tk]
    peers = D[D.sector == R.sector]
    verdict, why = qv.verdict(R)
    st.markdown(f"""<div style='display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin:6px 0 10px 0'>
      <div style='font-size:1.7rem;font-weight:800'>{R['name']} <span style='color:#94a3b8'>({tk})</span></div>
      <span class='badge' style='background:{BADGE[verdict]}22;color:{BADGE[verdict]};border:1px solid {BADGE[verdict]}'>{verdict}</span>
      <span class='badge' style='background:{SIDE_COLORS[R.side]}22;color:{SIDE_COLORS[R.side]}'>Book: {R.side}</span>
      </div><div class='caption'>{R.sector} · {R.industry} · {why}</div>""", unsafe_allow_html=True)

    c = st.columns(8)
    kpi(c[0], "Price", fnum(R.price), f"52w {fnum(R.low_52w, 0)}–{fnum(R.high_52w, 0)}")
    kpi(c[1], "Market cap", fmoney(R.market_cap), f"TEV {fmoney(R.tev)}")
    kpi(c[2], "EBIT / TEV", fp(R.ebit_tev), f"sector {fp(peers.ebit_tev.median())}")
    kpi(c[3], "ROC", fp(R.roc, 0), f"sector {fp(peers.roc.median(), 0)}")
    kpi(c[4], "FS score", f"{fnum(R.fs_score, 0)}/10", f"Piotroski {fnum(R.piotroski, 0)}/9")
    kpi(c[5], "PMAN", fp(R.pman, 2), f"M-score {fnum(R.m_score)}")
    kpi(c[6], "Distress pct", fp(R.p_pfd, 0), f"lower = safer · Altman Z {fnum(R.altman_z, 1)}")
    kpi(c[7], "Quality pct", fp(R.quality, 0), f"value pct {fp(R.value_composite, 0)}")

    a, b = st.columns([1, 1.15])
    with a:
        st.markdown("<div class='section'>QV pillar radar vs sector & universe</div>", unsafe_allow_html=True)
        fig = go.Figure()
        radar(fig, [D[c_].median() for c_ in qv.PILLARS.values()], "Universe median", "#475569", False)
        radar(fig, [peers[c_].median() for c_ in qv.PILLARS.values()], f"{R.sector} median", "#38BDF8", False)
        radar(fig, [R[c_] for c_ in qv.PILLARS.values()], tk, ACCENT)
        st.plotly_chart(polar_layout(fig, 440))
    with b:
        st.markdown("<div class='section'>Where it ranks inside its sector</div>", unsafe_allow_html=True)
        keys = ["EBIT / TEV", "FCF / TEV", "ROC", "Long-term ROA", "CFOA", "Margin stability", "FS score",
                "Altman Z", "PMAN", "Scaled total accruals", "PFD", "Net buyback yield", "12-1 momentum"]
        rk = []
        for k_ in keys:
            col, hib, unit = METRICS[k_]
            s_ = peers[col]
            if pd.isna(R[col]) or s_.notna().sum() < 3:
                continue
            p_ = (s_ < R[col]).mean() if hib else (s_ > R[col]).mean()
            shown = fnum(R[col] * 1e4) + " ×10⁻⁴" if col == "pfd" else (fp(R[col]) if unit == "%" else fnum(R[col]))
            rk.append((k_, 100 * p_, shown))
        rk = pd.DataFrame(rk, columns=["Metric", "pct", "value"]).iloc[::-1]
        fig = go.Figure(go.Bar(x=rk.pct, y=rk.Metric, orientation="h", text=rk.value, textposition="outside",
                               marker=dict(color=rk.pct, colorscale="RdYlGn", cmin=0, cmax=100)))
        fig.add_vline(x=50, line_dash="dot", line_color="#94a3b8")
        fig.update_xaxes(range=[0, 115], title="Sector percentile (100 = best)")
        st.plotly_chart(style_fig(fig, 420, False))

    st.markdown("<div class='section'>Ch 6 · Financial strength signals</div>", unsafe_allow_html=True)
    tiles = st.columns(10)
    for i, s_ in enumerate(qv.FS_SIGNALS):
        v = R.get(s_, np.nan)
        cls, mark = ("na", "–") if pd.isna(v) else (("pass", "✓") if v >= 1 else ("fail", "✗"))
        tiles[i].markdown(f"<div class='tile {cls}'>{mark}<br>{SIG_LABEL[s_]}</div>", unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        st.markdown("<div class='section'>Ch 3 · Beneish M-score anatomy</div>", unsafe_allow_html=True)
        comp_ = [k for k in BENEISH_MANIP]
        vals = [R.get(f"m_{k.lower()}", np.nan) for k in comp_]
        fig = go.Figure()
        fig.add_bar(y=comp_, x=vals, orientation="h", name=tk, marker_color=ACCENT,
                    text=[fnum(v) for v in vals], textposition="outside")
        fig.add_scatter(y=comp_, x=[BENEISH_NON[k] for k in comp_], mode="markers", name="Avg non-manipulator",
                        marker=dict(symbol="line-ns-open", size=22, color="#22C55E", line=dict(width=3)))
        fig.add_scatter(y=comp_, x=[BENEISH_MANIP[k] for k in comp_], mode="markers", name="Avg manipulator",
                        marker=dict(symbol="line-ns-open", size=22, color="#EF4444", line=dict(width=3)))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_fig(fig, 380))
        st.caption(f"M-score {fnum(R.m_score)} → PMAN {fp(R.pman, 2)}. Beneish flags M > −1.78 "
                   f"(PMAN > 3.8%). Sector-relative PMAN percentile: {fp(R.p_pman, 0)}.")
    with b:
        st.markdown("<div class='section'>Statement trends (Yahoo annual)</div>", unsafe_allow_html=True)
        H = HIST[HIST.ticker == tk].sort_values("fiscal_year")
        if len(H):
            fig = make_subplots(rows=2, cols=2, subplot_titles=("Revenue & EBIT ($B)", "Margins",
                                                                "Free cash flow ($B)", "ROA & ROC"))
            yrs = H.fiscal_year.astype(str)
            fig.add_bar(x=yrs, y=H.revenue / 1e9, name="Revenue", marker_color="#475569", row=1, col=1)
            fig.add_bar(x=yrs, y=H.ebit / 1e9, name="EBIT", marker_color=ACCENT, row=1, col=1)
            fig.add_scatter(x=yrs, y=H.gross_profit / H.revenue, name="Gross", row=1, col=2,
                            line=dict(color="#22C55E", width=3))
            fig.add_scatter(x=yrs, y=H.ebit / H.revenue, name="EBIT", row=1, col=2,
                            line=dict(color="#F59E0B", width=3))
            fig.add_bar(x=yrs, y=H.fcf / 1e9, name="FCF", row=2, col=1,
                        marker_color=np.where(H.fcf >= 0, LONG_C, SHORT_C))
            fig.add_scatter(x=yrs, y=H.net_income / H.total_assets, name="ROA", row=2, col=2,
                            line=dict(color="#38BDF8", width=3))
            fig.update_yaxes(tickformat=".0%", row=1, col=2)
            fig.update_yaxes(tickformat=".0%", row=2, col=2)
            st.plotly_chart(style_fig(fig, 380, False))

    a, b = st.columns([1.3, 1])
    with a:
        st.markdown("<div class='section'>Price vs S&P 500 (rebased to 100)</div>", unsafe_allow_html=True)
        np_ = norm_prices([tk])
        fig = go.Figure()
        if "^GSPC" in np_:
            fig.add_scatter(x=np_.index, y=np_["^GSPC"], name="S&P 500", line=dict(color="#64748B", width=2))
        if tk in np_:
            fig.add_scatter(x=np_.index, y=np_[tk], name=tk, line=dict(color=ACCENT, width=3))
            ma = PRICES[tk].rolling(200).mean() / PRICES[tk].bfill().iloc[0] * 100
            fig.add_scatter(x=ma.index, y=ma, name="200-day MA", line=dict(color="#F59E0B", dash="dot"))
        st.plotly_chart(style_fig(fig, 340))
    with b:
        st.markdown("<div class='section'>Distress & solvency</div>", unsafe_allow_html=True)
        z = R.altman_z
        fig = go.Figure(go.Indicator(mode="gauge+number", value=float(np.clip(np.nan_to_num(z), 0, 6)),
                                     number={"suffix": "", "valueformat": ".2f"},
                                     title={"text": "Altman Z (capped at 6)"},
                                     gauge={"axis": {"range": [0, 6]}, "bar": {"color": "#e2e8f0"},
                                            "steps": [{"range": [0, 1.81], "color": "#7f1d1d"},
                                                      {"range": [1.81, 2.99], "color": "#78350f"},
                                                      {"range": [2.99, 6], "color": "#14532d"}]}))
        st.plotly_chart(style_fig(fig, 250, False))
        st.caption(f"CHS PFD {R.pfd*1e4:.2f} per 10,000 (sector pct {fp(R.p_pfd, 0)}) · Debt/Equity "
                   f"{fnum(R.debt_to_equity)} · Current ratio {fnum(R.current_ratio)} · Interest cover "
                   f"{fnum(R.interest_coverage, 1)}×")

    st.markdown("<div class='section'>Industry peers</div>", unsafe_allow_html=True)
    pe = D[D.industry == R.industry].sort_values("market_cap", ascending=False)
    pe_t = pe[["ticker", "name", "market_cap", "ebit_tev", "roc", "fs_score", "pman", "quality", "side"]].copy()
    pe_t["market_cap"] /= 1e9
    pe_t[["ebit_tev", "roc", "pman", "quality"]] *= 100

    def hl(row):
        return ["background-color: rgba(124,92,255,.25)" if row.ticker == tk else "" for _ in row]

    st.dataframe(pe_t.style.apply(hl, axis=1).format({"market_cap": "{:.1f}", "ebit_tev": "{:.1f}%",
                                                      "roc": "{:.0f}%", "fs_score": "{:.0f}", "pman": "{:.2f}%",
                                                      "quality": "{:.0f}"}, na_rep="—"),
                 hide_index=True, height=min(420, 40 + 35 * len(pe_t)))
    if isinstance(R.summary, str) and R.summary:
        with st.expander("Business description (Yahoo)"):
            st.write(R.summary)

# ===========================================================================
# 6. Head-to-head
# ===========================================================================
H2H = [("EBIT / TEV", "ebit_tev", True, fp), ("FCF / TEV", "fcf_tev", True, fp),
       ("Earnings yield", "earnings_yield", True, fp), ("EV / EBIT", "ev_ebit", False, lambda x: fnum(x, 1)),
       ("ROC", "roc", True, lambda x: fp(x, 0)), ("Long-term ROA", "lt_roa", True, fp),
       ("CFOA", "cfoa", True, fp), ("Gross margin", "gross_margin", True, fp),
       ("Margin stability", "margin_stability", True, lambda x: fnum(x, 1)),
       ("FS score /10", "fs_score", True, lambda x: fnum(x, 0)), ("Piotroski /9", "piotroski", True, lambda x: fnum(x, 0)),
       ("PMAN", "pman", False, lambda x: fp(x, 2)), ("Scaled total accruals", "sta", False, fp),
       ("PFD ×10⁴", "pfd", False, lambda x: fnum(x * 1e4)), ("Altman Z", "altman_z", True, fnum),
       ("Debt / equity", "debt_to_equity", False, fnum), ("Net buyback yield", "net_buyback_yield", True, fp),
       ("Short % float", "short_pct_float", False, fp), ("12-1 momentum", "momentum_12_1", True, fp),
       ("Quality pct", "quality", True, lambda x: fp(x, 0)), ("Value composite", "value_composite", True, lambda x: fp(x, 0))]
H2H_COLORS = [ACCENT, "#22C55E", "#F59E0B", "#38BDF8"]

with tabs[5]:
    st.markdown("<div class='caption'>Pick 2–4 companies. Every metric is scored, the winner of each row is "
                "highlighted, and a scoreboard tallies the wins.</div>", unsafe_allow_html=True)
    default_h = [t for t in list(LONGS.index[:1]) + list(SHORTS.index[:1])]
    sel = st.multiselect("Companies", opts, default=default_h, max_selections=4,
                         format_func=lambda t: LABEL.get(t, t), key="h2h")
    if len(sel) >= 2:
        X = D.loc[sel]
        wins = {t: 0 for t in sel}
        rows = []
        for lab, col, hib, f in H2H:
            vals = X[col]
            best = (vals.idxmax() if hib else vals.idxmin()) if vals.notna().any() else None
            if best is not None:
                wins[best] += 1
            rows.append({"Metric": lab, **{t: f(X.loc[t, col]) for t in sel}, "_best": best})
        sb = st.columns(len(sel))
        for i, t in enumerate(sel):
            kpi(sb[i], f"{t} · {X.loc[t, 'side']}", f"{wins[t]} wins", qv.verdict(X.loc[t])[0])
        a, b = st.columns([1, 1.1])
        with a:
            fig = go.Figure()
            for i, t in enumerate(sel):
                radar(fig, [X.loc[t, c_] for c_ in qv.PILLARS.values()], t, H2H_COLORS[i], fill=True)
            fig.update_traces(opacity=.55)
            st.plotly_chart(polar_layout(fig, 470))
        with b:
            tbl = pd.DataFrame(rows)
            best = tbl.pop("_best")

            def win_style(row):
                return ["background-color: rgba(34,197,94,.28); font-weight:700" if c_ == best[row.name] else ""
                        for c_ in row.index]

            st.dataframe(tbl.style.apply(win_style, axis=1), hide_index=True, height=460)
        a, b = st.columns(2)
        with a:
            st.markdown("<div class='section'>Price race (rebased to 100)</div>", unsafe_allow_html=True)
            np_ = norm_prices(sel)
            fig = go.Figure()
            for i, t in enumerate(sel):
                if t in np_:
                    fig.add_scatter(x=np_.index, y=np_[t], name=t, line=dict(color=H2H_COLORS[i], width=2.5))
            if "^GSPC" in np_:
                fig.add_scatter(x=np_.index, y=np_["^GSPC"], name="S&P 500", line=dict(color="#64748B", dash="dot"))
            st.plotly_chart(style_fig(fig, 360))
        with b:
            st.markdown("<div class='section'>Financial strength signal grid</div>", unsafe_allow_html=True)
            grid = X[qv.FS_SIGNALS].rename(columns=SIG_LABEL)
            fig = px.imshow(grid, color_continuous_scale=[[0, "#7f1d1d"], [1, "#14532d"]], zmin=0, zmax=1,
                            aspect="auto", text_auto=False)
            fig.update_traces(text=np.where(grid.values >= 1, "✓", np.where(grid.isna().values, "–", "✗")),
                              texttemplate="%{text}", textfont=dict(size=18))
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig, 360, False))
        st.markdown("<div class='section'>Margin & return trends</div>", unsafe_allow_html=True)
        HH = HIST[HIST.ticker.isin(sel)].copy()
        HH["EBIT margin"] = HH.ebit / HH.revenue
        HH["ROA"] = HH.net_income / HH.total_assets
        HH["FCF / assets"] = HH.fcf / HH.total_assets
        long_h = HH.melt(id_vars=["ticker", "fiscal_year"], value_vars=["EBIT margin", "ROA", "FCF / assets"])
        fig = px.line(long_h, x="fiscal_year", y="value", color="ticker", facet_col="variable", markers=True,
                      color_discrete_sequence=H2H_COLORS)
        fig.update_yaxes(tickformat=".0%", matches=None)
        fig.for_each_annotation(lambda a_: a_.update(text=a_.text.split("=")[-1]))
        st.plotly_chart(style_fig(fig, 330))
    else:
        st.info("Select at least two companies.")

# ===========================================================================
# 7. Backtest
# ===========================================================================
STRAT_COLORS = {"QV long": LONG_C, "QV short": SHORT_C, "Long-short": ACCENT, "Magic Formula": "#F59E0B",
                "Value only": "#38BDF8", "Quality only": "#EC4899", "Universe (EW)": "#94A3B8",
                "S&P 500": "#E2E8F0"}
UKW = dict(qv_excl=qv_excl, sectors=tuple(secs), cap_lo=cap_lo * 1e9, cap_hi=cap_hi * 1e9,
           min_years=max(2, min_years - 1), fp_weight=fp_w / 100, sector_neutral=neutral)
MODEL = dict(value_metric=qv.VALUE_METRICS[v_metric], excl_pman=ex_pman / 100, excl_accrual=ex_acc / 100,
             excl_pfd=ex_pfd / 100, value_cut=v_cut / 100, min_fs=min_fs, signal_tilt=tilt / 100,
             n_long=n_long, n_short=n_short, short_weights=sw)


@st.cache_resource(max_entries=12)
def _score_cache(ukey):
    return {}


@st.cache_data(show_spinner="Running point-in-time backtest …", max_entries=24)
def cached_backtest(ukw_items, model_items, rebalance, weighting, cost_bps, start):
    ukw, model = dict(ukw_items), dict(model_items)
    model["short_weights"] = dict(model["short_weights"])
    return qbt.run_backtest(PANEL, ADJ, ADJ["^GSPC"], ukw, model, rebalance=rebalance, weighting=weighting,
                            cost_bps=cost_bps, start=start, scored_cache=_score_cache(ukw_items))


def _items(d):
    return tuple(sorted((k, tuple(sorted(v.items())) if isinstance(v, dict) else v) for k, v in d.items()))


with tabs[6]:
    if PANEL is None:
        st.info("The backtest needs `panel.parquet` and `prices_hist.parquet`. Re-run **QV_Builder.ipynb** "
                "(the new version builds them automatically) and push the `data/` folder.")
    else:
        st.markdown("<div class='caption'>Point-in-time test of the model in the sidebar: at each rebalance the "
                    f"screen only sees statements filed ≥{META.get('lag_days', 90)} days earlier and prices up to "
                    "that day, then holds the books until the next rebalance (weekly, dividend-adjusted).</div>",
                    unsafe_allow_html=True)
        all_dates = sorted(pd.to_datetime(PANEL["date"].unique()))
        c = st.columns([1, 1, 1, 1, 1.3])
        reb = c[0].selectbox("Rebalance", ["Monthly", "Quarterly", "Semi-annual", "Annual"], index=1)
        wtg = c[1].selectbox("Position weights", ["Equal", "Market cap"])
        cost = c[2].slider("Trading cost (bps/side)", 0, 100, 10, 5)
        rf_bt = c[3].number_input("Risk-free rate %", 0.0, 10.0, 4.2, 0.1) / 100
        start = c[4].select_slider("Start", options=all_dates, value=all_dates[0],
                                   format_func=lambda x: x.strftime("%b %Y"))
        res = cached_backtest(_items(UKW), _items(MODEL), {"Monthly": "M", "Quarterly": "Q",
                                                            "Semi-annual": "S", "Annual": "A"}[reb],
                              wtg, cost, start)
        if not res or res["returns"].empty:
            st.warning("Not enough history for these settings — move the start date earlier or rebalance more often.")
        else:
            R = res["returns"]
            mk = R["S&P 500"]
            stats = pd.DataFrame({k: qbt.perf_stats(R[k], mk, rf_bt) for k in R}).T.astype(float)
            L = stats.loc["QV long"] if "QV long" in stats.index else pd.Series(dtype=float)
            k = st.columns(7)
            kpi(k[0], "QV long CAGR", fp(L.get("CAGR")), f"S&P {fp(stats.loc['S&P 500', 'CAGR'])}")
            kpi(k[1], "Sharpe", fnum(L.get("Sharpe")), f"S&P {fnum(stats.loc['S&P 500', 'Sharpe'])}")
            kpi(k[2], "Max drawdown", fp(L.get("Max drawdown")), f"S&P {fp(stats.loc['S&P 500', 'Max drawdown'])}")
            kpi(k[3], "CAPM alpha", fp(L.get("Alpha (ann.)")), f"t-stat {fnum(L.get('Alpha t-stat'))}")
            kpi(k[4], "Beta", fnum(L.get("Beta")), f"R² {fnum(L.get('R²'))}")
            kpi(k[5], "Long-short CAGR", fp(stats.loc["Long-short", "CAGR"]) if "Long-short" in stats.index else "—",
                f"vol {fp(stats.loc['Long-short', 'Volatility']) if 'Long-short' in stats.index else '—'}")
            kpi(k[6], "Avg turnover", fp(res["turnover"].get("QV long"), 0), f"per {reb.lower()} rebalance")

            show = st.multiselect("Strategies", list(R.columns), default=[s for s in ["QV long", "QV short", "Long-short",
                                  "Magic Formula", "Value only", "S&P 500"] if s in R.columns])
            a, b = st.columns([1.6, 1])
            with a:
                st.markdown("<div class='section'>Growth of $10,000</div>", unsafe_allow_html=True)
                logy = st.toggle("Log scale", value=False)
                eq = 10_000 * (1 + R[show].fillna(0)).cumprod()
                fig = go.Figure()
                for s in show:
                    fig.add_scatter(x=eq.index, y=eq[s], name=s, line=dict(color=STRAT_COLORS.get(s), width=3 if s in ("QV long", "Long-short") else 1.8,
                                                                          dash="dot" if s == "S&P 500" else None))
                for d0 in res["dates"]:
                    if d0 >= eq.index[0]:
                        fig.add_vline(x=d0, line_width=0.5, line_color="#334155")
                if logy:
                    fig.update_yaxes(type="log")
                fig.update_yaxes(tickprefix="$", tickformat=",.0f")
                st.plotly_chart(style_fig(fig, 430))
            with b:
                st.markdown("<div class='section'>Drawdowns</div>", unsafe_allow_html=True)
                fig = go.Figure()
                for s in show:
                    dd = qbt.drawdowns(R[s])
                    fig.add_scatter(x=dd.index, y=dd, name=s, line=dict(color=STRAT_COLORS.get(s), width=1.6),
                                    fill="tozeroy" if s == "QV long" else None)
                fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(style_fig(fig, 470, False))

            st.markdown("<div class='section'>Ch 11 replication — strategy scorecard</div>", unsafe_allow_html=True)
            pct_cols = ["Total return", "CAGR", "Volatility", "Max drawdown", "Alpha (ann.)", "Months beating S&P"]
            tbl = stats.copy()
            tbl["Turnover"] = [res["turnover"].get(i, np.nan) for i in tbl.index]
            fmt = {c_: "{:.1%}" for c_ in pct_cols + ["Turnover"]}
            fmt.update({c_: "{:.2f}" for c_ in ["Sharpe", "Sortino", "Calmar", "Alpha t-stat", "Beta", "R²", "Info ratio"]})
            st.dataframe(tbl.style.format(fmt, na_rep="—")
                         .background_gradient(subset=["CAGR", "Sharpe"], cmap="RdYlGn"), height=330)

            a, b = st.columns(2)
            with a:
                st.markdown("<div class='section'>CAPM regression (weekly excess returns)</div>", unsafe_allow_html=True)
                strat = st.selectbox("Strategy", [s for s in R.columns if s != "S&P 500"], key="capm_s")
                rfw = (1 + rf_bt) ** (1 / 52) - 1
                xy = pd.DataFrame({"x": mk - rfw, "y": R[strat] - rfw}).dropna()
                fig = px.scatter(xy, x="x", y="y", opacity=.65, labels={"x": "S&P 500 excess", "y": f"{strat} excess"})
                fig.update_traces(marker=dict(color=STRAT_COLORS.get(strat, ACCENT), size=7))
                if len(xy) > 5:
                    bb, aa = np.polyfit(xy.x, xy.y, 1)
                    xs = np.linspace(xy.x.min(), xy.x.max(), 20)
                    fig.add_scatter(x=xs, y=aa + bb * xs, mode="lines", line=dict(color="#F59E0B", width=3),
                                    name=f"β = {bb:.2f}, α = {aa * 52:.1%}/yr")
                fig.update_xaxes(tickformat=".0%")
                fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(style_fig(fig, 400))
            with b:
                st.markdown("<div class='section'>Rolling 26-week return vs S&P 500</div>", unsafe_allow_html=True)
                roll = ((1 + R).rolling(26).apply(np.prod, raw=True) - 1)
                fig = go.Figure()
                for s in [x for x in ["QV long", "Long-short", "Magic Formula"] if x in R]:
                    fig.add_scatter(x=roll.index, y=roll[s] - roll["S&P 500"], name=s,
                                    line=dict(color=STRAT_COLORS[s], width=2.2))
                fig.add_hline(y=0, line_color="#64748B")
                fig.update_yaxes(tickformat=".0%", title="Excess return")
                st.plotly_chart(style_fig(fig, 400))

            a, b = st.columns([1.3, 1])
            with a:
                st.markdown("<div class='section'>Monthly returns</div>", unsafe_allow_html=True)
                ms = st.selectbox("Strategy", list(R.columns), key="mt_s")
                mt = qbt.monthly_table(R[ms])
                fig = px.imshow(mt * 100, text_auto=".1f", aspect="auto", color_continuous_scale="RdYlGn",
                                zmin=-15, zmax=15, labels=dict(color="%"))
                fig.update_yaxes(type="category")
                st.plotly_chart(style_fig(fig, 60 + 60 * len(mt), False))
            with b:
                st.markdown("<div class='section'>Weekly return distribution</div>", unsafe_allow_html=True)
                fig = go.Figure()
                for s in [x for x in ["QV long", "S&P 500"] if x in R]:
                    fig.add_histogram(x=R[s], name=s, opacity=.65, nbinsx=40, marker_color=STRAT_COLORS[s])
                fig.update_layout(barmode="overlay")
                fig.update_xaxes(tickformat=".0%")
                st.plotly_chart(style_fig(fig, max(260, 60 + 60 * len(mt))))

            a, b = st.columns([1, 1.4])
            with a:
                st.markdown("<div class='section'>Where the long book's return came from</div>", unsafe_allow_html=True)
                at = res["attribution"]
                if len(at):
                    agg = at.groupby("sector")["contrib"].sum().sort_values()
                    fig = go.Figure(go.Bar(x=agg.values, y=agg.index, orientation="h",
                                           marker_color=np.where(agg.values >= 0, LONG_C, SHORT_C),
                                           text=[fp(v) for v in agg.values], textposition="outside"))
                    span = max(abs(agg.max()), abs(agg.min()), 1e-6)
                    fig.update_xaxes(tickformat=".0%", title="Sum of period contributions",
                                     range=[min(0, agg.min()) - 0.25 * span, max(0, agg.max()) + 0.3 * span])
                    st.plotly_chart(style_fig(fig, 380, False))
            with b:
                st.markdown("<div class='section'>Holdings explorer</div>", unsafe_allow_html=True)
                lg = res["log"]
                if len(lg):
                    pick_d = st.selectbox("Formation date", sorted(lg["formed"].unique(), reverse=True),
                                          format_func=lambda x: x.strftime("%d %b %Y"))
                    sub = lg[lg.formed == pick_d].copy()
                    held = sub["held_to"].iloc[0]
                    l_, s_ = sub[sub.book == "QV long"], sub[sub.book == "QV short"]
                    st.caption(f"Held to {held:%d %b %Y} · long avg {fp(l_['return'].mean())} · "
                               f"short avg {fp(s_['return'].mean())} · hit rate {fp((l_['return'] > 0).mean(), 0)}")
                    sub["return"] *= 100
                    sub["ebit_tev"] *= 100
                    sub["quality"] *= 100
                    st.dataframe(sub[["book", "ticker", "name", "sector", "return", "ebit_tev", "quality", "fs_score"]]
                                 .sort_values(["book", "return"], ascending=[True, False]),
                                 column_config={"return": st.column_config.NumberColumn("Period return %", format="%.1f"),
                                                "ebit_tev": st.column_config.NumberColumn("EBIT/TEV %", format="%.1f"),
                                                "quality": st.column_config.ProgressColumn("Quality", min_value=0, max_value=100, format="%.0f"),
                                                "fs_score": st.column_config.NumberColumn("FS", format="%d")},
                                 hide_index=True, height=330)

            st.markdown("<div class='section'>Parameter sensitivity (QV long book)</div>", unsafe_allow_html=True)
            c = st.columns([1, 1, 1, 1])
            y_param = c[0].selectbox("Rows", ["Exclusion % (PMAN, accruals, PFD)", "Minimum FS score", "Number of longs"])
            met = c[1].selectbox("Metric", ["CAGR", "Sharpe", "Alpha (ann.)", "Max drawdown"])
            sreb = c[2].selectbox("Grid rebalance", ["Quarterly", "Semi-annual", "Annual"])
            go_ = c[3].button("▶ Run sensitivity grid", type="primary")
            if go_:
                ymap = {"Exclusion % (PMAN, accruals, PFD)": ("exclusions", [0.0, 0.05, 0.10, 0.20]),
                        "Minimum FS score": ("min_fs", [0, 4, 6, 8]),
                        "Number of longs": ("n_long", [10, 25, 40, 60])}
                yn, yv = ymap[y_param]
                xv = [0.05, 0.10, 0.20, 0.30, 0.50]
                with st.spinner("Re-running the backtest for every grid cell …"):
                    grid = qbt.sensitivity(PANEL, ADJ, ADJ["^GSPC"], UKW, MODEL, "value_cut", xv, yn, yv, metric=met,
                                           rebalance={"Quarterly": "Q", "Semi-annual": "S", "Annual": "A"}[sreb],
                                           scored_cache=_score_cache(_items(UKW)), rf=rf_bt)
                st.session_state["sens"] = (grid, y_param, met)
            if "sens" in st.session_state:
                grid, yl, met_ = st.session_state["sens"]
                is_pct = met_ != "Sharpe"
                fig = go.Figure(go.Heatmap(
                    z=grid.values.astype(float), x=[f"cheapest {int(x * 100)}%" for x in grid.columns],
                    y=[str(y if not isinstance(y, float) else f"{y:.0%}") for y in grid.index],
                    text=[[fp(v) if is_pct else fnum(v) for v in row] for row in grid.values.astype(float)],
                    texttemplate="%{text}", colorscale="RdYlGn", showscale=False))
                fig.update_yaxes(title=yl)
                fig.update_xaxes(title="Value cutoff")
                st.plotly_chart(style_fig(fig, 340, False))

            with st.expander("⚠️ Read before trusting these numbers"):
                st.markdown(f"""
- **Short history:** Yahoo keeps ~4 fiscal years of statements and the screen needs two, so the test covers
  {R.index[0]:%b %Y} – {R.index[-1]:%b %Y}. The book's tests span decades — treat this as a sanity check, not proof.
- **Survivorship bias:** the universe is *today's* NYSE list, so companies that were delisted or acquired are missing.
  This flatters every long strategy.
- **Signals:** insider and short-interest data aren't available historically, so the signal tilt only uses buybacks here.
- **Costs:** {cost} bps per side × turnover is subtracted at each rebalance; shorts ignore borrow fees.
- **Long-short** = weekly long return minus short return (dollar-neutral approximation).
""")

# ===========================================================================
# 8. Portfolio builder
# ===========================================================================
with tabs[7]:
    if ADJ is None:
        st.info("The portfolio builder needs `prices_hist.parquet` — re-run **QV_Builder.ipynb** and push `data/`.")
    else:
        mode = st.radio("Build from", ["QV long book", "QV long + short book", "Custom picks"], horizontal=True)
        if mode == "Custom picks":
            picks = st.multiselect("Holdings (up to 60)", opts, default=list(LONGS.index[:12]), max_selections=60,
                                   format_func=lambda t: LABEL.get(t, t), key="pf_pick")
            long_t, short_t = picks, []
        elif mode == "QV long book":
            long_t, short_t = list(LONGS.index), []
        else:
            long_t, short_t = list(LONGS.index), list(SHORTS.index)

        with st.expander("⚙️ Optimizer settings", expanded=True):
            c = st.columns(4)
            scheme = c[0].selectbox("Weighting", qpf.SCHEMES, index=5)
            er_m = c[1].selectbox("Expected returns", ["CAPM", "CAPM + QV alpha", "Historical mean"])
            rf_p = c[2].number_input("Risk-free rate %", 0.0, 10.0, 4.2, 0.1, key="pf_rf") / 100
            mrp = c[3].number_input("Market risk premium %", 0.0, 12.0, 5.5, 0.1) / 100
            c = st.columns(4)
            qa = c[0].slider("QV alpha (top vs bottom score) %", 0.0, 8.0, 3.0, 0.5,
                             disabled=er_m != "CAPM + QV alpha") / 100
            look = c[1].select_slider("Covariance lookback (years)", [1, 2, 3, 5], 3)
            shrink = c[2].slider("Covariance shrinkage", 0.0, 1.0, 0.2, 0.05)
            amount = c[3].number_input("Investment ($)", 1_000, 100_000_000, 100_000, 1_000)
            c = st.columns(4)
            max_w = c[0].slider("Max weight per stock %", 2, 50, 10) / 100
            min_w = c[1].slider("Min weight per stock %", 0.0, 5.0, 0.0, 0.5) / 100
            sec_cap = c[2].slider("Max per sector %", 10, 100, 35, 5) / 100
            if short_t:
                lx = c[3].slider("Long exposure %", 50, 200, 130, 10) / 100
                sx = st.slider("Short exposure %", 0, 150, 30, 10) / 100
            else:
                lx, sx = 1.0, 0.0

        if len(long_t) < 2:
            st.info("Pick at least two holdings.")
        else:
            mkt_w = ADJ["^GSPC"].resample("W-FRI").last().pct_change()
            Rl = qpf.weekly_returns(ADJ, long_t, look)
            mr = mkt_w.reindex(Rl.index).fillna(0)
            dropped = sorted(set(long_t) - set(Rl.columns))
            cov_l = qpf.covariance(Rl, shrink)
            mu_l = qpf.expected_returns(er_m, Rl, mr, rf_p, mrp, D["long_score"], qa)
            sec_l = D["sector"].reindex(cov_l.index)
            wl = qpf.weights(scheme, mu_l, cov_l, rf_p, D["market_cap"], D["long_score"], max_w, min_w, sec_l, sec_cap)
            W = wl * lx
            if short_t:
                Rs = qpf.weekly_returns(ADJ, short_t, look)
                cov_s = qpf.covariance(Rs, shrink)
                s_scheme = scheme if scheme in ("Equal weight", "Market cap", "Inverse volatility", "Risk parity",
                                                "Minimum variance") else "Inverse volatility"
                if scheme == "QV score weighted":
                    s_scheme = scheme
                mu_s = qpf.expected_returns("CAPM", Rs, mkt_w.reindex(Rs.index).fillna(0), rf_p, mrp)
                ws = qpf.weights(s_scheme, mu_s, cov_s, rf_p, D["market_cap"], D["short_score"], max_w, min_w,
                                 D["sector"].reindex(cov_s.index), 1.0)
                W = pd.concat([W, -ws * sx]).groupby(level=0).sum()
            Rall = qpf.weekly_returns(ADJ, list(W.index), look)
            W = W.reindex(Rall.columns).fillna(0)
            cov = qpf.covariance(Rall, shrink)
            mra = mkt_w.reindex(Rall.index).fillna(0)
            mu = qpf.expected_returns(er_m, Rall, mra, rf_p, mrp, D["long_score"], qa)
            beta = qpf.betas(Rall, mra)
            ps = qpf.port_stats(W, mu, cov, rf_p, beta)
            fan, risk = qpf.monte_carlo(W, mu, cov, amount)
            if dropped:
                st.caption(f"Not enough price history for: {', '.join(dropped)} (left out).")

            k = st.columns(7)
            kpi(k[0], "Expected return", fp(ps["Expected return"]), er_m)
            kpi(k[1], "Volatility", fp(ps["Volatility"]), f"{look}y weekly, shrink {shrink:.0%}")
            kpi(k[2], "Sharpe", fnum(ps["Sharpe"]), f"rf {rf_p:.1%}")
            kpi(k[3], "Beta", fnum(ps["Beta"]), f"net exposure {fp(lx - sx, 0)}")
            kpi(k[4], "Holdings", f"{ps['Holdings']}", f"effective N {fnum(ps['Effective N'], 1)}")
            kpi(k[5], "1-yr VaR 95%", fp(risk["VaR 95%"]), f"CVaR {fp(risk['CVaR 95%'])}")
            kpi(k[6], "P(loss) 1 yr", fp(risk["P(loss)"], 0), f"median ${risk['Median 1y value']:,.0f}")

            a, b = st.columns([1, 1.25])
            with a:
                st.markdown("<div class='section'>Allocation</div>", unsafe_allow_html=True)
                sb = pd.DataFrame({"ticker": W.index, "w": W.values,
                                   "sector": D["sector"].reindex(W.index).fillna("Other").values})
                sb["side"] = np.where(sb.w >= 0, "Long", "Short")
                sb["abs"] = sb.w.abs()
                fig = px.sunburst(sb[sb["abs"] > 1e-4], path=["side", "sector", "ticker"], values="abs",
                                  color="sector", color_discrete_sequence=px.colors.qualitative.Bold)
                fig.update_traces(insidetextorientation="radial")
                st.plotly_chart(style_fig(fig, 430, False))
            with b:
                st.markdown("<div class='section'>Efficient frontier (long side)</div>", unsafe_allow_html=True)
                cloud = qpf.random_portfolios(mu_l, cov_l)
                fr = qpf.frontier(mu_l, cov_l, max_w, min_w, sectors=sec_l, sector_cap=sec_cap)
                fig = go.Figure()
                fig.add_scatter(x=cloud.vol, y=cloud.ret, mode="markers", name="Random portfolios",
                                marker=dict(size=4, color=(cloud.ret - rf_p) / cloud.vol, colorscale="Viridis",
                                            opacity=.45, showscale=False))
                fig.add_scatter(x=fr.vol, y=fr.ret, mode="lines", name="Efficient frontier",
                                line=dict(color="#F59E0B", width=3))
                bl = qpf.betas(Rl, mr)
                comp = []
                for sc in qpf.SCHEMES:
                    try:
                        w_ = qpf.weights(sc, mu_l, cov_l, rf_p, D["market_cap"], D["long_score"], max_w, min_w,
                                         sec_l, sec_cap)
                        st_ = qpf.port_stats(w_, mu_l, cov_l, rf_p, bl)
                        comp.append({"Scheme": sc, **st_})
                    except Exception:  # noqa: BLE001
                        pass
                comp = pd.DataFrame(comp)
                sym = ["circle", "square", "diamond", "cross", "triangle-up", "star", "hexagon"]
                pal = px.colors.qualitative.Pastel
                for j, row_ in comp.reset_index(drop=True).iterrows():
                    fig.add_scatter(x=[row_["Volatility"]], y=[row_["Expected return"]], mode="markers",
                                    name=row_["Scheme"], marker=dict(size=13 if row_["Scheme"] != scheme else 20,
                                                                     symbol=sym[j % 7], color=pal[j % len(pal)],
                                                                     line=dict(width=2 if row_["Scheme"] == scheme else 0,
                                                                               color="#fff")))
                if len(comp):
                    tang = comp.loc[comp["Sharpe"].idxmax()]
                    xs = np.linspace(0, cloud.vol.max(), 10)
                    fig.add_scatter(x=xs, y=rf_p + tang["Sharpe"] * xs, mode="lines", name="Capital market line",
                                    line=dict(color="#22C55E", dash="dash"))
                fig.update_xaxes(tickformat=".0%", title="Volatility")
                fig.update_yaxes(tickformat=".0%", title="Expected return")
                st.plotly_chart(style_fig(fig, 430))

            st.markdown("<div class='section'>Holdings, risk & order ticket</div>", unsafe_allow_html=True)
            last_px = PRICES.ffill().iloc[-1] if len(PRICES) else ADJ.ffill().iloc[-1]
            alloc = qpf.allocate(W, last_px, amount)
            rc = qpf.risk_contrib(W, cov)
            ht = alloc.join(pd.DataFrame({"risk_contrib": rc, "exp_return": mu, "beta": beta}))
            ht = ht.join(D[["name", "sector", "ebit_tev", "fs_score", "quality", "pman"]], how="left")
            ht = ht.sort_values("weight", ascending=False).reset_index().rename(columns={"index": "ticker"})
            for c_ in ["weight", "risk_contrib", "exp_return", "ebit_tev", "quality", "pman"]:
                ht[c_] = ht[c_] * 100
            st.dataframe(ht[["ticker", "name", "sector", "weight", "risk_contrib", "exp_return", "beta", "price",
                             "shares", "actual $", "ebit_tev", "fs_score", "quality", "pman"]],
                         column_config={"weight": st.column_config.NumberColumn("Weight %", format="%.1f"),
                                        "risk_contrib": st.column_config.NumberColumn("Risk contrib %", format="%.1f"),
                                        "exp_return": st.column_config.NumberColumn("E[R] %", format="%.1f"),
                                        "beta": st.column_config.NumberColumn("β", format="%.2f"),
                                        "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                                        "shares": st.column_config.NumberColumn("Shares", format="%d"),
                                        "actual $": st.column_config.NumberColumn("Position $", format="$%,.0f"),
                                        "ebit_tev": st.column_config.NumberColumn("EBIT/TEV %", format="%.1f"),
                                        "fs_score": st.column_config.NumberColumn("FS", format="%d"),
                                        "quality": st.column_config.ProgressColumn("Quality", min_value=0, max_value=100, format="%.0f"),
                                        "pman": st.column_config.NumberColumn("PMAN %", format="%.2f")},
                         hide_index=True, height=380)
            invested = alloc["actual $"].clip(lower=0).sum()
            st.caption(f"Long positions ${invested:,.0f} · short positions ${abs(alloc['actual $'].clip(upper=0).sum()):,.0f} · "
                       f"uninvested cash from whole-share rounding ${amount * lx - invested:,.0f}")
            st.download_button("⬇️ Download order ticket (CSV)", ht.to_csv(index=False), "qv_portfolio.csv", "text/csv")

            a, b = st.columns(2)
            with a:
                st.markdown("<div class='section'>Weight vs risk contribution</div>", unsafe_allow_html=True)
                top = ht.head(25)
                fig = go.Figure()
                fig.add_bar(x=top.ticker, y=top.weight, name="Weight %", marker_color=ACCENT)
                fig.add_bar(x=top.ticker, y=top.risk_contrib, name="Risk contribution %", marker_color="#F59E0B")
                st.plotly_chart(style_fig(fig, 360))
            with b:
                st.markdown("<div class='section'>Correlation matrix</div>", unsafe_allow_html=True)
                cm = Rall[[t for t in ht.ticker[:25] if t in Rall]].corr()
                fig = px.imshow(cm, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
                st.plotly_chart(style_fig(fig, 360, False))

            a, b = st.columns(2)
            with a:
                st.markdown("<div class='section'>Monte Carlo: next 12 months</div>", unsafe_allow_html=True)
                fig = go.Figure()
                fig.add_scatter(x=fan.index, y=fan.p95, line=dict(width=0), showlegend=False)
                fig.add_scatter(x=fan.index, y=fan.p5, fill="tonexty", fillcolor="rgba(124,92,255,.15)",
                                line=dict(width=0), name="5–95%")
                fig.add_scatter(x=fan.index, y=fan.p75, line=dict(width=0), showlegend=False)
                fig.add_scatter(x=fan.index, y=fan.p25, fill="tonexty", fillcolor="rgba(124,92,255,.35)",
                                line=dict(width=0), name="25–75%")
                fig.add_scatter(x=fan.index, y=fan.p50, line=dict(color=ACCENT, width=3), name="Median")
                fig.add_hline(y=amount, line_dash="dot", line_color="#94a3b8")
                fig.update_xaxes(title="Weeks")
                fig.update_yaxes(tickprefix="$", tickformat=",.0f")
                st.plotly_chart(style_fig(fig, 360))
            with b:
                st.markdown("<div class='section'>These weights over the lookback (in-sample)</div>",
                            unsafe_allow_html=True)
                hb = qpf.backtest_weights(W, Rall, mra) * amount
                fig = go.Figure()
                fig.add_scatter(x=hb.index, y=hb["Portfolio"], name="Portfolio", line=dict(color=ACCENT, width=3))
                fig.add_scatter(x=hb.index, y=hb["S&P 500"], name="S&P 500", line=dict(color="#94A3B8", dash="dot"))
                fig.update_yaxes(tickprefix="$", tickformat=",.0f")
                st.plotly_chart(style_fig(fig, 360))
                st.caption("In-sample: today's picks and weights applied to past prices. Use the Backtest tab for an "
                           "honest out-of-sample test.")

            st.markdown("<div class='section'>Compare weighting schemes (long side)</div>", unsafe_allow_html=True)
            if len(comp):
                st.dataframe(comp.style.format({"Expected return": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}",
                                                "Beta": "{:.2f}", "Largest weight": "{:.1%}", "Effective N": "{:.1f}"})
                             .highlight_max(subset=["Sharpe"], color="rgba(34,197,94,.35)")
                             .highlight_min(subset=["Volatility"], color="rgba(56,189,248,.35)"), hide_index=True)

            prof = pd.DataFrame({
                "Metric": ["EBIT / TEV", "ROC", "FS score", "PMAN", "Quality pct", "Value pct"],
                "Portfolio (long side, weighted)": [
                    fp((wl * D["ebit_tev"].reindex(wl.index)).sum()), fp((wl * D["roc"].reindex(wl.index)).sum(), 0),
                    fnum((wl * D["fs_score"].reindex(wl.index)).sum(), 1), fp((wl * D["pman"].reindex(wl.index)).sum(), 2),
                    fp((wl * D["quality"].reindex(wl.index)).sum(), 0),
                    fp((wl * D["value_composite"].reindex(wl.index)).sum(), 0)],
                "Universe median": [fp(D.ebit_tev.median()), fp(D.roc.median(), 0), fnum(D.fs_score.median(), 1),
                                    fp(D.pman.median(), 2), "50%", "50%"]})
            st.markdown("<div class='section'>QV profile of the portfolio</div>", unsafe_allow_html=True)
            st.dataframe(prof, hide_index=True)

# ===========================================================================
# 9. Methodology
# ===========================================================================
with tabs[8]:
    st.markdown("<div class='section'>How every chapter is used</div>", unsafe_allow_html=True)
    meth = pd.DataFrame([
        ("1 & 11", "Magic Formula", "rank(EBIT/TEV) + rank(ROC); ROC = EBIT ÷ (net working capital + net PPE)",
         "Benchmark book; Ch 11 comparison"),
        ("2–3", "Beneish M-score → PMAN",
         "M = −4.84 + .920·DSRI + .528·GMI + .404·AQI + .892·SGI + .115·DEPI − .172·SGAI + 4.679·TATA − .327·LVGI; PMAN = Φ(M)",
         "Exclude top X%"),
        ("3", "STA, SNOA → COMBOACCRUAL",
         "STA = (ΔCA − ΔCash − (ΔCL − ΔSTD − ΔTP) − Dep) ÷ TA; SNOA = (operating assets − operating liabilities) ÷ TA; "
         "COMBOACCRUAL = avg pct(STA, SNOA)", "Exclude top X%"),
        ("4", "PFD (Campbell-Hilscher-Szilagyi)",
         "LPFD = −20.12·NIMTAAVG + 1.60·TLMTA − 7.88·EXRETAVG + 1.55·SIGMA − .005·RSIZE − 2.27·CASHMTA + .070·MB − .09·PRICE − 8.87; PFD = 1/(1+e^−LPFD)",
         "Exclude top X%; Altman Z & Z'' shown for reference"),
        ("5", "Franchise power",
         "Geometric-avg ROA & ROC, CFOA = Σ FCF ÷ TA, MM = max(pct margin growth, pct margin stability); P_FP = pct(avg)",
         "Quality (weight slider)"),
        ("6", "Financial strength (FS)",
         "10 binary signals: ROA, FCFTA, ACCRUAL, LEVER, LIQUID, NEQISS, ΔROA, ΔFCFTA, ΔMARGIN, ΔTURN (+ Piotroski 9)",
         "Quality; optional minimum"),
        ("7–8", "Price ratios", "EBIT/TEV, EBITDA/TEV, FCF/TEV, GP/TEV, E/M, B/M, normalized EBIT/TEV, composite",
         "Buy the cheapest X%"),
        ("9", "Signals", "Net buyback yield, insider net purchases (6m), short interest % float", "Optional tilt"),
        ("Backtest", "Point-in-time simulation",
         "At each rebalance: statements filed ≥90 days earlier, prices up to that date → rebuild every metric → form books → hold",
         "Backtest tab; Ch 11-style comparison vs Magic Formula, value-only, quality-only"),
        ("Portfolio", "CAPM & mean-variance",
         "E[R] = rf + β·MRP (± QV alpha); Σ = shrunk weekly covariance; equal / cap / inverse-vol / risk parity / min-var / max-Sharpe / score",
         "Portfolio builder tab"),
        ("10–11", "Quantitative Value model",
         "Screen out manipulation/accruals/distress → cheapest decile → rank by quality = w·P_FP + (1−w)·P_FS",
         "Long book; short book = mirror image"),
    ], columns=["Chapter", "Concept", "Formula as implemented", "Used for"])
    st.dataframe(meth, hide_index=True, height=420,
                 column_config={"Formula as implemented": st.column_config.TextColumn(width="large")})
    st.markdown("""
**Data notes**
- All fundamentals and prices come from **Yahoo Finance** (yfinance). Yahoo provides ~4 years of annual
  statements, so the "8-year" franchise-power measures use every year available (usually 4).
- PFD uses annual net income ÷ 4 as the quarterly NIMTA proxy and ~14 months of daily prices.
- Financials, utilities and REITs are excluded by default, as in the book; you can switch that off,
  but their accounting ratios are not meaningful.
- The short book is this app's mirror-image extension of the QV logic (expensive + low quality +
  red flags). It is a screen, not investment advice.
""")
