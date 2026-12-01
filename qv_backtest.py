"""
qv_backtest.py
--------------
Point-in-time backtesting for the Quantitative Value model.

How it avoids look-ahead bias
  * At each formation date t, a company only "knows" annual statements whose
    fiscal year ended at least `lag_days` before t (default 90 days, roughly
    when a 10-K is filed).
  * Market cap, TEV, momentum and distress inputs use prices up to t only.
  * Portfolios are formed at t and held until the next rebalance using
    dividend-adjusted weekly prices.

Known limits (shown in the app)
  * Survivorship bias: the universe is today's NYSE list.
  * Yahoo keeps ~4 fiscal years of statements, so tests start ~2 years back.
  * Insider and short-interest signals are not available historically.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import qv_engine as qv

PANEL_COLS = [
    "market_cap", "tev", "ebit_tev", "ebitda_tev", "fcf_tev", "gp_tev", "earnings_yield",
    "book_to_market", "norm_ebit_tev", "roc", "roa", "gross_margin", "sta", "snoa", "m_score",
    "pman", "pfd", "altman_z", "lt_roa", "lt_roc", "cfoa", "margin_growth", "margin_stability",
    "fs_score", "piotroski", "net_buyback_yield", "share_change", "insider_net_pct",
    "short_pct_float", "momentum_12_1", "years_of_data",
]


# ---------------------------------------------------------------------------
# 1. Panel build (run in Colab by data_builder.py)
# ---------------------------------------------------------------------------
def build_panel(history: pd.DataFrame, universe: pd.DataFrame, close: pd.DataFrame,
                adj: pd.DataFrame, market: pd.Series | None, lag_days: int = 90,
                min_cap: float = 2e9, freq: str = "MS", verbose: bool = True) -> pd.DataFrame:
    """Rebuild every company's QV metrics at each month start using only the
    data that would have been available then."""
    hist = {}
    for tk, g in history.groupby("ticker"):
        g = g.sort_values("fiscal_year").copy()
        g.index = g["fiscal_year"].astype(str)
        g["_fy_end"] = [pd.Period(x, "M").end_time.normalize() for x in g.index]
        hist[tk] = g.drop(columns=["ticker", "fiscal_year"])
    uni = universe.set_index("ticker")
    close = close.sort_index()
    adj = adj.sort_index()

    first_fy = min(g["_fy_end"].iloc[1] for g in hist.values() if len(g) >= 2)
    start = max(first_fy + pd.Timedelta(days=lag_days), close.index[0] + pd.Timedelta(days=200))
    months = pd.date_range(start.normalize(), close.index[-1], freq=freq)
    trade_dates = sorted({close.index[close.index.searchsorted(m)] for m in months
                          if close.index.searchsorted(m) < len(close.index)})
    rows = []
    for i, t in enumerate(trade_dates):
        mwin = market.loc[t - pd.Timedelta(days=420):t] if market is not None else None
        for tk, g in hist.items():
            if tk not in close.columns or tk not in uni.index:
                continue
            h_t = g[g["_fy_end"] + pd.Timedelta(days=lag_days) <= t]
            if len(h_t) < 2:
                continue
            c_hist = close[tk].loc[:t].dropna()
            if c_hist.empty or (t - c_hist.index[-1]).days > 21:
                continue
            price_t = float(c_hist.iloc[-1])
            c_now = close[tk].dropna()
            mcap_now = uni.at[tk, "market_cap"]
            ratio = (h_t["shares"].iloc[-1] / g["shares"].iloc[-1]) if "shares" in g else np.nan
            if not np.isfinite(ratio) or not (0.5 <= ratio <= 2.0):
                ratio = 1.0
            mcap_t = float(mcap_now * price_t / float(c_now.iloc[-1]) * ratio)
            if mcap_t < min_cap:
                continue
            info = {"marketCap": mcap_t, "currentPrice": price_t}
            pwin = adj[tk].loc[t - pd.Timedelta(days=420):t] if tk in adj else None
            m = qv.company_metrics(h_t.drop(columns="_fy_end"), info, pwin, mwin, None)
            rec = {k: m.get(k, np.nan) for k in PANEL_COLS}
            rec.update(date=t, ticker=tk, sector=uni.at[tk, "sector"], industry=uni.at[tk, "industry"],
                       name=uni.at[tk, "name"])
            rows.append(rec)
        if verbose:
            print(f"  panel {i + 1}/{len(trade_dates)}  {t.date()}")
    panel = pd.DataFrame(rows)
    for c in PANEL_COLS:
        panel[c] = pd.to_numeric(panel[c], errors="coerce").astype("float32")
    return panel


# ---------------------------------------------------------------------------
# 2. Backtest
# ---------------------------------------------------------------------------
STRATEGIES = {
    "QV long": "Ch 11 model: screens → cheapest → best quality",
    "QV short": "Mirror image: expensive + weak + red flags",
    "Long-short": "QV long minus QV short (dollar-neutral)",
    "Magic Formula": "Ch 1: rank(EBIT/TEV) + rank(ROC), no screens",
    "Value only": "Cheapest N by the chosen value metric",
    "Quality only": "Top N by QV quality, any price",
    "Universe (EW)": "Every stock in the universe, equal weight",
    "S&P 500": "^GSPC benchmark",
}


def rebalance_dates(panel: pd.DataFrame, rebalance: str = "M", start=None, end=None) -> list:
    ds = sorted(pd.to_datetime(panel["date"].unique()))
    if start is not None:
        ds = [d for d in ds if d >= pd.Timestamp(start)]
    if end is not None:
        ds = [d for d in ds if d <= pd.Timestamp(end)]
    step = {"M": 1, "Q": 3, "S": 6, "A": 12}[rebalance]
    return ds[::step]


def filter_and_score(panel_t: pd.DataFrame, qv_excl=True, sectors=(), cap_lo=0.0, cap_hi=1e15,
                     min_years=2, fp_weight=0.5, sector_neutral=False) -> pd.DataFrame:
    d = panel_t
    if qv_excl:
        d = d[~d["sector"].isin(qv.QV_EXCLUDED_SECTORS)]
    if sectors:
        d = d[d["sector"].isin(sectors)]
    d = d[(d["market_cap"] >= cap_lo) & (d["market_cap"] <= cap_hi)]
    d = d[d["years_of_data"].fillna(0) >= min_years]
    d = d.set_index("ticker", drop=False).rename_axis(None).astype({c: "float64" for c in PANEL_COLS})
    return qv.score_universe(d, fp_weight=fp_weight, sector_neutral=sector_neutral)


def build_books(d: pd.DataFrame, model: dict, n: int) -> dict[str, list]:
    vcol = model.get("value_metric", "ebit_tev")
    res, _ = qv.run_qv_model(d, with_reasons=False, **model)
    books = {
        "QV long": res.index[res.side == "LONG"].tolist(),
        "QV short": res.index[res.side == "SHORT"].tolist(),
        "Magic Formula": d.sort_values("mf_rank").head(n).index.tolist(),
        "Value only": d[vcol].dropna().sort_values(ascending=False).head(n).index.tolist(),
        "Quality only": d["quality"].dropna().sort_values(ascending=False).head(n).index.tolist(),
        "Universe (EW)": d.index.tolist(),
    }
    return books


def _path(adj: pd.DataFrame, tickers: list, t0, t1, weights: pd.Series | None):
    """Buy-and-hold value path from t0 to t1 (weights drift). Returns (weekly
    returns, per-ticker total returns)."""
    cols = [t for t in tickers if t in adj.columns]
    if not cols:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    P = adj.loc[t0:t1, cols].ffill()
    if P.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    P = P.loc[:, P.iloc[0].notna()]
    if P.shape[1] == 0:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    rel = P / P.iloc[0]
    w = (weights.reindex(P.columns).fillna(0) if weights is not None
         else pd.Series(1.0, index=P.columns))
    w = w / w.sum() if w.sum() > 0 else pd.Series(1 / P.shape[1], index=P.columns)
    val = rel.mul(w, axis=1).sum(axis=1)
    return val.pct_change().dropna(), rel.iloc[-1] - 1


def run_backtest(panel: pd.DataFrame, adj: pd.DataFrame, market: pd.Series, universe_kw: dict,
                 model: dict, rebalance: str = "M", weighting: str = "Equal", cost_bps: float = 10.0,
                 start=None, end=None, scored_cache: dict | None = None) -> dict:
    """Run every strategy through history. Returns weekly returns, holdings log,
    per-period table and sector attribution."""
    dates = rebalance_dates(panel, rebalance, start, end)
    if len(dates) < 2:
        return {}
    last_px = adj.index[-1]
    n = model.get("n_long", 25)
    rets: dict[str, list] = {k: [] for k in STRATEGIES if k not in ("Long-short", "S&P 500")}
    prev: dict[str, set] = {}
    turnover: dict[str, list] = {k: [] for k in rets}
    log, attrib = [], []
    for i, t0 in enumerate(dates):
        t1 = dates[i + 1] if i + 1 < len(dates) else last_px
        if t1 <= t0:
            continue
        key = (t0,)
        if scored_cache is not None and key in scored_cache:
            d = scored_cache[key]
        else:
            d = filter_and_score(panel[panel["date"] == t0], **universe_kw)
            if scored_cache is not None:
                scored_cache[key] = d
        if len(d) < 20:
            continue
        books = build_books(d, model, n)
        for name, tks in books.items():
            w = d.loc[tks, "market_cap"] if weighting == "Market cap" and tks else None
            r, tot = _path(adj, tks, t0, t1, w)
            if r.empty:
                continue
            s = set(tks)
            to = 1.0 if name not in prev else (1 - len(s & prev[name]) / max(len(s), 1))
            prev[name] = s
            turnover[name].append(to)
            r = r.copy()
            r.iloc[0] -= 2 * to * cost_bps / 1e4
            rets[name].append(r)
            if name in ("QV long", "QV short"):
                for tk, tr in tot.items():
                    log.append({"formed": t0.date(), "held_to": t1.date(), "book": name, "ticker": tk,
                                "name": d.at[tk, "name"] if "name" in d else tk, "sector": d.at[tk, "sector"],
                                "return": float(tr), "ebit_tev": d.at[tk, "ebit_tev"],
                                "quality": d.at[tk, "quality"], "fs_score": d.at[tk, "fs_score"]})
                if name == "QV long" and len(tot):
                    wt = 1 / len(tot)
                    for tk, tr in tot.items():
                        attrib.append({"period": t0, "sector": d.at[tk, "sector"], "contrib": wt * float(tr)})
    R = pd.DataFrame({k: pd.concat(v) for k, v in rets.items() if v}).sort_index()
    R = R[~R.index.duplicated(keep="first")]
    if "QV long" in R and "QV short" in R:
        R["Long-short"] = R["QV long"] - R["QV short"]
    mk = market.loc[R.index.min() - pd.Timedelta(days=10):R.index.max()].pct_change()
    R["S&P 500"] = mk.reindex(R.index)
    R = R.dropna(how="all")
    return {
        "returns": R,
        "dates": dates,
        "turnover": {k: float(np.mean(v)) if v else np.nan for k, v in turnover.items()},
        "log": pd.DataFrame(log),
        "attribution": pd.DataFrame(attrib),
    }


# ---------------------------------------------------------------------------
# 3. Statistics
# ---------------------------------------------------------------------------
def perf_stats(r: pd.Series, mkt: pd.Series, rf: float = 0.04, ppy: float = 52.0) -> dict:
    r = r.dropna()
    if len(r) < 4:
        return {}
    eq = (1 + r).cumprod()
    years = max((r.index[-1] - r.index[0]).days / 365.25, 1 / 52)
    cagr = eq.iloc[-1] ** (1 / years) - 1
    vol = r.std() * math.sqrt(ppy)
    rf_p = (1 + rf) ** (1 / ppy) - 1
    ex = r - rf_p
    sharpe = ex.mean() / r.std() * math.sqrt(ppy) if r.std() > 0 else np.nan
    dn = r[r < 0].std()
    sortino = ex.mean() / dn * math.sqrt(ppy) if dn and dn > 0 else np.nan
    dd = eq / eq.cummax() - 1
    mdd = dd.min()
    out = {"Total return": eq.iloc[-1] - 1, "CAGR": cagr, "Volatility": vol, "Sharpe": sharpe,
           "Sortino": sortino, "Max drawdown": mdd, "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan}
    m = mkt.reindex(r.index)
    ok = m.notna()
    if ok.sum() > 8:
        y, x = ex[ok].values, (m[ok] - rf_p).values
        X = np.column_stack([np.ones_like(x), x])
        beta_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta_hat
        s2 = resid.var(ddof=2)
        cov = s2 * np.linalg.inv(X.T @ X)
        a, b = beta_hat
        out.update({"Alpha (ann.)": a * ppy, "Alpha t-stat": a / math.sqrt(cov[0, 0]) if cov[0, 0] > 0 else np.nan,
                    "Beta": b, "R²": 1 - resid.var() / y.var() if y.var() > 0 else np.nan})
        act = r[ok] - m[ok]
        te = act.std() * math.sqrt(ppy)
        out["Info ratio"] = act.mean() * ppy / te if te > 0 else np.nan
        mo = (1 + r).resample("ME").prod() - 1
        mm = (1 + m[ok]).resample("ME").prod() - 1
        out["Months beating S&P"] = float((mo.reindex(mm.index) > mm).mean())
    return out


def drawdowns(r: pd.Series) -> pd.Series:
    eq = (1 + r.fillna(0)).cumprod()
    return eq / eq.cummax() - 1


def monthly_table(r: pd.Series) -> pd.DataFrame:
    mo = (1 + r.dropna()).resample("ME").prod() - 1
    t = pd.DataFrame({"year": mo.index.year, "month": mo.index.strftime("%b"), "ret": mo.values})
    order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    piv = t.pivot(index="year", columns="month", values="ret").reindex(columns=order)
    piv["Year"] = (1 + mo).groupby(mo.index.year).prod() - 1
    return piv


def sensitivity(panel, adj, market, universe_kw, model, x_name, x_vals, y_name, y_vals,
                metric="CAGR", rebalance="Q", scored_cache=None, rf=0.04) -> pd.DataFrame:
    """Grid of QV-long performance over two model parameters."""
    out = pd.DataFrame(index=y_vals, columns=x_vals, dtype=float)
    for yv in y_vals:
        for xv in x_vals:
            m = dict(model)
            for nm, v in ((x_name, xv), (y_name, yv)):
                if nm == "exclusions":
                    m.update(excl_pman=v, excl_accrual=v, excl_pfd=v)
                else:
                    m[nm] = v
            res = run_backtest(panel, adj, market, universe_kw, m, rebalance=rebalance,
                               cost_bps=0, scored_cache=scored_cache)
            if res and "QV long" in res["returns"]:
                st = perf_stats(res["returns"]["QV long"], res["returns"]["S&P 500"], rf)
                out.loc[yv, xv] = st.get(metric, np.nan)
    return out
