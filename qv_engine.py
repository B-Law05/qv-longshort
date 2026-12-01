"""
qv_engine.py
------------
All calculations from *Quantitative Value* (Gray & Carlisle), written so the
same code runs in Google Colab (data build) and in the Streamlit app (scoring).

Two layers:
  1. company_metrics()  -> raw, per-company numbers from Yahoo statements
  2. score_universe()   -> cross-sectional percentiles, the QV model and a
                           long/short book driven by user settings

Chapter map
  Ch 1  / Ch 11  Magic Formula (ROC + EBIT/TEV) and its problems
  Ch 2-3         Forensic accounting: Beneish M-score -> PMAN, STA, SNOA,
                 COMBOACCRUAL
  Ch 4           Financial distress: Campbell-Hilscher-Szilagyi PFD (+ Altman Z)
  Ch 5           Franchise power: long-term ROA / ROC, CFOA, margin growth &
                 stability (MM)
  Ch 6           Financial strength: 10-signal FS score (+ classic Piotroski 9)
  Ch 7-8         Price ratios: EBIT/TEV, EBITDA/TEV, FCF/TEV, GP/TEV, E/M, B/M,
                 normalized EBIT/TEV, composite
  Ch 9           Signals: buybacks, insider buying, short interest
  Ch 10-11       Quantitative Value model: screen out manipulators & distress,
                 buy the cheapest, then rank by quality
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Yahoo Finance line items -> canonical names (first match wins)
# ---------------------------------------------------------------------------
ITEM_ALIASES: dict[str, list[str]] = {
    "revenue": ["Total Revenue", "Operating Revenue"],
    "cogs": ["Cost Of Revenue", "Reconciled Cost Of Revenue"],
    "gross_profit": ["Gross Profit"],
    "sga": ["Selling General And Administration"],
    "ebit": ["EBIT", "Operating Income"],
    "ebitda": ["EBITDA", "Normalized EBITDA"],
    "net_income": ["Net Income Common Stockholders", "Net Income",
                   "Net Income From Continuing Operation Net Minority Interest"],
    "net_income_cont": ["Net Income From Continuing Operation Net Minority Interest",
                        "Net Income Continuous Operations", "Net Income"],
    "dep_is": ["Reconciled Depreciation",
               "Depreciation And Amortization In Income Statement"],
    "interest_expense": ["Interest Expense"],
    "total_assets": ["Total Assets"],
    "current_assets": ["Current Assets"],
    "current_liabilities": ["Current Liabilities"],
    "cash": ["Cash And Cash Equivalents",
             "Cash Cash Equivalents And Short Term Investments"],
    "cash_sti": ["Cash Cash Equivalents And Short Term Investments",
                 "Cash And Cash Equivalents"],
    "receivables": ["Accounts Receivable", "Receivables"],
    "inventory": ["Inventory"],
    "net_ppe": ["Net PPE"],
    "total_debt": ["Total Debt"],
    "long_term_debt": ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"],
    "current_debt": ["Current Debt", "Current Debt And Capital Lease Obligation"],
    "equity": ["Stockholders Equity", "Common Stock Equity"],
    "total_liabilities": ["Total Liabilities Net Minority Interest"],
    "retained_earnings": ["Retained Earnings"],
    "tax_payable": ["Income Tax Payable", "Total Tax Payable"],
    "minority_interest": ["Minority Interest"],
    "preferred": ["Preferred Stock Equity", "Preferred Stock"],
    "shares": ["Ordinary Shares Number", "Share Issued"],
    "cfo": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
    "capex": ["Capital Expenditure"],
    "fcf": ["Free Cash Flow"],
    "dep_cf": ["Depreciation And Amortization", "Depreciation Amortization Depletion"],
    "buyback": ["Repurchase Of Capital Stock", "Common Stock Payments"],
    "issuance": ["Issuance Of Capital Stock", "Common Stock Issuance"],
}

# Sectors Gray & Carlisle remove before screening (accounting ratios break down)
QV_EXCLUDED_SECTORS = ["Financial Services", "Utilities", "Real Estate"]

# Default total US equity market cap used for CHS RSIZE (dollars)
US_MARKET_CAP = 60e12


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _safe_div(a, b):
    try:
        if a is None or b is None:
            return np.nan
        a = float(a)
        b = float(b)
        if not np.isfinite(a) or not np.isfinite(b) or b == 0:
            return np.nan
        return a / b
    except (TypeError, ValueError):
        return np.nan


def _nz(x, default=0.0):
    try:
        x = float(x)
        return x if np.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def tidy_statements(income: pd.DataFrame | None,
                    balance: pd.DataFrame | None,
                    cashflow: pd.DataFrame | None) -> pd.DataFrame:
    """Convert yfinance annual statements (rows=items, cols=dates) into one
    frame indexed by fiscal year end (ascending) with canonical columns."""
    frames = []
    for st in (income, balance, cashflow):
        if st is None or not isinstance(st, pd.DataFrame) or st.empty:
            continue
        s = st.copy()
        s.columns = pd.to_datetime(s.columns, errors="coerce")
        s = s.loc[:, s.columns.notna()]
        s.columns = s.columns.to_period("M")
        s = s.T.groupby(level=0).first()  # one row per fiscal month
        frames.append(s)
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, axis=1)
    raw = raw.loc[:, ~raw.columns.duplicated()]
    out = pd.DataFrame(index=raw.index)
    for key, aliases in ITEM_ALIASES.items():
        col = next((a for a in aliases if a in raw.columns), None)
        out[key] = pd.to_numeric(raw[col], errors="coerce") if col else np.nan
    # fill obvious derivations
    if out["gross_profit"].isna().all() and not out["cogs"].isna().all():
        out["gross_profit"] = out["revenue"] - out["cogs"]
    out["cogs"] = out["cogs"].fillna(out["revenue"] - out["gross_profit"])
    out["fcf"] = out["fcf"].fillna(out["cfo"] + out["capex"].fillna(0))
    out["dep"] = out["dep_cf"].fillna(out["dep_is"])
    out["ebitda"] = out["ebitda"].fillna(out["ebit"] + out["dep"])
    out["total_debt"] = out["total_debt"].fillna(
        out["long_term_debt"].fillna(0) + out["current_debt"].fillna(0))
    out["total_liabilities"] = out["total_liabilities"].fillna(
        out["total_assets"] - out["equity"])
    # drop empty fiscal years (yfinance sometimes returns a stub column)
    keep = out[["revenue", "total_assets"]].notna().any(axis=1)
    out = out[keep].sort_index()
    out.index = out.index.astype(str)
    return out


# ---------------------------------------------------------------------------
# Per-company metrics
# ---------------------------------------------------------------------------
def company_metrics(h: pd.DataFrame, info: dict, prices: pd.Series | None = None,
                    market: pd.Series | None = None,
                    insider: dict | None = None) -> dict:
    """Compute every raw (non-percentile) QV metric for one company.

    h       : tidy annual statements from tidy_statements(), ascending by year
    info    : yfinance Ticker.info subset
    prices  : daily close series (~1 year) for distress / momentum inputs
    market  : daily close series for the market (S&P 500)
    insider : dict with 'net_shares' (6m net insider purchases) and 'buys','sells'
    """
    m: dict = {}
    n = len(h)
    m["years_of_data"] = n
    if n == 0:
        return m

    def g(col, back=0):
        idx = n - 1 - back
        if idx < 0 or col not in h:
            return np.nan
        v = h[col].iloc[idx]
        return float(v) if pd.notna(v) else np.nan

    mcap = _nz(info.get("marketCap"), np.nan)
    price = _nz(info.get("currentPrice") or info.get("regularMarketPrice")
                or info.get("previousClose"), np.nan)
    m["market_cap"] = mcap
    m["price"] = price

    # ---- Enterprise value (TEV) -------------------------------------------
    debt = g("total_debt")
    cash = g("cash_sti")
    pref = _nz(g("preferred"))
    mi = _nz(g("minority_interest"))
    tev = mcap + _nz(debt) + pref + mi - _nz(cash) if np.isfinite(mcap) else np.nan
    if not np.isfinite(tev) or tev <= 0:
        tev = _nz(info.get("enterpriseValue"), np.nan)
    m["tev"] = tev

    rev, gp, ebit, ebitda = g("revenue"), g("gross_profit"), g("ebit"), g("ebitda")
    ni, cfo, fcf = g("net_income"), g("cfo"), g("fcf")
    ta, ta1 = g("total_assets"), g("total_assets", 1)
    eq = g("equity")

    # ---- Ch 7-8: price ratios (higher = cheaper) --------------------------
    m["ebit_tev"] = _safe_div(ebit, tev)
    m["ebitda_tev"] = _safe_div(ebitda, tev)
    m["fcf_tev"] = _safe_div(fcf, tev)
    m["gp_tev"] = _safe_div(gp, tev)
    m["earnings_yield"] = _safe_div(ni, mcap)          # E/M
    m["book_to_market"] = _safe_div(eq, mcap)          # B/M
    m["sales_tev"] = _safe_div(rev, tev)
    avg_ebit = h["ebit"].dropna().mean() if "ebit" in h else np.nan
    m["norm_ebit_tev"] = _safe_div(avg_ebit, tev)      # Graham-style normalized
    m["pe"] = _safe_div(mcap, ni) if _nz(ni) > 0 else np.nan
    m["pb"] = _safe_div(mcap, eq) if _nz(eq) > 0 else np.nan
    m["ev_ebit"] = _safe_div(tev, ebit) if _nz(ebit) > 0 else np.nan

    # ---- Ch 1 / 11: Magic Formula return on capital -----------------------
    def roc_at(back):
        ca, cl = g("current_assets", back), g("current_liabilities", back)
        c, std = _nz(g("cash", back)), _nz(g("current_debt", back))
        ppe = g("net_ppe", back)
        if not (np.isfinite(ca) and np.isfinite(cl)):
            nwc = 0.0
        else:
            nwc = max((ca - c) - (cl - std), 0.0)
        cap = nwc + _nz(ppe)
        return _safe_div(g("ebit", back), cap) if cap > 0 else np.nan

    m["roc"] = roc_at(0)

    # ---- Profitability basics ----------------------------------------------
    m["roa"] = _safe_div(ni, ta)
    m["roe"] = _safe_div(ni, eq) if _nz(eq) > 0 else np.nan
    m["gross_margin"] = _safe_div(gp, rev)
    m["ebit_margin"] = _safe_div(ebit, rev)
    m["fcf_margin"] = _safe_div(fcf, rev)
    m["debt_to_equity"] = _safe_div(debt, eq) if _nz(eq) > 0 else np.nan
    m["current_ratio"] = _safe_div(g("current_assets"), g("current_liabilities"))
    m["interest_coverage"] = _safe_div(ebit, abs(_nz(g("interest_expense"), np.nan)))
    m["revenue"] = rev
    m["ebit"] = ebit
    m["net_income"] = ni
    m["fcf"] = fcf
    m["total_assets"] = ta
    m["revenue_growth"] = _safe_div(rev, g("revenue", 1)) - 1

    # ---- Ch 3: Beneish M-score -> PMAN -------------------------------------
    def ratio(a, b, default=1.0):
        v = _safe_div(a, b)
        return v if np.isfinite(v) else default

    if n >= 2:
        rev1 = g("revenue", 1)
        dsri = ratio(_safe_div(g("receivables"), rev), _safe_div(g("receivables", 1), rev1))
        gm_t, gm_1 = _safe_div(gp, rev), _safe_div(g("gross_profit", 1), rev1)
        gmi = ratio(gm_1, gm_t) if _nz(gm_t) > 0 else 1.0
        aq_t = 1 - _safe_div(_nz(g("current_assets")) + _nz(g("net_ppe")), ta)
        aq_1 = 1 - _safe_div(_nz(g("current_assets", 1)) + _nz(g("net_ppe", 1)), ta1)
        aqi = ratio(aq_t, aq_1)
        sgi = ratio(rev, rev1)
        d_t, d_1 = g("dep"), g("dep", 1)
        dr_t = _safe_div(d_t, _nz(d_t) + _nz(g("net_ppe")))
        dr_1 = _safe_div(d_1, _nz(d_1) + _nz(g("net_ppe", 1)))
        depi = ratio(dr_1, dr_t)
        sgai = ratio(_safe_div(g("sga"), rev), _safe_div(g("sga", 1), rev1))
        lv_t = _safe_div(_nz(g("current_liabilities")) + _nz(g("long_term_debt")), ta)
        lv_1 = _safe_div(_nz(g("current_liabilities", 1)) + _nz(g("long_term_debt", 1)), ta1)
        lvgi = ratio(lv_t, lv_1)
        tata = _safe_div(_nz(g("net_income_cont"), np.nan) - _nz(cfo, np.nan), ta)
        tata = tata if np.isfinite(tata) else 0.0
        comps = dict(DSRI=dsri, GMI=gmi, AQI=aqi, SGI=sgi, DEPI=depi,
                     SGAI=sgai, LVGI=lvgi, TATA=tata)
        # winsorize extreme ratios so one odd line item can't dominate
        for k in comps:
            lo, hi = (-1.0, 1.0) if k == "TATA" else (0.0, 5.0)
            comps[k] = float(np.clip(comps[k], lo, hi))
        mscore = (-4.84 + 0.920 * comps["DSRI"] + 0.528 * comps["GMI"]
                  + 0.404 * comps["AQI"] + 0.892 * comps["SGI"]
                  + 0.115 * comps["DEPI"] - 0.172 * comps["SGAI"]
                  + 4.679 * comps["TATA"] - 0.327 * comps["LVGI"])
        m.update({f"m_{k.lower()}": v for k, v in comps.items()})
        m["m_score"] = mscore
        m["pman"] = _norm_cdf(mscore)

        # ---- Ch 3: Scaled total accruals & scaled net operating assets -----
        d_ca = g("current_assets") - g("current_assets", 1)
        d_cash = _nz(g("cash")) - _nz(g("cash", 1))
        d_cl = g("current_liabilities") - g("current_liabilities", 1)
        d_std = _nz(g("current_debt")) - _nz(g("current_debt", 1))
        d_tp = _nz(g("tax_payable")) - _nz(g("tax_payable", 1))
        sta_num = d_ca - d_cash - (d_cl - d_std - d_tp) - _nz(g("dep"))
        m["sta"] = _safe_div(sta_num, ta)
    else:
        m["m_score"] = np.nan
        m["pman"] = np.nan
        m["sta"] = np.nan

    op_assets = _nz(ta, np.nan) - _nz(g("cash"))
    op_liab = (_nz(ta, np.nan) - _nz(g("current_debt")) - _nz(g("long_term_debt"))
               - mi - pref - _nz(eq))
    m["snoa"] = _safe_div(op_assets - op_liab, ta)

    # ---- Ch 4: Altman Z and Z'' ---------------------------------------------
    wc = _nz(g("current_assets"), np.nan) - _nz(g("current_liabilities"), np.nan)
    tl = g("total_liabilities")
    x1, x2 = _safe_div(wc, ta), _safe_div(g("retained_earnings"), ta)
    x3, x4 = _safe_div(ebit, ta), _safe_div(mcap, tl)
    x5 = _safe_div(rev, ta)
    m["altman_z"] = (1.2 * _nz(x1) + 1.4 * _nz(x2) + 3.3 * _nz(x3)
                     + 0.6 * _nz(x4) + 1.0 * _nz(x5)) if np.isfinite(ta) else np.nan
    x4b = _safe_div(eq, tl)
    m["altman_z2"] = (6.56 * _nz(x1) + 3.26 * _nz(x2) + 6.72 * _nz(x3)
                      + 1.05 * _nz(x4b)) if np.isfinite(ta) else np.nan

    # ---- Ch 4: Campbell-Hilscher-Szilagyi probability of financial distress
    mta = _nz(mcap, np.nan) + _nz(tl, np.nan)
    nimta = _safe_div(_nz(ni, np.nan) / 4.0, mta)   # quarterly NI proxy
    tlmta = _safe_div(tl, mta)
    cashmta = _safe_div(_nz(g("cash_sti"), np.nan), mta)
    be = _nz(eq, np.nan)
    adj_be = be + 0.1 * (_nz(mcap, np.nan) - be) if np.isfinite(be) else np.nan
    if np.isfinite(adj_be) and adj_be <= 0:
        adj_be = 1.0
    mb = _safe_div(mta, adj_be)
    rsize = math.log(mcap / US_MARKET_CAP) if np.isfinite(mcap) and mcap > 0 else np.nan
    px = math.log(min(price, 15.0)) if np.isfinite(price) and price > 0 else np.nan
    exret, sigma, mom12, mom6, ret_1y = np.nan, np.nan, np.nan, np.nan, np.nan
    if prices is not None and len(prices.dropna()) >= 20:
        # date-based windows so this works with daily (live) or weekly (backtest) prices
        p = prices.dropna()
        p = p[p > 0]
        end = p.index[-1]
        if len(p) >= 20 and (end - p.index[0]).days > 120:
            gaps = np.diff(p.index.values).astype("timedelta64[D]").astype(float)
            ppy = 365.25 / max(float(np.median(gaps)), 1.0)
            r = np.log(p).diff().dropna()
            r3 = r[r.index > end - pd.Timedelta(days=92)]
            sigma = float((r3 if len(r3) >= 8 else r).std() * math.sqrt(ppy))

            def px_ago(days):
                s_ = p[p.index <= end - pd.Timedelta(days=days)]
                return float(s_.iloc[-1]) if len(s_) else float(p.iloc[0])
            p12, p1, p6 = px_ago(365), px_ago(30), px_ago(182)
            ret_1y = float(p.iloc[-1] / p12 - 1)
            mom12 = float(p1 / p12 - 1)
            mom6 = float(p.iloc[-1] / p6 - 1)
            if market is not None and len(market.dropna()) >= 20:
                mk = market.dropna()
                mk = mk[mk.index <= end]
                sm = np.log(p.resample("ME").last()).diff().dropna()
                mm_ = np.log(mk.resample("ME").last()).diff().dropna()
                ex = (sm - mm_).dropna().tail(12)
                if len(ex):
                    w = 2 ** (-(np.arange(len(ex))[::-1]) / 3.0)   # CHS geometric decay
                    exret = float(np.sum(w * ex.values) / np.sum(w))
    m["sigma"] = sigma
    m["exret"] = exret
    m["momentum_12_1"] = mom12
    m["momentum_6m"] = mom6
    m["return_1y"] = ret_1y
    parts = [nimta, tlmta, exret, sigma, rsize, cashmta, mb, px]
    if all(np.isfinite(v) for v in parts):
        lpfd = (-20.12 * nimta + 1.60 * tlmta - 7.88 * exret + 1.55 * sigma
                - 0.005 * rsize - 2.27 * cashmta + 0.070 * mb - 0.09 * px - 8.87)
        m["pfd"] = 1.0 / (1.0 + math.exp(-lpfd))
    else:
        m["pfd"] = np.nan

    # ---- Ch 5: Franchise power (uses every year Yahoo provides) ------------
    roa_s = (h["net_income"] / h["total_assets"]).replace([np.inf, -np.inf], np.nan).dropna()
    roc_s = pd.Series([roc_at(b) for b in range(n)][::-1]).dropna()
    m["lt_roa"] = float(np.prod(1 + roa_s.clip(-0.99, 5)) ** (1 / len(roa_s)) - 1) if len(roa_s) else np.nan
    m["lt_roc"] = float(np.prod(1 + roc_s.clip(-0.99, 10)) ** (1 / len(roc_s)) - 1) if len(roc_s) else np.nan
    m["cfoa"] = _safe_div(h["fcf"].dropna().sum(), ta) if h["fcf"].notna().any() else np.nan
    gm_s = (h["gross_profit"] / h["revenue"]).replace([np.inf, -np.inf], np.nan).dropna()
    gm_s = gm_s[gm_s > 0]
    if len(gm_s) >= 2:
        m["margin_growth"] = float((gm_s.iloc[-1] / gm_s.iloc[0]) ** (1 / (len(gm_s) - 1)) - 1)
    else:
        m["margin_growth"] = np.nan
    if len(gm_s) >= 3 and gm_s.std() > 0:
        m["margin_stability"] = float(min(gm_s.mean() / gm_s.std(), 200.0))
    else:
        m["margin_stability"] = np.nan

    # ---- Ch 6: Financial strength (QV 10 signals) + Piotroski 9 -------------
    fs: dict[str, float] = {}
    if n >= 2:
        roa_t, roa_1 = _safe_div(ni, ta), _safe_div(g("net_income", 1), ta1)
        fcfta_t, fcfta_1 = _safe_div(fcf, ta), _safe_div(g("fcf", 1), ta1)
        lev_t, lev_1 = _safe_div(_nz(g("long_term_debt")), ta), _safe_div(_nz(g("long_term_debt", 1)), ta1)
        cr_t = _safe_div(g("current_assets"), g("current_liabilities"))
        cr_1 = _safe_div(g("current_assets", 1), g("current_liabilities", 1))
        sh_t, sh_1 = g("shares"), g("shares", 1)
        net_iss = _nz(g("issuance")) + _nz(g("buyback"))   # buyback is negative in Yahoo
        gm_t, gm_1 = _safe_div(gp, rev), _safe_div(g("gross_profit", 1), g("revenue", 1))
        at_t, at_1 = _safe_div(rev, ta), _safe_div(g("revenue", 1), ta1)
        def b(cond):
            return np.nan if cond is None else float(bool(cond))
        def gt(a, c=0.0):
            return None if not np.isfinite(a) else a > c
        fs["FS_ROA"] = b(gt(roa_t))
        fs["FS_FCFTA"] = b(gt(fcfta_t))
        fs["FS_ACCRUAL"] = b(gt(fcfta_t - roa_t) if np.isfinite(fcfta_t) and np.isfinite(roa_t) else None)
        fs["FS_LEVER"] = b(gt(lev_1 - lev_t, -1e-9) if np.isfinite(lev_t) and np.isfinite(lev_1) else None)
        fs["FS_LIQUID"] = b(gt(cr_t - cr_1) if np.isfinite(cr_t) and np.isfinite(cr_1) else None)
        if np.isfinite(sh_t) and np.isfinite(sh_1) and sh_1 > 0:
            fs["FS_NEQISS"] = float(sh_t <= sh_1 * 1.001)
        else:
            fs["FS_NEQISS"] = float(net_iss <= 0)
        fs["FS_dROA"] = b(gt(roa_t - roa_1) if np.isfinite(roa_t) and np.isfinite(roa_1) else None)
        fs["FS_dFCFTA"] = b(gt(fcfta_t - fcfta_1) if np.isfinite(fcfta_t) and np.isfinite(fcfta_1) else None)
        fs["FS_dMARGIN"] = b(gt(gm_t - gm_1) if np.isfinite(gm_t) and np.isfinite(gm_1) else None)
        fs["FS_dTURN"] = b(gt(at_t - at_1) if np.isfinite(at_t) and np.isfinite(at_1) else None)
        vals = [v for v in fs.values() if np.isfinite(v)]
        m["fs_score"] = float(np.nansum(list(fs.values()))) if len(vals) >= 7 else np.nan
        m["fs_signals_available"] = len(vals)

        # classic Piotroski (2000) 9-point F-score
        cfo_ta = _safe_div(cfo, ta)
        pio = {
            "P_ROA": b(gt(roa_t)),
            "P_CFO": b(gt(cfo_ta)),
            "P_dROA": fs["FS_dROA"],
            "P_ACCRUAL": b(gt(cfo_ta - roa_t) if np.isfinite(cfo_ta) and np.isfinite(roa_t) else None),
            "P_dLEVER": fs["FS_LEVER"],
            "P_dLIQUID": fs["FS_LIQUID"],
            "P_EQ_OFFER": fs["FS_NEQISS"],
            "P_dMARGIN": fs["FS_dMARGIN"],
            "P_dTURN": fs["FS_dTURN"],
        }
        pv = [v for v in pio.values() if np.isfinite(v)]
        m["piotroski"] = float(np.nansum(list(pio.values()))) if len(pv) >= 6 else np.nan
        m.update(pio)
    else:
        m["fs_score"] = np.nan
        m["piotroski"] = np.nan
    m.update(fs)

    # ---- Ch 9: signals ---------------------------------------------------------
    bb = -_nz(g("buyback"))
    iss = _nz(g("issuance"))
    m["net_buyback_yield"] = _safe_div(bb - iss, mcap)
    m["share_change"] = _safe_div(g("shares"), g("shares", 1)) - 1 if n >= 2 else np.nan
    m["short_pct_float"] = _nz(info.get("shortPercentOfFloat"), np.nan)
    m["insider_own"] = _nz(info.get("heldPercentInsiders"), np.nan)
    m["inst_own"] = _nz(info.get("heldPercentInstitutions"), np.nan)
    m["beta"] = _nz(info.get("beta"), np.nan)
    dy = info.get("trailingAnnualDividendYield")   # fraction (0.02 = 2%)
    if dy is None and info.get("dividendYield") is not None:
        dy = _nz(info.get("dividendYield")) / 100.0   # newer yfinance: percent
    m["dividend_yield"] = _nz(dy, np.nan)
    ins = insider or {}
    m["insider_net_shares"] = _nz(ins.get("net_shares"), np.nan)
    m["insider_buys"] = _nz(ins.get("buys"), np.nan)
    m["insider_sells"] = _nz(ins.get("sells"), np.nan)
    so = _nz(info.get("sharesOutstanding"), np.nan)
    m["insider_net_pct"] = _safe_div(m["insider_net_shares"], so)
    return m


# ---------------------------------------------------------------------------
# Cross-sectional scoring
# ---------------------------------------------------------------------------
VALUE_METRICS = {
    "EBIT / TEV (QV pick)": "ebit_tev",
    "EBITDA / TEV": "ebitda_tev",
    "FCF / TEV": "fcf_tev",
    "Gross profit / TEV": "gp_tev",
    "Earnings yield (E/M)": "earnings_yield",
    "Book-to-market (B/M)": "book_to_market",
    "Normalized EBIT / TEV": "norm_ebit_tev",
    "Composite (all price ratios)": "value_composite",
}

FS_SIGNALS = ["FS_ROA", "FS_FCFTA", "FS_ACCRUAL", "FS_LEVER", "FS_LIQUID",
              "FS_NEQISS", "FS_dROA", "FS_dFCFTA", "FS_dMARGIN", "FS_dTURN"]
PIOTROSKI_SIGNALS = ["P_ROA", "P_CFO", "P_dROA", "P_ACCRUAL", "P_dLEVER",
                     "P_dLIQUID", "P_EQ_OFFER", "P_dMARGIN", "P_dTURN"]


def _pct(s: pd.Series, groups: pd.Series | None = None, ascending=True) -> pd.Series:
    """Percentile rank 0-1 (NaN stays NaN). Optionally within groups."""
    s = pd.to_numeric(s, errors="coerce")
    if groups is None:
        return s.rank(pct=True, ascending=ascending)
    out = s.groupby(groups).rank(pct=True, ascending=ascending)
    small = groups.map(groups.value_counts()) < 5      # tiny groups -> global
    out[small] = s.rank(pct=True, ascending=ascending)[small]
    return out


def score_universe(df: pd.DataFrame, fp_weight: float = 0.5,
                   sector_neutral: bool = False) -> pd.DataFrame:
    """Add percentile scores. Value metrics: higher pct = cheaper.
    Quality / safety: higher pct = better."""
    d = df.copy()
    grp = d["sector"] if sector_neutral and "sector" in d else None

    # value composite (Ch 8)
    vcols = ["ebit_tev", "ebitda_tev", "fcf_tev", "gp_tev", "earnings_yield", "book_to_market"]
    vp = pd.concat([_pct(d[c], grp) for c in vcols], axis=1)
    d["value_composite"] = vp.mean(axis=1, skipna=True).where(vp.notna().sum(axis=1) >= 3)
    for c in list(VALUE_METRICS.values()):
        d[f"p_{c}"] = _pct(d[c], grp)

    # Ch 3 COMBOACCRUAL (higher = worse accruals)
    d["p_sta"] = _pct(d["sta"], grp)
    d["p_snoa"] = _pct(d["snoa"], grp)
    d["comboaccrual"] = d[["p_sta", "p_snoa"]].mean(axis=1)
    d["p_pman"] = _pct(d["pman"], grp)
    d["p_pfd"] = _pct(d["pfd"], grp)

    # Ch 5 franchise power
    d["p_lt_roa"] = _pct(d["lt_roa"], grp)
    d["p_lt_roc"] = _pct(d["lt_roc"], grp)
    d["p_cfoa"] = _pct(d["cfoa"], grp)
    d["mm"] = pd.concat([_pct(d["margin_growth"], grp), _pct(d["margin_stability"], grp)],
                        axis=1).max(axis=1)
    fp_raw = d[["p_lt_roa", "p_lt_roc", "p_cfoa", "mm"]].mean(axis=1)
    d["p_fp"] = _pct(fp_raw, grp)

    # Ch 6 financial strength
    d["p_fs"] = _pct(d["fs_score"], grp)

    # Ch 10 quality
    w = float(np.clip(fp_weight, 0, 1))
    q = w * d["p_fp"].fillna(d["p_fs"]) + (1 - w) * d["p_fs"].fillna(d["p_fp"])
    d["quality"] = _pct(q, grp)

    # Ch 9 signals (buybacks good, insider buying good, short interest bad)
    sig = pd.concat([
        _pct(d["net_buyback_yield"], grp),
        _pct(d["insider_net_pct"], grp),
        _pct(d["short_pct_float"], grp, ascending=False),
    ], axis=1)
    d["signals"] = sig.mean(axis=1)

    # Ch 1 / 11 Magic Formula
    d["mf_rank"] = d["ebit_tev"].rank(ascending=False) + d["roc"].rank(ascending=False)
    d["p_magic"] = _pct(-d["mf_rank"])
    d["p_roc"] = _pct(d["roc"], grp)

    # pillar scores 0-100 for charts
    d["pillar_value"] = 100 * d["value_composite"]
    d["pillar_franchise"] = 100 * d["p_fp"]
    d["pillar_strength"] = 100 * d["p_fs"]
    d["pillar_integrity"] = 100 * (1 - d[["p_pman", "comboaccrual"]].mean(axis=1))
    d["pillar_solvency"] = 100 * (1 - d["p_pfd"])
    d["pillar_signals"] = 100 * d["signals"]
    d["pillar_momentum"] = 100 * _pct(d["momentum_12_1"], grp)
    return d


PILLARS = {
    "Value": "pillar_value",
    "Franchise power": "pillar_franchise",
    "Financial strength": "pillar_strength",
    "Earnings integrity": "pillar_integrity",
    "Solvency": "pillar_solvency",
    "Signals": "pillar_signals",
    "Momentum": "pillar_momentum",
}


def run_qv_model(d: pd.DataFrame, value_metric: str = "ebit_tev",
                 excl_pman: float = 0.05, excl_accrual: float = 0.05,
                 excl_pfd: float = 0.05, value_cut: float = 0.10,
                 min_fs: int = 0, signal_tilt: float = 0.0,
                 n_long: int = 25, n_short: int = 25,
                 short_weights: dict | None = None,
                 with_reasons: bool = True) -> tuple[pd.DataFrame, list]:
    """The Quantitative Value checklist (Ch 11) plus a mirror-image short book.

    Returns the frame with 'side' (LONG / SHORT / -) & reasons, and a funnel list.
    """
    d = d.copy()
    funnel = [("Universe", len(d))]

    # Step 1: avoid permanent loss of capital
    ok = pd.Series(True, index=d.index)
    if excl_pman > 0:
        ok &= ~(d["p_pman"] > 1 - excl_pman)
    funnel.append((f"Remove top {excl_pman:.0%} PMAN", int(ok.sum())))
    if excl_accrual > 0:
        ok &= ~(d["comboaccrual"] > 1 - excl_accrual)
    funnel.append((f"Remove top {excl_accrual:.0%} COMBOACCRUAL", int(ok.sum())))
    if excl_pfd > 0:
        ok &= ~(d["p_pfd"] > 1 - excl_pfd)
    funnel.append((f"Remove top {excl_pfd:.0%} PFD", int(ok.sum())))
    if min_fs > 0:
        ok &= d["fs_score"].fillna(-1) >= min_fs
        funnel.append((f"FS score ≥ {min_fs}", int(ok.sum())))

    # Step 2: buy cheap (value first)
    vcol = value_metric if value_metric == "value_composite" else value_metric
    vp = _pct(d.loc[ok, vcol])
    cheap = pd.Series(False, index=d.index)
    cheap.loc[vp.index] = vp >= 1 - value_cut
    funnel.append((f"Cheapest {value_cut:.0%} by value", int(cheap.sum())))

    # Step 3: buy quality (rank the cheap names)
    long_score = d["quality"] * (1 - signal_tilt) + d["signals"].fillna(0.5) * signal_tilt
    d["long_score"] = long_score
    longs = long_score[cheap].dropna().sort_values(ascending=False).head(n_long).index
    funnel.append((f"Top {n_long} by quality", len(longs)))

    # Short book: expensive + low quality + red flags (Ch 3, 4, 11 "glamour")
    sw = short_weights or {"expensive": 0.35, "low_quality": 0.25, "manipulation": 0.15,
                           "accruals": 0.10, "distress": 0.10, "signals": 0.05}
    tot = sum(sw.values()) or 1.0
    exp_ = 1 - _pct(d[vcol])
    parts = {
        "expensive": exp_,
        "low_quality": 1 - d["quality"],
        "manipulation": d["p_pman"],
        "accruals": d["comboaccrual"],
        "distress": d["p_pfd"],
        "signals": 1 - d["signals"],
    }
    ss = sum(parts[k].fillna(0.5) * sw.get(k, 0) for k in parts) / tot
    d["short_score"] = ss
    shorts = ss.drop(index=longs, errors="ignore").sort_values(ascending=False).head(n_short).index

    d["side"] = "—"
    d.loc[longs, "side"] = "LONG"
    d.loc[shorts, "side"] = "SHORT"
    d["passes_screens"] = ok
    d["is_cheap"] = cheap
    d["reasons"] = ""
    if with_reasons and len(longs):
        d.loc[longs, "reasons"] = d.loc[longs].apply(_long_reasons, axis=1)
    if with_reasons and len(shorts):
        d.loc[shorts, "reasons"] = d.loc[shorts].apply(_short_reasons, axis=1)
    return d, funnel


def _fmt_pct(x):
    return "n/a" if pd.isna(x) else f"{x:.1%}"


def _long_reasons(r):
    out = []
    if pd.notna(r.get("ebit_tev")):
        out.append(f"EBIT/TEV {_fmt_pct(r['ebit_tev'])}")
    if pd.notna(r.get("fs_score")):
        out.append(f"FS {int(r['fs_score'])}/10")
    if pd.notna(r.get("p_fp")) and r["p_fp"] > 0.7:
        out.append("strong franchise")
    if pd.notna(r.get("net_buyback_yield")) and r["net_buyback_yield"] > 0.02:
        out.append("buying back stock")
    if pd.notna(r.get("pman")) and r["pman"] < 0.01:
        out.append("clean accounting")
    return " · ".join(out)


def _short_reasons(r):
    out = []
    if pd.notna(r.get("ebit_tev")):
        out.append(f"EBIT/TEV {_fmt_pct(r['ebit_tev'])}")
    if pd.notna(r.get("pman")) and r["pman"] > 0.0375:
        out.append(f"PMAN {r['pman']:.1%}")
    if pd.notna(r.get("comboaccrual")) and r["comboaccrual"] > 0.8:
        out.append("high accruals")
    if pd.notna(r.get("pfd")) and r.get("p_pfd", 0) > 0.8:
        out.append("distress risk")
    if pd.notna(r.get("fs_score")) and r["fs_score"] <= 3:
        out.append(f"weak FS {int(r['fs_score'])}/10")
    if pd.notna(r.get("share_change")) and r["share_change"] > 0.03:
        out.append("diluting")
    return " · ".join(out)


def verdict(row: pd.Series) -> tuple[str, str]:
    """Plain-English verdict for one company (used by Company X-Ray)."""
    v, q = row.get("value_composite", np.nan), row.get("quality", np.nan)
    pman, pfd = row.get("p_pman", np.nan), row.get("p_pfd", np.nan)
    if pd.notna(pman) and pman > 0.95:
        return "AVOID", "Top 5% manipulation risk — fails the QV forensic screen"
    if pd.notna(pfd) and pfd > 0.95:
        return "AVOID", "Top 5% distress risk — fails the QV distress screen"
    if pd.notna(v) and pd.notna(q):
        if v > 0.8 and q > 0.6:
            return "LONG CANDIDATE", "Cheap and high quality — the QV sweet spot"
        if v > 0.8:
            return "VALUE TRAP RISK", "Cheap, but quality is weak"
        if v < 0.2 and q < 0.4:
            return "SHORT CANDIDATE", "Expensive glamour with weak quality"
        if v < 0.2:
            return "QUALITY, PRICEY", "Good business, but you pay up for it"
    return "NEUTRAL", "Middle of the pack on value and quality"
