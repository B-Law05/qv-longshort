"""
qv_portfolio.py
---------------
Portfolio construction for the QV app: expected returns (CAPM, historical,
CAPM + QV alpha), covariance with shrinkage, seven weighting schemes with
position / sector caps, efficient frontier, risk contributions, Monte Carlo
and share allocation.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SCHEMES = ["Equal weight", "Market cap", "Inverse volatility", "Risk parity",
           "Minimum variance", "Maximum Sharpe", "QV score weighted"]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def weekly_returns(prices: pd.DataFrame, tickers: list, years: float = 3.0) -> pd.DataFrame:
    cols = [t for t in tickers if t in prices.columns]
    P = prices[cols].loc[prices.index[-1] - pd.Timedelta(days=int(365.25 * years)):]
    P = P.resample("W-FRI").last()
    R = P.pct_change().iloc[1:]
    keep = R.notna().mean() >= 0.6          # need ~60% of the window
    return R.loc[:, keep].fillna(0.0)


def covariance(R: pd.DataFrame, shrink: float = 0.2, ppy: int = 52) -> pd.DataFrame:
    """Sample covariance shrunk toward its diagonal (simple Ledoit-Wolf style)."""
    S = R.cov() * ppy
    D = pd.DataFrame(np.diag(np.diag(S)), index=S.index, columns=S.columns)
    return (1 - shrink) * S + shrink * D


def betas(R: pd.DataFrame, mkt: pd.Series) -> pd.Series:
    m = mkt.reindex(R.index).fillna(0)
    v = m.var()
    return R.apply(lambda c: c.cov(m) / v if v > 0 else np.nan)


def expected_returns(method: str, R: pd.DataFrame, mkt: pd.Series, rf: float, mrp: float,
                     scores: pd.Series | None = None, qv_alpha: float = 0.0) -> pd.Series:
    b = betas(R, mkt)
    capm = rf + b * mrp
    if method == "Historical mean":
        return R.mean() * 52
    if method == "CAPM + QV alpha" and scores is not None:
        s = scores.reindex(R.columns).fillna(0.5)
        return capm + qv_alpha * (2 * s - 1)      # +alpha for top score, −alpha for bottom
    return capm


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------
def _constraints(n, sectors: pd.Series | None, sector_cap: float | None):
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    if sectors is not None and sector_cap and sector_cap < 1:
        for s in sectors.unique():
            idx = np.where(sectors.values == s)[0]
            cons.append({"type": "ineq", "fun": lambda w, i=idx: sector_cap - np.sum(w[i])})
    return cons


def _solve(obj, n, bounds, cons, x0=None):
    x0 = np.full(n, 1 / n) if x0 is None else x0
    res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-10})
    w = np.clip(res.x if res.success else x0, 0, None)
    return w / w.sum()


def _cap(w: pd.Series, max_w: float, sectors=None, sector_cap=None, iters=50) -> pd.Series:
    """Enforce caps on heuristic (non-optimised) weights by redistributing."""
    w = w.clip(lower=0)
    w = w / w.sum()
    for _ in range(iters):
        over = w > max_w + 1e-12
        if sectors is not None and sector_cap and sector_cap < 1:
            sw = w.groupby(sectors).sum()
            for s in sw[sw > sector_cap + 1e-12].index:
                m = sectors == s
                w[m] *= sector_cap / sw[s]
        w[over] = max_w
        free = w < max_w - 1e-12
        if sectors is not None and sector_cap and sector_cap < 1:
            sw = w.groupby(sectors).sum()
            free &= ~sectors.isin(sw[sw >= sector_cap - 1e-9].index)
        gap = 1 - w.sum()
        if abs(gap) < 1e-9 or not free.any():
            break
        w[free] += gap * w[free] / w[free].sum() if w[free].sum() > 0 else gap / free.sum()
    return w / w.sum()


def weights(scheme: str, mu: pd.Series, cov: pd.DataFrame, rf: float, mcap: pd.Series | None = None,
            score: pd.Series | None = None, max_w: float = 0.10, min_w: float = 0.0,
            sectors: pd.Series | None = None, sector_cap: float | None = None) -> pd.Series:
    names = cov.index
    n = len(names)
    max_w = max(max_w, 1 / n + 1e-6)
    S = cov.values
    sec = sectors.reindex(names) if sectors is not None else None
    bounds = [(min_w, max_w)] * n
    cons = _constraints(n, sec, sector_cap)
    if scheme == "Equal weight":
        w = pd.Series(1 / n, index=names)
    elif scheme == "Market cap":
        w = mcap.reindex(names).fillna(mcap.median())
    elif scheme == "Inverse volatility":
        w = 1 / np.sqrt(np.diag(S))
        w = pd.Series(w, index=names)
    elif scheme == "QV score weighted":
        w = score.reindex(names).fillna(0.5) ** 2
    elif scheme == "Minimum variance":
        w = pd.Series(_solve(lambda x: x @ S @ x, n, bounds, cons), index=names)
    elif scheme == "Maximum Sharpe":
        m = mu.reindex(names).values

        def neg_sharpe(x):
            v = math.sqrt(max(x @ S @ x, 1e-12))
            return -(x @ m - rf) / v
        w = pd.Series(_solve(neg_sharpe, n, bounds, cons), index=names)
    elif scheme == "Risk parity":
        def erc(x):
            pv = x @ S @ x
            rc = x * (S @ x) / pv
            return np.sum((rc - 1 / n) ** 2) * 1e3
        w = pd.Series(_solve(erc, n, bounds, cons), index=names)
    else:
        raise ValueError(scheme)
    if scheme in ("Equal weight", "Market cap", "Inverse volatility", "QV score weighted"):
        w = _cap(pd.Series(w, index=names, dtype=float), max_w, sec, sector_cap)
    return w


def port_stats(w: pd.Series, mu: pd.Series, cov: pd.DataFrame, rf: float, beta: pd.Series) -> dict:
    w = w.reindex(cov.index).fillna(0)
    er = float(w @ mu.reindex(cov.index))
    vol = float(math.sqrt(max(w @ cov.values @ w, 0)))
    return {"Expected return": er, "Volatility": vol,
            "Sharpe": (er - rf) / vol if vol > 0 else np.nan,
            "Beta": float(w @ beta.reindex(cov.index).fillna(1)),
            "Holdings": int((w.abs() > 1e-4).sum()),
            "Largest weight": float(w.abs().max()),
            "Effective N": float(1 / np.sum(w ** 2)) if np.sum(w ** 2) > 0 else np.nan}


def risk_contrib(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    w = w.reindex(cov.index).fillna(0)
    pv = w @ cov.values @ w
    return pd.Series(w.values * (cov.values @ w.values) / pv, index=cov.index) if pv > 0 else w * 0


def frontier(mu: pd.Series, cov: pd.DataFrame, max_w: float, min_w: float = 0.0, points: int = 25,
             sectors=None, sector_cap=None) -> pd.DataFrame:
    names = cov.index
    n = len(names)
    max_w = max(max_w, 1 / n + 1e-6)
    m, S = mu.reindex(names).values, cov.values
    bounds = [(min_w, max_w)] * n
    sec = sectors.reindex(names) if sectors is not None else None
    base = _constraints(n, sec, sector_cap)
    w_min = _solve(lambda x: x @ S @ x, n, bounds, base)
    w_max = _solve(lambda x: -(x @ m), n, bounds, base)
    lo, hi = float(w_min @ m), float(w_max @ m)
    out = []
    for tr in np.linspace(lo, hi, points):
        cons = base + [{"type": "eq", "fun": lambda x, t=tr: x @ m - t}]
        w = _solve(lambda x: x @ S @ x, n, bounds, cons, x0=w_min)
        out.append({"ret": float(w @ m), "vol": float(math.sqrt(w @ S @ w))})
    return pd.DataFrame(out).drop_duplicates().sort_values("vol")


def random_portfolios(mu: pd.Series, cov: pd.DataFrame, k: int = 1500, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(cov)
    W = rng.dirichlet(np.full(n, 0.6), size=k)
    m, S = mu.reindex(cov.index).values, cov.values
    ret = W @ m
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, S, W))
    return pd.DataFrame({"ret": ret, "vol": vol})


def monte_carlo(w: pd.Series, mu: pd.Series, cov: pd.DataFrame, value: float = 10_000,
                weeks: int = 52, sims: int = 2000, seed: int = 7) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    w = w.reindex(cov.index).fillna(0).values
    m = mu.reindex(cov.index).values / 52
    L = np.linalg.cholesky(cov.values / 52 + 1e-10 * np.eye(len(w)))
    Z = rng.standard_normal((sims, weeks, len(w)))
    R = m + Z @ L.T
    pr = R @ w
    paths = value * np.cumprod(1 + pr, axis=1)
    q = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    fan = pd.DataFrame(q.T, columns=["p5", "p25", "p50", "p75", "p95"])
    fan.index = np.arange(1, weeks + 1)
    end = paths[:, -1] / value - 1
    var95 = -np.percentile(end, 5)
    cvar95 = -end[end <= np.percentile(end, 5)].mean()
    return fan, {"Median 1y value": float(np.median(paths[:, -1])), "VaR 95%": float(var95),
                 "CVaR 95%": float(cvar95), "P(loss)": float((end < 0).mean())}


def allocate(w: pd.Series, prices: pd.Series, amount: float) -> pd.DataFrame:
    px = prices.reindex(w.index)
    dollars = w * amount
    shares = np.floor(dollars.abs() / px) * np.sign(dollars)
    return pd.DataFrame({"weight": w, "price": px, "target $": dollars, "shares": shares,
                         "actual $": shares * px})


def backtest_weights(w: pd.Series, R: pd.DataFrame, mkt: pd.Series) -> pd.DataFrame:
    """Fixed weights rebalanced weekly over the lookback (in-sample!)."""
    cols = [c for c in w.index if c in R.columns]
    pr = (R[cols] * w[cols]).sum(axis=1)
    return pd.DataFrame({"Portfolio": (1 + pr).cumprod(),
                         "S&P 500": (1 + mkt.reindex(R.index).fillna(0)).cumprod()})
