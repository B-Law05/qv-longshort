"""
data_builder.py
---------------
Pulls Yahoo Finance data for ~1,000 NYSE mid/large caps and writes the files
the Streamlit app reads. Run it in Google Colab (see QV_Builder.ipynb):

    python data_builder.py --n 1000 --min-cap 2e9

Outputs (in ./data):
    universe.parquet   one row per company, every raw QV metric
    history.parquet    annual statement history (for trend charts)
    prices.parquet     ~14 months of daily closes (+ ^GSPC) for charts & PFD
    prices_hist.parquet ~6 years of weekly dividend-adjusted closes (backtest & portfolio)
    panel.parquet      point-in-time QV metrics at every month start (backtest)
    meta.json          build date, counts, settings

The build is resumable: raw Yahoo responses are cached in ./cache, so if Colab
disconnects you can just run it again and it continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from qv_backtest import build_panel
from qv_engine import company_metrics, tidy_statements

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Accept": "application/json, text/plain, */*"}

INFO_KEYS = ["longName", "shortName", "sector", "industry", "exchange", "country",
             "marketCap", "enterpriseValue", "currentPrice", "regularMarketPrice",
             "previousClose", "sharesOutstanding", "shortPercentOfFloat",
             "heldPercentInsiders", "heldPercentInstitutions", "beta",
             "dividendYield", "trailingAnnualDividendYield", "trailingPE", "forwardPE", "priceToBook",
             "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "longBusinessSummary",
             "website", "fullTimeEmployees", "recommendationKey",
             "targetMeanPrice", "financialCurrency"]


# ---------------------------------------------------------------------------
# 1. Universe: NYSE mid & large caps
# ---------------------------------------------------------------------------
def get_universe(n: int = 1000, min_cap: float = 2e9) -> pd.DataFrame:
    """NYSE-listed stocks sorted by market cap (largest first).

    The ticker list comes from the NASDAQ public screener (it lists every NYSE
    stock); all fundamentals and prices afterwards come from Yahoo Finance.
    Falls back to S&P 500 + S&P 400 constituents filtered to NYSE via Yahoo.
    """
    try:
        url = ("https://api.nasdaq.com/api/screener/stocks?tableonly=true"
               "&limit=10000&offset=0&exchange=NYSE&download=true")
        rows = requests.get(url, headers=UA, timeout=30).json()["data"]["rows"]
        df = pd.DataFrame(rows)
        df["marketCap"] = pd.to_numeric(df["marketCap"], errors="coerce")
        df = df[~df["symbol"].str.contains(r"\^|\s", regex=True, na=True)]
        df["ticker"] = df["symbol"].str.strip().str.replace("/", "-", regex=False)
        df = df[df["marketCap"] >= min_cap].sort_values("marketCap", ascending=False)
        print(f"NASDAQ screener: {len(df)} NYSE stocks ≥ ${min_cap/1e9:.0f}B")
        return df[["ticker", "name", "marketCap"]].head(n).reset_index(drop=True)
    except Exception as e:  # noqa: BLE001
        print("NASDAQ screener unavailable, falling back to S&P 500/400:", e)

    tickers = []
    for url in ["https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"]:
        html = requests.get(url, headers=UA, timeout=30).text
        t = pd.read_html(html)[0]
        col = "Symbol" if "Symbol" in t else t.columns[0]
        tickers += t[col].astype(str).str.replace(".", "-", regex=False).tolist()
    return pd.DataFrame({"ticker": sorted(set(tickers)), "name": None, "marketCap": np.nan})


# ---------------------------------------------------------------------------
# 2. Yahoo pulls (cached, retried, threaded)
# ---------------------------------------------------------------------------
def _insider_summary(t: yf.Ticker) -> dict:
    out = {}
    try:
        ip = t.insider_purchases
        if isinstance(ip, pd.DataFrame) and not ip.empty:
            lab = ip.columns[0]
            ip = ip.set_index(lab)
            shares_col = "Shares" if "Shares" in ip.columns else ip.columns[0]
            def get(label):
                for k in ip.index:
                    if str(k).lower().startswith(label):
                        return pd.to_numeric(ip.loc[k, shares_col], errors="coerce")
                return np.nan
            out["buys"] = get("purchases")
            out["sells"] = get("sales")
            out["net_shares"] = get("net shares")
    except Exception:  # noqa: BLE001
        pass
    return out


def fetch_one(ticker: str, cache_dir: str = "cache", max_tries: int = 4) -> dict | None:
    path = os.path.join(cache_dir, f"{ticker}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    for attempt in range(max_tries):
        try:
            t = yf.Ticker(ticker)
            info = t.info or {}
            raw = {
                "ticker": ticker,
                "info": {k: info.get(k) for k in INFO_KEYS},
                "income": t.income_stmt,
                "balance": t.balance_sheet,
                "cashflow": t.cashflow,
                "insider": _insider_summary(t),
            }
            if raw["info"].get("marketCap") is None and (raw["income"] is None or raw["income"].empty):
                raise ValueError("empty response")
            with open(path, "wb") as f:
                pickle.dump(raw, f)
            return raw
        except Exception as e:  # noqa: BLE001
            wait = 2 ** attempt + random.random() * 2
            if attempt == max_tries - 1:
                print(f"  ✗ {ticker}: {e}")
                return None
            time.sleep(wait)
    return None


def fetch_all(tickers: list[str], workers: int = 6, cache_dir: str = "cache") -> list[dict]:
    os.makedirs(cache_dir, exist_ok=True)
    out, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, tk, cache_dir): tk for tk in tickers}
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            if r:
                out.append(r)
            if done % 50 == 0:
                print(f"  fetched {done}/{len(tickers)}  (ok: {len(out)})")
    return out


def fetch_prices(tickers: list[str], period: str = "14mo", chunk: int = 150) -> pd.DataFrame:
    frames = []
    allt = list(tickers) + ["^GSPC"]
    for i in range(0, len(allt), chunk):
        batch = allt[i:i + chunk]
        for attempt in range(3):
            try:
                px = yf.download(batch, period=period, auto_adjust=True, progress=False,
                                 threads=True)["Close"]
                if isinstance(px, pd.Series):
                    px = px.to_frame(batch[0])
                frames.append(px)
                break
            except Exception as e:  # noqa: BLE001
                print("  price batch retry:", e)
                time.sleep(5 * (attempt + 1))
        print(f"  prices {min(i + chunk, len(allt))}/{len(allt)}")
    prices = pd.concat(frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()]
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    return prices.sort_index()


def fetch_hist_prices(tickers: list[str], period: str = "6y", chunk: int = 150):
    """Weekly unadjusted closes (for point-in-time market cap) and
    dividend-adjusted closes (for returns)."""
    closes, adjs = [], []
    allt = list(tickers) + ["^GSPC"]
    for i in range(0, len(allt), chunk):
        batch = allt[i:i + chunk]
        for attempt in range(3):
            try:
                px = yf.download(batch, period=period, interval="1wk", auto_adjust=False,
                                 progress=False, threads=True)
                c, a = px["Close"], px["Adj Close"]
                if isinstance(c, pd.Series):
                    c, a = c.to_frame(batch[0]), a.to_frame(batch[0])
                closes.append(c)
                adjs.append(a)
                break
            except Exception as e:  # noqa: BLE001
                print("  weekly batch retry:", e)
                time.sleep(5 * (attempt + 1))
        print(f"  weekly history {min(i + chunk, len(allt))}/{len(allt)}")

    def tidy(frames):
        f = pd.concat(frames, axis=1)
        f = f.loc[:, ~f.columns.duplicated()]
        f.index = pd.to_datetime(f.index).tz_localize(None)
        return f.sort_index()
    return tidy(closes), tidy(adjs)


# ---------------------------------------------------------------------------
# 3. Build
# ---------------------------------------------------------------------------
def build(n: int = 1000, min_cap: float = 2e9, out_dir: str = "data",
          cache_dir: str = "cache", workers: int = 6, nyse_only: bool = True,
          backtest: bool = True, lag_days: int = 90) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    uni = get_universe(n=int(n * 1.15), min_cap=min_cap)   # pad: some tickers fail
    tickers = uni["ticker"].tolist()
    print(f"Fetching fundamentals for {len(tickers)} tickers …")
    raws = fetch_all(tickers, workers=workers, cache_dir=cache_dir)

    print("Fetching prices …")
    prices = fetch_prices([r["ticker"] for r in raws])
    market = prices.get("^GSPC")

    rows, hist = [], []
    for r in raws:
        info = r["info"]
        if nyse_only and info.get("exchange") not in (None, "NYQ", "NYSE", "NYS"):
            continue
        h = tidy_statements(r["income"], r["balance"], r["cashflow"])
        if h.empty:
            continue
        px = prices[r["ticker"]] if r["ticker"] in prices else None
        m = company_metrics(h, info, px, market, r.get("insider"))
        m.update({
            "ticker": r["ticker"],
            "name": info.get("longName") or info.get("shortName") or r["ticker"],
            "sector": info.get("sector") or "Unknown",
            "industry": info.get("industry") or "Unknown",
            "summary": (info.get("longBusinessSummary") or "")[:900],
            "website": info.get("website"),
            "employees": info.get("fullTimeEmployees"),
            "analyst_rec": info.get("recommendationKey"),
            "target_price": info.get("targetMeanPrice"),
            "high_52w": info.get("fiftyTwoWeekHigh"),
            "low_52w": info.get("fiftyTwoWeekLow"),
            "fiscal_year": h.index[-1],
        })
        rows.append(m)
        hh = h.copy()
        hh["ticker"] = r["ticker"]
        hh["fiscal_year"] = hh.index
        hist.append(hh.reset_index(drop=True))

    df = pd.DataFrame(rows)
    df = df[df["market_cap"] >= min_cap].sort_values("market_cap", ascending=False).head(n)
    df = df.reset_index(drop=True)
    history = pd.concat(hist, ignore_index=True)
    history = history[history["ticker"].isin(df["ticker"])]
    keep_px = [c for c in prices.columns if c in set(df["ticker"]) or c == "^GSPC"]

    df.to_parquet(os.path.join(out_dir, "universe.parquet"), index=False)
    history.to_parquet(os.path.join(out_dir, "history.parquet"), index=False)
    prices[keep_px].astype("float32").to_parquet(os.path.join(out_dir, "prices.parquet"))
    if backtest:
        print("Fetching ~6 years of weekly prices for the backtest …")
        close_h, adj_h = fetch_hist_prices(df["ticker"].tolist())
        adj_h.astype("float32").to_parquet(os.path.join(out_dir, "prices_hist.parquet"))
        print("Rebuilding point-in-time QV metrics for every month (this takes a few minutes) …")
        panel = build_panel(history, df, close_h, adj_h, adj_h.get("^GSPC"), lag_days=lag_days,
                            min_cap=min_cap)
        panel.to_parquet(os.path.join(out_dir, "panel.parquet"), index=False)
        print(f"  panel: {len(panel):,} company-months, {panel['date'].nunique()} formation dates")

    meta = {
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "companies": int(len(df)),
        "min_market_cap": min_cap,
        "source": "Yahoo Finance via yfinance (ticker list: NASDAQ NYSE screener)",
        "price_start": str(prices.index.min().date()),
        "price_end": str(prices.index.max().date()),
        "lag_days": lag_days,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"✓ Saved {len(df)} companies to {out_dir}/")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--min-cap", type=float, default=2e9)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--all-exchanges", action="store_true")
    ap.add_argument("--no-backtest", action="store_true")
    a = ap.parse_args()
    build(n=a.n, min_cap=a.min_cap, workers=a.workers, nyse_only=not a.all_exchanges,
          backtest=not a.no_backtest)
