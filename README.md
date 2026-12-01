# 📊 QV Long/Short Lab

A Streamlit app that screens ~1,000 NYSE mid & large caps with every chapter of
Gray & Carlisle's *Quantitative Value*, builds a long and a short book, and lets you
dig into any company. All data comes from Yahoo Finance.

**Workflow:** Google Colab (pull data) → GitHub (store code + data) → Streamlit Cloud (host the app)

## What's inside

| Tab | What it does |
|---|---|
| 🧭 Dashboard | KPIs, the Ch 11 checklist funnel, a value-vs-quality map, sector mix, long vs short medians |
| 📈 Long / Short book | Ranked books with reasons, CSV download, **Ch 11 Magic Formula vs QV** comparison |
| 🧮 F-Score lab | QV 10-signal FS score *and* Piotroski 9, F-score inside value quintiles, pass rates by sector, cheap + strong screen |
| 🏭 Sector & industry | Sector scorecard heatmap, distributions, market treemap, industry drill-down, **industry-relative value z-scores** |
| 🔬 Company X-Ray | Verdict badge, 7-pillar radar vs sector, sector percentile bars, FS signal tiles, **Beneish M-score anatomy vs manipulator averages**, statement trends, price vs S&P, Altman gauge, peers |
| ⚔️ Head-to-head | 2–4 companies: overlaid radar, 21-metric table with winners highlighted, win scoreboard, price race, FS signal grid, trend lines |
| 🧪 Backtest | **Point-in-time** test of the sidebar model: monthly/quarterly/semi-annual/annual rebalancing, equal or cap weights, trading costs. Ch 11 replication (QV vs Magic Formula vs value-only vs quality-only vs universe vs S&P), growth of $10k, drawdowns, full stats table (CAGR, Sharpe, Sortino, Calmar, CAPM α/β with t-stat, info ratio), CAPM regression chart, rolling excess return, monthly heatmap, return distribution, sector attribution, holdings explorer per rebalance, parameter-sensitivity heatmap |
| 💼 Portfolio builder | Build from the long book, long + short book, or custom picks. 7 weighting schemes (equal, market cap, inverse vol, risk parity, min variance, max Sharpe, QV score), CAPM / historical / CAPM + QV-alpha expected returns, shrunk covariance, position & sector caps, 130/30-style exposure. Efficient frontier with capital market line, scheme comparison, risk contributions, correlation matrix, Monte Carlo 1-yr fan chart with VaR/CVaR, share-level order ticket (CSV) |
| 📚 Methodology | Every chapter → formula → how it's used |

**Sidebar:** 5 strategy presets, universe filters, PMAN / COMBOACCRUAL / PFD exclusion sliders, minimum FS,
value metric + cutoff, franchise vs strength weight, signal tilt, sector-neutral ranking, book sizes, and
six short-score weights.

## Files

```
app.py               Streamlit app
qv_engine.py         All QV calculations (shared by Colab and the app)
qv_backtest.py       Point-in-time panel build, backtest engine, statistics
qv_portfolio.py      Expected returns, covariance, optimizers, frontier, Monte Carlo
data_builder.py      Yahoo Finance download + metric build
QV_Builder.ipynb     Colab notebook: runs the build and pushes data/ to GitHub
requirements.txt     Packages for Streamlit Cloud
.streamlit/config.toml  Dark theme
data/                Created by the notebook (universe, history, prices, prices_hist, panel, meta)
```

## Setup (one time)

1. **GitHub:** create a new repo (e.g. `qv-longshort`) → *Add file → Upload files* → drag in everything
   from this folder (keep the `.streamlit` folder) → Commit.
2. **Token:** GitHub → Settings → Developer settings → Fine-grained tokens → new token with
   *Contents: Read and write* on the repo.
3. **Colab:** open `QV_Builder.ipynb` in Colab (File → Open notebook → GitHub tab, or upload it).
   Add the token under 🔑 Secrets as `GITHUB_TOKEN`, set `GITHUB_USER` / `REPO` in the first cell,
   then *Runtime → Run all*. Start with `N_COMPANIES = 100` to test, then 1000 (~40–70 min including the
   backtest panel).
4. **Streamlit:** share.streamlit.io → Create app → your repo, branch `main`, file `app.py` → Deploy.

To refresh the data, re-run the notebook; Streamlit redeploys when the push lands.

## Notes

- **Backtest honesty:** each rebalance only uses statements filed ≥90 days earlier and prices up to that date.
  Yahoo keeps ~4 fiscal years, so the test covers roughly the last 2½ years, and the universe is today's NYSE
  list (survivorship bias). Treat it as a sanity check, not proof.

- Yahoo gives ~4 years of annual statements, so the book's 8-year franchise-power measures use all years available.
- PFD uses annual net income ÷ 4 as the quarterly proxy; distress inputs use ~14 months of daily prices.
- The ticker *list* comes from NASDAQ's public NYSE screener (falls back to S&P 500/400); every number comes from Yahoo.
- The short book is an extension of the book's logic (expensive + weak quality + red flags). Not investment advice.
