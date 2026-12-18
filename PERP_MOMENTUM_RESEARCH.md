# Multi-Asset Long-Only Perpetual Momentum

Status: research backtest. The live layer remains spot long-only. The perp research path is also
long-only now; all short-sleeve code and reports were removed after the short experiments failed
walk-forward validation.

## 1. What is implemented

- `src/perp/data.py` — Binance USDⓈ-M perpetual klines and funding history with local caching.
- `src/perp/universe.py` — point-in-time monthly top-10 universe from a 20-coin candidate pool,
  ranked by trailing 30-day dollar volume, with an 8/12 entry-exit buffer and 2-month minimum
  hold; new listings need 30 daily observations.
- `src/perp/momentum.py` — long-only cross-sectional Momentum portfolio backtester with fees,
  slippage, historical funding, volatility targeting, and a hard gross cap.
- `src/perp/attribution.py` — trade-episode and PnL attribution.
- Production research scripts:
  - `scripts/walk_forward_perp_xs_rolling.py` — 2y/6m/6m rolling walk-forward and ensemble.
  - `scripts/combine_perp_timeframes.py` — 4h + 1h blend.
  - `scripts/blend_core_satellite.py` — 1h core + perp satellite allocation.
  - `scripts/analyze_perp_ensemble.py` — monthly/time concentration.
  - `scripts/build_portfolio_report.py` — HTML report with trades, activity, and per-coin charts.

## 2. Current strategy

- Universe: 20 candidates, monthly dynamic top 10.
- Signals: cross-sectional long-only Momentum.
  - ROC over 16h (`4` 4h bars / `16` 1h bars);
  - close above a 1500h SMA;
  - rank eligible names by `ROC / realized volatility`;
  - long the top `N` names, equal weight.
- Grid: thresholds 2% / 3.5% / 5.5% × N = 1 / 2 / 3, equal-weight ensemble.
- 4h and 1h ensembles are blended 50/50.
- Portfolio: 40% 1h BTC long-only core + 60% perp satellite.
- Costs: 0.05% fee + 0.02% slippage per side; historical funding.
- No shorting. No leverage above the configured gross cap (default 1x).

## 3. Current results

Rolling 2y/6m/6m OOS, dynamic universe, long-only:

| Variant | CAGR | Vol | Sharpe | Max DD | 2x-cost CAGR | 2x-cost Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| 4h ensemble | 6.77% | 10.74% | 0.66 | -9.63% | 3.39% | 0.36 |
| 1h ensemble | 15.01% | 10.74% | 1.36 | -15.07% | 6.73% | 0.66 |
| 4h+1h blend | 10.93% | 9.87% | 1.10 | -9.83% | 5.15% | 0.56 |
| 40% core / 60% satellite | 12.26% | 10.77% | 1.13 | -6.83% | 8.72% | 0.83 |

Full dynamic report period (2020-10 → 2026-12):

| Scope | CAGR | Vol | Sharpe | Max DD |
|---|---:|---:|---:|---:|
| Core, report period | 19.49% | 18.23% | 1.07 | -17.48% |
| Satellite | 12.61% | 11.73% | 1.07 | -24.31% |
| **40% core / 60% satellite** | **15.74%** | **11.88%** | **1.29** | **-16.75%** |

Last two years (2024-12 → 2026-12):

| Scope | CAGR | Sharpe | Max DD |
|---|---:|---:|---:|
| Core | 8.28% | 0.56 | -12.22% |
| Satellite | -1.68% | -0.14 | -14.95% |
| Combined 40/60 | 2.46% | 0.28 | -10.63% |

Trading activity:

| Period | Trades | Trades/Month | Win rate | PF | Median hold |
|---|---:|---:|---:|---:|---:|
| Full report | 2,019 | 27.3 | 37.5% | 1.63 | 24h |
| Last 2 years | 465 | 19.4 | 35.5% | 1.67 | 24h |

## 4. Data limitations

- Binance BTC spot 1h starts 2017-08 (about 9.3 years).
- Perps start 2019–2020; a constant 20-coin universe starts 2020-09.
- A true 10-year combined perp backtest is not possible with exchange history.
- The fixed top-10 basket is a hindsight upper bound; the dynamic universe is the realistic
  baseline.

## 5. Limitations

- No margin, liquidation, borrow, or exchange position-mode modeling.
- Close-to-close returns; no maker queue, partial fills, or order-book impact.
- These are limits of the legacy vectorized long-only momentum study in
  `src/perp/momentum.py`. For isolated/cross margin, leverage, liquidation, funding,
  and intrabar stop research, use the separate `src/perp_backtest/` engine; its
  accounting rules and limitations are documented in
  [`PERP_CONTRACT_BACKTEST.md`](PERP_CONTRACT_BACKTEST.md).
- The satellite is event-driven and has high time concentration.
- The last two years are weak; this is not a steady monthly return stream.
- The report is research-only; no perp live execution path exists.

## 6. Reproduce

```bash
# Rolling long-only dynamic universe
python scripts/walk_forward_perp_xs_rolling.py

# 4h + 1h blend
python scripts/combine_perp_timeframes.py \
  --equity-a results/wf_longonly_4h_ensemble_oos_equity.csv \
  --equity-b results/wf_longonly_1h_ensemble_oos_equity.csv

# Core / satellite allocation
python scripts/blend_core_satellite.py \
  --core-data data/historical/btc_1h_3650d.csv \
  --satellite-equity results/perp_mtf_longonly_1x_equity.csv \
  --satellite-2x-equity results/perp_mtf_longonly_2x_equity.csv

# HTML report
python scripts/build_portfolio_report.py
```
