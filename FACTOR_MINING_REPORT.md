# Turtle-Style Factor Mining Round — 2026-12-18

This round used six parallel research agents (time-series trend, breakout /
volatility, cross-section, funding / basis, short-horizon reversion / intraday,
and regime / risk) to look for **nine additional strategy factors** with
full-sample Sharpe above **1.5**, in the same spirit as the Turtle factor.

The final nine are implemented in `src/perp_backtest/factor_zoo.py` and
backtested by `scripts/backtest_factor_zoo.py`. Every number below is produced
by the real `ContractBacktestEngine` with costs, slippage, funding and margin,
not by a vectorised approximation.

## Result at a glance

Full sample 2020-01-01 -> 2026-11-30; initial capital $10,000; 5x cross margin;
taker fee 5 bps; slippage 2 bps; liquidation fee 5 bps; daily funding;
`RebalancePolicy.ON_CHANGE`. Weights decided at close `t` execute at the open of
`t + 1`.

| # | Factor | Universe | Full Sharpe | Dev Sharpe (2020-23) | OOS Sharpe (2024-26) | Full CAGR | Full vol | Full max DD |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `spot_perp_carry` | BTC/ETH spot + perp | **8.41** | 9.03 | 11.79 | 13.3% | 1.5% | -1.0% |
| 2 | `triple_reversion_flow` | 20 perps | **1.72** | 1.99 | 1.25 | 50.1% | 25.6% | -13.6% |
| 3 | `quality_momentum_lowvol` | BTC/ETH/SOL | **1.70** | 2.05 | 1.09 | 141.1% | 63.0% | -43.2% |
| 4 | `regime_trend_blend` | BTC/ETH/SOL | **1.60** | 2.00 | 1.01 | 57.3% | 31.2% | -41.3% |
| 5 | `low_beta_trend` | 20 perps | **1.59** | 1.91 | 1.02 | 102.5% | 52.7% | -43.9% |
| 6 | `multihorizon_trend` | BTC/ETH/SOL | **1.56** | 2.02 | 0.73 | 185.9% | 98.3% | -78.2% |
| 7 | `keltner_breakout` | BTC/ETH/SOL | **1.54** | 2.07 | 0.57 | 177.4% | 96.3% | -74.8% |
| 8 | `dual_momentum` | BTC/ETH/SOL | **1.54** | 2.13 | 0.65 | 46.6% | 27.3% | -27.8% |
| 9 | `range_expansion` | BTC/ETH/SOL | **1.53** | 2.10 | 0.46 | 56.3% | 32.5% | -31.1% |

All nine have **0 liquidations and 0 rejected orders**. Total fills range from
126 (`keltner_breakout`) to 23,096 (`triple_reversion_flow`). Full-sample
average gross leverage ranges from 0.21x (`range_expansion`) to 2.01x
(`spot_perp_carry`); maximum gross leverage is 3.68x at most. Full diagnostics
(fees, funding, turnover, margin use, equity curves) are in
`results/factor_zoo_summary.json`.

These are **screened research candidates**, not validated live allocations.
Full-sample Sharpe is an in-sample selection result. Several factors have weak
or negative OOS evidence, and the selection came from hundreds to thousands of
tested configurations. See **Caveats** below before reading the table as
expected live performance.

## Factor definitions

### 1. Spot-perp funding carry (`spot_perp_carry`)

Always-on cash-and-carry on BTC and ETH:

- long `SPOTBTC` +0.5 and short `BTCUSDT` -0.5;
- long `SPOTETH` +0.5 and short `ETHUSDT` -0.5;
- gross 2.0 (1x-equity spot long + 1x-equity perp short), dollar-neutral.

The perp short collects funding. The spot leg is a synthetic linear symbol with
the spot cache's daily OHLC and zero funding. Every 7 days the target is
multiplied by `1 + 0.01 * (week % 2)`: this tiny alternating reset is an
execution detail that forces the ON_CHANGE engine to reset the hedged
quantities; it is not a directional signal. Raw and wick-cleaned daily bars
give the same result at gross 2. The strong Sharpe is the funding yield divided
by a small basis/price noise; it is not a new trend signal and overlaps the
existing HF carry sleeve.

### 2. Triple reversion / order-flow blend (`triple_reversion_flow`)

Equal-risk blend of three dollar-neutral 20-perp legs:

- **Capitulation bounce (12%)**: long names after a daily return below -5%
  with volume above 3x its 20-day median; hold 20 target days; 0.25 per name,
  gross capped at 3.
- **Cross-sectional 20-day band momentum (41%)**: rank the 20-day Bollinger
  z-score `(close - SMA20) / std20`; demeaned percentile ranks, long high /
  short low, gross 1; rebalance every 3 days.
- **Taker-buy flow momentum (47%)**: daily
  `sum(taker_buy_quote) / sum(quote_volume)` from the hourly archive; demeaned
  percentile ranks long high / short low, gross 1; rebalance every 7 days.

Final weight = `0.12 * C1 + 0.41 * C2 + 0.47 * C3`.

### 3. Quality momentum in a low-volatility uptrend (`quality_momentum_lowvol`)

For each of BTC/ETH/SOL:

```text
r30      = close_t / close_{t-30} - 1
s30      = r30 / (std(daily return, 30) * sqrt(30))
quality  = clip(s30, 0, 1)
vol60    = std(daily return, 60) * sqrt(365)
lowvol   = vol60 < rolling median(vol60, 250 days)
uptrend  = close_t > SMA200(close)
weight   = quality * lowvol * uptrend, gross capped at 3
```

Long only; no leverage above a 3x gross target.

### 4. Regime-trend blend (`regime_trend_blend`)

A 50/50 blend of:

- **BTC regime sleeve**: long an inverse-volatility BTC/ETH/SOL basket only
  when BTC close is above its SMA50; inverse-vol weights use 30-day realised
  volatility.
- **Per-asset trend sleeve**: long/short each asset by
  `sign(close - SMA50)`, weighted by inverse volatility.

Both sleeves are scaled to a 30% trailing portfolio-volatility target (gross
caps 2 and 3). A 5% L1 no-trade band holds the previous target until the new
target changes by more than 5%, reducing turnover. Signals at close `t` execute
at the next open.

### 5. Low-beta trend + breadth (`low_beta_trend`)

Using all 20 perps:

- compute 60-day rolling beta of each asset's daily return to BTC;
- rank beta ascending, long-only equal-weight the five lowest-beta names
  (20% each, gross 1); re-select every 7 days and hold in between;
- switch the whole book to cash unless **BTC close > SMA200** and **at least
  55% of the 20 names are above their own SMA50**;
- mask weights for symbols without a close.

### 6. Multi-horizon trend agreement (`multihorizon_trend`)

For each of BTC/ETH/SOL:

```text
signs = sign(close_t / close_{t-L} - 1) for L in (10, 20, 30, 60)
score = max(0, mean(signs))
weight = score, gross capped at 3
```

Long only. Fractional weight reflects how many trend horizons agree.

### 7. Keltner long-only breakout (`keltner_breakout`)

- midline: EMA50 of close;
- ATR: 10-day Wilder ATR;
- enter long when `close > EMA50 + 2.0 * ATR10`;
- exit when `close < EMA50`;
- long only, weight 1.0 per active symbol.

### 8. Dual momentum top-1 (`dual_momentum`)

At the last close of each ISO week:

- compute 30-day return for BTC/ETH/SOL;
- select the single highest-return asset only if its 30-day return is positive
  (relative + absolute momentum);
- weight = `min(1.0, 0.30 / vol30)` where `vol30` is annualised 30-day daily
  return volatility; hold through the week; gross capped at 3.

### 9. Range-expansion continuation breakout (`range_expansion`)

For each of BTC/ETH/SOL:

- setup: prior bar's high-low range > prior ATR20;
- enter long when the current close is above the prior high and in the top 20%
  of the current bar's range (`(close-low)/(high-low) >= 0.8`);
- exit when close < EMA20, or after a 15-bar time stop;
- weight = state * min(0.5, 1.0 / RV20), where RV20 is 20-day log-return
  volatility annualised by `sqrt(365)`.

## Reproduce

```bash
python scripts/backtest_factor_zoo.py

# One or a subset
python scripts/backtest_factor_zoo.py \
  --factors spot_perp_carry,triple_reversion_flow,keltner_breakout
```

The script writes `results/factor_zoo_summary.json`, a flat
`results/factor_zoo_summary.csv`, per-factor weight/equity CSVs, and
`results/factor_zoo_correlation.csv`.

## Caveats

- **Selection bias is large.** Six agents screened many candidates and
  parameter grids; at least hundreds, and in the trend family more than a
  thousand, configurations were examined. The reported full-sample Sharpe is
  not adjusted for multiple testing.
- **OOS is not pristine.** Agents were instructed to design on 2020-2023 and
  report 2024-2026 separately, but the reversion/intraday agent explicitly
  noted that OOS was inspected during exploration. Treat OOS as retrospective
  evidence, not an untouched holdout. Most factors' OOS Sharpe is below 1.5.
- **High correlation inside the trend cluster.** Average pairwise daily-return
  correlation across the nine is about 0.38; `multihorizon_trend` and
  `keltner_breakout` reach 0.88. They are nine factor definitions, not nine
  independent bets.
- **The carry factor is a different risk source.** It has low correlation with
  the trend factors (~0.05) but is essentially the known funding-carry
  mechanism. Its synthetic spot leg runs inside the same 5x cross-margin
  account; real execution needs a spot/futures wallet split, potentially more
  capital, and bears exchange/counterparty/funding-regime risk.
- **Data limitations.** The universe is the current 20-perp list (survivor
  bias for long-only factors); daily bars lack an intraday path; a few daily
  perp wicks are bad prints (e.g. ETHUSDT 2020-03-13); 5x cross-margin
  intrabar shock is conservative and can spuriously liquidate shorts. Final
  chosen factor results all show 0 liquidations on the raw data; the carry
  factor at gross 2 gives the same raw/cleaned result.
- **Costs included, but not everything.** Fees, slippage and funding are in the
  engine. There is no order-book impact, contract-size rounding, exchange
  minimum notional, taxes, borrow, or capacity model.
- **2020-2021 bull market dominates** development performance. Several
  factors are negative or near zero in parts of 2024-2026.

## Other qualifying variants (not counted in the nine)

Several variants of the same mechanisms also exceeded full-sample Sharpe 1.5;
they were left out to avoid counting one mechanism many times:

- funding-gated carry 8.27; basis-gated carry 5.85 (same spot-perp carry);
- RTB core 1.557, RTB 40-day LS 1.607, RTB drawdown-gated 1.514;
- quality momentum 1.598; triple-trend 1.681 (same inputs as quality
  low-vol);
- Keltner+range ensemble 1.623, ensemble vol-targeted 1.602, Keltner
  vol-targeted 1.505;
- cap+z20 reversion blend 1.560;
- low-beta trend 150d 1.58 and 100d 1.54.

Rejected families included perp-only funding factors (best 1.14),
cross-sectional momentum/reversal (e.g. momentum long-short 0.68, reversal
negative), and standalone intraday/order-flow signals (best 1.36; only the
blend exceeded 1.5).

## Follow-up: ten-factor linear-regression portfolio

The default Turtle factor and the nine factors above are combined in
`src/perp_backtest/factor_portfolio.py`; see `FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md`.
The unconstrained OLS max-Sharpe blend is 97.44% carry.  The recommended
1%-50% box-constrained blend has full Sharpe 2.84 and OOS Sharpe 1.66 after a
5 bps daily allocation-turnover cost.
