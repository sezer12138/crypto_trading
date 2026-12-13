# Multi-Asset Long/Short Perpetual Momentum

Status: research backtest, not a live strategy. The live layer remains spot-only long/flat.

> **Correction:** earlier XS results did not select short positions because ineligible names
> were ranked at `-inf`, which occupied the bottom short ranks. This is fixed in
> `src/perp/momentum.py`. Sections 11–12 and the regenerated dynamic reports below include
> shorts. Tables in earlier sections are **legacy pre-fix results** and should not be cited as
> current short-capable performance.

## 1. What was added

- `src/perp/data.py` — Binance USDⓈ-M perpetual klines and historical funding rates with
  local CSV caching.
- `src/perp/momentum.py` — multi-asset long/short Momentum portfolio backtester with fees,
  slippage, funding, volatility targeting, and two portfolio modes:
  - `ts`: time-series long/short per asset;
  - `xs`: cross-sectional long top-N / short bottom-N.
- `scripts/backtest_perp_momentum.py` — CLI runner that fetches a 10-coin universe, runs one
  or both modes, and saves equity, per-year returns, JSON metrics, and a PNG chart.
- `tests/test_perp_momentum.py` — signal direction, costs/funding, cross-sectional selection,
  and finite-metric tests.

Default universe: BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK, DOT (USDT-margined perps).

## 2. Design

- Signals use closed candles only; weights are applied to the next bar return (`weights.shift(1)`).
- Long/short Momentum:
  - long when ROC > threshold, momentum > 0, and close > trend SMA;
  - short when ROC < -threshold, momentum < 0, and close < trend SMA;
  - optional hold-until-opposite behavior for time-series mode.
- Sizing:
  - per-asset volatility target (`target_vol / realized_vol`), capped by `max_asset_weight`;
  - optional portfolio volatility proxy scaling;
  - `gross_leverage` is a hard cap on `sum(abs(weight))`, including after portfolio-vol scaling.
    Default `1.0` means no leverage above 100% notional.
- Costs:
  - fee + slippage on turnover (default 0.05% + 0.02% per side);
  - historical funding applied at funding timestamps, sign-aware (long pays positive funding,
    short receives it).
- Metrics: CAGR, annualized vol, Sharpe, max drawdown, Calmar, average/max gross exposure,
  % time invested, turnover, fee/funding drag, position changes, per-year returns.

Default 4h parameters are time-equivalent to the 1h Momentum defaults:

```text
ROC 16h      -> 4 bars
momentum 12h -> 3 bars
trend 1500h  -> 375 bars
vol 720h     -> 180 bars
threshold 5.5%
```

## 3. Five-year results (Dec 2021 – Dec 2026, 4h, 10 symbols)

Baseline: current 1h long-only BTC Momentum:

| Metric | Value |
|---|---:|
| Total return | +95.72% |
| CAGR | 14.38% |
| Sharpe | 0.71 |
| Max DD | -15.42% |
| Round trips | 21 |

Perp variants:

| Variant | Total | CAGR | Vol | Sharpe | Max DD | Avg/max gross | Time invested | Fee drag | Funding |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| TS, vol target 20%, threshold 2% | +62.06% | 10.14% | 14.85% | 0.72 | -20.24% | 28.5% / 58.2% | 96.6% | 6.13% | 4.83% |
| XS, vol target 20%, threshold 5.5% | +68.05% | 10.94% | 11.68% | **0.95** | **-12.51%** | 3.7% / 51.8% | 15.0% | 8.78% | 2.10% |
| XS, vol target 20%, threshold 2% | +70.16% | 11.22% | 15.68% | 0.76 | -23.61% | 11.5% / 65.5% | 41.4% | 26.05% | 5.84% |
| TS, no portfolio vol target, threshold 5.5% | +66.80% | 10.78% | 52.80% | 0.46 | -64.12% | 96.5% / 100% | 99.7% | 7.69% | 17.97% |

Sharpe is the standard annualized mean/std ratio of net returns. "Time invested" is the share of
bars with non-zero gross exposure.

## 4. Interpretation

1. **Adding symbols and shorting does not automatically beat the 1h long-only strategy.**
   The naive time-series long/short portfolio has much higher volatility and drawdown; its
   Sharpe is lower.
2. **Volatility targeting is mandatory.** Without it, the 10-asset long/short portfolio ran at
   ~53% annualized vol and -64% drawdown.
3. **Cross-sectional mode is the more interesting direction.** The high-threshold variant has
   the best Sharpe and drawdown, but it is invested only a small fraction of the time
   (average gross exposure 3.7%), so returns come from a few concentrated periods. That is not
   yet enough evidence for live trading.
4. **Costs and funding matter.** XS low-threshold variants pay 26% fee drag and 5.8% funding
   drag over five years; high-turnover cross-sectional rebalancing is fee-sensitive.
5. **Shorting crypto momentum at 4h did not help risk-adjusted returns** in this sample. It
   added volatility and funding cost without a matching return improvement.

The best XS result has a higher Sharpe than the 1h baseline but lower CAGR, lower exposure, and
a short sample. It is a candidate for a **satellite/diversifier**, not a replacement for the
validated 1h Momentum.

## 5. Walk-forward: 3 years train / 1 year validation / 1 year test

Windows (UTC):

| Split | Start | End |
|---|---|---|
| Train | 2021-12-14 | 2024-12-14 |
| Validation | 2024-12-14 | 2025-12-14 |
| Test | 2025-12-14 | 2026-12-13 |

Grid: threshold 2.0% / 3.5% / 5.5% × N = 1 / 2 / 3 / 4 per side, 4h, 20% portfolio
vol target, 1x gross, 0.05% fee + 0.02% slippage per side. Selection uses **validation
Sharpe only** (positive validation return, DD > -30%, time invested > 3%); test is not used
for selection.

Selected config: **threshold 2.0%, N=1** (long top 1, short bottom 1).

| Split | CAGR | Sharpe | Max DD | Time invested |
|---|---:|---:|---:|---:|
| Train | 15.11% | 0.83 | -21.73% | 41.8% |
| Validation | 8.48% | 0.65 | -13.97% | 34.1% |
| Test | 17.50% | 1.16 | -9.37% | 26.4% |
| Test, 2x fees + 2x funding | 11.75% | 0.82 | -9.95% | — |

Selected config per year:

| Year | Return | Sharpe | Max DD | Time invested |
|---|---:|---:|---:|---:|
| 2022 (bear) | -2.09% | -0.05 | -19.01% | 32.9% |
| 2023 | +13.46% | 0.71 | -21.73% | 44.1% |
| 2024 (bull) | +32.73% | 1.52 | -13.36% | 50.7% |
| 2025 | +12.46% | 0.90 | -13.97% | 31.6% |
| 2026 (chop) | +17.46% | 1.18 | -9.37% | 27.7% |

### The important negative result

The best validation config is **not** the best train or test config:

| Split | Best config by Sharpe | Sharpe |
|---|---|---:|
| Train | threshold 5.5%, N=2 | 1.12 |
| Validation | threshold 2.0%, N=1 | 0.65 |
| Test (diagnostic only) | threshold 3.5%, N=4 | 1.94 |

Threshold and N rankings flip between periods. The selected 2%/N=1 config had a positive test
(17.5% CAGR, 1.16 Sharpe, -9.4% DD; still positive at 2x costs), but that is **one test year**
and the parameter choice is not stable. This is evidence of regime dependence, not a validated
edge.

Reproduce:

```bash
python scripts/walk_forward_perp_xs.py \
  --thresholds 0.02,0.035,0.055 --n-values 1,2,3,4
```

Outputs: `results/walk_forward_perp_xs_grid.csv`, `results/walk_forward_perp_xs_summary.json`.

## 6. Rolling 2y/6m/6m walk-forward and parameter ensemble

The single 3/1/1 split selected a different parameter in each period. To test this more
honestly, run a rolling 2-year train / 6-month validation / 6-month test, stepped every
6 months. Five folds fit inside the 5-year data; the stitched out-of-sample period is
2024-06-14 to 2026-12-13.

Grid: thresholds 2.0% / 3.5% / 5.5% × N = 1 / 2 / 3 per side (9 configs). Selection per fold
uses validation Sharpe; the **ensemble** is a fixed equal-weight average of all 9 configs and
does not use validation selection at all.

### Fold-selected OOS vs fixed ensemble

| Approach | Total | CAGR | Vol | Sharpe | Max DD | Time invested | Fee drag | Funding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Select best config per fold | +1.04% | 0.41% | 13.12% | 0.10 | -16.33% | 28.5% | 9.81% | 1.37% |
| Equal-weight ensemble, 1x costs | **+39.72%** | **14.33%** | 11.61% | **1.21** | **-9.92%** | 38.9% | 7.92% | 1.33% |
| Equal-weight ensemble, 2x costs | +27.39% | 10.18% | 11.60% | 0.89 | -10.44% | 38.9% | 15.84% | 2.65% |

The selected-per-fold approach is essentially flat out of sample, while the fixed ensemble is
positive in every year:

| Year | Return | Sharpe | Max DD |
|---|---:|---:|---:|
| 2024 (Jun–Dec) | +11.03% | 1.35 | -9.23% |
| 2025 | +6.10% | 0.63 | -9.92% |
| 2026 | +18.60% | 1.72 | -6.88% |

### Return concentration

For the ensemble over the OOS period:

| Statistic | Value |
|---|---:|
| Trades | 2,522 |
| Total PnL | 3,881 USDT |
| Top 5 trades | 454 USDT (11.7% of total) |
| Top 10 trades | 781 USDT (20.1% of total) |
| Top 5 share of positive PnL | 3.7% |
| Win rate | 49.6% |

This is not a "few lucky trades" result: the top 10 trades account for about one fifth of total
PnL and the win rate is close to 50%. The equity curve is still stepwise, however: gains are
concentrated in a few weeks/months, so time concentration remains a risk even when trade
concentration is moderate.

![XS ensemble stitched OOS](results/walk_forward_perp_xs_rolling_ensemble_oos.png)

### Interpretation

- **Single-parameter selection is not reliable.** The selected config changes across folds and
  the stitched selection OOS is flat.
- **The ensemble is the useful result.** Averaging thresholds and breadth removes the
  selection decision and is positive in every OOS year, including at 2x costs.
- **The ensemble still has caveats:** the thresholds were informed by earlier full-sample
  research, the OOS period is only 2.5 years, and there is no maker/margin model. Treat it as a
  research candidate, not a live strategy.

Reproduce:

```bash
python scripts/walk_forward_perp_xs_rolling.py \
  --train-years 2 --validation-months 6 --test-months 6 --step-months 6 \
  --thresholds 0.02,0.035,0.055 --n-values 1,2,3
```

Outputs: `results/walk_forward_perp_xs_rolling_grid.csv`, `_folds.csv`, `_summary.json`.

## 7. Time concentration and capital efficiency

### Monthly contribution

For the target-20% ensemble OOS curve (31 months):

| Statistic | Value |
|---|---:|
| Positive months | 51.6% |
| Best month | +22.12% (Nov 2024) |
| Worst month | -4.72% (Oct 2024) |
| Top 3 months PnL | 4,014 USDT |
| Top 5 months PnL | 4,881 USDT |
| Top 3 share of total PnL | **101.0%** |
| Top 5 share of total PnL | **122.9%** |
| Effective number of months | **6.0** |

The top-three months account for more than 100% of total PnL because all other months are net
negative. The equity curve is stepwise: the ensemble is not a steady monthly return stream; it
waits for rare broad momentum episodes and earns most of its return in a few months.

![Monthly contribution](results/perp_ensemble_monthly.png)

This is the main weakness of the XS ensemble: trade concentration is moderate (top 10 trades
~20% of PnL), but **time concentration is extreme**.

### Capital efficiency variants

Raising the portfolio volatility target scales exposure and return, but does not fix time
concentration:

| Portfolio vol target | CAGR | Vol | Max DD | Avg gross | 2x-cost CAGR | Top-3 month share |
|---|---:|---:|---:|---:|---:|---:|
| 20% | 14.33% | 11.61% | -9.92% | 6.8% | 10.18% | 101.0% |
| 30% | 21.45% | 17.28% | -14.46% | 10.0% | 14.98% | 102.7% |
| 40% | 28.22% | 22.64% | -18.63% | 13.0% | 19.46% | 104.8% |

Sharpe stays roughly 1.21 in all three; the higher target is mostly leverage on the same signal.
The top-3 month share even rises because the same few months are scaled up.

### What to optimize instead

1. **Treat XS as a satellite, not a full-capital strategy.**  
   Allocate 10–30% of capital to XS at a 20–30% vol target, and keep the rest in the 1h core,
   funding carry, or cash. Idle cash is a feature of a rare-event strategy; forcing it to be
   fully invested would add leverage and drawdown without adding signal.

2. **Use a second, low-correlation strategy.**  
   The 1h long-only Momentum and funding/basis carry are better uses of idle capital than
   increasing XS leverage. Measure the blended portfolio's correlation and drawdown.

3. **Increase the opportunity set, not the leverage.**  
   Add more liquid perps, a 1h XS variant, or a second timeframe. More independent signals can
   raise time invested; leverage cannot.

4. **Use dynamic risk budgeting.**  
   Scale XS up when signal breadth is high and down when only one or two assets qualify. Do not
   use a fixed higher vol target through dead periods.

5. **Only add margin/leverage after a liquidation model.**  
   If gross is raised above 1x, the backtest must include maintenance margin, liquidation, and
   funding on margin. The current results use 1x and no liquidation model.

## 8. Expanding the universe and adding 1h

We tested the three proposed fixes against the same rolling 2y/6m/6m harness:

1. expand from 10 to 20 large/liquid USDT perps;
2. add a 1h XS version;
3. blend 4h and 1h ensembles.

### Results

| Variant | CAGR | Vol | Sharpe | Max DD | 2x-cost CAGR | 2x-cost Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| 4h Top10, N=1/2/3 | 14.33% | 11.61% | 1.21 | -9.92% | 10.18% | 0.89 |
| 1h Top10, N=1/2/3 | 17.09% | 11.99% | 1.38 | -17.31% | 7.26% | 0.64 |
| 4h Top20, N=1/2/3 | 8.53% | 14.94% | 0.62 | -16.21% | 3.15% | 0.28 |
| 4h Top20, N=3/5/7 | 7.86% | 13.81% | 0.62 | -13.64% | 2.62% | 0.26 |
| 1h Top20, N=1/2/3 | 15.15% | 15.71% | 0.98 | -31.28% | 1.85% | 0.20 |
| 1h Top20, N=3/5/7 | 10.93% | 14.51% | 0.79 | -29.37% | -1.92% | -0.06 |
| **50/50 4h+1h Top10 blend** | **15.83%** | **10.63%** | **1.43** | **-10.41%** | **8.83%** | **0.85** |

The 50/50 blend correlation is 0.63. It improves Sharpe and drawdown vs either timeframe
alone, and remains positive at 2x costs. It is the best risk-adjusted variant tested.

### What did not work

- **Top20 expansion did not help.** More symbols diluted signal quality, increased correlation
  and fees, and lowered risk-adjusted returns. More symbols are not automatically more
  independent opportunities.
- **1h alone is more return but more fragile.** 1h Top10 has a higher CAGR than 4h, but a much
  larger drawdown and weaker 2x-cost performance. Its fee drag is 20.4% vs 7.9% for 4h.
- **The multi-timeframe blend helps, but does not solve time concentration.** The blend's top-3
  month share is 100.6% at 1x (HHI 0.216, effective 4.6 months) and 160.6% at 2x. It is still a
  rare-episode strategy.

### Implication

The best tested portfolio is the **4h + 1h Top10 blend**, not a larger universe and not a
higher-vol single timeframe. It still has low average gross exposure and high time concentration,
so it remains a satellite candidate; it does not fix the capital-efficiency problem by itself.

## 9. Core + satellite allocation

The integrated portfolio uses:

- **Core**: 1h BTC long-only Momentum (1500h trend, 720h vol target, 5% stop).
- **Satellite**: 50/50 blend of the 4h and 1h XS perp ensembles (20% portfolio vol target,
  1x gross).

Over the common OOS window (2024-06-16 → 2026-12-13, 911 daily observations):

| Component | CAGR | Vol | Sharpe | Max DD |
|---|---:|---:|---:|---:|
| Core only | 13.52% | 16.85% | 0.84 | -12.22% |
| Satellite only | 15.82% | 10.64% | 1.43 | -10.41% |

Daily correlation: **0.368**.

### Weight search

| Satellite weight | CAGR | Vol | Sharpe | Max DD | 2x-satellite CAGR | 2x-satellite Sharpe |
|---:|---:|---:|---:|---:|---:|---:|
| 20% | 14.22% | 14.40% | 1.00 | -9.95% | 12.80% | 0.91 |
| 30% | 14.52% | 13.31% | 1.09 | -8.80% | 12.40% | 0.95 |
| 50% | 15.04% | 11.50% | 1.28 | -7.22% | 11.51% | 1.01 |
| **60%** | **15.26%** | **10.85%** | **1.36** | **-7.09%** | **11.03%** | **1.02** |
| 80% | 15.60% | 10.24% | 1.47 | -8.12% | 9.98% | 0.99 |
| 85% | 15.66% | 10.24% | 1.47 | -8.47% | 9.70% | 0.96 |

- Max Sharpe with 1x satellite costs: **85% satellite** (1.47).
- Max Sharpe with 2x satellite costs: **60% satellite** (1.02).
- Inverse-volatility risk parity is also about **60% satellite**.

### Recommendation

Do not use the 85% peak just because it has the highest in-sample Sharpe. It is almost entirely
the satellite strategy and inherits its time concentration. Use **40% core / 60% satellite** as
the balanced allocation; **50/50** is the conservative variant; **70/30 core/satellite** is the
defensive variant from the earlier plan.

The 40/60 blend still has time concentration: top-3 months account for **104.9%** of total PnL,
HHI 0.208, effective ~4.8 months. The core reduces drawdown but does not turn the satellite into
a steady monthly return stream.

![Core + satellite blend](results/core_satellite_blend.png)

Reproduce:

```bash
python scripts/blend_core_satellite.py \
  --core-data data/historical/btc_1h_1825d.csv \
  --satellite-equity results/perp_mtf_1x_equity.csv \
  --satellite-2x-equity results/perp_mtf_2x_equity.csv
```

## 10. Ten-year request and integrated report

The requested 10-year combined backtest is **not possible with true perp data**:

- BTC spot 1h is available from 2017-08 (about 9.3 years).
- BTC/ETH perps start 2019; most alts start 2019–2020; SOL/AVAX start 2020-09.
- A constant 10-symbol perp universe therefore starts 2020-09 (about 6.2 years).

The integrated report therefore shows:

| Scope | Period | CAGR | Vol | Sharpe | Max DD |
|---|---:|---:|---:|---:|---:|
| Core 1h BTC, max history | 2017-08 → 2026-12 | 18.58% | 17.62% | 1.05 | -17.48% |
| Core, combined period | 2020-09 → 2026-12 | 19.28% | 18.14% | 1.06 | -17.48% |
| Satellite, combined period | 2020-09 → 2026-12 | 17.01% | 12.66% | 1.30 | -25.70% |
| **40% core / 60% satellite** | 2020-09 → 2026-12 | **18.38%** | **12.10%** | **1.45** | **-19.33%** |

The report contains:

- performance summary;
- equity and drawdown;
- monthly returns;
- **all 2,516 trades** (93 core round trips + 2,423 aggregate satellite trades);
- per-coin price curves with entry/exit markers;
- CSV/JSON artifacts.

![Portfolio equity](results/portfolio_10y_equity.png)

Report: `results/portfolio_10y_report.html`.

## 11. Dynamic monthly universe (top 10 by 30-day volume)

The fixed top-10 basket is selected with hindsight. A more realistic test selects the universe
point-in-time:

- candidate pool: 20 large/liquid USDT perps;
- ranking: trailing 30-day average dollar volume (`close * volume` proxy when quote volume is
  not cached);
- rebalance: monthly, using only data available before the month start;
- new listings: require at least 30 daily observations before they can be selected;
- top 10 selected each month; fewer only when the candidate pool has insufficient history.

Universe behavior over 87 monthly selections:

| Statistic | Value |
|---|---:|
| Candidate symbols | 20 |
| Average holdings | 9.5 |
| Average monthly changes | 1.25 |
| Median monthly changes | 1 |
| BTC selection frequency | 86/87 |
| ETH selection frequency | 84/87 |

### Results

| Variant (short-capable, corrected) | CAGR | Vol | Sharpe | Max DD | 2x-cost CAGR | 2x-cost Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| Stable dynamic 4h | 10.88% | 14.36% | 0.79 | -15.08% | 4.53% | 0.38 |
| Stable dynamic 1h | 12.09% | 14.51% | 0.86 | -20.03% | -3.68% | -0.19 |
| Stable dynamic 4h+1h | 11.53% | 12.81% | 0.92 | -12.27% | 0.40% | 0.09 |
| Stable dynamic 40/60 | 12.87% | 11.43% | 1.12 | -7.85% | 5.98% | 0.57 |
| Fixed top-10 4h+1h (upper bound) | 16.71% | 12.80% | 1.27 | -12.70% | 5.10% | 0.45 |

### Interpretation

- **Dynamic selection does not improve returns.** The fixed top-10 result is better, but that is
  partly because the fixed basket was chosen with hindsight.
- **The fixed top-10 backtest has survivorship/selection bias.** It includes coins that are
  liquid and survived to today. The dynamic universe is the more honest baseline.
- Dynamic 1h is similar to fixed 1h, but dynamic 4h is materially worse. Monthly universe
  rotation adds some cost and can drop coins just before they contribute.
- The dynamic 4h+1h blend still has time concentration: top-3 months are 121.4% of total PnL
  (HHI 0.263, effective 3.8 months), worse than the fixed blend.

### Stability-constrained universe

To reduce turnover, the selector now supports:

- enter only if ranked **top 8**;
- keep while ranked **top 12**;
- minimum hold: **2 months**;
- monthly rebalance, 30-day volume lookback, 30-day minimum history.

Over the 60 monthly selections in the 5-year dynamic walk-forward:

| Statistic | Unconstrained dynamic | Stable dynamic |
|---|---:|---:|
| Average holdings | 9.5 | 9.8 |
| Average monthly changes | 1.25 | **0.62** |
| Median monthly changes | 1.0 | **0.0** |

The buffer cuts turnover roughly in half, but it does not improve returns:

| Variant (corrected) | CAGR | Sharpe | Max DD | 2x-cost CAGR | 2x-cost Sharpe |
|---|---:|---:|---:|---:|---:|
| Stable dynamic 4h | 10.88% | 0.79 | -15.08% | 4.53% | 0.38 |
| Stable dynamic 1h | 12.09% | 0.86 | -20.03% | -3.68% | -0.19 |
| Stable dynamic 4h+1h | 11.53% | 0.92 | -12.27% | 0.40% | 0.09 |
| Stable dynamic 40/60 | 12.87% | 1.12 | -7.85% | 5.98% | 0.57 |
| Fixed top-10 4h+1h (upper bound) | 16.71% | 1.27 | -12.70% | 5.10% | 0.45 |

Stability reduces turnover but also removes some of the return. The dynamic universe remains below
the hindsight fixed top-10, which is expected: the fixed basket is the optimistic upper bound.

### Dynamic HTML report

The regenerated report uses the 20-candidate, monthly, stability-constrained universe:

| Scope | Period | CAGR | Vol | Sharpe | Max DD |
|---|---:|---:|---:|---:|---:|
| Core 1h BTC, max history | 2017-08 → 2026-12 | 18.58% | 17.62% | 1.05 | -17.48% |
| Core, combined period | 2020-10 → 2026-12 | 19.49% | 18.23% | 1.07 | -17.48% |
| Dynamic satellite | 2020-10 → 2026-12 | 5.23% | 13.67% | 0.44 | -33.04% |
| **40% core / 60% dynamic satellite** | 2020-10 → 2026-12 | **11.23%** | **12.30%** | **0.93** | **-17.17%** |

Report: `results/portfolio_dynamic_report.html`  
The report includes a Trading Activity section (frequency, win rate, profit factor, holding time,
per-sleeve and per-symbol breakdown) and one clear price chart per coin. Background shading is
the satellite long/short position; arrows show entries/exits for the last 90 days.
Trades: 4,092 (48 core round trips + 4,044 aggregate satellite trades).

Activity: 55.4 trades/month, 38.9% win rate, profit factor 1.40, median holding 24 hours.

**Recommendation:** use the dynamic universe as the realistic research baseline. Do not treat
the fixed top-10 result as a live expectation.

## 12. Last two years (2024-12-13 → 2026-12-13)

The dynamic 40% core / 60% satellite portfolio over the most recent two years:

| Scope | CAGR | Vol | Sharpe | Max DD | Final Equity |
|---|---:|---:|---:|---:|---:|
| Core 1h BTC | 8.28% | 16.86% | 0.56 | -12.22% | 11,727 |
| Dynamic satellite | -5.84% | 12.66% | -0.41 | -25.23% | 8,864 |
| **Combined 40/60** | **-0.02%** | **11.31%** | **0.05** | **-13.55%** | **9,995** |

Trading activity:

| Metric | Value |
|---|---:|
| Trades | 1,226 |
| Trades per month | 51.1 |
| Trades per year | 613.5 |
| Win rate | 39.7% |
| Profit factor | 1.43 |
| Avg win / avg loss | +0.18% / -0.09% |
| Median holding | 24 hours |
| Max win streak | 9 |
| Max loss streak | 16 |

By sleeve:

| Sleeve | Trades | Win rate |
|---|---:|---:|
| Core | 4 | 50.0% |
| Satellite | 1,222 | 39.7% |

The last two years are weak: the satellite lost money and the core only partially offset it.
This is a useful reminder that the longer-history result is regime-dependent, not a steady
return stream.

Report: `results/portfolio_dynamic_2y_report.html` (includes the same Trading Activity section and
per-coin arrow charts).

## 13. Separate short sleeve exploration

The corrected symmetric long/short sleeve still has a negative short leg. We then tested a
separately parameterized short sleeve:

- 4h bars, 20-candidate dynamic universe, monthly top-10;
- separate short threshold, stop, max holding, and BTC regime filter;
- short gross 25% of capital, N=3;
- grid over thresholds 2/3.5/5.5/8%, stops 3/5/10%, holds 0/3/7/14 days.

### Symmetric short grid: all variants lose

| Variant | Total | CAGR | Sharpe | Max DD | Trades | Win rate | PF |
|---|---:|---:|---:|---:|---:|---:|---:|
| Best short without low-vol filter | -27.0% | -4.39% | -0.29 | -38.2% | 2,648 | 33.4% | 0.92 |
| Best short with BTC bear regime | -15.5% | -2.38% | -0.31 | -23.8% | 496 | 31.5% | 0.82 |

Separate stops, holding limits, and a BTC bear-regime filter do **not** make the short sleeve
positive.

### Low-volatility filter: the only positive short variant

The short sleeve is positive only when it is restricted to **low-volatility** periods
(4h realized vol <= 1%):

| Portfolio | Total | CAGR | Vol | Sharpe | Max DD | Trades | Win rate | PF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Long-only XS | +62.54% | 7.17% | 12.68% | 0.61 | -31.74% | — | — | — |
| Low-vol short only | +7.71% | 1.06% | 1.98% | 0.54 | -2.19% | 102 | 45.1% | 2.06 |
| **75% long / 25% short** | **+56.72%** | **6.62%** | **9.69%** | **0.71** | **-22.18%** | — | — | — |

Best short config: threshold 3.5%, stop 5%, max hold 18 bars (3 days), no BTC regime filter,
vol <= 1%, short gross 25%.

Correlation between long and short sleeve: **-0.01**.

The short sleeve improves the combined drawdown (-31.7% -> -22.2%) and Sharpe (0.61 -> 0.71),
but it gives up return and only produces **102 short trades over six years**. This is a
potential hedge, not a proven standalone short alpha.

**Caveats:** close-based stops, no intrabar stop fills, no margin/liquidation, one 4h sample,
and a low-vol filter selected on the same data. It needs a walk-forward test before any live use.

### Walk-forward test of the short sleeve

The low-vol short result was selected on the full sample, so it was rerun with a rolling
2-year train / 6-month validation / 6-month test protocol. The grid searched thresholds
2/3.5/5.5/8%, stops 3/5/10%, holds 0/3/7 days, regime on/off, and no/low-vol filters.
Selection used validation Sharpe with at least 5 validation trades; test data was not used.

The seven selected folds produced **negative stitched OOS**:

| Selected OOS metric | Value |
|---|---:|
| Total return | **-8.15%** |
| CAGR | **-2.43%** |
| Vol | 6.30% |
| Sharpe | **-0.36** |
| Max DD | -14.95% |
| Bars | 7,567 (4h) |

The selected config changed every fold, and several validation winners failed immediately in
the next six months. Examples:

| Fold | Selected | Validation Sharpe | Test CAGR | Test Sharpe |
|---:|---|---:|---:|---:|
| 0 | low-vol, th3.5%, stop3% | 1.12 | +2.29% | 1.05 |
| 1 | no filter, th5.5%, stop3% | 1.24 | -12.32% | -2.01 |
| 4 | no filter, th2%, stop10%, hold18 | 0.48 | -9.73% | -1.00 |
| 6 | low-vol+regime, th2%, stop5%, hold18 | 2.69 | -1.46% | -0.77 |

**Conclusion:** the low-vol short edge does not survive walk-forward. It was a full-sample
selection artifact. Do not add a short sleeve to the live strategy yet.

### Smaller timeframes

The short sleeve was also tested on 15m and 5m bars, with time-equivalent lookbacks
(16h ROC, 12h momentum, 1500h trend, 720h volatility, 1500h BTC regime).

**15m, 2 years, 10 symbols, 72 variants:** every variant was negative. Best:

| Metric | Best 15m short |
|---|---:|
| Total return | -3.65% |
| CAGR | -2.11% |
| Sharpe | -0.21 |
| Max DD | -13.36% |
| Trades | 441 |
| Win rate | 36.7% |
| PF | 0.93 |

**5m, 1 year, 10 symbols, limited grid:** the best regime-on/low-vol variant was slightly
positive:

| Cost | CAGR | Vol | Sharpe | Max DD | Trades | Win rate | PF |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1x | +3.14% | 8.61% | 0.40 | -8.17% | 222 | 38.7% | 1.13 |
| 2x | **-0.37%** | 8.62% | 0.00 | -9.45% | 222 | 36.9% | 1.00 |

The 5m result is only one year, is not walk-forward validated, and disappears at 2x costs.
Smaller intervals therefore do **not** provide a robust short fix: 15m is negative and 5m is
cost-fragile and likely overfit.

### Daily trend short

Daily bars are the only short timeframe that survived the first walk-forward attempt. The daily
grid used 20 candidates, dynamic monthly top-10, 1d bars, short gross 25%, N=3, thresholds
8/10/15%, ROC 10/20 days, momentum 10/20 days, trend 50/100 days, stops 10/15%, holds 30/60
days, and BTC regime on/off.

Full-sample best (in-sample, not tradeable):

| Metric | Value |
|---|---:|
| Total return | +13.66% |
| CAGR | 1.83% |
| Sharpe | 0.19 |
| Max DD | -32.01% |
| Trades | 270 |
| Win rate | 37.8% |
| PF | 1.16 |

Rolling 2y/6m/6m walk-forward, 7 folds, selection on validation only:

| Selected OOS metric | 1x costs | 2x costs |
|---|---:|---:|
| Total return | **+12.72%** | **+11.65%** |
| CAGR | 3.53% | 3.24% |
| Vol | 12.20% | 12.21% |
| Sharpe | **0.35** | **0.32** |
| Max DD | -12.42% | -12.73% |

Fold test annualized returns were uneven: +3.7%, -0.5%, -2.3%, +1.1%, +16.2%, +8.4%, -1.1%.
The stitched OOS is driven mainly by two folds, so the result is not yet a stable standalone
short strategy.

The selected config still changes across folds (ROC 10/20, trend 50/100, regime mainly off),
and the edge is low (Sharpe ~0.35). Daily trend short is a **research candidate for a small
hedge**, not a replacement for the long-only strategy.

## 14. Limitations

- No margin/liquidation model. `gross_leverage` can be set above 1x, but the backtest then
  assumes the position can always be held and rebalanced; it does not simulate maintenance
  margin, liquidation, or exchange leverage tiers. The reported five-year runs use the default
  1.0 cap and never exceed 100% gross notional.
- Funding is applied at historical funding timestamps; no borrow, basis, or cross-margin effects.
- Close-to-close returns, not order-book execution; no maker queue, partial fills, or slippage
  impact.
- 10-symbol universe with 5 years of data. The 3/1/1 split has only one test year; the rolling
  ensemble has 2.5 years OOS across five folds, but it is still a short sample.
- Per-year 2021 is partial (data starts 2021-12), so its return is near zero.
- No live perp execution layer yet; the current live code is spot long/flat.

## 15. Reproduce

```bash
cd /Users/yangwenkai/code/crypto_trading-live

# 5-year, 10-symbol, 4h, both modes
python scripts/backtest_perp_momentum.py \
  --interval 4h --days 1825 --mode both \
  --threshold 0.02 --portfolio-target-vol 0.20

# best risk-adjusted XS variant
python scripts/backtest_perp_momentum.py \
  --interval 4h --days 1825 --mode xs \
  --threshold 0.055 --portfolio-target-vol 0.20
```

Outputs: `results/perp_momentum_*_equity.csv`, `_per_year.csv`, `_equity.png`, and a JSON summary.

## 16. Next steps

1. Run the same design on 1h data and a walk-forward split; do not select on the full 5 years.
2. Add hysteresis/cooldowns to XS to reduce turnover without losing the high-threshold edge.
3. Compare a **portfolio blend**: 1h long-only Momentum core + XS perp satellite.
4. Add maker execution assumptions and a conservative perp fill model before live.
5. If perp live is pursued, build the execution layer separately: margin, leverage, position
   mode, funding, liquidation buffer, and reconciliation.
