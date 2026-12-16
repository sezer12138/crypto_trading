# Quandora Factor Reconstruction and Backtest

Status: reconstructed and tested on branch `feat/quandora-factor`. A follow-up
with an expanded universe, funding costs, and funding/OI incremental tests is
in `QUANDORA_INCREMENT_RESEARCH.md`. The numbers below are for the initial
83-symbol reconstruction and are not directly comparable to the follow-up. The advertised
A-grade metrics were not reproduced under a strictly causal, cost-aware
reconstruction. Research only, not an investment recommendation.

## 1. Summary

The concept is: buy assets with persistent taker-buy pressure, stable return
tails, and not-yet-crowded large-order flow. In this reconstruction:

- **The full factor is not close to the advertised A-grade result.** For
  2022-2023, the top-30 universe produces net Sharpe 0.44 (gross 0.74),
  rank IC 2.86%, ICIR 0.14 and IC win rate 54.1%, versus the advertised
  Sharpe 1.72, rank IC 5.72%, ICIR 0.51 and IC win rate 67.05%.
- **Only the participation component (P) carries meaningful signal.**
  P-only has 2022-2023 rank IC 7.07% and net Sharpe 0.97. Adding T and L
  degrades the full factor to IC 2.86% and net Sharpe 0.44 in the same
  universe and period.
- **The factor is not momentum.** Average cross-sectional rank correlation
  with 30-day momentum is 0.033; after residualizing against momentum the
  7-day IC is 2.82% versus 2.74% before. The signal is distinct, but weak.
- **The strategy is cost-sensitive and unstable.** Annual turnover is about
  90-100x gross; moving from 0 to 7 to 14 bps per side takes 2022-2023 net
  Sharpe from 0.74 to 0.44 to 0.14. The 2024 calendar year lost 24.0% net.
- **The reported Sharpe can be approximated only by treating overlapping
  7-day returns as daily observations.** For the all-available universe, the
  naive overlapping 7-day Sharpe is 1.93 in 2022-2023 versus 0.56 for the
  daily-rebalanced portfolio and 0.73 when the 7-day horizon is annualized
  correctly. This is a plausible source of the discrepancy, not proof of it.

## 2. Reconstruction choices

The public formula leaves several implementation details unspecified. The
baseline choices below are deliberate, causal, and documented.

| Item | Choice |
|---|---|
| Data | Binance USDⓈ-M 1h klines from `data.binance.vision`, 2021-06-01 to 2026-11-30 |
| Symbols | 83 symbols with archived data; the candidate list includes expired LUNAUSDT and SRMUSDT |
| Universe | Point-in-time top 30 by trailing 30-day quote volume, reconstituted every 30 days |
| Signal timing | Computed on each UTC daily close; positions earn the next day's close-to-close return |
| Portfolio | Long top quintile / short bottom quintile, equal weight, dollar-neutral, gross exposure 1.0 |
| Rebalance | Daily (holdings 1, 3, and 7 days tested) |
| Costs | 7 bps per side (5 bps taker fee + 2 bps slippage); 0 and 14 bps reported |
| Funding | Not included in the baseline (limitation) |
| P | `MA7(MA7(Flow) * (1 + tanh(Activity)) / 2)`, Flow from daily taker-buy/sell volume, Activity from 7-day vs 28-day log-volume |
| T | 28-day rolling quantile range and standard deviation for Core, 28-day excess kurtosis clipped at zero for `K+`, 28-day smooth of Jump, 28-day standard deviation of `ln(sigma)` |
| L | Large-order proxy: hourly bars above the same UTC day's 90th-percentile quote volume; daily `BigBuy/Buy - BigSell/Sell`, then `MA14(D) - MA28(D.shift(14))` |
| IC | Daily Spearman rank IC against 7-day forward return; Newey-West t-stat uses lag 6 |
| Return annualization | Daily returns, 365 periods per year |

The exact large-order definition is not available from public klines. The L
component is therefore a proxy for concentrated hourly execution, not a
trade-level large-order measure.

## 3. Results

### 3.1 Advertised vs reconstruction, 2022-2023

| Metric | Quandora claim | Top-30 reconstruction | All-available reconstruction |
|---|---:|---:|---:|
| Sharpe | 1.7245 | 0.439 net / 0.739 gross | 0.561 net / 1.005 gross |
| Max drawdown | -10.30% | -18.65% | -14.26% |
| Rank IC (7D) | 5.72% | 2.86% | 3.42% |
| Rank ICIR | 0.5098 | 0.143 | 0.232 |
| IC win rate | 67.05% | 54.1% | 60.3% |
| Autocorrelation (full eval) | 0.9718 | 0.969 | 0.967 |

Full evaluation period (2022-01-01 to 2026-11-30), top-30: net Sharpe 0.118,
CAGR 0.21%, max drawdown -34.26%, rank IC 2.74%, ICIR 0.133, IC win rate 54.7%.
All-available universe: net Sharpe 0.314, CAGR 3.53%, max drawdown -22.98%.

### 3.2 Yearly, top-30, net of 7 bps/side

| Year | Return | Sharpe | Max DD | Mean 7D IC |
|---|---:|---:|---:|---:|
| 2022 | -0.69% | 0.08 | -18.65% | 0.0424 |
| 2023 | +15.87% | 0.82 | -10.41% | 0.0149 |
| 2024 | -23.97% | -1.00 | -34.26% | 0.0013 |
| 2025 | +25.29% | 1.16 | -14.25% | 0.0393 |
| 2026 (to Nov) | -7.83% | -0.38 | -17.66% | 0.0406 |

### 3.3 Cost and horizon sensitivity, 2022-2023

| Per-side cost | Net Sharpe | CAGR | Annual turnover |
|---|---:|---:|---:|
| 0 bps | 0.739 | 14.27% | 90.3x |
| 7 bps | 0.439 | 7.27% | 90.3x |
| 14 bps | 0.138 | 0.69% | 90.3x |

Holding the same targets for 3 or 7 days did not rescue the result: net Sharpe
was 0.11 and 0.10 in 2022-2023; the full-period values were 0.031 and 0.208.

### 3.4 Rank IC decay (full period, top-30)

| Horizon | Mean IC | ICIR | Newey-West t-stat | Win rate |
|---|---:|---:|---:|---:|
| 1 day | 1.95% | 0.092 | 3.90 | 53.5% |
| 3 days | 2.38% | 0.113 | 3.44 | 55.2% |
| 7 days | 2.74% | 0.133 | 2.74 | 54.7% |
| 14 days | 3.63% | 0.174 | 2.64 | 57.2% |
| 30 days | 4.28% | 0.205 | 2.48 | 56.5% |

IC increases with the horizon, so this reconstruction behaves more like a slow
state variable than a short-horizon high-frequency alpha.

### 3.5 Component ablations

Top-30, 2022-2023 (net 7 bps/side):

| Variant | 7D IC | Net Sharpe | Max DD | Annual turnover |
|---|---:|---:|---:|---:|
| P only | 0.0707 | 0.973 | -31.45% | 78.9x |
| T only | 0.0100 | 0.432 | -15.77% | 48.2x |
| L only (inverted) | -0.0005 | 0.401 | -16.59% | 169.3x |
| P + T | 0.0330 | -0.142 | -27.97% | 59.7x |
| P + L | 0.0440 | -0.284 | -30.75% | 140.4x |
| T + L | 0.0069 | 0.228 | -18.34% | 90.2x |
| Full Alpha | 0.0286 | 0.439 | -18.65% | 90.3x |

The pattern is similar over the full period: P-only IC 6.24% and net Sharpe
0.53, while the full factor has IC 2.74% and net Sharpe 0.12. T and L are
near-zero on a standalone basis in this reconstruction and dilute P when
combined. Because L is proxied, these results do not rule out a genuinely
informative trade-level large-order dataset; they do rule out the claim that
this simple public-data proxy adds value.

### 3.6 Momentum control and autocorrelation

- Alpha vs 30-day momentum cross-sectional rank correlation: 0.033.
- 7-day IC of 30-day momentum: 0.35%.
- Alpha residualized on momentum: 7-day IC 2.82% (vs 2.74% raw).
- 1-day cross-sectional rank autocorrelation of alpha: 0.969.
- Mean per-symbol time-series autocorrelation: 0.977.

The high autocorrelation matches the advertised 0.97 but is largely mechanical:
the formula stacks 7- to 28-day moving averages. It should not be read as
independent evidence of predictive power.

### 3.7 Robustness runs

| Variant | 2022-2023 net Sharpe | 2022-2023 IC | Full-period IC | Full-period net Sharpe |
|---|---:|---:|---:|---:|
| Top-30, excess kurtosis (baseline) | 0.439 | 2.86% | 2.74% | 0.118 |
| Top-30, raw kurtosis | 0.491 | 3.31% | 3.15% | 0.133 |
| Top-50 | 0.293 | 3.93% | 2.62% | -0.061 |
| All available (~72 names) | 0.561 | 3.42% | 2.72% | 0.314 |

No setting reached the advertised Sharpe or IC. Universe construction matters
more than the kurtosis definition.

## 4. Limitations

1. **Large-order proxy.** Public 1h klines do not identify individual large
   trades. The L component is approximated with hourly volume quantiles.
   Results for L are therefore inconclusive as a test of the original signal.
2. **Unspecified windows.** The formulas do not state the rolling window for
   quantiles, sigma, kurtosis, or `STD(ln sigma)`. This reconstruction uses
   28-day windows consistently; other choices may change results.
3. **Universe survivorship.** The candidate list is broad and includes two
   expired contracts, but it is still a hand-built list. A complete historical
   listing dataset would be better.
4. **No funding.** Funding is not included. For a daily-rebalanced long-short
   perpetual portfolio, funding can matter, usually making the result worse
   rather than better.
5. **Overlapping returns.** Seven-day forward returns overlap across adjacent
   days. IC t-statistics use Newey-West, but the reported ICIR is not
   overlap-corrected. The overlapping-horizon diagnostic shows how large the
   annualization distortion can be.
6. **Implementation mismatch.** Quantora's universe, weighting, execution
   assumptions, cost treatment, and exact feature definitions are not public.
   This is a reconstruction, not a bit-for-bit replication.
7. **2025-2026 data.** The repository's earlier research documents note that
   data after 2024 comes from the environment's extended data. The 2022-2024
   subperiod is reported separately.

## 5. Suggested next steps

1. Treat the participation component as the baseline; do not start from the
   full three-term formula.
2. Test Funding and Open Interest replacements for L as incremental signals
   on top of P, with IC measured against the P baseline.
3. Use a true point-in-time universe, non-overlapping or block-bootstrap
   evaluation, funding costs, and realistic perp taker fees and slippage.
4. Require the new component to add IC after controlling for P and momentum
   before giving it a place in the final score.
5. Avoid tuning the full formula on 2022-2023; reserve 2024+ as an untouched
   test period where possible.

## 6. Reproduce

```bash
# Download monthly 1h klines (resumable; results cache under data/quandora/)
python scripts/fetch_quandora_data.py --start 2021-06 --end 2026-11

# Baseline backtest and plots
python scripts/run_quandora_factor.py --save-plots

# Robustness variants
python scripts/run_quandora_factor.py --kurtosis-mode raw --output-prefix results/quandora_factor_kraw
python scripts/run_quandora_factor.py --universe-size 50 --output-prefix results/quandora_factor_u50
python scripts/run_quandora_factor.py --universe-size 100 --output-prefix results/quandora_factor_u100

# Tests
pytest tests/test_quandora_factor.py -q
```

Code: `src/quandora/data.py`, `src/quandora/factor.py`,
`src/quandora/backtest.py`, `scripts/fetch_quandora_data.py`,
`scripts/run_quandora_factor.py`, `tests/test_quandora_factor.py`.

Generated evidence under `results/` is gitignored: JSON summary, daily returns,
IC decay, ablations, yearly table, holding-period table, and two PNG plots.
