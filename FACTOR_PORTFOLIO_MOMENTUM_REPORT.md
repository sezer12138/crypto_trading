# Does the Built-In Momentum Strategy Improve the Factor Portfolio?

Date: 2026-12-18. The experiment adds the repository's built-in
`MomentumStrategy` as an eleventh daily return sleeve and refits the same
linear-regression portfolio.

> **Historical note:** this was the first Momentum-addition test, before the
> cluster/walk-forward optimizer was promoted. "Current default" below means
> the legacy ten-factor baseline at that point. The current default is the
> optimized eleven-factor strategy in `FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md`.

## Momentum sleeve definition

- Universe: BTCUSDT, ETHUSDT, SOLUSDT spot 1h.
- Strategy: the built-in Momentum strategy with the default 16/12/5.5% profile,
  1500-hour trend filter, and 30% annualized volatility target with 720-hour
  lookback.
- Execution: the default spot `BacktestEngine` — 10 bps commission, 10 bps
  slippage, 5% stop, minimum holding period and six-trade daily cap.
- The sleeve return is the equal-weight daily average of the three standalone
  coin backtests (only listed coins are included before SOL's 2020-08 listing).
  Data starts 2019 for warm-up; the saved factor starts 2020-01-01 and its
  first row is set to zero to align with the factor-zoo equity files.

Standalone Momentum sleeve over 2020-01-01 → 2026-11-30: Sharpe **1.31**,
CAGR 19.62%, annual vol 14.47%, max drawdown -18.56%, total return +245.44%.
This is a daily-return series from the spot engine, not a contract-engine
factor like the nine factor-zoo sleeves.

## Results

Weights are still fitted on 2020-01-01 → 2023-12-31; holdout is frozen
2024-01-01 → 2026-11-30. All numbers are after 5 bps daily allocation-turnover
cost.

### Same constraint as the legacy ten-factor baseline: min 1%, max 50%, sum 1

| Portfolio | Full Sharpe | Dev Sharpe | OOS Sharpe | 5y Sharpe | Full CAGR | Full vol | Full max DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy 10-factor baseline | 2.840 | 3.507 | 1.655 | 1.734 | 39.18% | 11.89% | -6.63% |
| Add Momentum, 11 factors | 2.842 | 3.508 | 1.661 | 1.737 | 38.76% | 11.77% | -6.57% |

Momentum receives the **1% floor** and the result is essentially unchanged:
full Sharpe +0.0014, OOS Sharpe +0.0056, 5y Sharpe +0.0025, while full CAGR
falls from 39.18% to 38.76% and total return from +885% to +865%.

### Relaxed zero-min sensitivity (max 50%, sum 1)

| Portfolio | Full Sharpe | Dev Sharpe | OOS Sharpe | 5y Sharpe | Full CAGR | Full vol | Full max DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 factors, no minimum | 2.954 | 3.643 | 1.751 | 1.796 | 36.33% | 10.69% | -5.69% |
| Add Momentum, 11 factors, no minimum | 2.977 | 3.655 | 1.815 | 1.829 | 32.77% | 9.68% | -5.14% |

Without the 1% floor, Momentum earns **8.69%**. Sharpe improves modestly
(+0.024 full, +0.064 OOS, +0.033 over 5y), volatility and drawdown fall, but
CAGR drops by 3.56 percentage points. The optimizer also gives zero weight to
`turtle`, `multihorizon_trend` and `keltner_breakout` in this variant.

### OLS diagnostic

The unconstrained OLS regression gives Momentum a tiny **-0.042%** weight
(negative), so it does not help the unconstrained max-Sharpe blend either.

## Verdict

**Adding Momentum is not clearly better under this first linear-regression test.** Under the then-current
constraints it is forced to the 1% floor and changes almost nothing. If the
1% floor is removed it becomes an 8.7% diversifier and improves risk-adjusted
metrics slightly, but lowers absolute return and removes three original
sleeves. At that point I kept the ten-factor default unchanged; the Momentum sleeve is
available as an optional eleventh sleeve for further work.

## Reproduce

```bash
python scripts/build_momentum_factor.py
python scripts/evaluate_momentum_addition.py
```

Outputs: `results/factor_momentum_summary.json`,
`results/factor_momentum_equity.csv`,
`results/factor_portfolio_momentum_summary.json`,
`results/factor_portfolio_momentum_comparison.csv`,
`results/factor_portfolio_momentum_weights.csv`.
