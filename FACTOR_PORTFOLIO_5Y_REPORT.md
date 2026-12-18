# Default Ten-Factor Portfolio — Five-Year Backtest Report

Window: **2021-12-01 → 2026-11-30** (1826 daily observations).
Default strategy: `bounded_recommended` from `config/factor_portfolio_default.yaml`.
All numbers are after the 5 bps daily allocation-turnover cost.

| Metric | Value |
|---|---:|
| Sharpe | 1.73 |
| CAGR | 16.94% |
| Annual volatility | 9.27% |
| Maximum drawdown | -5.84% |
| Total return | 118.76% |
| Calmar | 2.90 |

[Interactive five-year HTML report](results/factor_portfolio_5y_report.html)

## Yearly returns

| Year | Days | Return | Sharpe | Max DD |
|---|---:|---:|---:|---:|
| 2021 | 31 | -0.75% | -1.03 | -2.73% |
| 2022 | 365 | +2.74% | 0.40 | -5.71% |
| 2023 | 365 | +39.52% | 3.07 | -4.47% |
| 2024 | 366 | +37.26% | 2.81 | -5.20% |
| 2025 | 365 | +3.07% | 0.42 | -4.51% |
| 2026 | 334 | +8.70% | 1.27 | -3.40% |

2021 contains only December because the window starts on 2021-12-01.

## Default weights and five-year factor diagnostics

| Factor | Weight | Standalone 5y Sharpe | Weighted contribution (sum daily w*r, %) |
|---|---:|---:|---:|
| `turtle` | 1.00% | 0.64 | +1.96% |
| `spot_perp_carry` | 50.00% | 9.92 | +14.87% |
| `triple_reversion_flow` | 20.53% | 1.29 | +25.24% |
| `quality_momentum_lowvol` | 2.50% | 1.15 | +6.84% |
| `regime_trend_blend` | 8.33% | 0.99 | +12.28% |
| `low_beta_trend` | 1.76% | 0.95 | +2.86% |
| `multihorizon_trend` | 1.00% | 0.80 | +3.21% |
| `keltner_breakout` | 1.00% | 0.70 | +2.75% |
| `dual_momentum` | 5.26% | 0.82 | +5.63% |
| `range_expansion` | 8.62% | 0.49 | +5.22% |

## Method comparison over the same window

| Method | Sharpe | CAGR | Vol | Max DD | Total return |
|---|---:|---:|---:|---:|---:|
| bounded_recommended | 1.73 | 16.94% | 9.27% | -5.84% | 118.76% |
| ols_unconstrained | 9.07 | 6.66% | 0.71% | -0.94% | 38.09% |
| equal_weight | 1.08 | 33.50% | 31.33% | -27.82% | 324.43% |

## Important caveats

- The five-year window includes part of the 2020-2023 fitting period. It is not a clean
  out-of-sample report. The 2024-01-01 → 2026-11-30 OOS Sharpe is 1.66.
- The underlying ten factors were selected after a large number of configurations. This is
  retrospective research, not a live-performance forecast.
- `spot_perp_carry` uses daily marks. HF's own numbers show a much lower carry Sharpe under
  hourly marking.
- A full HTML version with equity, drawdown, weights, and monthly-return charts is at
  `results/factor_portfolio_5y_report.html`.
