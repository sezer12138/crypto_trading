# Legacy Ten-Factor Linear-Regression Portfolio

Date: 2026-12-18. This report combines the default Turtle factor with the nine
factors in `src/perp_backtest/factor_zoo.py`.

**Historical legacy baseline:** the `bounded_recommended` 1%-50% constrained
ten-factor portfolio was the default until 2026-12-18. Its frozen weights are
now in `config/factor_portfolio_legacy_10.yaml`; `LEGACY_PORTFOLIO_METHOD` in
`src/perp_backtest/factor_portfolio.py` identifies it. The current default is
the optimized eleven-factor walk-forward strategy in
`FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md`. The legacy five-year report is
`FACTOR_PORTFOLIO_5Y_REPORT.md` (HTML: `results/factor_portfolio_5y_report.html`).
Over 2021-12-01 -> 2026-11-30 the legacy portfolio returned Sharpe **1.73**, CAGR
**16.94%**, annual vol **9.27%**, max drawdown **-5.84%**, total return
**+118.76%** after the 5 bps daily allocation-turnover cost.

## Factor sleeves

The ten daily return streams are:

- `turtle`: the default BTC/ETH/SOL Turtle factor, defined as the equal-weight
  daily-return blend of System 1 and System 2;
- the nine factor-zoo sleeves: `spot_perp_carry`, `triple_reversion_flow`,
  `quality_momentum_lowvol`, `regime_trend_blend`, `low_beta_trend`,
  `multihorizon_trend`, `keltner_breakout`, `dual_momentum`, `range_expansion`.

Each sleeve's return series is its saved contract-engine equity curve's daily
percentage change. It already includes that sleeve's own fees, slippage and
funding. This is a fund-of-factors view: capital is allocated across sleeves,
not a new single-account target-weight matrix.

## Fit period and linear-regression method

Weights are fitted only on **2020-01-01 -> 2023-12-31**. The **2024-01-01 ->
2026-11-30** holdout is evaluated with frozen weights.

Let `X` be the matrix of daily factor returns and `y` a vector of ones. A
no-intercept OLS regression solves:

```text
min_w || X w - 1 ||^2
```

The normal equation gives `w ∝ (X'X)^-1 X'1`. Since `X'1 = mean(X)` and
`X'X = covariance + mean mean'`, the resulting direction is the same as the
maximum-Sharpe linear combination `covariance^-1 mean`. In other words, this
linear regression is the regression form of a max-Sharpe factor blend.

The **unconstrained OLS** solution is reported as the pure mathematical
optimum. It is not a practical ten-factor allocation: it gives **97.44%** to
`spot_perp_carry` and has small negative weights on several other factors.

The **recommended bounded portfolio** uses the same Sharpe objective with
long-only box constraints:

```text
sum(w) = 1
0.01 <= w_i <= 0.50 for every factor
```

This includes all ten factors (1% minimum) and prevents one sleeve from
dominating (50% maximum). It is solved by deterministic projected-gradient
ascent starting from equal weights. The cap is a risk-design choice, not a
claim that 50% is statistically optimal.

## Portfolio backtest

Weights are reset daily to the fixed target. A 5 bps cost is charged on
factor-allocation turnover (the factor sleeves already include their own
internal costs). All numbers below are after this cost.

| Method | Full Sharpe | Dev Sharpe | OOS Sharpe | Full CAGR | Full vol | Full max DD | OOS CAGR | OOS max DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **OLS unconstrained** | **8.72** | 9.49 | 10.11 | 14.17% | 1.52% | -0.94% | 7.32% | -0.51% |
| **Bounded 1%-50% (recommended)** | **2.84** | 3.51 | **1.66** | 39.18% | 11.89% | -6.63% | 15.89% | -5.84% |
| Equal-weight ten factors | 1.96 | 2.54 | 0.93 | 99.39% | 39.03% | -30.58% | 27.13% | -27.82% |

Recommended bounded full-sample total return is **+885.31%** (final equity
$98,531 from $10,000); OOS total return is **+53.78%**. Annual allocation
turnover averages **2.12x equity** for the bounded portfolio and 0.22x for the
unconstrained solution. Gross (pre-allocation-cost) Sharpe is 2.85 and 8.73
respectively, so the 5 bps turnover charge is small.

The OLS solution's Sharpe is almost entirely the daily-marked carry sleeve:
its full volatility is only 1.52% and max drawdown -0.94%. The bounded
portfolio keeps 50% in carry, adds the next-best diversifiers, and has
11.89% full volatility and a -6.63% max drawdown.

## Weights

| Factor | OLS unconstrained | Bounded 1%-50% (recommended) | Equal weight |
|---|---:|---:|---:|
| `turtle` | -0.21% | 1.00% | 10.00% |
| `spot_perp_carry` | 97.44% | 50.00% | 10.00% |
| `triple_reversion_flow` | 1.14% | 20.53% | 10.00% |
| `quality_momentum_lowvol` | 0.37% | 2.50% | 10.00% |
| `regime_trend_blend` | 0.97% | 8.33% | 10.00% |
| `low_beta_trend` | -0.25% | 1.76% | 10.00% |
| `multihorizon_trend` | -0.18% | 1.00% | 10.00% |
| `keltner_breakout` | 0.06% | 1.00% | 10.00% |
| `dual_momentum` | 0.74% | 5.26% | 10.00% |
| `range_expansion` | -0.08% | 8.62% | 10.00% |

The unconstrained weights sum to one but allow small negative sleeves (short
the sleeve, not shorting the underlying assets). The bounded weights are
long-only and sum to exactly one.

## Interpretation

- The linear regression is doing what it is supposed to do: `spot_perp_carry`
  has an extremely high daily Sharpe and near-zero correlation with the trend
  factors, so the unconstrained Sharpe-optimal blend is almost all carry.
  This is a useful diagnostic but not a meaningful ten-factor combination.
- With the 1%-50% box constraint, capital is spread across all ten sleeves.
  The portfolio is still carry-heavy (50%) because carry is by far the
  strongest risk-adjusted sleeve; the rest goes mainly to
  `triple_reversion_flow` (20.5%), `range_expansion` (8.6%),
  `regime_trend_blend` (8.3%), and `dual_momentum` (5.3%).
- Equal weight is much worse than the regression allocation (full Sharpe 1.96
  vs 2.84; OOS 0.93 vs 1.66), but the constrained portfolio is not equal-risk
  or correlation-aware beyond the covariance used in the Sharpe objective.
- The OOS Sharpe 1.66 clears 1.5, but it is much lower than the in-sample 3.51.
  The ten underlying factors themselves were selected after screening hundreds
  to thousands of candidates, so this is not an unbiased prospective result.
- The 50% cap and 1% floor were chosen as practical risk constraints; their
  sensitivity was inspected on the holdout, so OOS is retrospective evidence,
  not a clean untouched holdout.
- The carry sleeve uses daily marks in this factor-zoo data. HF's own numbers
  show the same carry can have a much lower Sharpe when marked hourly (e.g.
  3.50 vs 10.69 OOS). The portfolio Sharpe should be read with that
  measurement-frequency caveat.

## Reproduce

```bash
python scripts/backtest_factor_zoo.py
python scripts/backtest_turtle.py
python scripts/backtest_factor_portfolio.py

# Sensitivity example: stricter concentration cap
python scripts/backtest_factor_portfolio.py --max-weight 0.30
```

Outputs:

- `results/factor_portfolio_summary.json` — weights and full/dev/OOS metrics
  for the OLS, bounded and equal-weight portfolios;
- `results/factor_portfolio_weights.csv`;
- `results/factor_portfolio_equity.csv`.

`scripts/build_factor_portfolio_report.py` builds the five-year HTML/Markdown
report and `results/factor_portfolio_5y_summary.json`.

Implementation:

- `src/perp_backtest/factor_portfolio.py` — factor-return loading, OLS fit,
  bounded Sharpe fit, daily-rebalanced portfolio simulation and cost model;
- `scripts/backtest_factor_portfolio.py` — CLI and result export;
- `tests/test_factor_portfolio.py` — ten-sleeve contract, OLS/max-Sharpe
  equivalence, box constraints, turnover cost and Turtle blend tests.
