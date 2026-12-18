# Optimized 11-Factor Portfolio — Cluster Risk Budget + Walk-Forward

Date: 2026-12-18. This implements the robustness programme from
`FACTOR_COMBINATION_METHODS_RESEARCH.md` on the eleven factor sleeves:
Turtle + nine factor-zoo factors + the built-in Momentum strategy.

**Current default:** this optimized eleven-factor walk-forward pipeline is
promoted to the default multi-factor strategy. Its committed settings and
final-fold base weights are in `config/factor_portfolio_default.yaml`;
`DEFAULT_PORTFOLIO_METHOD = "walk_forward_cluster_vol_target"` identifies it.
The previous ten-factor regression portfolio is kept as the legacy baseline
in `config/factor_portfolio_legacy_10.yaml`.

## Strategy construction

### 1. Cluster risk budget

| Cluster | Factors | Cap |
|---|---|---:|
| carry | `spot_perp_carry` | 50% |
| trend | `turtle`, `quality_momentum_lowvol`, `regime_trend_blend`, `multihorizon_trend`, `keltner_breakout`, `dual_momentum`, `range_expansion`, `momentum` | 50% |
| reversal/flow | `triple_reversion_flow` | 25% |
| low-beta | `low_beta_trend` | 10% |

Within each cluster we use **ERC** on a Ledoit-Wolf shrunk covariance matrix.
The cluster return streams are then passed through a **capped max-Sharpe**
optimizer with the caps above. Carry is hard-capped at 50% by design.

### 2. Shrinkage, constraints, bootstrap

- Covariance: Ledoit-Wolf linear shrinkage toward the scaled-identity target.
- ERC: solves `0.5 w'Cw - sum(log w)` to equalise risk contributions.
- Cluster max Sharpe: long-only, sum 1, per-cluster upper caps.
- Resampling: 100 circular block-bootstrap samples (20-day blocks), refit the
  whole procedure and average the 11 final factor weights.
- Daily factor-allocation rebalancing costs 5 bps on turnover.

### 3. Causal volatility target

The final daily target weights are scaled by:

```text
scale_t = clip(target_vol / realised_vol_{t-1}, 0.5, 1.5)
realised_vol = trailing 60-day std of the un-scaled walk-forward returns * sqrt(365)
target_vol = 10%
```

The scale uses returns through the previous day only. The first 60 test days
use scale 1. Scaling can use leverage up to 1.5x; allocation turnover cost is
charged after scaling. The average scale is 1.24.

### 4. Walk-forward

- Expanding training window; first test 2022-01-01; six-month steps; 10 folds;
  final test ends 2026-11-30.
- In each fold weights are fitted only on data through the day before the test
  period, then held for the full six months (volatility scaling is daily).
- The previous 2024-2026 holdout is **not** used as the sole validation. The
  full walk-forward is now the primary evidence.

## Walk-forward results

Window 2022-01-01 -> 2026-11-30 (1,795 daily observations), after 5 bps
allocation-turnover cost.

| Portfolio | Sharpe | CAGR | Annual vol | Max DD | Total return | Avg turnover |
|---|---:|---:|---:|---:|---:|---:|
| Cluster weights, no vol target | 1.810 | 16.36% | 8.57% | -5.56% | +110.70% | 1.61x/yr |
| **Final: + 10% vol target** | **1.851** | **19.44%** | **9.86%** | **-6.31%** | **+139.58%** | 4.42x/yr |

Yearly Sharpe for the final vol-targeted version: 2022 0.29, 2023 3.16,
2024 2.78, 2025 0.82, 2026 1.44. The strategy is still heavily dependent on
2023-2024; 2022 and 2025 are weak.

### Comparison with the legacy ten-factor baseline

The legacy baseline is static weights fitted on 2020-2023, so its 2022-2023 is
in-sample and the comparison is not perfectly like-for-like. For context:

| Strategy | Window | Sharpe | CAGR | Vol | Max DD |
|---|---|---:|---:|---:|---:|
| Legacy 10-factor baseline | 2022-2026 | 1.777 | 17.4% | 9.3% | -5.8% |
| New 11-factor walk-forward (VT) | 2022-2026 | 1.851 | 19.4% | 9.9% | -6.3% |
| Legacy 10-factor baseline | 2024-2026 | 1.655 | 15.9% | 9.2% | -5.8% |
| New 11-factor walk-forward (VT) | 2024-2026 | 1.78 | 17.8% | 9.5% | -5.8% |

The new strategy has slightly higher volatility and drawdown in exchange for
higher return and Sharpe. It is now the committed default.

## Average and latest weights

The walk-forward average and final-fold weights:

| Factor | Average across folds | Final fold (2026 H2) |
|---|---:|---:|
| `spot_perp_carry` | 50.00% | 50.00% |
| `triple_reversion_flow` | 20.10% | 23.03% |
| `momentum` | 8.38% | 7.27% |
| `dual_momentum` | 4.36% | 3.87% |
| `low_beta_trend` | 4.09% | 3.74% |
| `range_expansion` | 3.81% | 3.65% |
| `regime_trend_blend` | 3.76% | 3.31% |
| `quality_momentum_lowvol` | 1.84% | 1.72% |
| `turtle` | 1.66% | 1.54% |
| `keltner_breakout` | 1.02% | 0.95% |
| `multihorizon_trend` | 0.98% | 0.91% |

## Validation

### Combinatorial purged cross-validation

6 contiguous blocks, 2 test blocks per path, 5-day purge around test blocks,
15 paths. Each path fits the cluster optimizer on the other blocks and
evaluates the two held-out blocks with 5 bps cost. The cross-validation uses
the deterministic cluster weights (no bootstrap or vol overlay).

- Path Sharpe: mean **2.68**, median **2.65**, min **0.99**, max **4.02**.
- 25th/75th percentile: 2.13 / 3.46.
- 15/15 paths positive.

CPCV is a distributional diagnostic, not a chronological trading record; it
uses future blocks in training by design. Walk-forward is the sequential
out-of-sample result above.

### Deflated Sharpe Ratio

For the final walk-forward vol-targeted returns (T=1,795):

- Daily Sharpe 0.0969 (annualised 1.851); skew 1.34; raw kurtosis 13.88.
- PSR against zero is effectively 1.0.
- With **N=100 independent trials**, expected maximum daily Sharpe under the
  null is 0.0559; DSR z = **1.83**, p = **0.034**.
- With N=200, z falls to 1.57, p=0.058 (borderline).

The result survives a moderate multiple-testing haircut but not a very large
one. `N` is an assumption: the research process screened many factor
definitions and configurations before these eleven sleeves existed.

## Verdict

This is a more defensible version than unconstrained OLS: the cluster caps keep
carry at 50%, ERC avoids single-factor dominance inside clusters, shrinkage
and bootstrap stabilise weights, and the walk-forward is genuinely sequential.
The walk-forward Sharpe 1.851 is slightly better than the old default's
1.777 over the same window, but the improvement is modest, 2022/2025 are weak,
and the daily-marked carry still dominates. The 2024-2026 holdout is no longer
a clean validation set; use the walk-forward/CPCV/DSR evidence as a whole.

## Reproduce

```bash
python scripts/build_momentum_factor.py
python scripts/optimize_factor_portfolio.py
```

Implementation: `src/perp_backtest/factor_optimizer.py`.
Outputs: `results/factor_portfolio_optimized_11_summary.json`,
`results/factor_portfolio_optimized_11_returns.csv`,
`results/factor_portfolio_optimized_11_equity.csv`,
`results/factor_portfolio_optimized_11_weights.csv`.
