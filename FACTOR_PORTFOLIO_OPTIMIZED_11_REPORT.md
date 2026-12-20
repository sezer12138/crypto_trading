# Optimized 11-Factor Portfolio — Cluster Risk Budget + Walk-Forward

> **Superseded on 2026-12-20.** The current default is the 13-factor portfolio with
> P top-30 (hold 3 days) and VWAP-dip event clusters; see
> `FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md`. This file documents the previous
> default and remains a historical reference.

Date: 2026-12-20. This updates the 2026-12-18 report with the promoted
trend-risk-cap default. The strategy combines eleven sleeves: Turtle, the nine
factor-zoo factors and the built-in Momentum strategy.

**Current default:** `DEFAULT_PORTFOLIO_METHOD =
"walk_forward_cluster_risk_cap_vol_target"`. The committed settings and
final-fold base weights are in `config/factor_portfolio_default.yaml`. The
variant caps the trend cluster's training-window **risk-contribution share at
45%** in addition to the cluster weight caps. The previous ten-factor
regression portfolio remains the legacy baseline in
`config/factor_portfolio_legacy_10.yaml`.

## Strategy construction

### 1. Cluster risk budget and risk-contribution cap

| Cluster | Factors | Weight cap |
|---|---|---:|
| carry | `spot_perp_carry` | 50% |
| trend | `turtle`, `quality_momentum_lowvol`, `regime_trend_blend`, `multihorizon_trend`, `keltner_breakout`, `dual_momentum`, `range_expansion`, `momentum` | 50% |
| reversal/flow | `triple_reversion_flow` | 25% |
| low-beta | `low_beta_trend` | 10% |

Within each cluster we use **ERC** on a Ledoit-Wolf shrunk covariance matrix.
The cluster return streams are then passed through a **capped max-Sharpe**
optimizer. In addition to the weight caps above, the trend cluster's
risk-contribution share `w_i(Σw)_i / w'Σw` is capped at **45%** in every
training fold. The constraint is solved with SciPy SLSQP on the cluster-level
covariance; `--no-risk-cap` recovers the previous weight-only optimizer.

### 2. Shrinkage, constraints, bootstrap

- Covariance: Ledoit-Wolf linear shrinkage toward the scaled-identity target.
- ERC: solves `0.5 w'Cw - sum(log w)` to equalise risk contributions.
- Cluster max Sharpe: long-only, sum 1, cluster weight caps, and the trend
  risk-contribution cap.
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
charged after scaling. The average scale is 1.25.

### 4. Walk-forward

- Expanding training window; first test 2022-01-01; six-month steps; 10 folds;
  final test ends 2026-11-30.
- In each fold weights are fitted only on data through the day before the test
  period, then held for the full six months (volatility scaling is daily).
- The previous 2024-2026 holdout is **not** used as the sole validation. The
  full walk-forward is the primary evidence.

## Walk-forward results

Window 2022-01-01 -> 2026-11-30 (1,795 daily observations), after 5 bps
allocation-turnover cost.

| Portfolio | Sharpe | CAGR | Annual vol | Max DD | Total return | Avg turnover |
|---|---:|---:|---:|---:|---:|---:|
| Cluster weights, no vol target | 1.857 | 16.69% | 8.51% | -5.60% | +113.62% | 1.58x/yr |
| **Final: + 10% vol target** | **1.905** | **20.07%** | **9.86%** | **-5.88%** | **+145.87%** | 4.43x/yr |

Yearly Sharpe for the final vol-targeted version: 2022 0.46, 2023 3.16,
2024 2.91, 2025 0.80, 2026 1.46. The strategy is still heavily dependent on
2023-2024; 2022 and 2025 are weak.

The previous 2026-12-18 default (no risk-contribution cap) had Sharpe 1.851,
CAGR 19.44%, annual vol 9.86% and max drawdown -6.31%. The promoted variant
adds about 0.054 Sharpe and 0.63 pp of CAGR while slightly reducing drawdown;
annual volatility is essentially unchanged.

### Comparison with the legacy ten-factor baseline

The legacy baseline is static weights fitted on 2020-2023, so its 2022-2023 is
in-sample and the comparison is not perfectly like-for-like. For context:

| Strategy | Window | Sharpe | CAGR | Vol | Max DD |
|---|---|---:|---:|---:|---:|
| Legacy 10-factor baseline | 2022-2026 | 1.777 | 17.4% | 9.3% | -5.8% |
| New 11-factor walk-forward (VT) | 2022-2026 | 1.905 | 20.1% | 9.9% | -5.9% |
| Legacy 10-factor baseline | 2024-2026 | 1.655 | 15.9% | 9.2% | -5.8% |
| New 11-factor walk-forward (VT) | 2024-2026 | 1.830 | 18.3% | 9.4% | -5.7% |

## Average and latest weights

The walk-forward average and final-fold weights:

| Factor | Average across folds | Final fold (2026 H2) |
|---|---:|---:|
| `spot_perp_carry` | 50.00% | 50.00% |
| `triple_reversion_flow` | 21.48% | 23.57% |
| `momentum` | 7.69% | 6.86% |
| `low_beta_trend` | 4.84% | 4.51% |
| `dual_momentum` | 4.00% | 3.65% |
| `range_expansion` | 3.50% | 3.44% |
| `regime_trend_blend` | 3.45% | 3.13% |
| `quality_momentum_lowvol` | 1.69% | 1.62% |
| `turtle` | 1.52% | 1.46% |
| `keltner_breakout` | 0.93% | 0.90% |
| `multihorizon_trend` | 0.90% | 0.86% |

## Validation

### Combinatorial purged cross-validation

6 contiguous blocks, 2 test blocks per path, 5-day purge around test blocks,
15 paths. Each path fits the cluster optimizer (with the same 45% trend risk
cap) on the other blocks and evaluates the two held-out blocks with 5 bps
cost. The cross-validation uses the deterministic cluster weights (no
bootstrap or vol overlay).

- Path Sharpe: mean **2.69**, median **2.65**, min **1.01**, max **4.02**.
- 25th/75th percentile: 2.13 / 3.46.
- 15/15 paths positive.

CPCV is a distributional diagnostic, not a chronological trading record; it
uses future blocks in training by design. Walk-forward is the sequential
out-of-sample result above.

### Deflated Sharpe Ratio

For the final walk-forward vol-targeted returns (T=1,795):

- Daily Sharpe 0.0997 (annualised 1.905); skew 1.28; raw kurtosis 12.87.
- PSR against zero is effectively 1.0.
- With **N=100 independent trials**, expected maximum daily Sharpe under the
  null is 0.0559; DSR z = **1.96**, p = **0.025**.
- With N=200, z = 1.70, p = 0.045 (borderline but still below 5%).

The result survives a moderate multiple-testing haircut; it should not be read
as passing every possible correction. `N` is an assumption: the research
process screened many factor definitions and configurations before these
eleven sleeves existed, and the risk-cap variant was selected on the same
2022-2026 window.

## Verdict

The trend risk-contribution cap is a small, transparent improvement over the
previous cluster-weight-capped optimizer: it shifts a little weight from the
trend cluster toward reversal/flow and low-beta, raises walk-forward Sharpe
from 1.851 to 1.905, and reduces the maximum drawdown from -6.31% to -5.88%.
The improvement is modest and comes mostly from 2022 and 2024; 2025 is slightly
weaker. 2024-2026 is no longer a clean holdout, and the variant was selected
after examining the same data. Treat the walk-forward, CPCV and DSR evidence
as retrospective, not as a guarantee of future performance. The daily-marked
carry sleeve still dominates the capital allocation.

## Reproduce

```bash
python scripts/build_momentum_factor.py
python scripts/optimize_factor_portfolio.py
python scripts/build_factor_portfolio_optimized_11_report_zh.py \
  --results-dir results/factor11_default_riskcap45_20261220
```

`scripts/optimize_factor_portfolio.py` now uses the 45% trend risk cap by
default; pass `--no-risk-cap` for the pre-2026-12-20 optimizer.

Implementation: `src/perp_backtest/factor_optimizer.py` (canonical optimizer,
including the risk-cap solver), `src/perp_backtest/factor_optimizer_v2.py`
(research alternatives such as risk parity / inverse vol / grouped trend).
Outputs: `results/factor11_default_riskcap45_20261220/`.
