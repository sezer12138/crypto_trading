# 13-Factor Candidate v2 — Risk Hardening Report

Date: 2026-12-21

> **Default decision (2026-12-22):** v2 is promoted to the default strategy.
> v1 remains available as the frozen research baseline.

> **Latest update:** after this report, all caches were refreshed through
> 2026-12-20 and v1/v2 were rerun on the same window. The latest comparison is
> in `FACTOR13_SAME_WINDOW_COMPARISON_20261220.md`: v1 Sharpe 2.738 vs v2
> Sharpe 2.650; the 25% reversal cap reduces average reversal risk share from
> 39.29% to 22.50% but does not improve same-window Sharpe or max drawdown.

This report documents the risk-control candidate produced after the 2026-12-21
review. It is deliberately separate from `FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md`,
which remains the frozen v1 baseline through 2026-12-19.

## 1. Status and evidence boundary

- Frozen baseline: `config/factor_portfolio_frozen_20261220.yaml`.
- Risk-hardened candidate: `config/factor_portfolio_default.yaml`,
  `factor13_candidate_v2_20261221`.
- Candidate result window: **2023-01-01 -> 2026-11-30**.
- The local data cache ends on 2026-11-30. The v1 report ends on 2026-12-19.
  The two headline tables are therefore not directly comparable.
- This is still a candidate selected on the same 2022-2026 history. It is not a
  new prospective holdout. Prospective monitoring starts from 2026-12-20.

## 2. Changes made

1. Added a **25% risk-contribution cap for `reversal_flow`**.
   The v1 average risk share was about 39%; the new average is about 22.5%.
   This is a risk-budget change, not an alpha or sleeve-parameter change.
2. Added a deterministic multi-start fallback to the risk-capped max-Sharpe
   solver. Some bootstrap samples had a feasible 25% solution that SLSQP missed
   from the original starts.
3. Added deterministic stress scenarios and downside/stress covariance
   diagnostics.
4. Added a combined 13-sleeve symbol-target replay through the contract engine,
   with same-account cross margin and a separate spot/perp wallet model.
5. Fixed the VWAP event walk-forward validation slice so the first test bar is
   excluded from selection.
6. Added a compact audit bundle with config/data hashes, fold details, top-8
   selections, contribution/correlation tables and validation checks.
7. Removed evidence-skipping behavior from the two 13-factor live tests; missing
   evidence now fails the test.

## 3. Candidate performance

After 5 bps allocation turnover cost, vol-targeted:

| Metric | Candidate v2 |
|---|---:|
| Sharpe | **2.715** |
| CAGR | **27.12%** |
| Annual volatility | **8.99%** |
| Max drawdown | **-4.69%** |
| Total return | **+156.01%** |
| Average vol scale | 1.321 |
| Final vol scale | 1.500 |

The v1 report's 2.739 Sharpe and 25.74% CAGR are through 2026-12-19 and are
kept as the frozen baseline. The candidate's 2023-2024 Sharpe is 3.128 and
2025-2026-to-November Sharpe is 2.224.

Risk-cap result (average across the 8 training folds, training covariance):

| Cluster | Average weight | Average risk share |
|---|---:|---:|
| carry | 44.39% | 22.2% |
| trend | 11.38% | 21.5% |
| reversal_flow | 13.64% | **22.5%** |
| low_beta | 4.29% | 6.1% |
| p_top30 | 9.06% | 12.2% |
| vwap_event | 17.25% | 15.5% |

The cap is enforced on the training-window covariance. It is not a guarantee
that the ex-post full-sample covariance share stays below 25%; the stress
report's sample-covariance share for reversal_flow is 26.3%.

## 4. Stress diagnostics

The stress report is in
`results/factor13_default_20261220/factor13_stress_report.json`.
Scenarios use the final effective sleeve weights (base weight x 1.5).

| Scenario | Cumulative return | Max drawdown |
|---|---:|---:|
| Carry earns -10 bp/day for 60 days | -4.13% | -4.13% |
| 5% one-day adverse basis move in carry | -3.51% | -3.51% |
| 10% one-day shock to P, VWAP and triple | -6.31% | -6.31% |
| VWAP loses 3% per day for 5 days | -3.53% | -3.53% |
| Combined scenario | **-13.40%** | **-13.40%** |

Risk-share diagnostics:

| Covariance | Largest risk share |
|---|---:|
| Sample covariance | reversal_flow 26.3% |
| Downside covariance | p_top30 29.8% |
| Worst 10% portfolio days | vwap_event 38.6% |

The training covariance cap does not prevent the stress-period risk from
concentrating in the alt-alpha sleeves.

## 5. Combined contract-engine replay

`results/factor13_default_20261220/factor13_contract_replay.json` reports the
combined symbol targets, not just sleeve-level return weighting.

Same-account cross-margin replay:

| Metric | Value |
|---|---:|
| Sharpe | 2.412 |
| CAGR | 25.55% |
| Annual volatility | 9.63% |
| Max drawdown | -5.04% |
| Average gross / equity | **1.359x** |
| Max gross / equity | **1.833x** |
| Average margin utilization | 27.2% |
| Max margin utilization | 36.7% |
| Liquidations | 0 |
| Rejections | 0 |

This is lower than the optimizer's 2.715 because the replay uses daily bars,
samples the event sleeve at 23:00 UTC, and includes the actual contract-engine
execution/cost model. The gap is a model-basis difference, not a new alpha
result.

Separate-wallet replay (70% spot capital / 30% perp capital, fully collateralised
spot, 5x cross margin for the perp wallet):

- The full target is not fundable. The replay scales the target to **90.7%** to
  fit both wallets.
- Even after that scaling, the **perp wallet equity is depleted at collateral
  iteration 2** (minimum perp equity 0.00). The spot wallet still has 7,000 of
  its initial 7,000.
- This is the central implementation finding: a synthetic same-account carry
  hedge does not imply that a fully funded spot wallet plus a separate 5x perp
  wallet can survive without collateral transfers. The perp short leg is
  unhedged inside its own wallet and can be liquidated while the spot wallet is
  profitable.

## 6. VWAP event validation fix

`src/hf/event_carry.py` now uses `validation_window()`, which drops the first
test bar from the validation slice. The event config was regenerated with 10
folds and 80 top-8 selections. The audit bundle contains every selected
configuration in `factor13_event_top8.csv`.

## 7. Audit bundle

The compact audit package is at:

- `artifacts/factor13_audit_20261221/`
- `artifacts/factor13_audit_20261221.zip`
- Latest v2 audit through 2026-12-20: `artifacts/factor13_audit_20261220.zip`

It contains:

- summary JSON, daily returns, daily weights, equity;
- fold table and event top-8 table;
- contribution and 13x13 correlation tables;
- config snapshot, data manifest, audit manifest;
- stress report and contract replay;
- `SHA256SUMS`.

The audit check recomputed the reported Sharpe/CAGR/drawdown and final weights
from the daily returns and weights. All differences are below 1e-12.

## 8. Test status

The focused risk/evidence suite passed 44 tests, including:

- optimizer risk-cap and solver tests;
- VWAP validation-window regression;
- stress scenarios;
- target alignment;
- audit helper tests;
- 13-factor shadow validation and symbol-target tests with missing-evidence
  failures enabled.

The full repository suite still needs optional research dependencies
(`optuna`, `matplotlib`) that are not installed in the verification runtime;
the focused suite does not skip missing 13-factor evidence.

## 9. What is still not proven

- The candidate is still selected on the same historical data.
- The v2 numbers are not a prospective out-of-sample record.
- The separate-wallet model shows a collateral failure, so the current
  same-account cross-margin result must not be presented as directly executable
  without a collateral-transfer or treasury policy.
- The event sleeve's daily replay is an approximation; intraday event margin is
  not modeled.
