# 13-Factor v1 vs v2 — Same-Window Comparison through 2026-12-20

Date: 2026-12-21

This report refreshes the research data through **2026-12-20** and compares
the frozen v1 allocation with the v2 risk-capped candidate on the **same data,
same 8 walk-forward folds and same cost assumptions**.

## 1. Data refresh

- Binance REST was unreachable from the research environment.
- All cached klines were refreshed from public `data.binance.vision` daily
  archives through 2026-12-20.
- Funding archives were refreshed for October and November 2026. The December
  2026 funding archive was not yet published, so December funding is zero for
  both runs. This affects both candidates identically and makes the comparison
  fair, but the absolute December return is slightly optimistic.
- The P top-30 hold-3 sleeve was rebuilt through 2026-12-20. A few delisted or
  archive-stale symbols (for example EOS, LUNA, MATIC) do not have a December
  20 bar; point-in-time universe selection excludes them when they are not
  eligible.

## 2. Same-window headline results

Window: **2023-01-01 -> 2026-12-20**, after 5 bps allocation turnover cost,
vol-targeted:

| Metric | v1 — frozen, no reversal cap | v2 — 25% reversal cap | Delta |
|---|---:|---:|---:|
| Sharpe | **2.738** | **2.650** | **-0.088** |
| CAGR | 25.72% | 26.22% | +0.50 pp |
| Annual volatility | 8.49% | 8.94% | +0.45 pp |
| Max drawdown | **-3.59%** | **-4.69%** | **-1.10 pp** |
| Total return | 148.27% | 152.22% | +3.95 pp |
| Average daily return | 6.371 bp | 6.491 bp | +0.120 bp |
| CPCV median Sharpe | 2.571 | 2.578 | +0.007 |
| DSR z (N=100) | 3.43 | 3.17 | -0.26 |

The v1 rerun reproduces the original report's 2.739 Sharpe / 25.74% CAGR /
8.50% vol / -3.59% max drawdown almost exactly. This is a strong check that the
data refresh and sleeve rebuild are on the intended window.

Daily vol-targeted return correlation between v1 and v2 is **0.9571**.

## 3. What the risk cap did

Average training-window risk shares:

| Cluster | v1 | v2 | Delta |
|---|---:|---:|---:|
| carry | 16.35% | 22.25% | +5.89 pp |
| trend | 14.34% | 21.50% | +7.16 pp |
| **reversal_flow** | **39.29%** | **22.50%** | **-16.79 pp** |
| low_beta | 4.45% | 6.11% | +1.66 pp |
| p_top30 | 11.23% | 12.18% | +0.95 pp |
| vwap_event | 14.34% | 15.47% | +1.13 pp |

The cap works mechanically: reversal_flow is no longer the dominant risk
source. But the risk does not disappear; it is redistributed mainly to carry
and trend.

This is **not a free improvement**:

- Sharpe is lower by 0.088;
- volatility is higher by 0.45 pp;
- max drawdown is worse by 1.10 pp, concentrated in 2023;
- CAGR and total return are slightly higher, but the risk-adjusted result is
  worse in this sample.

So the correct conclusion is: **v2 is a lower reversal-risk portfolio, not a
dominant portfolio.** If the objective is explicitly to cap reversal_flow risk,
v2 does that. If the objective is to maximize backtest Sharpe, v1 is better on
this sample.

## 4. Yearly breakdown

| Year | v1 Sharpe | v2 Sharpe | v1 return | v2 return | v1 max DD | v2 max DD |
|---|---:|---:|---:|---:|---:|---:|
| 2023 | 3.547 | 3.024 | 33.86% | 35.63% | -3.07% | -4.69% |
| 2024 | 3.206 | 3.224 | 43.61% | 42.75% | -3.59% | -3.93% |
| 2025 | 2.212 | 2.273 | 14.84% | 15.57% | -2.85% | -2.89% |
| 2026 YTD | 1.820 | 1.863 | 12.46% | 12.72% | -3.42% | -3.10% |

The main drawdown difference comes from 2023. v2 is slightly better on Sharpe
in 2024-2026, but much worse in 2023.

## 5. Stress comparison

| Scenario | v1 cumulative | v2 cumulative | v1 max DD | v2 max DD |
|---|---:|---:|---:|---:|
| Carry -10 bp/day for 60 days | -4.03% | -4.13% | -4.03% | -4.13% |
| Carry one-day -5% basis shock | -3.43% | -3.51% | -3.43% | -3.51% |
| P + VWAP + triple one-day -10% | -6.73% | -6.31% | -6.73% | -6.31% |
| VWAP -3%/day for 5 days | -3.56% | -3.53% | -3.56% | -3.53% |
| Combined | **-13.73%** | **-13.40%** | **-13.73%** | **-13.40%** |

The combined stress loss improves modestly, mainly because the alt-crash loss
is smaller. The funding/basis stress is slightly worse because carry weight is
higher. Full-sample sample-covariance reversal risk falls from about 33.9% to
26.4%, still above the 25% training-window cap.

## 6. Contract-engine replay

| Run | Same-account Sharpe | CAGR | Vol | Max DD | Avg gross | Max gross |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 2.369 | 23.68% | 9.15% | -5.02% | 1.393x | 1.857x |
| v2 | 2.326 | 24.49% | 9.61% | -5.04% | 1.362x | 1.833x |

Both separate-wallet replays still fail: with a 70/30 fully collateralised
spot / separate perp-wallet split, the perp wallet is depleted at collateral
iteration 2 even after target scaling. The v1 target scale is 93.97%; the v2
target scale is 90.71%. The same-account cross-margin approximation remains
the only one that does not show wallet depletion, and it relies on shared
collateral.

## 7. Decision

**Decision update (2026-12-22): v2 is promoted to the default strategy.**
The analysis below records why this is a risk-mandate choice, not a claim that
v2 dominates v1 on every metric.

For a risk-controlled mandate, v2 is defensible: it materially lowers the
largest cluster risk. But it does **not** improve the same-window Sharpe or
max drawdown. I would keep both as explicit alternatives:

- **v1**: frozen research baseline, higher Sharpe, higher reversal risk;
- **v2**: risk-controlled candidate, lower reversal risk, slightly lower Sharpe
  and worse drawdown in this sample.

Do not silently choose v2 just because it has a risk cap. The next decision
should be based on the risk mandate and prospective shadow/testnet evidence,
not on the backtest headline alone.

## 8. Artifacts

- `artifacts/factor13_compare_20261220/COMPARISON.md`
- `artifacts/factor13_compare_20261220/comparison.json`
- `artifacts/factor13_compare_20261220/comparison_metrics.csv`
- `artifacts/factor13_compare_20261220/comparison_risk_shares.csv`
- `artifacts/factor13_compare_20261220/comparison_stress.csv`
- `artifacts/factor13_compare_20261220/comparison_contract_replay.csv`
- `artifacts/factor13_audit_v1_20261220.zip`
- `artifacts/factor13_audit_v2_20261220.zip`
