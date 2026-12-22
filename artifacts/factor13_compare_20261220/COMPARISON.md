# 13-Factor v1 vs v2 — Same-Window Comparison

Window: **2023-01-01 -> 2026-12-20**

| Metric | v1 (no reversal cap) | v2 (25% cap) | Delta |
|---|---:|---:|---:|
| sharpe | 2.7381 | 2.6502 | -0.0879 |
| cagr_pct | 25.7218 | 26.2221 | +0.5004 |
| annual_vol_pct | 8.4931 | 8.9396 | +0.4465 |
| max_drawdown_pct | -3.5948 | -4.6928 | -1.0980 |
| total_return_pct | 148.2666 | 152.2153 | +3.9487 |
| avg_daily_bps | 6.3713 | 6.4909 | +0.1195 |

CPCV median Sharpe: v1 2.571, v2 2.578

DSR z: v1 3.43, v2 3.17

Daily vol-targeted return correlation: 0.9571

## Average risk shares

| Cluster | v1 | v2 | Delta |
|---|---:|---:|---:|
| carry | 16.35% | 22.25% | +5.89% |
| trend | 14.34% | 21.50% | +7.16% |
| reversal_flow | 39.29% | 22.50% | -16.79% |
| low_beta | 4.45% | 6.11% | +1.66% |
| p_top30 | 11.23% | 12.18% | +0.95% |
| vwap_event | 14.34% | 15.47% | +1.13% |

## Stress scenarios

| Scenario | v1 cumulative | v2 cumulative | v1 max DD | v2 max DD |
|---|---:|---:|---:|---:|
| funding_reversal | -4.03% | -4.13% | -4.03% | -4.13% |
| basis_blowout | -3.43% | -3.51% | -3.43% | -3.51% |
| alt_crash | -6.73% | -6.31% | -6.73% | -6.31% |
| vwap_stop_streak | -3.56% | -3.53% | -3.56% | -3.53% |
| combined | -13.73% | -13.40% | -13.73% | -13.40% |

## Contract-engine replay

| Run | Same-account Sharpe | CAGR | Vol | Max DD | Avg gross | Max gross | Split-wallet status |
|---|---:|---:|---:|---:|---:|---:|---|
| v1 | 2.369 | 23.68% | 9.15% | -5.02% | 1.393x | 1.857x | failed |
| v2 | 2.326 | 24.49% | 9.61% | -5.04% | 1.362x | 1.833x | failed |

## Final weights

| Sleeve | v1 | v2 | Delta |
|---|---:|---:|---:|
| triple_reversion_flow | 17.02% | 14.29% | -2.73% |
| vwap_event | 16.08% | 15.91% | -0.16% |
| multihorizon_trend | 0.32% | 0.38% | +0.06% |
| keltner_breakout | 0.34% | 0.40% | +0.06% |
| turtle | 0.53% | 0.62% | +0.10% |
| p_top30 | 11.77% | 11.88% | +0.11% |
| quality_momentum_lowvol | 0.60% | 0.73% | +0.12% |
| regime_trend_blend | 1.01% | 1.19% | +0.19% |
| dual_momentum | 1.20% | 1.42% | +0.22% |
| low_beta_trend | 2.05% | 2.28% | +0.23% |
| range_expansion | 1.37% | 1.64% | +0.27% |
| momentum | 2.04% | 2.43% | +0.39% |
| spot_perp_carry | 45.69% | 46.83% | +1.14% |
