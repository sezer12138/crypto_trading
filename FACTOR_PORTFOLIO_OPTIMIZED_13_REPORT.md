# 优化 13 因子多因子组合 — 默认策略回测报告

数据截至 **2026-12-19（最后一个完整 UTC 日）**；报告生成 2026-12-20。
2026-12-20 起，默认策略由“11 因子 + trend 风险上限 45%”切换为
“11 因子 + P top-30 + VWAP-dip event”的 13 因子组合。

默认方法：`walk_forward_cluster_risk_cap_alt_alpha_vol_target`
默认配置：`config/factor_portfolio_default.yaml`

## 1. 核心结果

| 指标 | 新默认 13 因子 | 同窗口旧默认 11 因子 | 同 fold 11 因子 refit |
|---|---:|---:|---:|
| 回测窗口 | 2023-01-01 → 2026-12-19 | 2023-01-01 → 2026-12-19 | 2023-01-01 → 2026-12-19 |
| Sharpe | **2.739** | 2.214 | 2.038 |
| CAGR | **25.74%** | 24.45% | 22.51% |
| 年化波动 | **8.50%** | 10.11% | 10.22% |
| 最大回撤 | **-3.59%** | -5.66% | -5.86% |
| 总收益 | **+148.27%** | — | +123.90% |
| 平均换手 | **3.72x** | — | 4.65x |

- 新默认 Sharpe 比同窗口旧默认高 **+0.525**，比同 fold 11 因子 baseline 高 **+0.701**。
- 与同 fold baseline 的 20-day block-bootstrap 2000 次的 90% 区间：
  **+0.281 到 +1.167**，P(Δ>0)=0.9975。
- 新默认 2023–2024 Sharpe **3.309**，2025–2026-12-19 **2.014**。
- 不能把新默认的 2.739 和旧默认全窗口 2022–2026 的 1.903 直接比较：P 的
  funding 与 VWAP event 的 OOS 历史分别从 2021-06 和 2022-04-16 开始，新默认
  只有 2022-04-16 之后的共同训练历史，首个测试日是 2023-01-01。

![equity comparison](results/factor13_default_20261220/report_assets/equity.png)

## 2. 默认策略参数

### 2.1 六个 cluster

| cluster | 因子 | 权重上限 | 风险贡献上限 |
|---|---|---:|---:|
| carry | `spot_perp_carry` | 50% | — |
| trend | `turtle`, `quality_momentum_lowvol`, `regime_trend_blend`, `multihorizon_trend`, `keltner_breakout`, `dual_momentum`, `range_expansion`, `momentum` | 50% | 45% |
| reversal_flow | `triple_reversion_flow` | 25% | — |
| low_beta | `low_beta_trend` | 10% | — |
| **p_top30** | new: Quandora Participation P | **20%** | **20%** |
| **vwap_event** | new: VWAP-dip event ensemble | **20%** | **20%** |

`p_top30` 使用 point-in-time top-30 universe，P signal 每日按横截面 top/bottom 20%
多空，**持有 3 天后调仓**，7 bps/side，计入 funding。`vwap_event` 是原有
VWAP-dip 的 walk-forward top-8 event ensemble，OOS 收益从 2022-04-16 开始，
并延伸到 2026-12-19（最后加入一个部分测试 fold）。

### 2.2 其他参数

- Expanded walk-forward：首测 **2023-01-01**，6 个月 step，8 folds；
  首折训练段 2022-04-16 → 2022-12-31，之后逐折扩展，最后一折训练到 2026-06-30。
- Covariance：Ledoit-Wolf shrinkage 到 scaled identity；簇内 ERC；簇间 capped
  max-Sharpe，带 cluster weight caps 和 cluster risk-contribution caps。
- Bootstrap：100 次 circular block bootstrap，20-day block，seed=42。
- Volatility target：10% 年化、60 日回看、scale [0.5, 1.5]。
- Allocation cost：5 bps 日换手成本；各 sleeve 自身费用、funding 已计入其收益。
- 平均 volatility scale：1.358；最后一日 scale：1.5。

## 3. 权重与风险预算

### 3.1 平均 / 最后 fold 权重

| 因子 | 平均权重 | 最后 fold 权重 |
|---|---:|---:|
| `spot_perp_carry` | 42.80% | 45.69% |
| `triple_reversion_flow` | 19.20% | 17.02% |
| `vwap_event` | 16.88% | 16.08% |
| `p_top30` | 8.92% | 11.77% |
| `low_beta_trend` | 3.63% | 2.05% |
| `momentum` | 2.27% | 2.04% |
| `range_expansion` | 1.57% | 1.37% |
| `dual_momentum` | 1.37% | 1.20% |
| `regime_trend_blend` | 1.15% | 1.01% |
| `quality_momentum_lowvol` | 0.85% | 0.60% |
| `turtle` | 0.57% | 0.53% |
| `keltner_breakout` | 0.44% | 0.34% |
| `multihorizon_trend` | 0.36% | 0.32% |

平均 cluster 权重：carry 42.80%、trend 8.58%、reversal_flow 19.20%、
low_beta 3.63%、p_top30 8.92%、vwap_event 16.88%。两个新 sleeve 合计平均约
**25.6%**，不是最初 5–10% 的保守预算。

平均 cluster 风险贡献（按训练期协方差估计）：carry 16.4%、trend 14.3%、
**reversal_flow 39.3%**、low_beta 4.4%、p_top30 11.2%、vwap_event 14.3%。
`reversal_flow` 是目前组合最大的单一风险来源，这是下一步应当监控并把风险
上限补上的地方。

## 4. 分年表现

| 年份 | Sharpe | 收益 | 年化波动 | 最大回撤 |
|---|---:|---:|---:|---:|
| 2023 | 3.55 | +33.86% | 8.32% | -3.07% |
| 2024 | 3.21 | +43.61% | 11.47% | -3.59% |
| 2025 | 2.21 | +14.84% | 6.35% | -2.85% |
| 2026（至 12-19） | 1.82 | +12.47% | 6.79% | -3.38% |

![yearly returns](results/factor13_default_20261220/report_assets/yearly.png)

## 5. 回撤

![drawdown comparison](results/factor13_default_20261220/report_assets/drawdown.png)

## 6. 稳健性检验

- **Walk-forward**：8 folds，expanding，首测 2023-01-01；每折权重只用测试日之前
  的训练窗口拟合，测试期冻结，只有 vol scale 逐日更新。
- **同 fold 11 因子 baseline**：Sharpe 2.038，CAGR 22.51%，vol 10.22%，
  max DD -5.86%，平均换手 4.65x。新默认的改善不只是换了一个更短的窗口。
- **Bootstrap**：对 baseline vs 新默认的日收益做 20-day block bootstrap 2000 次，
  Sharpe 差的 90% 区间 **+0.281 到 +1.167**。
- **CPCV**（6 blocks、2 test、5-day purge、15 paths、含新 clusters）：
  mean 2.537，median **2.560**，min 1.530，max 3.761，15/15 为正。
- **Deflated Sharpe**（N=100）：z=3.43，p=0.0003，PSR(vs0)=1.0。
  这个 DSR 看起来很强，但它没有完全惩罚本轮对 caps / holding / universe 的多轮
  搜索；不要把它读成独立验证。
- **2025–2026 子区间**：旧 11 因子 baseline Sharpe 1.056，新默认 2.014。

## 7. 口径、限制和风险

- **不是新的 holdout**：P、VWAP、universe 和 cluster caps 都是在同一段
  2022–2026 数据上筛选/调参的，2025–2026 也已经被查看。本次替换默认是研究
  选择，不是前瞻样本外验证。
- **回测起点变短**：新默认从 2023-01-01 开始，不能给出 2022 全年的 13 因子
  可比结果。旧默认在 2022–2026-12-19 的 Sharpe 是 1.903（含 2022）。
- **P 的 universe 敏感**：top-30 hold3 的 Sharpe 是 1.332；top-50 只有 0.261。
  不要因为换成 top-50 还能得到好看的结果就替换默认 universe。
- **VWAP 尾部集中**：top 10 个 event day 占 event PnL 的 54.1%；是 long-only、
  crash-rebound 型策略，在极端行情里可能与现有 sleeve 同时承压。
- **风险贡献集中**：加入新 sleeve 后 reversal_flow 的平均风险贡献约 39.3%。
  交易成本：`p_top30` 约 66.2x/年（hold 3d）、`vwap_event` 的收益已计入自身
  7 bps/side 费用；P 的 funding 和成本已经计入它的 net return。
- **数据**：价格和 funding 均来自 Binance（data.binance.vision + fapi REST）；
  139-name universe 中 138 个有 K 线，截至 12-19 有 129 个仍有行情，23 个
  funding 文件更早结束（退市或归档停止）。完整覆盖见
  `results/binance_refresh_20261220/data_manifest.json`。
- 所有历史回测不代表未来收益，也不是投资建议。

## 8. 复现

```bash
python scripts/optimize_factor_portfolio.py --results-dir results/factor13_default_20261220
```

新默认策略的 canonical 结果在
`results/factor13_default_20261220/factor_portfolio_optimized_13_*`。
配置在 `config/factor_portfolio_default.yaml`；旧 11 因子结果保留在
`results/factor11_binance_to_now_20261220/` 作为历史对照。
