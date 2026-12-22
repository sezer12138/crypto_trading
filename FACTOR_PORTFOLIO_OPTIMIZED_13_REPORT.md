# 优化 13 因子多因子组合 — 默认策略回测报告

> **Status note (2026-12-21).** This report describes the frozen
> `factor13_candidate_v1` baseline through 2026-12-19. The current candidate
> (`factor13_candidate_v2_20261221`) adds a 25% `reversal_flow` risk-contribution
> cap and is documented in `FACTOR13_RISK_HARDENING_REPORT.md`. The 2.739 Sharpe
> below is not the result of the risk-hardened candidate.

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
**25.8%**，不是最初 5–10% 的保守预算。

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


## 8. 因子级细节、收益贡献、相关性与稳定性

本节统一使用 **2023-01-01 → 2026-12-19** 的 13 个 sleeve 日净收益。
单因子统计是各 sleeve 自身的收益（各自已经有交易成本/funding），不是按组合权重后的
贡献；贡献拆分使用组合目标权重 `weight_i,t × vol_scale_t × return_i,t`。


### 8.1 现货-永续资金费 Carry — `spot_perp_carry`


- **cluster**：`carry`（Carry 资金费率）；**平均基础权重** 42.80%；**最后 fold 权重** 45.69%。

- **标的**：BTCUSDT / ETHUSDT 现货 + USDT-M 永续（4 条腿）

- 持仓：每个币对做多现货 `+0.5`、做空永续 `-0.5`；两对合计 gross `2.0`，按币对美元中性。

- 信号：always-on，不做趋势或强弱判断。收益主要来自空头永续收到的正资金费，以及现货-永续基差；funding 转负时会亏钱。

- 调仓：每 7 个交易日把目标整体乘以 `1.00` 或 `1.01`（交替），让 ON_CHANGE 引擎重置对冲数量；这是执行细节，不是 alpha 信号。

- 执行：合约引擎，5x cross margin；5 bps taker fee、2 bps slippage、5 bps liquidation fee、每日 funding。

- 实现细节：现货腿用 1h spot 数据日度聚合为线性合成 symbol，和永续放在同一个保证金账户中模拟。真实执行需要现货与合约钱包拆分。



### 8.2 三重反转 / 订单流 — `triple_reversion_flow`


- **cluster**：`reversal_flow`（反转 / 订单流）；**平均基础权重** 19.20%；**最后 fold 权重** 17.02%。

- **标的**：20 个 USDT-M 永续

- 最终信号 = `0.12 × 恐慌反弹 + 0.41 × 横截面 band 动量 + 0.47 × taker-buy 订单流动量`。

- 恐慌反弹（12%）：单日收益 `< -5%` 且成交量 `> 20 日中位量的 3 倍` 时做多；单名目标权重 `0.25`、持有 20 个目标日，子腿 gross 上限 `3`。这个子腿只做多。

- 20 日 band 动量（41%）：`z20 = (close - SMA20) / std20`；对 20 个币做百分位排名、去均值并按绝对值归一到 gross 1（多高 z、空低 z），每 3 个交易日重算并持有。

- taker-buy flow 动量（47%）：日度 `sum(taker_buy_quote) / sum(quote_volume)`（从 1h 数据汇总）的横截面百分位排名，归一到 gross 1，多高/空低，每 7 个交易日重算。

- 两条横截面腿按 dollar-neutral 目标配权；恐慌反弹子腿只做多。权重以收盘时信息计算，下一根日线开盘执行。



### 8.3 VWAP-dip event — `vwap_event`


- **cluster**：`vwap_event`（VWAP event）；**平均基础权重** 16.88%；**最后 fold 权重** 16.08%。

- **标的**：20 个 USDT-M 永续；long-only event sleeve。

- 原始信号：`dev = close / trailing VWAP(close, volume, window) - 1`；window ∈ {2h, 4h}，当 `dev` 向下穿过 −2% / −2.5% / −3% / −4% 阈值时入场。

- 持有：4 / 12 / 24 小时；单名目标 cap 0.25 或 0.5；只做多。BTC 100-day EMA（`ema2400`）过滤新开仓，不屏蔽已有仓位。

- 选择：48 个候选配置，12 个月训练 + 6 个月验证，用验证 Sharpe 选 top-8，然后在接下来 6 个月的测试窗口等权组合；训练/验证/测试按时间向前滚动。

- 成本：taker 5 bps + slippage 2 bps（7 bps/side）并计 funding；这里是 event-only 的日收益，不包含 carry。尾部很集中，OOS 全期（2022-04 → 2026-12）中 top10 event days 约占 event PnL 的 54.1%。

- 窗口：2022-04-16 起；本次刷新加入了 2026-10-16 → 2026-12-19 的最后部分 fold（验证窗口在前，仍保持因果）。



### 8.4 P top-30（Participation） — `p_top30`


- **cluster**：`p_top30`（P top-30）；**平均基础权重** 8.92%；**最后 fold 权重** 11.77%。

- **标的**：USDT-M 永续，point-in-time top-30 by trailing 30-day quote volume，每 30 天更新一次；候选池 138 个有数据的 symbol。

- 信号 `P`：先由日度 taker-buy 数据得到 `flow = (buy - sell) / (buy + sell)`；`activity = (MA7(log volume) - MA28(log volume)) / std28(log volume)`；`weighted_flow = MA7(flow) * (1 + tanh(activity)) / 2`；最后 `P = MA7(weighted_flow)`。

- 组合：每日按 P 在 top-30 内做横截面排名，做多 top 20%、做空 bottom 20%，等权 dollar-neutral，gross 1；信号带 `hold 3 days`（3 天调仓）。

- 成本：7 bps/side + 每日 funding；point-in-time top-30 是核心设计，top-50 的历史结果明显更差（Sharpe 0.261），不要把它当成同一因子。

- 用途：sleeve 的日净收益进入组合的 `p_top30` cluster；cap 20% / risk cap 20%。



### 8.5 低 Beta 趋势 — `low_beta_trend`


- **cluster**：`low_beta`（低 Beta）；**平均基础权重** 3.63%；**最后 fold 权重** 2.05%。

- **标的**：20 个 USDT-M 永续

- 对每个币计算相对 BTC 日收益的 60 日滚动 beta（至少 30 个观测）。

- 每 7 个交易日重新排序，等权做多 beta 最低的 5 个币（各 20%，总 gross 1），中间持有不变。

- 市场开关：仅当 BTC `close > SMA200` 且 20 个币中 `close > 自身 SMA50` 的比例 `> 55%` 时持有，否则全部空仓。

- long-only；权重计算只用当日及之前的数据，次日开盘执行。



### 8.6 1h Momentum — `momentum`


- **cluster**：`trend`（趋势）；**平均基础权重** 2.27%；**最后 fold 权重** 2.04%。

- **标的**：BTC / ETH / SOL 现货 1h

- 底层是仓库内置 `MomentumStrategy`，在 BTC/ETH/SOL 现货 1h 上分别回测，再把三个币的日收益等权平均。SOL 上市前只用已上市币种。

- 基础信号：16 小时 ROC `> 5.5%` 且 12 小时价格动量 `> 0`（向上穿越阈值）→ 买入；16 小时 ROC `< -5.5%` 且 12 小时动量 `< 0`（向下穿越阈值）→ 平仓。

- 趋势过滤：1500 小时 SMA；只屏蔽均线下方的**新开多**信号，不阻止平仓。

- 波动目标：720 小时 lookback；入场目标权重 `= min(0.95, 30% / 年化已实现波动)`；当实际权重超过目标 `0.10` 时减仓，最大权重 0.95。

- 执行：现货 `BacktestEngine`；10 bps 手续费、10 bps 滑点、5% 止损、最短持有期、每日最多 6 笔交易。



### 8.7 区间扩张突破 — `range_expansion`


- **cluster**：`trend`（趋势）；**平均基础权重** 1.57%；**最后 fold 权重** 1.37%。

- **标的**：BTC / ETH / SOL

- 设置条件：上一根日线的 `high - low > 上一根 ATR20`。

- 做多入场：当日 `close > 前一日 high`，且收盘在当日 high–low 区间上 20%（`(close - low) / (high - low) >= 0.8`）。

- 出场：`close < EMA20`，或持有达到 15 个交易日的时间止损。代码也写了对称的做空条件，但最终 `clip(lower=0)` 只保留多头。

- 仓位：`state × min(0.50, 1 / RV20)`；RV20 是 20 日对数收益年化波动（最低按 5% 处理）。



### 8.8 双动量 Top-1 — `dual_momentum`


- **cluster**：`trend`（趋势）；**平均基础权重** 1.37%；**最后 fold 权重** 1.20%。

- **标的**：BTC / ETH / SOL

- 每周最后一个收盘时，计算 BTC/ETH/SOL 的 30 日收益；只选 30 日收益最高且为正的 1 个币（相对 + 绝对动量）。

- 权重 `= min(1.0, 0.30 / vol30)`，其中 `vol30` 是 30 日年化日收益波动；权重持有到下一周。

- 仅做多或空仓；周内 `ffill`，gross 上限 3x。



### 8.9 制度趋势混合 — `regime_trend_blend`


- **cluster**：`trend`（趋势）；**平均基础权重** 1.15%；**最后 fold 权重** 1.01%。

- **标的**：BTC / ETH / SOL

- 先用 30 日已实现波动率的倒数做 inverse-vol 权重，并做归一化。

- 制度腿（50%）：只有 BTC `close > SMA50` 时，做多 BTC/ETH/SOL 的 inverse-vol 篮子；30 日 vol target 30%，gross 上限 2。

- 趋势腿（50%）：每个资产按 `sign(close - SMA50)` 做多/做空，再乘 inverse-vol 权重；同样 30% vol target，gross 上限 3。

- 两条腿 50/50 合成，再应用 5% L1 无交易带：目标权重变化 L1 `> 5%` 才更新，否则维持上一期目标。



### 8.10 低波动质量动量 — `quality_momentum_lowvol`


- **cluster**：`trend`（趋势）；**平均基础权重** 0.85%；**最后 fold 权重** 0.60%。

- **标的**：BTC / ETH / SOL

- `r30 = close_t / close_(t-30) - 1`；`s30 = r30 / (std(日收益, 30) × √30)`；`quality = clip(s30, 0, 1)`。

- `vol60 = std(日收益, 60) × √365`；`lowvol = vol60 < 过去 250 日 vol60 中位数`（最少 125 个观测）。

- `uptrend = close > SMA200`。

- 权重 `= quality × lowvol × uptrend`，clip 到 `[0, 1]`；long only，gross 上限 3x。



### 8.11 海龟双系统 — `turtle`


- **cluster**：`trend`（趋势）；**平均基础权重** 0.57%；**最后 fold 权重** 0.53%。

- **标的**：BTC / ETH / SOL

- System 1：20 日 Donchian 突破入场、10 日反向通道出场，并带“上次盈利后跳过下一同向突破”的过滤。

- System 2：55 日 Donchian 入场、20 日出场，不带过滤。

- 两者共用：ATR20 作为 N；每个 unit 让 1N 的反向波动对应 1% 权益风险；2N 止损；每有利移动 0.5N 加仓；单标的 max 4 units，组合 max 12 units；允许做空。

- 执行：日线、收盘信号、下一日开盘成交；合约引擎，5x cross margin。

- Turtle 因子 = `0.5 × System 1 日收益 + 0.5 × System 2 日收益`，不是两条资金曲线的直接相加。



### 8.12 Keltner 通道突破 — `keltner_breakout`


- **cluster**：`trend`（趋势）；**平均基础权重** 0.44%；**最后 fold 权重** 0.34%。

- **标的**：BTC / ETH / SOL

- 中线是 EMA50(close)，波动带是 ATR10（Wilder 风格平滑）。

- 做多：`close > EMA50 + 2 × ATR10`；平多：`close < EMA50`。

- 代码也计算了对称的空头状态，但最终 `clip(lower=0)`，所以实际只保留多头。

- 每个活跃标的权重 1.0，不做波动缩放；long-only。



### 8.13 多周期趋势一致 — `multihorizon_trend`


- **cluster**：`trend`（趋势）；**平均基础权重** 0.36%；**最后 fold 权重** 0.32%。

- **标的**：BTC / ETH / SOL

- 对 10 / 20 / 30 / 60 日四个视窗，分别取 `sign(close_t / close_(t-L) - 1)`。

- `score = max(0, mean(signs))`；权重 = score，gross 上限 3x。

- long-only；四个期限全部为正时 score=1，多数为负时回到 0。



### 8.14 每个因子的收益贡献

贡献的计算是加性的毛分解：

```text
贡献_i = mean_t( effective_weight_i,t × return_i,t ) × 10000   (bp/日)
effective_weight_i,t = base_weight_i,t × vol_scale_t
```

13 项合计 **6.4268 bp/日**，而同窗口 vol-targeted net return 为 **6.3758 bp/日**；
差额约 0.051 bp/日就是组合层 5 bps 换手成本。贡献占比是相对的，不表示可以单独
交易这些贡献，也不把成本摊回每个因子。


| 因子 | 平均基础权重 | 平均有效权重 | 贡献 bp/日 | 年化算术贡献 | 贡献占比 |
|---|---:|---:|---:|---:|---:|
| `vwap_event` | 16.88% | 22.79% | 1.89 | 6.91% | 29.48% |
| `triple_reversion_flow` | 19.20% | 25.90% | 1.36 | 4.95% | 21.10% |
| `spot_perp_carry` | 42.80% | 58.74% | 0.94 | 3.42% | 14.56% |
| `p_top30` | 8.92% | 12.23% | 0.85 | 3.11% | 13.25% |
| `low_beta_trend` | 3.63% | 4.70% | 0.36 | 1.31% | 5.58% |
| `quality_momentum_lowvol` | 0.85% | 1.12% | 0.18 | 0.66% | 2.80% |
| `regime_trend_blend` | 1.15% | 1.53% | 0.17 | 0.62% | 2.64% |
| `momentum` | 2.27% | 3.02% | 0.16 | 0.58% | 2.48% |
| `dual_momentum` | 1.37% | 1.83% | 0.13 | 0.47% | 2.00% |
| `multihorizon_trend` | 0.36% | 0.48% | 0.11 | 0.41% | 1.75% |
| `keltner_breakout` | 0.44% | 0.58% | 0.11 | 0.40% | 1.70% |
| `turtle` | 0.57% | 0.76% | 0.09 | 0.32% | 1.37% |
| `range_expansion` | 1.57% | 2.09% | 0.08 | 0.30% | 1.29% |

![factor contribution](results/factor13_default_20261220/report_assets/contribution.png)


最大的三个贡献来自 **VWAP event (29.5%)、triple_reversion_flow (21.1%)、spot_perp_carry (14.6%)**；P top-30 贡献 13.2%。carry 平均基础权重仍有 42.8%，但因为年化波动只有 0.55%，它的贡献占比低于权重。VWAP 和 P 的权重合计约 25.8%，贡献合计约 42.7%。

**年度贡献（bp/日，按有效权重）：**


| 因子 | 2023 | 2024 | 2025 | 2026（至 12-19） |
|---|---:|---:|---:|---:|
| `vwap_event` | 2.04 | 2.81 | 0.72 | 2.00 |
| `triple_reversion_flow` | 2.45 | 2.71 | -0.15 | 0.39 |
| `spot_perp_carry` | 1.31 | 1.21 | 0.76 | 0.45 |
| `p_top30` | 0.62 | 0.78 | 2.18 | -0.21 |
| `low_beta_trend` | 0.31 | 0.93 | 0.03 | 0.15 |
| `quality_momentum_lowvol` | 0.27 | 0.31 | 0.05 | 0.10 |
| `regime_trend_blend` | 0.17 | 0.22 | 0.11 | 0.18 |
| `momentum` | 0.12 | 0.27 | 0.17 | 0.08 |
| `dual_momentum` | 0.21 | 0.14 | 0.15 | 0.01 |
| `multihorizon_trend` | 0.17 | 0.21 | 0.05 | 0.01 |
| `keltner_breakout` | 0.21 | 0.16 | 0.01 | 0.05 |
| `turtle` | 0.16 | 0.05 | -0.04 | 0.19 |
| `range_expansion` | 0.09 | 0.36 | -0.15 | 0.02 |


2025 年组合的主要贡献来自 P top-30（2.18 bp/日）与 VWAP（0.72 bp/日）；同期
triple_reversion_flow 与 low_beta_trend 接近打平。2026 年 P 的贡献转为负（-0.21 bp/日），
VWAP 仍贡献 2.00 bp/日，这说明两个新 sleeve 的年份表现相关性低，但同时也说明 P 的
贡献并不稳定。

### 8.15 因子相关性

13 个因子全部两两 Pearson 日收益相关性的平均值为 **0.316**。相关最高的几对：


| 因子对 | 相关系数 |
|---|---:|
| `multihorizon_trend` — `keltner_breakout` | 0.87 |
| `multihorizon_trend` — `momentum` | 0.83 |
| `multihorizon_trend` — `dual_momentum` | 0.80 |
| `keltner_breakout` — `momentum` | 0.80 |
| `regime_trend_blend` — `multihorizon_trend` | 0.78 |
| `quality_momentum_lowvol` — `keltner_breakout` | 0.76 |
| `keltner_breakout` — `dual_momentum` | 0.73 |
| `quality_momentum_lowvol` — `multihorizon_trend` | 0.71 |
| `dual_momentum` — `momentum` | 0.71 |
| `regime_trend_blend` — `dual_momentum` | 0.69 |


最高的 0.87 出现在 `multihorizon_trend` 与 `keltner_breakout` 之间，说明趋势簇内部仍然
是相近的风险暴露；P 与所有旧因子的相关系数都在 −0.07 到 +0.06 之间，VWAP 和旧因子
最高是 `low_beta_trend` 0.44、`triple_reversion_flow` 0.29，其余大多 0.14–0.24。
P 与 VWAP 的相关系数为 **−0.04**。完整的 13×13 矩阵在
`factor_correlation_13.csv`，下图是同一矩阵：

![factor correlation](results/factor13_default_20261220/report_assets/correlation.png)

### 8.16 因子的稳定性

下面的 `fold positive` 是 8 个 walk-forward 测试窗口中，单因子收益为正的 fold 数；
fold Sharpe 的中位/最小/最大来自同一组 fold。单因子收益率是 sleeve 自身规模，
不能直接和组合 Sharpe 比较，但可以用来观察稳定性。


| 因子 | 单独 Sharpe | CAGR | 年化波动 | 最大回撤 | 正收益日占比 | fold positive | fold Sharpe 中位 | 最差 fold | 偏度 | 超额峰度 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vwap_event` | 1.97 | 38.5% | 17.3% | -12.0% | 13.1% | 7/8 | 1.86 | -0.36 | 5.04 | 66.4 |
| `triple_reversion_flow` | 1.33 | 23.4% | 16.8% | -13.2% | 50.4% | 6/8 | 1.10 | -1.11 | 2.55 | 22.3 |
| `spot_perp_carry` | 12.46 | 7.1% | 0.5% | -0.6% | 81.2% | 8/8 | 15.54 | 1.39 | 2.26 | 11.4 |
| `p_top30` | 1.43 | 35.7% | 23.2% | -19.9% | 53.8% | 7/8 | 1.67 | -1.77 | -0.01 | 2.6 |
| `low_beta_trend` | 1.07 | 40.4% | 38.5% | -34.3% | 17.6% | 5/8 | 0.69 | -1.03 | 4.16 | 59.6 |
| `quality_momentum_lowvol` | 1.31 | 75.5% | 53.6% | -39.6% | 19.9% | 7/8 | 1.05 | 0.00 | 1.66 | 18.5 |
| `regime_trend_blend` | 1.53 | 52.0% | 30.3% | -25.0% | 50.3% | 8/8 | 1.37 | 0.22 | 1.41 | 10.3 |
| `momentum` | 1.43 | 22.6% | 15.0% | -11.8% | 32.4% | 7/8 | 1.62 | -1.18 | 1.70 | 11.8 |
| `dual_momentum` | 1.20 | 32.4% | 26.2% | -27.8% | 33.1% | 5/8 | 1.05 | -1.36 | 2.37 | 23.4 |
| `multihorizon_trend` | 1.22 | 98.1% | 84.2% | -67.7% | 29.3% | 7/8 | 1.06 | -1.06 | 1.32 | 10.6 |
| `keltner_breakout` | 1.01 | 66.1% | 84.5% | -64.2% | 25.1% | 6/8 | 0.71 | -0.93 | 1.51 | 13.7 |
| `turtle` | 0.74 | 31.3% | 66.3% | -66.7% | 39.8% | 5/8 | 0.33 | -0.85 | 1.17 | 13.5 |
| `range_expansion` | 0.69 | 15.6% | 26.0% | -31.1% | 14.9% | 5/8 | 0.86 | -1.21 | 1.00 | 14.5 |


- **最稳定**：`spot_perp_carry` 8/8 fold 为正，fold Sharpe 中位 15.54，且年化波动
  只有 0.55%；`regime_trend_blend` 也是 8/8 正，但贡献较小。
- **趋势因子内部差异大**：`multihorizon_trend`、`keltner_breakout` 的单独 Sharpe 约
  1.0–1.2，但 fold 中最差约 −1；`turtle` 5/8 fold 为正、最差 fold −0.85，作为小
  sleeve 可以，但不应该以 standalone 方式独立加仓。
- **新 sleeve 的尾部很厚**：`vwap_event` 的正收益日只有 13.1%，超额峰度 66.4，
  但 7/8 fold 为正，贡献占比 29.5%；`p_top30` 7/8 fold 为正，最差 fold −1.77，
  2025 年贡献最好而 2026 年转负。两者都不是“平稳的小 alpha”，需要小仓位和尾部
  风险控制。
- **低 Beta / quality momentum** 的单独年化波动 38–54%、最大回撤 34–40%，
  虽然名义 Sharpe 尚可，但在组合里只有很小的权重；单看百分比收益会被高波动误导。

## 9. 复现

```bash
python scripts/optimize_factor_portfolio.py --results-dir results/factor13_default_20261220
```

新默认策略的 canonical 结果在
`results/factor13_default_20261220/factor_portfolio_optimized_13_*`。
配置在 `config/factor_portfolio_default.yaml`；旧 11 因子结果保留在
`results/factor11_binance_to_now_20261220/` 作为历史对照。
