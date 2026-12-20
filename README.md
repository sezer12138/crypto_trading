# Crypto Trading Data Fetcher & Backtest System

加密货币多因子组合与策略研究仓库。当前核心是一条 **13 因子、cluster 风险预算、
causal walk-forward、10% 波动率目标**的多因子组合；另有海龟、单资产 Momentum、
VWAP-dip event 与 Quandora P 等研究模块。

> **当前默认策略（2026-12-20 起）：13 因子 cluster-capped walk-forward 组合。**
> 默认方法 `walk_forward_cluster_risk_cap_alt_alpha_vol_target`；默认配置
> [`config/factor_portfolio_default.yaml`](config/factor_portfolio_default.yaml)；
> 默认策略回测报告
> [`FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md`](FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md)。

## 当前默认策略：13 因子多因子组合

默认组合由 **11 个原有多因子 sleeve + 2 个 alt-alpha sleeve** 组成，分为 6 个
cluster。当前回测使用 **2023-01-01 → 2026-12-19** 的 8 折 expanding walk-forward
（首折训练从 2022-04-16 开始，因为 VWAP event OOS 从该日开始）。

### 最近回测结果（vol-targeted，扣 5 bps 组合换手成本）

| 指标 | 新默认 13 因子 | 同窗口旧默认 11 因子 | 同 fold 11 因子 refit |
|---|---:|---:|---:|
| Sharpe | **2.739** | 2.214 | 2.038 |
| CAGR | **25.74%** | 24.45% | 22.51% |
| 年化波动 | **8.50%** | 10.11% | 10.22% |
| 最大回撤 | **-3.59%** | -5.66% | -5.86% |
| 平均换手 | 3.72x | — | 4.65x |
| CPCV 中位 Sharpe | 2.560（15/15 为正） | — | — |
| DSR (N=100) | z=3.43, p=0.0003 | — | — |

- 数据截至 **2026-12-19**（最后一个完整 UTC 日）。
- 新默认回测从 2023-01-01 开始，不能和旧默认全窗口 2022–2026 的 Sharpe 1.903 直接比较。
- 这是同一段 2022–2026 历史上筛选、调参的候选结果，不是新的 untouched holdout。
- 新默认 Sharpe 相对同 fold baseline +0.701；20-day block bootstrap 90% 区间
  `+0.281` 到 `+1.167`。

### 组合构造

| cluster | sleeve | 权重上限 | 风险贡献上限 |
|---|---|---:|---:|
| carry | `spot_perp_carry` | 50% | — |
| trend | `turtle`, `quality_momentum_lowvol`, `regime_trend_blend`, `multihorizon_trend`, `keltner_breakout`, `dual_momentum`, `range_expansion`, `momentum` | 50% | 45% |
| reversal_flow | `triple_reversion_flow` | 25% | — |
| low_beta | `low_beta_trend` | 10% | — |
| **p_top30** | 新增：Quandora Participation P | **20%** | **20%** |
| **vwap_event** | 新增：VWAP-dip event ensemble | **20%** | **20%** |

- 协方差：Ledoit-Wolf linear shrinkage toward scaled identity。
- 簇内：ERC；簇间：capped max-Sharpe，带权重上限和风险贡献上限（SciPy SLSQP）。
- 权重再平滑：100 次 circular block bootstrap，20 日 block，seed 42。
- 波动率目标：年化 10%，60 日回看，scale `[0.5, 1.5]`，只用 t-1 及以前数据。
- 成本：组合层 5 bps allocation turnover；各 sleeve 自身成本与 funding 已计入 sleeve 收益。

### 两个新增 alpha sleeve

- **`p_top30`**：Quandora Participation P（taker-buy flow 乘以 abnormal volume activity）；
  point-in-time top-30（按 30 日 quote volume 选择，30 日刷新），每日横截面排名，
  做多 top 20% / 做空 bottom 20%，dollar-neutral gross 1，**hold 3 天**；
  7 bps/side 成本并计入 funding。top-50 版本表现明显更差，因此默认仅用 top-30。
- **`vwap_event`**：20 个 USDT 永续上的 VWAP-dip 事件 ensemble；`close / trailing VWAP - 1`
  向下穿过 −2% 到 −4% 阈值时做多，持有 4/12/24h，top-8 参数按 12 个月训练 +
  6 个月验证选出，long-only，BTC 100-day EMA 过滤；收益尾部集中，top10 event days
  约占 event PnL 的 54%。

更详细的逐因子策略规则、收益贡献、13×13 相关性、fold 稳定性见报告
[`FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md`](FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md)
第 8 节及 `results/factor13_default_20261220/` 下的明细 CSV。

### 关键结果与限制（必读）

- 贡献最大：`vwap_event` 29.5%、`triple_reversion_flow` 21.1%、
  `spot_perp_carry` 14.6%、`p_top30` 13.3%。13 个 sleeve 合计毛贡献约
  6.427 bp/日，扣费后 vol-targeted 净收益 6.376 bp/日。
- 13 因子日收益两两相关平均 0.316；趋势簇内部最高 0.87，P 与旧因子几乎不相关，
  P 与 VWAP 相关 −0.04。
- 加入新 sleeve 后 `reversal_flow` 平均风险贡献约 39%，是当前最大单一风险来源。
- `vwap_event` 是 long-only crash-rebound 型策略，尾部很集中；`p_top30` universe
  很敏感。两者都是同一段历史中筛选出来的，不能当作无偏 OOS 业绩。
- 更早的 10 因子线性回归组合仍可通过 `config/factor_portfolio_legacy_10.yaml`
  作 legacy baseline；旧 11 因子版本可通过下面的 `--no-alt-alpha` 重跑。

## 回测 / 复现命令

当前默认结果目录是 `results/factor13_default_20261220/`（`results/` 和 `data/` 均不提交）。
已有缓存时只需最后一条：

```bash
# 1) 11 个核心 sleeve 的日收益（写入同一个 results-dir）
python scripts/backtest_turtle.py --cache-dir data/historical \
  --results-dir results/factor13_default_20261220 \
  --system both --symbols BTCUSDT,ETHUSDT,SOLUSDT
python scripts/backtest_factor_zoo.py --cache-dir data/historical \
  --results-dir results/factor13_default_20261220
python scripts/build_momentum_factor.py --cache-dir data/historical \
  --results-dir results/factor13_default_20261220

# 2) 两个 alt-alpha 输入：factor_p_top30_equity.csv / factor_vwap_event_equity.csv
#    P 的构造见 src/quandora/factor.py + scripts/run_quandora_factor.py；
#    VWAP event 见 src/hf/event_carry.py + scripts/hf_event_carry.py。
#    当前 results/factor13_default_20261220/ 中已有这两个输入文件。

# 3) 默认 13 因子 walk-forward 优化与回测（首测 2023-01-01，8 折）
python scripts/optimize_factor_portfolio.py --results-dir results/factor13_default_20261220

# 4) 测试
pytest tests/test_factor_optimizer.py tests/test_factor_portfolio.py \
  tests/test_hf_event_carry.py tests/test_factor_zoo.py -q
```

输出（`results/factor13_default_20261220/`）：

- `factor_portfolio_optimized_13_summary.json` — 指标、fold、CPCV、DSR、权重
- `factor_portfolio_optimized_13_returns.csv` — 逐日 base / vol-targeted 收益
- `factor_portfolio_optimized_13_weights.csv` — 逐日目标权重
- `factor_details.csv` — 每个因子的 Sharpe、CAGR、回撤、贡献、fold 稳定性
- `factor_correlation_13.csv` — 13×13 日收益相关性
- `factor_contribution_by_year_bp.csv` — 分年贡献

复现旧 11 因子版本（仅用于历史对照）：

```bash
python scripts/optimize_factor_portfolio.py \
  --results-dir results/factor11_binance_to_now_20261220 \
  --no-alt-alpha --first-test 2022-01-01
```

### 数据

- 默认组合的 11 个核心 sleeve 来自 Binance USD-M 永续和 BTC/ETH/SOL 现货 1h；
  原始价格与 funding 数据均由 Binance 提供。
- P 使用 139-name 候选池（138 个有数据；point-in-time top-30）和 Binance 日度
  funding；VWAP event 使用 20 个 USDT 永续 1h。
- 数据覆盖/来源/结束日期的 manifest：
  `results/binance_refresh_20261220/data_manifest.json`。
- 历史数据抓取脚本：`scripts/fetch_hf_archives.py`、`scripts/fetch_quandora_data.py`；
  研究数据不提交到 Git。

## 研究文档与来源

- 组合回测报告：[FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md](FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md)
- 因子挖掘与 9 个 factor-zoo 因子：[FACTOR_MINING_REPORT.md](FACTOR_MINING_REPORT.md)
- 组合方法调研：[FACTOR_COMBINATION_METHODS_RESEARCH.md](FACTOR_COMBINATION_METHODS_RESEARCH.md)
- Quandora P：[QUANDORA_FACTOR_RESEARCH.md](QUANDORA_FACTOR_RESEARCH.md)、
  [QUANDORA_INCREMENT_RESEARCH.md](QUANDORA_INCREMENT_RESEARCH.md)
- VWAP-dip event / 中高频研究：[HF_STRATEGY_RESEARCH.md](HF_STRATEGY_RESEARCH.md)、
  [HF_CONTRACT_ENGINE_RERUN.md](HF_CONTRACT_ENGINE_RERUN.md)
- 永续引擎：[PERP_CONTRACT_BACKTEST.md](PERP_CONTRACT_BACKTEST.md)
- 海龟策略：[TURTLE_STRATEGY.md](TURTLE_STRATEGY.md)
- 单资产 Momentum：[MOMENTUM_STRATEGY.md](MOMENTUM_STRATEGY.md)

旧 11 因子报告、10 因子线性回归报告及其旧 report builder 已从当前分支删除，
避免与当前默认策略混淆；需要历史实现时看对应 Git commit。

## 其他代码 / 快速开始

仓库其余部分是通用单资产策略回测、Turtle、HF event 数据抓取和研究工具，
与当前 13 因子默认策略相互独立：

```bash
pip install -r requirements.txt
python run_backtest.py --coin btc --strategy momentum
python scripts/backtest_turtle.py --cache-dir data/historical --results-dir results
python scripts/hf_event_carry.py --prefix hf_event_verify
pytest tests/ -q
```

核心目录：

- `src/perp_backtest/factor_optimizer.py` — cluster optimizer /
  risk-cap solver / walk-forward / CPCV
- `src/perp_backtest/factor_portfolio.py` — 因子收益 loader 与默认权重
- `src/perp_backtest/factor_zoo.py` — 9 个 factor-zoo sleeve
- `src/perp_backtest/turtle.py` — Turtle sleeve
- `src/quandora/` — P 因子的信号与回测
- `src/hf/` — VWAP-dip event / carry 研究代码
- `scripts/optimize_factor_portfolio.py` — 默认 13 因子 walk-forward 主入口
- `config/factor_portfolio_default.yaml` — 当前默认配置

## 测试与风险提示

```bash
pytest tests/ -q
```

最近一次运行：550 passed，1 个与多因子策略无关的既有 `hf_live` 测试失败。
所有结果为历史回测，不构成实盘建议；研究过程存在多重检验和样本内选择偏差。
