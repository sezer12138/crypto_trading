# Crypto Trading Data Fetcher & Backtest System

中高频加密货币交易策略回测系统，支持 BTC/ETH/SOL 的历史数据获取、策略回测和收益可视化。

> **当前默认策略（2026-12-20）：11 因子 cluster-capped walk-forward 组合 + trend 风险贡献上限 45%。** 四簇 risk budget：carry 上限 50%、trend 50%（含 Momentum）、reversal/flow 25%、low-beta 10%；簇内 ERC + Ledoit-Wolf shrinkage，簇间 capped max Sharpe 并限制 trend 的风险贡献 ≤45%，100 次 block bootstrap，10% causal vol target。Walk-forward（2022-01-01 → 2026-11-30，10 折，扣 5 bps）Sharpe **1.905**、CAGR 20.07%、年化波动 9.86%、最大回撤 -5.88%；CPCV 中位 Sharpe 2.65、DSR(N=100) p=0.025。默认配置见 `config/factor_portfolio_default.yaml`，报告见 [FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md](FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md)。旧 10 因子线性回归版保留为 legacy baseline。

## 🆕 中高频事件策略（Carry-Anchored Event Strategy，2026-12 研究）

针对原 1h/4h Momentum 组合“太慢、近期夏普偏低”的问题，新增了一套研究策略：

> **70% BTC+ETH 现货-永续资金费率对冲（delta-neutral carry） + 30% Walk-Forward VWAP 超跌事件集成**

- 旧向量化权重引擎口径，样本外（2022-04-16 → 2026-10-16，扣费/资金费率）：日频夏普 **2.61**、年化 **13.4%**、最大回撤 **-2.9%**；近两年夏普 **2.85**、年化 **18.1%**；2 倍成本压力测试夏普 **2.24**。
- 事件腿：约 2.9 笔/日、89 笔/月、中位持仓 4 小时；20 个永续合约，只做多；BTC 100 日 EMA 趋势过滤，验证集只用于选参。
- 纯中高频 taker alpha（订单流 / 反转 / lead-lag / 配对 / 日内季节性）在 7bp/边成本下均未达到夏普 2.0，详细失败结论见研究文档。

完整报告与文档：

- 交互式报告：[results/hf_strategy_report.html](results/hf_strategy_report.html)
- 研究文档：[HF_STRATEGY_RESEARCH.md](HF_STRATEGY_RESEARCH.md)
- 永续合约引擎复算：[HF_CONTRACT_ENGINE_RERUN.md](HF_CONTRACT_ENGINE_RERUN.md) — 同一套权重/资金费率，用 `src/perp_backtest/` 按实际数量、逐仓/全仓保证金、资金费率和逐 bar 再平衡成本重跑：样本外日频夏普 **1.86**、年化 **9.34%**、最大回撤 **-3.92%**；无强平/拒单，收益下降主要来自旧权重引擎未计的实际漂移再平衡换手成本。
- 运行策略：`python scripts/hf_event_carry.py`
- 生成报告：`python scripts/build_hf_report.py`

> 这是研究回测，不是实盘建议；carry 腿涉及现货+永续对冲、保证金和基差风险，事件腿是危机反弹型策略、收益时间集中。实盘前必须先 paper/testnet 验证。

### 🧪 Binance Testnet 执行层（2026-12）

组合策略已集成到 **Binance Spot Testnet + Binance USDⓈ-M Futures Testnet**（两个账户、两套 API Key）：

- **70% carry**：现货测试网买入 BTC/ETH，同时在永续测试网做空等额 BTC/ETH；首次运行建仓，之后按月或权益偏离再平衡。
- **30% 事件腿**：每个 1h 收盘，用测试网历史数据按最近 6 个月验证集夏普选出 Top-8 参数，检测 VWAP 超跌并持有 4/12/24h；20 个永续，只做多。
- **净额管理**：carry 空头与事件多头在同一个单向（One-way）永续账户内按净头寸调仓；状态里两腿仍分开记录。
- **风控**：保证金上限、日亏损/最大回撤熔断、KILL 文件、最小下单金额、确定性 clientOrderId 防重复、`--flatten-testnet` 一键平仓。
- **现货/期货资金不匹配**：可用 `spot_equity_cap` 限制计入策略的现货权益，剩余现货 USDT 保持闲置；完整 70/30 约需 `spot_equity_cap ≈ 3.25 × 期货权益`。
- **PnL 口径**：策略权益 = 浮动管理 Spot（含 Spot 腿浮盈/浮亏）+ Futures 权益；闲置 Spot USDT 固定在外。Futures 未实现 PnL 只反映永续腿，carry 的 Spot 腿反向盈亏在“Spot 浮盈”里，策略真实 PnL 看策略权益变化/当日 PnL。
- **监控页面**：`scripts/run_hf_dashboard.py` 提供只读本地 Web 监控（持仓/Delta、账户/保证金、资金费率、实时点差与手续费、术语说明、选参、事件持仓、净值曲线、策略订单与成交历史），默认 `http://127.0.0.1:8765/`，可和 runner 同时运行。

快速使用（完整步骤和资金分配见 runbook）：

```bash
cp config/hf_testnet.example.yaml config/hf_testnet.yaml
cp .env.example .env                  # 填入两套 testnet key（.env 已 gitignore）
# 或 export BINANCE_SPOT_API_KEY/SECRET 与 BINANCE_FUTURES_API_KEY/SECRET

python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --check
python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --once
python scripts/run_hf_testnet.py --config config/hf_testnet.yaml
python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --account
python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --flatten-testnet --reset-state

# 只读 Web 监控（可选，另开一个终端）
python scripts/run_hf_dashboard.py --config config/hf_testnet.yaml --port 8765
# 浏览器打开 http://127.0.0.1:8765/
```

详细操作手册：[HF_TESTNET_RUNBOOK.md](HF_TESTNET_RUNBOOK.md)。注意：这是 testnet 管道与执行层验证，不是实盘；测试网价格、成交、资金费率和流动性均与主网不同，测试网结果不能当作实盘收益预期。

## 🐢 海龟策略因子（Turtle Trading，2026-12 新增）

基于 `src/perp_backtest/` 的永续合约回测引擎新增了经典海龟策略：

- **System 1**：20 日唐奇安突破、10 日反向通道/2N 止损，20 日 ATR 定仓，0.5N 金字塔加仓（最多 4 unit/币），同方向上一笔盈利后跳过下一次突破（简化版过滤）。
- **System 2**：55 日突破、20 日退出、不加盈利过滤。
- 组合级共享 **12 unit** 上限（原始海龟的组合风险限制）；多空双向；目标权重只在入场/加仓/退出时变化。
- **默认海龟策略因子 universe 为 BTC/ETH/SOL**（1% 风险/unit、4 units/币、12-unit 组合上限）。2020-01 → 2026-11 样本内，含手续费/滑点/资金费率：S1 总收益 **+2,798.8%** / CAGR **62.7%** / Sharpe **1.04** / 最大回撤 **-75.4%**；S2 总收益 **+3,931.1%** / CAGR **70.6%** / Sharpe **1.09** / 最大回撤 **-63.9%**。无强平/拒单，但年化波动约 70-75%，**仍是高风险研究策略，不能直接当作实盘配置**。
- 20 币全市场版本保留为对照：`python scripts/backtest_turtle.py --symbols all`（S1 总收益 +111.8% / 最大回撤 -92.1%；S2 +697.3% / -91.3%）。两个版本、风险敏感性和实现差异见 [TURTLE_STRATEGY.md](TURTLE_STRATEGY.md)。

复跑：`python scripts/backtest_turtle.py`；实现位于 `src/perp_backtest/turtle.py`，测试位于 `tests/test_turtle.py`。

## 🧪 海龟式因子挖掘（2026-12-18，多 agent）

6 个并行研究 agent 从趋势、突破/波动率、截面、资金费率、短线反转/订单流和状态风控六个方向筛选，最终保留 **9 个不同机制的因子**。全部用真实永续合约引擎回测（日线、5x 全仓、含手续费/滑点/资金费率），全样本夏普均 >1.5：

| 因子 | Universe | 全样本 Sharpe | 样本外 Sharpe | 最大回撤 |
|---|---|---:|---:|---:|
| `spot_perp_carry` | BTC/ETH spot+perp | 8.41 | 11.79 | -1.0% |
| `triple_reversion_flow` | 20 perps | 1.72 | 1.25 | -13.6% |
| `quality_momentum_lowvol` | BTC/ETH/SOL | 1.70 | 1.09 | -43.2% |
| `regime_trend_blend` | BTC/ETH/SOL | 1.60 | 1.01 | -41.3% |
| `low_beta_trend` | 20 perps | 1.59 | 1.02 | -43.9% |
| `multihorizon_trend` | BTC/ETH/SOL | 1.56 | 0.73 | -78.2% |
| `keltner_breakout` | BTC/ETH/SOL | 1.54 | 0.57 | -74.8% |
| `dual_momentum` | BTC/ETH/SOL | 1.54 | 0.65 | -27.8% |
| `range_expansion` | BTC/ETH/SOL | 1.53 | 0.46 | -31.1% |

9 个因子均为 0 强平 / 0 拒单，但筛选过程测试了数百到上千组配置，**全样本 Sharpe 存在明显多重检验和样本内选择偏差**；多数因子 2024-26 样本外 Sharpe <1.5，不能直接当实盘收益预期。规则、数据质量问题、相关性（趋势簇最高 0.88）及未计入的其他合格变体见 [FACTOR_MINING_REPORT.md](FACTOR_MINING_REPORT.md)。

复跑：`python scripts/backtest_factor_zoo.py`；实现位于 `src/perp_backtest/factor_zoo.py`，测试位于 `tests/test_factor_zoo.py`。

## 🧮 10 因子线性回归组合

旧版把默认 Turtle 因子（System 1/2 日收益等权平均）和上面 9 个因子做成 fund-of-factors，权重只用 2020-01 → 2023-12 拟合，2024-01 → 2026-11 冻结验证。该版本现保留为 legacy baseline。

- **纯 OLS 回归**（无截距、目标为常数收益向量）等价于最大夏普线性组合：它给出 `spot_perp_carry` 97.44%，全样本 Sharpe 8.72 / OOS 10.11；数学最优但几乎是单一 carry，不是有意义的十因子组合。
- **旧版默认（legacy）：带约束的线性回归组合**（每个因子最少 1%、最多 50%、权重和 1）。全样本 Sharpe **2.84**、CAGR 39.18%、年化波动 11.89%、最大回撤 -6.63%；OOS Sharpe **1.66**、OOS CAGR 15.89%、OOS 最大回撤 -5.84%（已扣每日再平衡的 5 bps 权重换手成本）。
- 旧版权重：carry 50.0%、triple_reversion_flow 20.5%、range_expansion 8.6%、regime_trend_blend 8.3%、dual_momentum 5.3%、quality_momentum_lowvol 2.5%、low_beta_trend 1.8%，其余 4 个因子各 1.0%。
- 等权十因子基准全样本 Sharpe 1.96 / OOS 0.93；回归组合明显更好，但 OOS 远低于样本内 3.51，且底层因子本身经过大量筛选，不能当作无偏前瞻业绩。
- **Momentum 加入测试**：把仓库内置 `MomentumStrategy`（BTC/ETH/SOL 现货 1h、1500h 趋势过滤 + 30% 波动目标）作为第 11 个 sleeve 重新拟合。当时 1%-50% 约束下 momentum 只拿到 1% 下限，Sharpe 几乎不变（2.840→2.842）；去掉 1% 下限后它拿到 8.69%，Sharpe 小幅升到 2.977，但 CAGR 降 3.56pp。后来采用 cluster/walk-forward 优化后，11 因子版成为当前默认。详见 [FACTOR_PORTFOLIO_MOMENTUM_REPORT.md](FACTOR_PORTFOLIO_MOMENTUM_REPORT.md)。
- **组合方法调研**：对比了 1/N、逆波动率、ERC、最小方差、最大分散化、HRP 和约束最大夏普，并整理了 shrink covariance、resampled optimization、HRP/NCO、Black-Litterman、vol targeting 等方法。见 [FACTOR_COMBINATION_METHODS_RESEARCH.md](FACTOR_COMBINATION_METHODS_RESEARCH.md)。
- **当前默认：11 因子稳健优化版 + trend 风险贡献上限 45%**：carry/趋势/反转/low-beta 四簇 risk budget，簇内 ERC，Ledoit-Wolf shrinkage 协方差 + capped max Sharpe + 100 次 block bootstrap，10% causal vol target，expanding walk-forward（2022-01 起，10 折，5 bps 换手成本）。在权重上限之上，还限制 trend 簇的训练期风险贡献份额 ≤45%（当前默认，2026-12-20 起）。最终 walk-forward Sharpe **1.905**、CAGR 20.07%、波动 9.86%、最大回撤 -5.88%；CPCV 15 条路径中位 Sharpe 2.65、最低 1.01；DSR N=100 时 z=1.96 / p=0.025。默认配置见 `config/factor_portfolio_default.yaml`；旧 10 因子配置移到 `config/factor_portfolio_legacy_10.yaml`。详见 [FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md](FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md)。

完整方法、权重、成本假设和局限见 [FACTOR_PORTFOLIO_REPORT.md](FACTOR_PORTFOLIO_REPORT.md)。复跑：`python scripts/backtest_factor_portfolio.py`；实现位于 `src/perp_backtest/factor_portfolio.py`。

## 📁 项目结构

```
crypto_trading/
├── README.md                    # 本文件
├── requirements.txt             # Python 依赖
├── setup.sh                     # 安装脚本
├── quick_start.py               # 快速测试脚本
├── run_backtest.py              # 主回测程序 ⭐
├── PERP_CONTRACT_BACKTEST.md    # 永续合约回测引擎说明
├── TURTLE_STRATEGY.md           # 海龟策略规则与回测结果
├── FACTOR_MINING_REPORT.md      # 9 个海龟式因子的多 agent 挖掘报告
├── FACTOR_PORTFOLIO_REPORT.md   # 10 因子线性回归组合报告
├── FACTOR_PORTFOLIO_5Y_REPORT.md # 旧版 10 因子组合最近 5 年报告（legacy）
├── FACTOR_PORTFOLIO_MOMENTUM_REPORT.md # 加入 Momentum 因子的对比测试
├── FACTOR_COMBINATION_METHODS_RESEARCH.md # 多因子组合方法调研
├── FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md # 11 因子 cluster/walk-forward 优化报告
│
├── config/
│   ├── settings.yaml           # 配置文件
│   ├── factor_portfolio_default.yaml # 当前默认 11 因子优化策略配置
│   └── factor_portfolio_legacy_10.yaml # 旧版 10 因子组合权重
│
├── src/                         # 源代码
│   ├── main.py                 # 实时数据获取主入口
│   ├── data_fetcher.py         # 实时数据获取
│   ├── websocket_client.py     # WebSocket 实时流
│   ├── historical_data.py      # 历史数据获取 ⭐
│   ├── strategies/             # 交易策略包 ⭐
│   │   ├── __init__.py         # 工厂函数 get_strategy()
│   │   ├── _base.py            # TradingStrategy 基类
│   │   ├── _helpers.py         # 共享辅助函数
│   │   ├── constants.py        # 策略常量定义
│   │   ├── ma_cross.py         # 双均线策略
│   │   ├── rsi.py              # RSI策略
│   │   ├── ...                 # 其他11个策略模块
│   ├── backtest.py             # 现货 long/flat 回测引擎 ⭐
│   ├── perp_backtest/          # 保证金感知的永续合约回测引擎 + 海龟策略
│   ├── hf/                     # 中高频策略与权重回测
│   ├── perp/                   # 永续动量研究
│   ├── utils.py                # 工具函数
│   └── visualization/          # 可视化包 ⭐
│       ├── __init__.py         # Visualizer 类组合
│       ├── _base.py            # 基类和辅助函数
│       ├── _constants.py       # 可视化常量
│       ├── equity.py           # 权益曲线
│       ├── price_signals.py    # 价格信号图
│       ├── monthly.py          # 月度收益热力图
│       ├── comparison.py       # 策略对比图
│       └── report.py           # 报告生成
│
├── data/                        # 数据目录
│   ├── raw/                    # 原始数据
│   ├── historical/             # 历史K线数据
│   └── processed/              # 处理后数据
│
├── logs/                        # 日志文件
│   ├── backtest.log            # 回测日志
│   └── backtest_*.json         # 决策记录
│
└── results/                     # 回测结果
    ├── *_equity.png            # 权益曲线
    ├── *_signals.png           # 交易信号图
    ├── *_monthly.png           # 月度收益图
    └── strategy_comparison.png # 策略对比
```

## 🎯 核心功能

### 1. 历史数据获取 (`src/historical_data.py`)

**功能：** 从 Binance 获取 BTC/ETH/SOL 的历史K线数据

**数据源确认：**
- ✅ Binance API (api.binance.com) - 免费，支持2年历史数据
- 支持时间粒度：1m, 5m, 15m, 1h, 4h, 1d
- 自动分页处理，突破1000条限制；每页按实际 K 线周期衔接，空响应会重试同一时间窗口，避免 5m 数据缺口

**主要方法：**
```python
fetcher = HistoricalDataFetcher()

# 获取2小时K线数据（2年）
df = fetcher.fetch_historical_data(
    coin='btc',        # 币种
    interval='1h',     # 时间粒度
    days=730,          # 天数
    save_path='data/historical/btc_1h_730d.csv'
)

# 批量获取多个币种
results = fetcher.get_all_coins_historical(
    coins=['btc', 'eth', 'sol'],
    interval='1h',
    days=730
)
```

### 2. 交易策略 (`src/strategies/` package)

**已实现策略：**

#### 2.1 双均线交叉策略 (MovingAverageCrossStrategy)
- **类型：** 中频趋势跟踪
- **逻辑：** 短均线上穿长均线买入，下穿卖出
- **参数：** short_window=10, long_window=30

#### 2.2 RSI 超买超卖策略 (RSIStrategy)
- **类型：** 中高频均值回归
- **逻辑：** RSI<30 买入，RSI>70 卖出
- **参数：** period=14, oversold=30, overbought=70

#### 2.3 布林带策略 (BollingerBandsStrategy)
- **类型：** 中高频通道突破
- **逻辑：** 价格触及下轨买入，触及上轨卖出
- **参数：** window=20, num_std=2.0

#### 2.4 多因子组合策略 (MultiFactorStrategy) ⭐推荐
- **类型：** 高频综合策略
- **逻辑：** 结合均线趋势 + RSI + 成交量 + 波动率
- **因子权重：**
  - 均线趋势 (30%)
  - RSI 归一化 (30%)
  - 成交量确认 (20%)
  - 波动率过滤 (20%)

#### 2.5 均值回归策略 (MeanReversionStrategy)
- **类型：** 高频统计套利
- **逻辑：** 价格偏离均值过大时反向操作
- **参数：** window=20, entry_z=2.0, exit_z=0.5

#### 2.6 MACD趋势策略 (MACDStrategy)
- **类型：** 中频趋势跟踪
- **逻辑：** MACD线上穿信号线买入，下穿卖出
- **参数：** fast=12, slow=26, signal=9

#### 2.7 突破策略 (BreakoutStrategy)
- **类型：** 高频趋势跟踪
- **逻辑：** 价格突破N周期高点买入，突破N周期低点卖出
- **参数：** window=20, confirmation=True

#### 2.8 VWAP均值回归策略 (VWAPStrategy)
- **类型：** 高频均值回归
- **逻辑：** 价格低于VWAP买入，高于VWAP卖出
- **参数：** window=20, deviation=0.01

#### 2.9 动量策略 (MomentumStrategy)
- **类型：** 中频趋势跟踪
- **逻辑：** 买入和卖出分别使用独立的价格变化率(ROC)、动量周期和阈值
- **买入参数：** buy_roc_period=16, buy_momentum_period=12, buy_threshold=0.055
- **卖出参数：** sell_roc_period=16, sell_momentum_period=12, sell_threshold=0.055
- **区间配置：** 回测会按币种和K线区间查找配置；BTC/1h 显式使用以上通用默认值，BTC/5m 使用买入参数 `4032, 12, 0.055` 和卖出参数 `48, 864, 0.035`，其他组合回退到通用默认值
- **参数搜索：** 省略参数范围时，小时级数据使用原始网格，分钟级数据会把小时长度转换成对应K线数量；候选参数还必须通过三个时间稳定性区间和最终验证集检查
- **详细说明：** [MOMENTUM_STRATEGY.md](MOMENTUM_STRATEGY.md)
- **默认风控 overlay：** BTC/ETH/SOL 1h 默认在信号外层叠加 1500 小时趋势过滤和 30% 年化波动目标，可用 `--plain-momentum` 关闭。5 年（2021-11 ~ 2026-11）对比原始信号：BTC +95.7%（回撤 -15.4%）vs +69.9%（-50.5%）；ETH +70.1%（-27.8%）vs -29.4%（-59.2%）；SOL +108.5%（-15.2%）vs -19.9%（-82.7%）。最后一年 holdout 三资产均为正；但 BTC 5 年仅约 21 个完整回合，统计功效有限
- **注意：** 当前对称默认值来自旧版三参数训练集排名第一的结果（训练收益 121.50%、夏普比率 2.14、回撤 -16.98%），但时间顺序验证集收益为 -18.16%、夏普比率为 -2.02。BTC/5m 配置是 1800 天扩大搜索的训练稳定性第一名，训练收益 457.26%、稳定性复合收益 434.08%，但验证收益为 -19.01%，低于旧配置同期的 30.50%，且验证回撤 -36.43%。该配置是按用户选择启用的实验参数，并未通过自动采用门槛

#### 2.10 ATR动态止损策略 (ATRStopLossStrategy)
- **类型：** 高频趋势跟踪
- **逻辑：** 基于ATR的动态止损和止盈
- **参数：** atr_period=14, multiplier=2.0, trend_ma=50

#### 2.11 随机指标策略 (StochasticStrategy)
- **类型：** 中高频均值回归
- **逻辑：** K线上穿D线且低于20买入，K线下穿D线且高于80卖出
- **参数：** k_period=14, d_period=3

#### 2.12 网格交易策略 (GridStrategy)
- **类型：** 中高频震荡市策略
- **逻辑：** 在预设价格区间内，每隔一定间距挂单买入和卖出
- **适用市场：** 震荡行情
- **参数：** lower_price, upper_price, grid_num, amount_per_grid
- **风险提示：** 单边行情可能穿网亏损
- **使用：** `python run_backtest.py --strategy grid`

#### 2.13 马丁格尔策略 (MartingaleStrategy) ⚠️ 高风险
- **类型：** 高风险博弈策略
- **逻辑：** 亏损后加倍下注，直到获利后回到初始下注额
- **适用场景：** 极小资金测试，不适合实盘
- **参数：** base_amount, multiplier, max_steps, target_profit, stop_loss
- **风险提示：** 需要充足资金，连续亏损可能爆仓
- **使用：** `python run_backtest.py --strategy martingale`

**使用方式：**
```python
from strategies import get_strategy

# 获取策略
strategy = get_strategy('multi_factor')

# 或自定义参数
strategy = MultiFactorStrategy(
    ma_short=5,
    ma_long=20,
    rsi_period=14,
    volume_threshold=1.5
)

# 生成信号
df_with_signals = strategy.generate_signals(df)
```

### 3. 回测引擎

仓库按资产和保证金模型保留四个独立回测引擎，互不替代：

| 引擎 | 入口 | 适用场景 |
|---|---|---|
| 现货 long/flat | `src/backtest.py` → `BacktestEngine` | 13 个内置现货策略；只做多或空仓，无做空、杠杆和资金费率 |
| 永续动量研究 | `src/perp/momentum.py` → `run_perp_momentum_backtest` | 多资产、只做多、可设 gross leverage 的向量化动量研究；包含费用和资金费率，不含保证金/强平/盘中止损 |
| HF 权重回测 | `src/hf/backtest.py` → `run_portfolio` | 可做多/做空的目标权重回测，支持 funding；现有 HF carry/event 结果使用此引擎，不含保证金/强平/盘中止损 |
| **永续合约引擎** | **`src/perp_backtest/` → `ContractBacktestEngine`** | **做多/做空、逐仓/全仓、杠杆、初始/维持保证金、强平、taker 手续费、滑点、资金费率、盘中止损/移动止损** |

新永续合约回测引擎的完整说明、事件顺序、公式和限制见
[PERP_CONTRACT_BACKTEST.md](PERP_CONTRACT_BACKTEST.md)。它与 `src/backtest.py`
完全分离；不要把它用于现有现货策略，也不要把它静默替换为已发布的 HF 回测结果。

#### 3.1 现货 long/flat 回测引擎 (`src/backtest.py`)

本节仅描述现货 long/flat 引擎。

**功能：** 模拟历史交易，计算收益和风险指标

**特点：**
- ✅ 模拟真实交易环境（手续费 0.1%，滑点 0.1%）
- ✅ 详细的交易记录和决策日志
- ✅ 完整的绩效指标计算
- ✅ 支持仓位管理

**使用方式：**
```python
from backtest import BacktestEngine

engine = BacktestEngine(
    initial_capital=10000.0,  # 初始资金
    commission_rate=0.001,    # 手续费
    slippage=0.001,          # 滑点
    position_size=0.95,      # 仓位比例
    drawdown_breaker_enabled=True,
    loss_cooldown_enabled=True,
)

# 运行回测
result = engine.run_backtest(df, strategy, coin='BTC')

# 查看指标
print(result.metrics)
# {
#     'total_return_pct': 156.5,      # 总收益率
#     'annual_return_pct': 78.2,      # 年化收益
#     'sharpe_ratio': 1.85,           # 夏普比率
#     'max_drawdown_pct': -25.3,      # 最大回撤
#     'win_rate_pct': 62.5            # 胜率
# }

# 保存决策日志
result.save_logs('logs/backtest_decisions.json')
```

```bash
python run_backtest.py --strategy momentum
python run_backtest.py --interval 5m --days 720 --compare
```

账户级 20% 熔断和连续亏损冷却默认关闭；需要时分别加 `--enable-drawdown-breaker` 和 `--enable-loss-cooldown`。旧的 `--disable-*` 参数仍可传入但已无作用。单笔 5% 止损始终有效。5分钟等小时以下周期的通用交易成本 warning 与该机制无关，因此仍会显示。

**决策日志结构：**
```json
{
  "timestamp": "2024-01-15T10:30:00",
  "decision": "buy",
  "reason": "Signal: 1, Price: 43250.50, Cash: 5000.00, Position: 0",
  "price": 43250.50,
  "cash": 5000.00,
  "position": 0.1156,
  "total_value": 10000.00,
  "signal": 1
}
```

### 4. 可视化模块 (`src/visualization/` package)

**功能：** 生成专业的收益曲线、交易信号、月度收益热力图和多策略对比

**图表类型：**

| 图表 | 说明 | 文件名 |
|------|------|--------|
| **权益曲线图** | 资金变化、累计收益、回撤分析 | `*_equity.png` |
| **价格信号图** | 价格走势、买卖信号、成交量 | `*_signals.png` |
| **月度收益热力图** | 各月收益表现可视化 | `*_monthly.png` |
| **策略对比-核心指标** | 2×3 布局展示6大核心指标 | `comparison_metrics_*.png` |
| **策略排名** | 按夏普比率排序的水平条形图 | `comparison_ranking_*.png` |
| **权益曲线对比** | Top 5 策略的权益曲线对比 | `comparison_equity_*.png` |
| **基准对比表** | SPY / QQQ / 道指（DIA）同期买入持有收益、CAGR、最大回撤 | HTML 报表内嵌 |

**基准参考：** HTML 报表默认附带 SPY、QQQ 和 DIA（道指 ETF 代理）的同期买入持有对比；数据来自 Nasdaq 公开行情接口，缓存在 `data/benchmarks/`，价格收益不含股息。网络不可用时自动省略，也可用 `--no-benchmarks` 跳过。

**改进亮点（解决11策略拥挤问题）：**

1. **核心指标对比图** - 使用 2×3 子图布局，每个指标独立展示，避免柱状图拥挤
2. **策略排名图** - 水平条形图展示所有策略排名，更清晰易读
3. **权益曲线对比** - 只展示 Top 5 策略的权益曲线，避免线条重叠

**使用方式：**
```python
from visualization import Visualizer

viz = Visualizer(style='seaborn-v0_8-darkgrid')

# 生成单次回测报告
viz.create_full_report(
    result=result,
    df=df,
    strategy_name='Multi_Factor',
    coin='BTC',
    output_dir='results'
)

# 生成策略对比报告（针对多策略对比优化）
results = {
    'ma_cross': result1,
    'rsi': result2,
    'multi_factor': result3,
    # ... 更多策略
}
viz.create_comparison_report(results, coin='BTC', output_dir='results')

# 单独使用各个图表函数
viz.plot_equity_curve(result, title='My Strategy', save_path='equity.png')
viz.plot_metrics_comparison(results, save_path='metrics.png')
viz.plot_strategy_ranking(results, metric='sharpe_ratio', save_path='ranking.png')
viz.plot_equity_comparison(results, top_n=5, save_path='equity_comp.png')
```

**可视化参数说明：**

```python
Visualizer(
    style='seaborn-v0_8',  # Matplotlib 样式
    fig_dpi=300            # 图表分辨率
)
```

支持的样式：`'seaborn-v0_8'`, `'seaborn-v0_8-darkgrid'`, `'ggplot'`, `'bmh'` 等

## 🚀 快速开始

### 1. 安装依赖

```bash
cd ~/code/crypto_trading
pip install -r requirements.txt
```

### 2. 运行回测

```bash
# 默认回测 BTC 使用多因子策略（2年数据）
python run_backtest.py

# 回测 ETH 使用均线策略
python run_backtest.py --coin eth --strategy ma_cross

# 回测所有币种
python run_backtest.py --coin all

# 对比所有策略性能
python run_backtest.py --coin btc --compare
python run_backtest.py --coin all --compare   # BTC/ETH/SOL 各跑一遍对比

# 使用1小时数据回测2年
python run_backtest.py --interval 1h --days 730 --capital 50000
```

### 3. 查看结果

回测完成后，会在以下位置生成结果：
- **日志：** `logs/backtest_*.json` - 详细决策记录
- **图表：** `results/*.png` - 可视化图表
- **数据：** `data/historical/*.csv` - 历史数据

## 📊 回测示例

### 运行命令
```bash
python run_backtest.py --coin btc --strategy multi_factor --days 730
```

### 预期输出
```
🚀 开始回测 | 币种: BTC | 策略: multi_factor
============================================================
📥 下载历史数据...
✅ 成功获取 BTCUSDT 1h 数据: 1000 条
   进度: 50.0%
✅ 共获取 17520 条数据
💾 数据已保存至: data/historical/btc_1h_730d.csv

📊 回测结果:
   策略: multi_factor
   总收益率: 156.50%
   年化收益: 78.25%
   夏普比率: 1.85
   最大回撤: -25.30%
   胜率: 62.50%
   交易次数: 245

💾 决策日志已保存: logs/backtest_btc_multi_factor_20240208_121530.json
✅ 完整报告已生成: results/
```

## 📈 策略对比结果示例

```
============================================================
📊 策略对比结果
============================================================

Strategy        Return%      CAGR%        Sharpe    MaxDD%     Win%       Trades
-------------------------------------------------------------------------------------
ma_cross          89.50%       44.75%       1.20      -35.50%    55.20%      128
rsi               45.30%       22.65%       0.85      -28.40%    48.50%      256
bollinger        112.80%       56.40%       1.45      -22.10%    58.30%      189
multi_factor     156.50%       78.25%       1.85      -25.30%    62.50%      245
mean_reversion    67.20%       33.60%       1.05      -30.80%    52.10%      312
macd             134.60%       67.30%       1.65      -28.50%    59.80%      198
breakout         178.20%       89.10%       2.05      -22.40%    64.20%      156
vwap              76.40%       38.20%       1.15      -26.80%    56.50%      289
momentum         145.30%       72.65%       1.75      -24.60%    61.30%      212
atr_stop          98.70%       49.35%       1.35      -31.20%    57.80%      245
stochastic        82.50%       41.25%       1.10      -29.50%    54.60%      267
```

## ⚙️ 配置说明

### 修改策略参数

编辑 `src/strategies/constants.py` 中的策略参数常量：

```python
# src/strategies/constants.py
DEFAULT_MA_SHORT = 10       # 短期均线
DEFAULT_MA_LONG = 30        # 长期均线
DEFAULT_RSI_PERIOD = 14     # RSI周期
DEFAULT_RSI_OVERSOLD = 30   # RSI超卖阈值
DEFAULT_RSI_OVERBOUGHT = 70 # RSI超买阈值
```

或在创建策略实例时自定义参数：

```python
from strategies import MultiFactorStrategy

strategy = MultiFactorStrategy(
    ma_short=5,
    ma_long=20,
    rsi_period=14,
    volume_threshold=1.5
)
```

### 修改回测参数

编辑 `run_backtest.py` 中的默认参数：

```python
parser.add_argument(
    '--capital',
    type=float,
    default=10000.0,    # 修改初始资金
    help='初始资金'
)
```


## 🔬 分钟级策略调研

多品种、合约 long-only Momentum 的研究与回测结果见
[PERP_MOMENTUM_RESEARCH.md](PERP_MOMENTUM_RESEARCH.md)。

分钟级（1m）策略是否适合 Momentum、剥头皮/做市如何设计、需要哪些数据和模拟器，见
[MINUTE_LEVEL_STRATEGY_RESEARCH.md](MINUTE_LEVEL_STRATEGY_RESEARCH.md)。

## 🤖 实盘 / 模拟盘接入 (Live Trading)

当前仓库包含一套面向 Momentum 的实盘接入层，默认 **paper 模式**，不会下真实订单。完整设计见
[LIVE_TRADING_DESIGN.md](LIVE_TRADING_DESIGN.md)。

**支持：**

- Binance Spot / OKX Spot，单币种、1h、long/flat、市价单；
- `paper`：真实公共行情 + 模拟成交，无需 API key；
- `testnet`：Binance Testnet / OKX Demo；
- `live`：需要 `--confirm-live` 且环境变量 `LIVE_TRADING_ENABLED=1`；
- 风控：仓位上限、5% 止损、日亏损、最大回撤、stale data、kill switch；
- 状态持久化、订单幂等、JSONL 交易日志、启动对账。

**快速开始（paper）：**

```bash
cp config/live.example.yaml config/live.yaml
python scripts/run_live_momentum.py --config config/live.yaml --check   # 只读检查，不下单
python scripts/run_live_momentum.py --config config/live.yaml --account # 看余额/挂单/成交
python scripts/run_live_momentum.py --config config/live.yaml --flatten-testnet # 仅 testnet：卖出全部 BTC
python scripts/run_live_momentum.py --config config/live.yaml --once
```

**testnet 提示：** testnet.binance.vision 登录后只有 API Key 管理页，没有 Wallet/交易界面；请用 `--account` 查看余额，用 `--flatten-testnet` 卖掉初始赠送的 BTC，然后再启动机器人。

**testnet / live：**

```bash
export BINANCE_API_KEY=...
export BINANCE_API_SECRET=...
python scripts/run_live_momentum.py --config config/live.yaml --mode testnet

# 真实下单（确认后）
export LIVE_TRADING_ENABLED=1
python scripts/run_live_momentum.py --config config/live.yaml --mode live --confirm-live
```

OKX 使用 `OKX_API_KEY` / `OKX_API_SECRET` / `OKX_API_PASSPHRASE`。API key 仅授予现货交易权限，
禁止提现，并配置 IP 白名单。`config/live.yaml`、`data/live/` 和交易日志均被 gitignore。


### 1m K 线联调（仅 paper / testnet）

默认策略和参数是按 **1h** 校准的，直接用 1m 跑同样的 1500h 趋势过滤/720h 波动回看没有意义。
如果只是想尽快验证下单、状态、止损、journal 这些链路，可以用 **fast_test**：

```yaml
mode: testnet
interval: 1m
fast_test: true
```

或命令行：

```bash
python scripts/run_live_momentum.py --config config/live.yaml --mode testnet --fast-test
```

fast_test 使用 120 根趋势过滤、120 根波动回看、0.3% ROC 阈值；**只用于联调，不是已验证策略**。
它会显著增加交易频率和成本，且 **live 模式禁止 fast_test**。1m 测试建议把
`risk.stop_loss_pct` 调小（例如 0.01），否则 5% 止损在 1m 上几乎不会触发。

对应的 30 天回测：

```bash
python run_backtest.py --coin btc --strategy momentum --interval 1m --days 30 \
  --stop-loss-pct 0.01 --max-trades-per-day 1000 --no-viz
```

`src/strategies/momentum_profiles.py` 中已加入 BTC/ETH/SOL 的 1m plumbing-test 参数
（120 根趋势/波动窗口、0.3% ROC 阈值）。1m 回测只用于验证链路和成本影响，不代表策略有效。

**已知边界：** 止损按轮询周期用最新收盘价检查，不是逐笔；市价单存在滑点；live 前应先跑
paper 和 testnet，并从小额开始。

## 📝 项目做了什么？

1. **数据层：** 从 Binance 获取高质量的2年历史K线数据
2. **策略层：** 实现了13种经典中高频策略，包含趋势跟踪、均值回归、网格交易和马丁格尔
3. **回测层：** 完整的交易模拟，考虑手续费、滑点、仓位管理
4. **记录层：** 详细记录每一步决策，便于分析和优化
5. **可视化层：** 专业的收益曲线、回撤分析、策略对比

## 🔧 高级用法

### 自定义策略

```python
from strategies import TradingStrategy

class MyStrategy(TradingStrategy):
    def __init__(self):
        super().__init__("My_Custom_Strategy")

    def generate_signals(self, df):
        df = df.copy()
        # 你的交易逻辑
        df['signal'] = ...
        return df

# 使用
strategy = MyStrategy()
result = engine.run_backtest(df, strategy, coin='BTC')
```

**添加新策略到工厂函数：**

在 `src/strategies/__init__.py` 的 `get_strategy()` 函数中注册：

```python
def get_strategy(name: str, **kwargs) -> TradingStrategy:
    strategies = {
        "my_strategy": MyStrategy,
        # ... 其他策略
    }
    return strategies[name](**kwargs)
```

### 批量优化参数

```python
import itertools

best_result = None
best_params = None

for short, long in itertools.product([5, 10, 15], [20, 30, 50]):
    strategy = MovingAverageCrossStrategy(short, long)
    result = engine.run_backtest(df, strategy, coin='BTC')
    
    if best_result is None or result.metrics['sharpe_ratio'] > best_result.metrics['sharpe_ratio']:
        best_result = result
        best_params = (short, long)

print(f"最优参数: short={best_params[0]}, long={best_params[1]}")
```

## 🧪 Testing & Code Quality

### Run Unit Tests

```bash
# Install test dependencies
pip install pytest pytest-cov

# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_crypto_trading.py -v

# Run only fast tests (exclude slow/integration)
pytest tests/ -v -m "not slow and not integration"
```

### Code Quality Standards

本项目遵循以下代码质量标准：

#### 1. 类型提示 (Type Hints)
所有函数都包含完整的类型注解：
```python
def run_backtest(
    self, 
    df: pd.DataFrame, 
    strategy: object, 
    coin: str = "BTC"
) -> BacktestResult:
    ...
```

#### 2. 文档字符串 (Docstrings)
使用 Google 风格的文档字符串：
```python
def calculate_metrics(self) -> Dict[str, float]:
    """
    计算回测绩效指标
    
    计算的指标包括：
    - total_return_pct: 总收益率 (%)
    - sharpe_ratio: 夏普比率
    - max_drawdown_pct: 最大回撤 (%)
    
    Returns:
        包含各项指标的字典
        
    Example:
        >>> result.calculate_metrics()
        {'total_return_pct': 156.5, 'sharpe_ratio': 1.85}
    """
```

#### 3. 代码格式化 (Black)

```bash
# Install black
pip install black

# Format all code (line length 100)
black src/ tests/ --line-length 100

# Check formatting without changes
black --check src/ tests/ --line-length 100
```

#### 4. 代码结构

```
src/
├── __init__.py
├── backtest.py          # 回测引擎 (BacktestEngine, BacktestResult)
├── strategies/          # 交易策略包
│   ├── __init__.py      # get_strategy() 工厂函数
│   ├── _base.py         # TradingStrategy 基类
│   ├── _helpers.py      # 共享辅助函数
│   ├── constants.py     # 策略常量
│   └── *.py             # 各策略模块
├── visualization/       # 可视化包
│   ├── __init__.py      # Visualizer 类组合
│   ├── _base.py         # 基类
│   ├── _constants.py    # 可视化常量
│   └── *.py             # 各绘图 Mixin 模块
├── data_fetcher.py      # 实时数据获取
├── historical_data.py   # 历史数据获取
├── websocket_client.py  # WebSocket 客户端
└── utils.py             # 工具函数

tests/
├── __init__.py
└── test_crypto_trading.py
    ├── TestDataFetcher      # 数据获取测试
    ├── TestStrategies       # 策略测试
    ├── TestBacktest         # 回测引擎测试
    └── TestIntegration      # 集成测试
```

#### 5. 日志规范

使用分级日志系统：
```python
import logging

logger = logging.getLogger(__name__)

logger.info("🚀 回测引擎初始化")      # 关键流程
logger.debug("买入 @ $50000")         # 详细信息
logger.warning("数据可能缺失")        # 警告
logger.error("无法获取数据")          # 错误
```

## ⚠️ 风险提示

1. **历史回测不等于未来收益** - 过往表现不代表未来
2. **过拟合风险** - 优化参数可能导致过度拟合历史数据
3. **市场变化** - 策略可能在不同市场周期表现差异巨大
4. **实盘差异** - 实际交易还有网络延迟、流动性等问题

## 📚 依赖说明

```
pandas       - 数据处理
numpy        - 数值计算
requests     - API请求
matplotlib   - 可视化
pyyaml       - 配置解析
pytest       - 测试框架
black        - 代码格式化
```

## 🤝 贡献

欢迎提交 PR 添加新策略或优化功能！

## 📄 License

MIT License - 仅供学习和研究使用
