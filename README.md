# Crypto Trading Data Fetcher & Backtest System

加密货币多因子组合与策略研究仓库。当前核心是一条 **13 因子、cluster 风险预算、
causal walk-forward、10% 波动率目标**的多因子组合；另有海龟、单资产 Momentum、
VWAP-dip event 与 Quandora P 等研究模块。

> **当前默认策略（2026-12-22 起）：13 因子 cluster-capped walk-forward v2，
> 含 `reversal_flow` 25% 风险贡献上限。**
> 默认方法 `walk_forward_cluster_risk_cap_alt_alpha_vol_target`；默认配置
> [`config/factor_portfolio_default.yaml`](config/factor_portfolio_default.yaml)；
> 默认策略回测报告
> [`FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md`](FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md)。
> 2026-12-21 v2 风控报告：
> [`FACTOR13_RISK_HARDENING_REPORT.md`](FACTOR13_RISK_HARDENING_REPORT.md)。
> 2026-12-21 同窗口（截至 2026-12-20）v1/v2 对比：
> [`FACTOR13_SAME_WINDOW_COMPARISON_20261220.md`](FACTOR13_SAME_WINDOW_COMPARISON_20261220.md)。

## 当前默认策略：13 因子多因子组合

默认组合由 **11 个原有多因子 sleeve + 2 个 alt-alpha sleeve** 组成，分为 6 个
cluster。当前回测使用 **2023-01-01 → 2026-12-19** 的 8 折 expanding walk-forward
（首折训练从 2022-04-16 开始，因为 VWAP event OOS 从该日开始）。

### 最近回测结果（vol-targeted，扣 5 bps 组合换手成本）

> 下表是 **冻结 v1 基线（截至 2026-12-19）**。2026-12-21 的
> `factor13_candidate_v2_20261221` 新增 `reversal_flow` 25% 风险贡献上限，
> 数据截至 2026-11-30：Sharpe **2.715**、CAGR **27.12%**、年化波动 **8.99%**、
> 最大回撤 **-4.69%**。详见 `FACTOR13_RISK_HARDENING_REPORT.md`。
> 两段日期不同，不能把差异全部归因于风险上限。
>
> **2026-12-22 正式采用 v2 为默认；同窗口重跑（数据截至 2026-12-20）：**
> v1 无 reversal cap：Sharpe **2.738**、CAGR 25.72%、最大回撤 -3.59%；
> v2 25% cap：Sharpe **2.650**、CAGR 26.22%、最大回撤 -4.69%。
> 风险上限把 reversal_flow 平均风险贡献从 39.29% 降到 22.50%，
> 但同窗口 Sharpe 下降、回撤变差。详见
> `FACTOR13_SAME_WINDOW_COMPARISON_20261220.md`。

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
| reversal_flow | `triple_reversion_flow` | 25% | **25%（2026-12-21 新增）** |
| low_beta | `low_beta_trend` | 10% | — |
| **p_top30** | 新增：Quandora Participation P | **20%** | **20%** |
| **vwap_event** | 新增：VWAP-dip event ensemble | **20%** | **20%** |

- 协方差：Ledoit-Wolf linear shrinkage toward scaled identity。
- 簇内：ERC；簇间：capped max-Sharpe，带权重上限和风险贡献上限（SciPy SLSQP）。
- 权重再平滑：100 次 circular block bootstrap，20 日 block，seed 42。
- 波动率目标：年化 10%，60 日回看，scale `[0.5, 1.5]`，只用 t-1 及以前数据。
- 成本：组合层 5 bps allocation turnover；各 sleeve 自身成本与 funding 已计入 sleeve 收益。
- 2026-12-21 风控候选：冻结原配置为 `config/factor_portfolio_frozen_20261220.yaml`，
  新候选加入 `reversal_flow` 25% 风险贡献上限。该改动是风险控制，不是 alpha 调参；
  结果需用新数据重新生成，旧报告的 2.739 仍属于冻结基线。
- 组合回放必须区分 **sleeve target gross** 与 **实际 symbol gross**：最后一天仅 carry 的
  symbol gross 就约为权益的 `45.69% × 1.5 × 2.0 = 137%`，不能用 “target gross 1.5”
  代替真实名义敞口。`scripts/replay_factor13_contract.py` 会报告同账户 cross margin 与
  现货全额抵押 + 永续独立钱包两种口径。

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

## 模拟盘 Phase 1：shadow runner（已实现）

当前分支新增了 `src/factor_live/shadow.py` 和 `scripts/run_factor_shadow.py`，先跑
**allocation-level shadow lane**：不向交易所报单，只复现并持久化默认 13 因子组合的
逐日 sleeve 目标权重、vol scale 和 shadow ledger，供后续逐标的展开和 USD-M testnet 使用。

```bash
# 验证最后一折（2026-07-01 → 2026-12-19）与回测完全一致
python scripts/run_factor_shadow.py --check

# 初始化/推进 shadow。无新交易日时是 no-op；有新数据时按日推进
python scripts/run_factor_shadow.py --once

# 查看保存的状态与下一次目标
python scripts/run_factor_shadow.py --status
```

验证结果（172 个交易日）：

| 检查项 | 最大绝对误差 |
|---|---:|
| 最后 fold base weights vs config | 8.36e-11 |
| 重算 vol scale vs 回测 | 1.44e-14 |
| 逐日 target weights vs 回测有效权重 | 1.25e-10 |
| 重放日收益 vs vol-targeted net return | 1.27e-16 |

Shadow 状态和产物默认写入 `data/live/factor13_shadow/`（已 gitignore）：

- `state.json` — 当前 equity、pending target、上一次 mark date、base-return 尾部窗口；
- `decisions/decision_YYYY-MM-DD.json` — 当日收盘生成的下一交易日 sleeve 权重、
  base weights、vol scale 与 target gross；
- `ledger.csv` — shadow 逐日 gross/net return 与 equity；
- `journal.jsonl` — 状态推进日志；
- `validation_last_fold.json` — 上述逐项误差。

截至 2026-12-19 的首次状态：`vol_scale = 1.5`，下一目标日 `2026-12-20`，
target gross `1.5`，shadow 起始资金 10,000。`--check` / `--once` 会校验当前 fold
仍然是 2026-07-01 开始的这一折；到 fold 边界会 fail closed（`needs_refit=true`），
不会静默沿用旧权重。先用新数据重跑 `scripts/optimize_factor_portfolio.py` 更新
base weights，再执行 `--once` 即可把状态滚动到新 fold；equity 和 base-return 历史保留。

**Phase 1 边界**：目前只是 sleeve-level allocation shadow，不产生逐标的订单；
`factor_zoo` / Turtle / Momentum / P / VWAP event 的内部权重的逐标的展开、最小下单
金额、funding 和 Binance USD-M testnet 执行层是下一步。旧的 carry-anchored event
testnet runner 已删除；`src/hf/live/` 只保留可复用的 Binance USD-M futures client、
kline store 和 VWAP event selection helpers。

## 模拟盘 Phase 2：逐标的权重 + USD-M testnet 下单计划（已实现，未实盘）

`src/factor_live/targets.py` 把 sleeve 级 effective weight 展开为逐标的：

```text
effective_sleeve_weight = base_weight × vol_scale
symbol_target_weight = Σ effective_sleeve_weight × 该 sleeve 的内部 symbol 权重
```

- 8 个 factor-zoo sleeve：直接读取 `factor_zoo_*_weights.csv` 的 decision-date 行；
- Turtle：S1/S2 两个系统 target weights 的 50/50 平均；
- P top-30：point-in-time 权重按 `apply_holding_period(..., 3)` 展开；
- Momentum：按同一套 1h `BacktestEngine` 重跑到 decision close，再用一个
  flat synthetic bar 让 next-open pending order 成交，读取 BTC/ETH/SOL 的 post-fill
  long weight；因子是日收益等权平均，所以每个币再乘 `1/N`；
- VWAP event：从 event config 的当前 walk-forward fold 取 top-8 配置，
  用 `build_event_weights` 重建小时级 symbol weights，再平均。

当前（decision 2026-12-19 / target 2026-12-20）完整 13-sleeve 展开后：

- USD-M futures：**23 个 symbol，净额化后 gross 0.908**
- Spot carry 腿：BTC/ETH，**spot gross 0.692**
- momentum、event 当天为空仓，内部权重为 0
- spot 腿按 **futures account equity** 作为 sizing equity；Spot Testnet 的 free USDT
  必须至少覆盖需要买入的 spot notional（当前约 0.692 × futures equity），不够时拒绝执行
- 两个账户分别用 `BINANCE_SPOT_API_KEY/SECRET` 与 `BINANCE_FUTURES_API_KEY/SECRET`；
  `.env` 会被脚本自动加载（`load_dotenv(..., override=False)`）
- `--no-spot-carry` 可退回仅 USD-M 的 12-sleeve 模式，便于小账户调试
- **不做静默重归一化**：未执行的权重保留为现金

```bash
# 生成 symbol target（会重建 momentum/event，当前约 13 秒）
python scripts/run_factor_targets.py --json

# 把 4 个 testnet key 按 .env.example 填入项目根目录的 .env（gitignored）
# 脚本会自动读取 .env；无需手动 export
python scripts/run_factor_testnet.py --check

# 只想先跑 USD-M、不做 spot carry：
python scripts/run_factor_testnet.py --check --no-spot-carry

# 只计划不报单；确认后加 --execute 才会向 USD-M testnet 提交
python scripts/run_factor_testnet.py --once
python scripts/run_factor_testnet.py --once --execute
```

`src/factor_live/orders.py` 的 planner 会：

- 先对所有 sleeve 的目标权重做 **symbol 级净额化**，每个 symbol 最多一笔 delta 单；
- 用 `exchangeInfo` 的 `stepSize` / `minNotional` / `minQty` 过滤；
- 目标名义金额低于最小下单金额时 **skip 并保留现金**，不把权重偷偷转移到别的币；
- 可选 `max_gross_leverage` 对所有权重同比例缩放；
- `--check` 不提交订单，`--once --execute` 才提交；只允许 Binance USD-M **testnet**，
  强制 one-way mode；有 open order 时拒绝执行；spot 侧会检查 open order 与 free USDT；
- funding 已由 testnet 账户的 `totalMarginBalance` 自然计入 equity，不重复扣；
  `--check` 会额外查询最近 24h `FUNDING_FEE` 收入作为审计信息。

以 10,000 USDT 的模拟 equity 和当前公开 testnet filters 计算：会生成 22 笔订单，
仅 `FILUSDT`（目标约 4.62 USDT）低于 5 USDT minNotional 被跳过。No keys 的
虚拟账户连接尚未实际提交过订单；真实 API 交互只实现了 check/dry-run/execute 的
代码路径。**`.env.example` 中的 key 名称与脚本一致，填入 `.env` 后会自动读取。
目前 event 的 symbol 权重快照取 decision close (23:00 UTC)，完整
24h 内的小时级 event tick 还需在下一阶段接到循环调度；不要把它误认为已完成的
全天候 event runner。**

### Live dashboard

Read-only local monitoring dashboard:

```bash
python scripts/run_factor_dashboard.py --port 8765 --refresh 10
# open http://127.0.0.1:8765/
```

The dashboard polls ``/api/snapshot`` (cached for the refresh interval), combines live
USD-M account positions/margin with the spot balances, target weights, shadow state,
scheduler status, recent orders and scheduler log. It never submits orders or exposes
API keys. It keeps two PnL curves: **Total Account PnL** (all Spot Testnet assets +
USD-M Futures) and **Managed Strategy PnL** (futures equity + BTC/ETH carry only,
excluding idle faucet assets). The total-account launch baseline is marked estimated;
the managed baseline was recorded immediately after the initial rebalance. The current dashboard process is recorded in
``data/live/factor13_shadow/dashboard.pid``; logs go to
``logs/factor13_dashboard.out``.

### Live scheduler

`scripts/run_factor_live_scheduler.py` is the persistent testnet scheduler:

- every hour after the UTC hour close: `refresh_factor_live_data.py --event-only
  --skip-funding` -> rebuild the hour-specific event target -> `run_factor_testnet.py
  --once --execute` (delta only);
- every day at 00:05 UTC: refresh all data/funding -> rebuild factor sleeves -> rebuild
  P/event artifacts -> rerun the optimizer -> sync `final_fold_weights` to the default
  config when a new fold appears -> advance shadow -> rebuild targets -> execute the
  daily delta;
- uses a file lock (`data/live/factor13_shadow/scheduler.lock`) and logs to
  `logs/factor13_scheduler.log`.

The scheduler was launched in the background with its state in
`data/live/factor13_shadow/scheduler_state.json`.  The initial `--once --execute`
rebalance was also submitted to testnet (21 USD-M orders + 2 spot orders), after the
read-only check confirmed the spot plan contained only BTC/ETH.  The 2 USD-M targets
below minNotional (FIL/LTC) were skipped and left as cash.

### OKX demo lane（13-factor，独立于 Binance testnet）

`scripts/run_factor_okx_demo.py` is a separate OKX demo executor for the same 13-factor
symbol targets. It shares only the exchange-free strategy targets and planner; it does
not use any Binance exchange client or write any Binance testnet plan or order file.
Command reference, file locations and troubleshooting:
[OKX_DEMO_RUNBOOK.md](OKX_DEMO_RUNBOOK.md).

**一键启动（推荐）：**

```bash
python scripts/run_okx_demo_stack.py
```

这一个命令会同时启动 shared factor scheduler（数据/target 刷新）、OKX demo scheduler 和
OKX dashboard（默认 http://127.0.0.1:8766/）；Ctrl-C 会一起停掉三者，日志、PID 文件和
停止清理都由它管理。`--no-dashboard` 可不开网页，`--dry-run` 只打印子命令。

- Credentials: put `OKX_DEMO_API_KEY`, `OKX_DEMO_API_SECRET`, and
  `OKX_DEMO_API_PASSPHRASE` in the root `.env` (names are also in `.env.example`).
  The OKX demo lane never reads `BINANCE_*` or the Momentum lane's `OKX_API_*` names.
- Demo only: the dedicated client always sends `x-simulated-trading: 1` and has no live
  switch. The REST base defaults to `https://openapi.okx.com`; override it with
  `OKX_DEMO_BASE_URL` for a regional domain (for example `https://us.okx.com`).
- OKX account prerequisites: the demo account must not be in Spot mode (`acctLv` 2/3/4)
  and must use net position mode (`posMode=net_mode`, 买卖模式). The API key needs trade
  permission. Spot carry additionally needs spot trading enabled on the same account.
- Market mapping: Binance-style target symbols are mapped to OKX linear USDT SWAPs
  (`BTCUSDT` → `BTC-USDT-SWAP`). SWAP plan quantities are contracts; `markPx × ctVal` is
  used as the planner's USD notional per contract, and `lotSz` / `minSz` are enforced in
  contracts. Targets below the minimum order size are skipped and left as cash.
- OKX demo publishes a smaller instrument universe than live (193 SWAPs in the current
  demo response vs 571 live). For a missing **p_top30** slot the default OKX behaviour is
  to fill it from the next same-side name in that sleeve's own top-30 ADV universe at the
  ranking date that formed the held bucket (the sleeve has a three-day hold), skipping
  names that are selected already or unavailable on OKX demo. The moved weight equals
  the missing p_top30 contribution and both sides of the swap are recorded in
  `substitutions` in `okx_demo_last_plan.json`. On the 2026-12-23 target this substituted
  APT→NEAR, FET→SUI and WLD→XLM. Other sleeves (for example `triple_reversion_flow` UNI)
  are still skipped as `unavailable_in_demo` and left as cash; the rest of the plan is
  not renormalized. Use `--no-fill-missing` to disable substitution. This adjustment is
  OKX-lane only and does not alter the shared symbol target CSV. A held position whose
  instrument is missing still fails loudly instead of being silently ignored.
- Equity basis is OKX `totalEq` (USD). Unlike Binance testnet's two accounts, spot and
  swaps share one OKX account: the spot carry leg is sized from the same equity and
  needs free USDT. If that is not available, execution refuses instead of silently
  shrinking the plan. Use `--no-spot-carry` to trade only the SWAP leg.
- Outputs stay under `data/live/factor13_okx_demo/`: `okx_demo_last_plan.json`,
  `okx_demo_orders.jsonl`. The shared shadow state and target CSV are read from
  `data/live/factor13_shadow/`. A read-only dashboard is available (below); there is no
  scheduler integration yet.

```bash
# .env: OKX_DEMO_API_KEY=..., OKX_DEMO_API_SECRET=..., OKX_DEMO_API_PASSPHRASE=...
python scripts/run_factor_okx_demo.py --check
python scripts/run_factor_okx_demo.py --once                 # plan only
python scripts/run_factor_okx_demo.py --once --execute      # submit OKX demo orders
python scripts/run_factor_okx_demo.py --check --no-spot-carry
```

`--execute` refuses to run when OKX SWAP open orders exist (or, for spot carry, when
spot orders exist on the carry symbols), when the account mode/position mode is wrong, or
when the spot BUY orders need more free USDT than the account has. Orders use `clOrdId`
idempotency (`f13okx<date><digest>` for SWAP, `f13okxs<date><digest>` for spot), set cross
leverage per SWAP symbol, and are never retried automatically after an ambiguous network
error — query the order by `clOrdId` first.

### OKX demo dashboard（只读）

`scripts/run_factor_okx_demo_dashboard.py` serves an independent local dashboard for the
OKX demo lane. It uses only OKX read endpoints plus the OKX demo metric files and the
shared shadow target CSV; it never places orders, never exposes API keys and does not
import the Binance testnet clients. Its default port is 8766 (the Binance dashboard uses
8765), so both can run at the same time.

```bash
python scripts/run_factor_okx_demo_dashboard.py
# open http://127.0.0.1:8766/
# optional: --port 8766 --host 127.0.0.1 --refresh 10 --state-dir ... --shadow-dir ...
```

The page shows totalEq (USD), PnL since the dashboard baseline, unrealized PnL, free
USDT, actual vs target SWAP gross/net weight, spot carry value, initial-margin use, open
orders, the last plan and its skipped targets, SWAP positions vs target, the spot carry
leg, and recent orders from `okx_demo_orders.jsonl`, with an auto-refreshing PnL curve.
On the first successful snapshot it creates
`data/live/factor13_okx_demo/equity_baseline.json` from the last plan's equity (or the
current totalEq if there is no plan) and appends every snapshot to
`data/live/factor13_okx_demo/equity_history.csv`. To restart the PnL baseline, stop the
dashboard and delete those two files. History is written while the page is being polled;
the page itself only reads.

### OKX demo scheduler（常驻）

`--once` is a single cycle and exits. For continuous operation use the dedicated OKX
scheduler, which polls the shared `symbol_targets/target_<date>.csv` every 30 seconds and
runs `run_factor_okx_demo.py --once --execute` whenever that target is rewritten (its
content hash or modification time changes: hourly event updates and the daily rebuild).
It does not import Binance exchange
clients and submits only OKX demo orders. The shared daily/hourly target refresh itself
is still produced by the existing factor pipeline / scheduler; this process only follows
it.

```bash
python scripts/run_factor_okx_demo_scheduler.py
# flags: --interval 30 --retry 300 --executor-timeout 1800
#        --state-dir ... --shadow-dir ... --once   (check once for cron/tests)
```

It keeps a file lock (one instance only) and state at
`data/live/factor13_okx_demo/scheduler_state.json`, and logs to
`logs/factor13_okx_demo_scheduler.log` and `logs/factor13_okx_demo_executor.log`.
A failed executor run is retried after `--retry` seconds without advancing the processed
target signature. Do not start it together with a manual `--once --execute` run.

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

# 4) 压力测试、组合级合约回放与最小审计包
python scripts/stress_factor_portfolio.py --results-dir results/factor13_default_20261220
python scripts/replay_factor13_contract.py --results-dir results/factor13_default_20261220
python scripts/build_factor13_audit.py --results-dir results/factor13_default_20261220 \
  --event-config results/hf_event_binance_to_now_20261220_config.json

# 5) 测试
pytest tests/test_factor_optimizer.py tests/test_factor_portfolio.py \
  tests/test_hf_event_carry.py tests/test_factor_zoo.py tests/test_factor_live_shadow.py \
  tests/test_factor_stress.py tests/test_factor_live_targets.py -q
```

输出（`results/factor13_default_20261220/`）：

- `factor_portfolio_optimized_13_summary.json` — 指标、fold、CPCV、DSR、权重
- `factor_portfolio_optimized_13_returns.csv` — 逐日 base / vol-targeted 收益
- `factor_portfolio_optimized_13_weights.csv` — 逐日目标权重
- `factor_details.csv` — 每个因子的 Sharpe、CAGR、回撤、贡献、fold 稳定性
- `factor_correlation_13.csv` — 13×13 日收益相关性
- `factor_contribution_by_year_bp.csv` — 分年贡献
- `factor13_stress_report.json` — 样本协方差/下行协方差/压力期协方差的风险贡献与情景损失
- `factor13_contract_replay.json` — 同账户 cross margin 与现货全额抵押/永续独立钱包的
  实际 gross、保证金占用、强平与成交统计
- `artifacts/factor13_audit_20261220.zip` — 最新 v2 默认审计包与 SHA-256 清单
- `artifacts/factor13_compare_20261220.zip` — 同窗口 v1/v2 对比表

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

最近一次运行：532 passed，全部通过。
所有结果为历史回测，不构成实盘建议；研究过程存在多重检验和样本内选择偏差。
