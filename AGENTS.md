# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Project Overview

Crypto trading research system: 13 long-only strategies, a causal next-open backtester with
commission/slippage/risk controls, Binance/OKX historical data, chronological parameter
optimization with holdout adoption guards, and PNG/HTML reporting. All documentation, comments,
and log messages are in English only (README.md is the bilingual exception).

**Primary reference**: `src/strategy_and_backtest_tutorial.md` is the canonical deep-dive for
signal patterns, indicator math, execution semantics, risk management, and the optimization
protocol. Read it before implementing or modifying a strategy or the engine.

**Current state** (at the time of writing; see `git log` for newer progress):

- 13 built-in spot strategies; their `src/backtest.py` engine is long/flat only — no shorting,
  leverage, or funding. The separate margin-aware contract engine is in `src/perp_backtest/`
  (see `PERP_CONTRACT_BACKTEST.md`).
- Account-level drawdown breaker and consecutive-loss cooldown are **disabled by default** in `run_backtest.py`; enable them with `--enable-drawdown-breaker` and `--enable-loss-cooldown`.
- Validated parameter profiles exist only for **BTC/1h** (RSI and VWAP adopted; other strategies rejected).
- Momentum uses its own coin/interval profiles; BTC/ETH/SOL 1h default to a 1500-hour trend filter plus a 30% volatility target.
- Composable overlays add a long-term trend filter and volatility-target sizing without changing base signals.
- A rolling walk-forward harness selects on train-only windows and evaluates a frozen candidate on the next window.
- Full test suite: `pytest tests/ -q` (includes 26 contract-engine tests in
  `tests/test_contract_backtest.py`, 8 Turtle tests in `tests/test_turtle.py`, and 8 factor-zoo
  tests in `tests/test_factor_zoo.py`, 6 factor-portfolio tests in
  `tests/test_factor_portfolio.py`, and 8 factor-optimizer tests in
  `tests/test_factor_optimizer.py`).
- Live trading integration lives in `src/live/`; paper/testnet are ready, live is explicitly gated.
- Medium/high-frequency research lives in `src/hf/`; the current candidate is a 70% BTC+ETH
  delta-neutral carry + 30% walk-forward VWAP-dip event ensemble (report:
  `results/hf_strategy_report.html`, design: `HF_STRATEGY_RESEARCH.md`).

## Commands

```bash
# Install (optuna>=4,<5 is required for the optimizers)
pip install -r requirements.txt

# Backtest (default: BTC, multi_factor, 730 days, 1h, $10,000)
python run_backtest.py
python run_backtest.py --coin eth --strategy ma_cross
python run_backtest.py --interval 4h --days 365 --capital 50000
python run_backtest.py --source okx --no-viz                 # OKX data, no charts

# Compare strategies for one coin, or all three with --coin all
python run_backtest.py --coin btc --compare
python run_backtest.py --coin eth --compare --enable-drawdown-breaker --enable-loss-cooldown

# Run the default strategy across all three coins
python run_backtest.py --coin all

# Opt-in validated profiles (identity must match coin/interval/capital/costs/risk flags)
python run_backtest.py --coin btc --compare --interval 1h --days 730 \
  --strategy-profiles results/strategy_optimization_btc_1h_*/validated_profiles.json

# Optimize the 12 non-Momentum strategies (3 development folds + 20% holdout)
python scripts/optimize_strategies.py \
  --data data/historical/btc_1h_730d.csv --coin btc --interval 1h --trials 40

# Momentum grid search (chronological train/validation stability slices)
python scripts/grid_search_momentum.py \
  --data data/historical/btc_1h_730d.csv \
  --roc-periods 4,8,16,32 --momentum-periods 4,8,16 --thresholds 0.025,0.035,0.045

# Momentum Bayesian optimization (resumable Optuna TPE; default data is btc_5m_1800d)
python scripts/bayesian_search_momentum.py \
  --data data/historical/btc_1h_730d.csv --trials 300 --workers 4 \
  --output-prefix results/momentum_bayesian_btc_1h

# Rolling walk-forward: train on 180d, test the next 90d, step 90d
python scripts/walk_forward_momentum.py --coin btc --interval 1h \
  --train-days 180 --test-days 90 --step-days 90

# Restrict selection to overlays with fixed base parameters
python scripts/walk_forward_momentum.py --coin btc --interval 1h \
  --roc-periods 16 --thresholds 0.055

# Plain Momentum without the default trend/volatility overlays
python run_backtest.py --coin btc --strategy momentum --plain-momentum

# 1m plumbing-test backtest (short lookbacks, 1% stop, high daily cap)
python run_backtest.py --coin btc --strategy momentum --interval 1m --days 30 \
  --stop-loss-pct 0.01 --max-trades-per-day 1000 --no-viz

# Rolling long-only 2y/6m/6m walk-forward + equal-weight parameter ensemble
python scripts/walk_forward_perp_xs_rolling.py \
  --train-years 2 --validation-months 6 --test-months 6 --step-months 6

# Monthly PnL / time-concentration analysis for the long-only ensemble
python scripts/analyze_perp_ensemble.py \
  --equity results/wf_longonly_4h_ensemble_oos_equity.csv

# Blend 4h and 1h long-only ensemble equity curves
python scripts/combine_perp_timeframes.py \
  --equity-a results/wf_longonly_4h_ensemble_oos_equity.csv \
  --equity-b results/wf_longonly_1h_ensemble_oos_equity.csv --weight-a 0.5

# Search the 1h core / long-only satellite allocation
python scripts/blend_core_satellite.py \
  --core-data data/historical/btc_1h_3650d.csv \
  --satellite-equity results/perp_mtf_longonly_1x_equity.csv \
  --satellite-2x-equity results/perp_mtf_longonly_2x_equity.csv

# Build the max-history core+satellite HTML report
python scripts/build_portfolio_report.py

# Medium/high-frequency research: cache enriched perp/spot klines, run the carry-anchored event strategy,
# and build its interactive report
python scripts/fetch_hf_data.py --preset perp-1h-10y --preset perp-4h-10y --preset perp-15m-2y \
  --preset perp-5m-2y --preset perp-1m-2y --preset spot-1h-10y --preset spot-15m-2y
python scripts/hf_event_carry.py
python scripts/build_hf_report.py
# Rerun the same combined HF weights through the margin-aware contract engine
python scripts/hf_contract_engine_rerun.py
# Fallback fetch from Binance public monthly archives if the REST API is blocked
python scripts/fetch_hf_archives.py --start-month 2019-01 --end-month 2026-11

# Default Turtle factor: BTC/ETH/SOL; pass --symbols all for the 20-perp universe
python scripts/backtest_turtle.py

# Nine newly mined Turtle-style factors (2026-12-18); writes factor_zoo_summary.json
python scripts/backtest_factor_zoo.py

# Legacy 10-factor linear-regression baseline (not the current default)
python scripts/backtest_factor_portfolio.py

# Eleventh core sleeve: built-in Momentum on BTC/ETH/SOL spot 1h
python scripts/build_momentum_factor.py

# Walk-forward default 13-factor optimization: 11-factor core + P top-30 +
# VWAP event, cluster caps, shrinkage, bootstrap, vol target, CPCV and DSR
python scripts/optimize_factor_portfolio.py

# Rejected-stream research scripts (order-flow, carry, lead-lag, reversal)
python scripts/hf_orderflow.py --intervals 1h,15m,5m,4h
python scripts/hf_carry.py --mode all --output-prefix hf_carry --results-dir results
python scripts/hf_leadlag.py --family leadlag
python scripts/hf_reversal.py --section all

# Skip the QQQ/SPY/Dow Jones benchmark table in HTML reports
python run_backtest.py --coin btc --strategy momentum --no-benchmarks

# Live integration: paper mode (no keys), testnet, or gated live
cp config/live.example.yaml config/live.yaml
python scripts/run_live_momentum.py --config config/live.yaml --once
python scripts/run_live_momentum.py --config config/live.yaml --mode testnet

# Phase-1 13-factor allocation shadow (no exchange orders; writes to data/live/factor13_shadow/)
python scripts/run_factor_shadow.py --check
python scripts/run_factor_shadow.py --once
python scripts/run_factor_shadow.py --status

# Real-time data
python src/main.py                     # REST polling
python src/main.py --websocket         # WebSocket streaming

# Tests
pytest tests/ -q
pytest tests/ --cov=src --cov-report=html
pytest tests/ -v -m "not slow and not integration"
pytest tests/test_risk_management.py::TestStopLoss -v   # Single test class
pytest tests/test_contract_backtest.py -q              # Margin-aware perp contract engine
pytest tests/test_turtle.py -q                          # Turtle signal/stop/unit tests
pytest tests/test_factor_zoo.py -q                      # Nine factor-zoo builders
pytest tests/test_factor_portfolio.py -q                # Linear-regression ten-factor blend
pytest tests/test_factor_optimizer.py -q                # Cluster/walk-forward optimizer

# Format
black src/ tests/ scripts/ run_backtest.py --line-length 100
```

Optimization inputs are cached OHLCV CSVs at `data/historical/<coin>_<interval>_<days>d.csv`.
`data/historical/*.csv`, `logs/`, and `results/` are gitignored; do not commit generated evidence.

## Architecture

Five-layer pipeline: **Data → Strategy → Backtest → Optimization → Visualization**.
Real-time fetching is a separate side branch used only by `src/main.py`.

### Data Layer

- `src/historical_data.py` — Historical K-lines from Binance (`api.binance.com`, `api1.binance.com`
  mirror) or OKX (`www.okx.com`). BTC/ETH/SOL, intervals 1m/5m/15m/1h/4h/1d. Handles pagination,
  page-boundary retries, proxy detection/fallback, and emits a DataFrame with
  timestamp, open, high, low, close, volume.
- `src/data_fetcher.py` — REST price fetcher (CoinGecko/Binance) for real-time prices.
- `src/websocket_client.py` — Binance WebSocket streaming with reconnect/aggregation.

### Strategy Layer (`src/strategies/`)

- Base class `TradingStrategy` in `_base.py` — implement `generate_signals(df) → df` (adds `signal`:
  1=buy, -1=sell, 0=hold; plus a derived `position` column).
- Factory `get_strategy(name, **kwargs)` in `__init__.py` registers all 13 strategies:
  ma_cross, rsi, bollinger, multi_factor, mean_reversion, macd, breakout, vwap, momentum,
  atr_stop, stochastic, grid, martingale.
- **Execution-aware strategies** may implement
  `generate_order(bar, previous_bar, PortfolioState, bar_index) -> TradeOrder | None`. The engine
  prefers `generate_order` over the `signal` column when present. `GridStrategy` uses it to size
  each crossed level against actual filled inventory and to force an exit outside its range.
- `PortfolioState` (cash, quantity, cost_basis, entry_count, last_entry_quantity) and `TradeOrder`
  (signal, quantity, force) are defined in `_base.py`. Use them for any strategy whose sizing
  depends on filled inventory.
- Strategy hyperparameters live in `constants.py` — no magic numbers in strategy modules.
- **Profiles**:
  - `parameter_profiles.py` maps `(strategy, coin, interval)` to validated parameter dicts
    (currently BTC/1h RSI and VWAP, sourced from `constants.py`). `run_backtest.create_strategy`
    applies these automatically; direct `get_strategy()` calls keep generic defaults so the
    optimizer can still evaluate an untuned baseline.
  - `momentum_profiles.py` maps `(coin, interval)` to the six asymmetric Momentum parameters.
    Momentum is tuned only here, not through `--strategy-profiles`.
  - The same module defines `MOMENTUM_OVERLAY_PROFILES` and `build_momentum_strategy()`.
    BTC/ETH/SOL 1h default to `TrendFilterOverlay(window=1500)` plus
    `VolatilityTargetOverlay(target_vol=0.30, lookback=720)`; other coin/interval pairs stay
    plain. `run_backtest.create_strategy` uses the builder, and `--plain-momentum` opts out.
    The overlay defaults were selected on 5 years of 1h data with a 4-year chronological
    train split plus a frozen final year; BTC/1h still has only ~21 round trips over 5 years.
- `overlays.py` — composable wrappers for research variants:
  - `TrendFilterOverlay` masks buy signals while price is below an SMA (1500–2000 hours
    for Momentum); exits are never blocked.
  - `VolatilityTargetOverlay` sizes entries at `min(max_weight, target_vol / realized_vol)`
    and trims when actual weight exceeds the target by `rebalance_band`. It emits
    `TradeOrder` quantities through `generate_order`.
  - Both prefer precomputed `trend_<window>` / `vol_<lookback>` columns, which keeps
    walk-forward slices free of indicator warmup loss.
- Shared helpers in `_helpers.py`:
  - `forward_fill_position(df)` — derive `position` from `signal`.
  - `detect_crossover(df, fast_col, slow_col)` — golden/death cross signals.
  - `calculate_rsi(prices, period)` — RSI computation.
  - `convert_to_event_signals(df)` — collapse repeated state signals into single events.
  - `add_trend_filter(df, trend_window, trend_tolerance)` — suppress mean-reversion entries in
    strong trends (entries only; exits are never suppressed).

**Critical signal pattern**: emit **event-based** signals, not state-based. Setting `signal=1` on
every bar where a condition is true causes massive over-trading (we saw -90% returns from this bug).
Use `convert_to_event_signals()` to keep only the first bar of each state change. Mean-reversion
strategies (RSI, Bollinger, VWAP, mean_reversion, stochastic) should also use `add_trend_filter()`.

**To add a strategy**:

1. Create `src/strategies/<name>.py`, subclass `TradingStrategy`, call
   `convert_to_event_signals()` at the end of `generate_signals()`.
2. Add defaults to `constants.py`.
3. Register it in the `get_strategy()` dict in `__init__.py` and export it.
4. Add a search space in `optimization/strategy_search.py` (`STRATEGIES` tuple and the
   `suggest_parameters()` branch) if it should be optimizable.
5. Add tests (signal correctness, execution-aware sizing if applicable, optimizer coverage).

### Backtest Engines (independent by design)

Do not conflate the engines:

- `src/backtest.py` — spot long/flat `BacktestEngine` for the 13 built-in strategies; no
  shorting, leverage, funding, or intrabar stop-loss path.
- `src/perp/momentum.py` — vectorized long-only cross-sectional perp momentum study with fees,
  funding, and configurable gross leverage; no margin/liquidation/intrabar model.
- `src/hf/backtest.py` — vectorized signed-weight close-to-close portfolio engine used by the
  HF carry/event research; fees, slippage, funding, no explicit margin or liquidation.
- `src/perp_backtest/` — standalone event-driven linear-perpetual engine for realistic contract
  research: long/short, per-symbol leverage, isolated/cross margin, initial/maintenance margin,
  forced liquidation, fees, slippage, funding, intrabar stops/trailing stops. Canonical guide:
  `PERP_CONTRACT_BACKTEST.md`. It is deliberately independent of `backtest.py` and the HF engine.

The new contract engine takes signed target weights (target notional / prior-close equity) and
executes at the next bar open. See `PERP_CONTRACT_BACKTEST.md` for the target-weight input
contract, exact event ordering, accounting formulas, and limitations before using it for research.
Do not silently replace existing HF engine results; reproduce them with the engine that produced
them.

The contract-engine replay of the combined HF strategy is documented in
`HF_CONTRACT_ENGINE_RERUN.md` (script: `scripts/hf_contract_engine_rerun.py`). It reuses the
legacy walk-forward selections and target weights; the legacy engine reproduces Sharpe 2.61 while
the contract engine gives 1.86 with no liquidations, because actual-quantity enforcement charges
drift-rebalance turnover that the weight engine omitted. Treat the primary run as a unified cross
portfolio-collateral view; `--spot-margin-mode isolated` is a clearly labelled collateral stress
case.

### Backtest Layer (`src/backtest.py`, spot long/flat only)

`BacktestEngine` returns a `BacktestResult` dataclass (trades, equity_curve, daily_returns,
cumulative_returns, metrics, decision_log, execution_mode).

**Execution model** (`BACKTEST_MODEL_VERSION = "next_open_intrabar_v2"`):

- Signals are observed at bar close; orders fill at the **next bar's open**. `same_close` exists
  only as an explicit compatibility mode for old experiments.
- Opening gap protection runs before any pending order. Protective stops are active immediately
  after entry and use only previously known ATR.
- Intrabar stops trigger on the bar low but never assume a gap filled at the stop price; the fill
  is `min(open, stop_price)`.
- Partial exits and averaging-in are supported. Forced exits (stop, breaker, end-of-data) are
  recorded with `strategy_signal = -2` (`FORCED_SELL_SIGNAL`).
- In `next_open` mode, a drawdown breaker breach observed at the close schedules forced
  liquidation at the next bar's open; only `same_close` compatibility fills at the trigger close.

**Engine parameters** (defaults in the `__init__` signature; all are constructor arguments):

- `commission_rate=0.001`, `slippage=0.001`, `position_size=0.95` — long-only, cash-budgeted,
  no leverage; per-order quantity is capped by remaining exposure capacity.
- `min_holding_bars=5` (from `constants.py`) — defer normal exits before N bars after entry.
- `max_trades_per_day=6` (from `constants.py`) — resets on a new calendar day.
- `stop_loss_pct=0.05` (from `constants.py`) — per-trade protective stop; `use_atr_stop_loss`
  and `atr_stop_loss_multiplier` optionally replace it with an ATR distance.
- `max_drawdown_pct=0.20` (from `constants.py`) — account circuit breaker. Disabled by default
  in both the engine constructor and `run_backtest.py`; enable with `--enable-drawdown-breaker`.
  `breaker_cooldown_bars=0` means the halt is permanent for the run.
- `loss_cooldown_enabled` — after 3 consecutive losing round trips, block new entries for 24 bars
  (`max_consecutive_losses`, `consecutive_loss_cooldown`). Disabled by default in both the engine
  constructor and `run_backtest.py`; enable with `--enable-loss-cooldown`.
- `log_decisions=False` — per-bar decision rows are skipped by default for performance.
- `use_atr_trailing_stop=False`, `atr_trailing_multiplier=3.0` — opt-in trailing stop that
  updates from the highest close since entry using prior-bar ATR only.
- `max_holding_bars=0` — opt-in time stop; forces an exit at the next open after N bars.

**Metrics**: `total_return_pct`, `annual_return_pct`, `volatility_pct`, `sharpe_ratio`,
`sortino_ratio`, `max_drawdown_pct`, `calmar_ratio`, `win_rate_pct`, `total_trades`,
`trades_per_month`, `total_round_trips`, `average_win_pct`, `average_loss_pct`, `profit_factor`,
`median_holding_hours`, `total_cost`, `cost_drag_pct`, `market_exposure_pct`,
`blocked_entry_orders`, `deferred_exit_bars`, `buy_hold_return_pct` (underlying close-to-close,
not a simulated benchmark). All backtest engines use the shared definitions in `src/metrics.py`;
Sharpe is the standard arithmetic annualized ratio with a zero risk-free rate by default.

### Perpetual Contract Backtest Engine (`src/perp_backtest/`)

- `config.py` — `ContractSpec` (leverage, flat maintenance margin rate, `MarginMode.ISOLATED` or
  `CROSS`), `ContractBacktestConfig` (capital, taker fee, slippage, liquidation fee, optional
  fixed/trailing stop percentages, reentry-block flags).
- `accounting.py` — pure isolated maintenance/liquidation-price formulas.
- `engine.py` — validation plus the event loop: next-open target-weight rebalance, signed
  positions, isolated collateral buckets, shared cross wallet, funding at bar close, intrabar
  stop and liquidation fills, trailing-stop updates, rejected-order ledger, metrics.
- `result.py` — `ContractBacktestResult` with equity/returns, exposures, positions, actual
  weights, margin used, maintenance margin, fee/funding ledgers, fills, rejections, liquidations,
  yearly/monthly returns, and metrics.
- `turtle.py` — `TurtleConfig` / `TurtlePlan` / `build_turtle_plan`, the Donchian breakout,
  Wilder ATR N, unit sizing, pyramiding, 2N + channel stops, and shared 12-unit portfolio cap.
  It emits causal weights + a stop-price schedule for the engine; use
  `rebalance_policy="on_change"` so only entries/adds/exits trade. System 1 is 20/10 with a
  one-shot winner-skip approximation; System 2 is 55/20 without the filter. The default factor
  universe is `TURTLE_DEFAULT_UNIVERSE = (BTCUSDT, ETHUSDT, SOLUSDT)`; the 20-perp universe
  remains available with `--symbols all`.
- Tests: `tests/test_contract_backtest.py`, `tests/test_turtle.py`.
- Engine options added for Turtle: explicit `stop_prices` DataFrames (absolute levels active
  the next bar; incompatible with percentage stop settings) and `RebalancePolicy.ON_CHANGE`.
- It supports linear USDT-margined contracts only. All fills are full-size taker fills; there is
  no order-book/maker/partial-fill model. Cross liquidation uses a conservative simultaneous
  adverse-extreme test because OHLC data has no multi-asset intrabar path. There are no tiered
  margin tables, ADL, insurance fund, mark/index-price split, or margin-portfolio netting.
  Read the limitations section in `PERP_CONTRACT_BACKTEST.md` before interpreting results.

### Factor Zoo (`src/perp_backtest/factor_zoo.py`, 2026-12-18)

- Nine additional Turtle-style factors selected from a six-agent mining round:
  `spot_perp_carry`, `triple_reversion_flow`, `quality_momentum_lowvol`, `regime_trend_blend`,
  `low_beta_trend`, `multihorizon_trend`, `keltner_breakout`, `dual_momentum`, and
  `range_expansion`. All nine have full-sample Sharpe >1.5 under the real contract engine.
- `build_factor_weights(name, bars, taker_buy_share=None)` dispatches the builders.
  `scripts/backtest_factor_zoo.py` loads daily perp/funding/spot data, runs the engine, and
  writes `results/factor_zoo_summary.json` plus per-factor weight/equity CSVs.
- `FACTOR_MINING_REPORT.md` is the full report (rules, metrics, caveats). The mining screened
  hundreds to thousands of configurations; full-sample Sharpe is in-sample selected, most OOS
  Sharpe values are below 1.5, and trend variants are correlated. Do not present the table as
  live performance. The spot-perp carry also overlaps the existing HF carry sleeve and uses a
  synthetic spot leg in the same 5x cross-margin account.
- Tests: `tests/test_factor_zoo.py`.

### Factor Portfolio (`src/perp_backtest/factor_portfolio.py`, updated 2026-12-20)

- **Current default strategy:** `DEFAULT_PORTFOLIO_METHOD =
  "walk_forward_cluster_risk_cap_alt_alpha_vol_target"`. The default is the
  thirteen-sleeve portfolio: the original eleven sleeves plus `p_top30` (hold 3 days)
  and `vwap_event`. `config/factor_portfolio_default.yaml` records the six clusters,
  caps, walk-forward settings, and final/average weights. `load_default_portfolio_weights()`
  returns all 13 base weights.
- Factor return loaders: `load_factor_returns(..., include_momentum=True)` returns the
  eleven core sleeves; `include_alt_alpha=True` joins the two alt-alpha series and yields
  the 2022-04-16-onward 13-column panel. The alt series are expected as
  `factor_p_top30_equity.csv` and `factor_vwap_event_equity.csv` in the results directory.
  `load_alt_alpha_returns()` reads those two files.
- **Legacy baseline:** `LEGACY_PORTFOLIO_METHOD = "bounded_recommended"` and
  `config/factor_portfolio_legacy_10.yaml`, loaded by `load_legacy_portfolio_weights()`.
  It is the earlier 1%-50% ten-factor static regression blend and is kept only for
  historical comparison. `scripts/backtest_factor_portfolio.py` still runs that legacy
  comparison; it is not the default strategy.
- The default 13-sleeve configuration is in `config/factor_portfolio_default.yaml`
  (`DEFAULT_FACTOR_CLUSTERS`, `DEFAULT_CLUSTER_CAPS`, `DEFAULT_CLUSTER_RISK_CAPS` in
  `factor_optimizer.py`). The original `FACTOR_CLUSTERS` / `CLUSTER_CAPS` /
  `CLUSTER_RISK_CAPS` remain the four-cluster 11-factor core.
- `scripts/build_momentum_factor.py` rebuilds the built-in Momentum sleeve from
  BTC/ETH/SOL spot 1h data (1500h trend filter, 30% vol target, current `END`
  date 2026-12-19). `load_factor_returns(..., include_momentum=True)` loads
  `results/<results-dir>/factor_momentum_equity.csv`.
- Legacy helpers `fit_ols_weights`, `fit_bounded_sharpe_weights`,
  `simulate_daily_rebalanced_portfolio`, and the old ten-factor paths remain in
  `factor_portfolio.py` for historical comparisons only.
- Tests: `tests/test_factor_portfolio.py`.

### Factor Optimizer (`src/perp_backtest/factor_optimizer.py`, updated 2026-12-20)

- The default pipeline uses six clusters: four core clusters (carry, trend incl.
  momentum, reversal_flow, low_beta) plus `p_top30` and `vwap_event`. Core caps are
  50/50/25/10%; the two alt clusters each have a 20% weight cap and a 20% risk-contribution
  cap; the trend cluster retains a 45% risk-contribution cap.
- Methods: Ledoit-Wolf covariance shrinkage, within-cluster ERC, capped cluster
  max-Sharpe with risk-contribution constraints (SciPy SLSQP), circular block
  bootstrap (100 draws, 20-day blocks), and a causal 10% volatility target (60-day
  lookback, scale 0.5-1.5). Costs are 5 bps on allocation turnover.
- Default walk-forward: expanding training, first test **2023-01-01**, six-month
  steps, eight folds through 2026-12-19. The final result (after 5 bps cost) is
  Sharpe **2.739**, CAGR 25.74%, vol 8.50%, max DD -3.59%; same-fold 11-factor refit
  baseline is 2.038; same-window previous 11-factor default is 2.214. CPCV median
  2.560 / min 1.530; DSR N=100 z=3.43 / p=0.0003. See
  `FACTOR_PORTFOLIO_OPTIMIZED_13_REPORT.md` and
  `results/factor13_default_20261220/factor_portfolio_optimized_13_summary.json`.
- **2026-12-22 default: risk-hardened v2.** The frozen v1 config is
  `config/factor_portfolio_frozen_20261220.yaml`; the current candidate adds a
  25% `reversal_flow` risk-contribution cap (solver has a deterministic
  multi-start fallback). The latest same-window rerun through 2026-12-20 gives
  v1 Sharpe 2.738 / CAGR 25.72% / max DD -3.59% and v2 Sharpe 2.650 /
  CAGR 26.22% / max DD -4.69%; reversal average risk share falls from 39.29% to
  22.50%. See `FACTOR13_SAME_WINDOW_COMPARISON_20261220.md`,
  `FACTOR13_RISK_HARDENING_REPORT.md`, `scripts/compare_factor13_runs.py`,
  `scripts/stress_factor_portfolio.py`, `scripts/replay_factor13_contract.py`,
  and `scripts/build_factor13_audit.py`.
  The combined contract replay shows same-account gross 1.36x average / 1.83x
  max; a separate fully collateralised spot wallet plus 5x perp wallet is not
  fundable at full target and its perp wallet depletes without transfers.
- To reproduce the previous 11-factor trend-risk-cap 45% research version, pass
  `--no-alt-alpha --first-test 2022-01-01` to `scripts/optimize_factor_portfolio.py`.
  It writes the `factor_portfolio_optimized_11_*` prefix in that mode; the default
  mode writes `factor_portfolio_optimized_13_*`.
- Tests: `tests/test_factor_optimizer.py`.

### Optimization Layer (`src/optimization/`, `scripts/`)

- `data.py` — OHLCV validation, candle-cadence inference, chronological
  holdout/fold splitting, SHA-256 data fingerprint.
- `momentum_objective.py` / `momentum_evaluator.py` — Momentum search bounds, composite loss,
  fold/holdout backtests, process-worker state.
- `optuna_study.py` — persistent SQLite studies, auditable metadata, stale-trial recovery,
  sequential and process-parallel ask/tell runners (the parent process exclusively owns Optuna
  and SQLite; workers only run backtests).
- `momentum_report.py` — holdout comparison and five artifacts: `_trials.csv`, `_pareto.csv`,
  `_importance.csv`, `_summary.json`, `_report.html`.
- `strategy_search.py` — TPE spaces for the 12 non-Momentum strategies, causal construction of
  Grid/Martingale sizing, fold objective, and adoption checks.
- `strategy_profiles.py` / `strategy_report.py` — identity-checked profile validation and
  JSON/HTML evidence export.
- `walk_forward.py` — rolling window generation, train-subfold scoring, frozen-candidate
  test evaluation, stitched OOS series, and `folds.csv` / `results.json` / `report.html`.

Four entry points:

1. `scripts/grid_search_momentum.py` — Momentum grid search with chronological stability slices.
2. `scripts/bayesian_search_momentum.py` — resumable Optuna TPE for the six Momentum parameters
   (default 300 trials, 30 startup, 4 folds, 20% holdout, seed 42).
3. `scripts/optimize_strategies.py` — independent seeded TPE searches for the 12 non-Momentum
   strategies, 3 chronological development folds + one frozen 20% holdout.
4. `scripts/walk_forward_momentum.py` — rolling train/test evaluation of Momentum base
   parameters crossed with the trend-filter, volatility-target, and trailing/time-stop
   variants; also runs a fixed 16/12/5.5% baseline for comparison.

**Non-negotiable optimization rules**:

- Never rank, retune, or retry candidates on holdout data. Holdout is read once, after selection.
- Keep fast/slow windows ordered and only sample controls that actually affect execution.
- Keep Grid/Martingale calibration and coin sizing causal (use only data before the decision bar).
- Adoption requires all guards: positive holdout return, beat the default on holdout, holdout
  drawdown ≤ 30%, ≥ 2 holdout round trips, positive median development return, and ≥ 2 round
  trips in every development fold. Rejected candidates stay in `results.json` but not in
  `validated_profiles.json`.
- Runtime profiles require an exact identity match: execution model, coin, interval, initial
  capital, commission, slippage, position size, min holding, daily trade cap, stop loss, and the
  drawdown-breaker / loss-cooldown flags. Changing any of these invalidates the profile.
- The 20% holdout has already been analyzed; treat it as retrospective validation, not new
  prospective evidence. Reusing it for repeated tuning invalidates the adoption claim.
- Walk-forward selection must never inspect test-window metrics. Candidates with fewer than
  `min_round_trips` per train sub-fold are invalid, not ranked as safe cash positions.
- Do not auto-edit `src/strategies/momentum_profiles.py`; promotion is a manual decision.

### HF Research Layer (`src/hf/`)

- `data.py` — enriched Binance spot/perp kline cache (OHLCV + quote volume + trades +
  taker-buy volume) and funding alignment. `scripts/fetch_hf_data.py` refreshes it.
- `backtest.py` — causal close-to-close portfolio backtester with fees, slippage, funding,
  turnover and period metrics; the shared execution semantics for all HF streams.
- `signals.py` — ranked/buffered/z-score weights, causal rebalance helpers, rolling beta hedge.
- `portfolio.py` — sleeve blending and daily return metrics.
- `carry.py` — funding/basis/carry research (delta-neutral pair carry, XS funding, basis MR).
  Static BTC+ETH delta-neutral carry is the high-Sharpe anchor (full-period Sharpe ~4.0).
- `event_carry.py` — final strategy: VWAP-dip event ensemble (walk-forward top-8 parameter
  selection, BTC 100d EMA regime filter) plus the delta-neutral carry sleeve and blending.
- `orderflow.py`, `leadlag.py`, `reversal.py` — research streams; no standalone candidate
  survived net OOS tests (see `HF_STRATEGY_RESEARCH.md` and `results/hf_*_summary.md`).
- `scripts/hf_event_carry.py` is the main runner; `scripts/build_hf_report.py` builds the
  self-contained interactive report.

### Live Layer (`src/live/`)

- `src/live/` is a separate spot-only execution layer; it does not modify the backtester.
- `exchange/` contains `BinanceClient`, `OKXClient`, and `PaperExchange` behind the
  `ExchangeClient` interface (closed candles, balances, instrument filters, market orders,
  client-order lookup).
- `engine.py` polls closed 1h candles, calls `build_momentum_strategy()` and the same
  `generate_order()` overlays, then applies risk checks and place orders.
- `risk.py` enforces position cap, 5% stop, daily loss, max drawdown, minimum notional,
  stale data, and a kill-switch file.
- `state.py` persists last processed bar, entry price, equity anchors, and halt flags; the
  journal is JSONL.
- `cli.py` / `scripts/run_live_momentum.py` support `paper` (default), `testnet`, and `live`.
  Live requires `--confirm-live` plus `LIVE_TRADING_ENABLED=1`; keys come from environment
  variables only.
- Design and rollout plan: `LIVE_TRADING_DESIGN.md`.

### Factor Shadow Runner (`src/factor_live/`, `scripts/run_factor_shadow.py`, 2026-12-20)

- **Phase 1, allocation-level only:** validates and records the default 13-factor sleeve-level
  target weights, vol scale and shadow ledger. It does not compute per-symbol orders and does
  not call an exchange. The next implementation gate is expanding each sleeve's internal
  per-symbol weights, then the Binance USD-M testnet execution layer.
- `shadow.py` validates the last fold against the saved walk-forward artifacts: 172 days
  (2026-07-01 -> 2026-12-19), base weight max diff 8.36e-11, recomputed scale max diff 1.44e-14,
  effective target max diff 1.25e-10, replay return max diff 1.27e-16. State starts at
  `data/live/factor13_shadow/` with equity 10,000 on 2026-12-19, next target 2026-12-20,
  scale 1.5, target gross 1.5.
- `scripts/run_factor_shadow.py --check` (validate), `--once` (initialise/advance; no-op with
  no new day) and `--status`. Decisions, ledger and JSONL journal are written after validation.
- Fold guard: the current fold starts 2026-07-01 and nominally ends 2027-01-01; the runner
  fails closed at the boundary instead of continuing with stale base weights. Rerun the default
  optimizer on new data, then a subsequent `--once` rolls the state to the new fold while keeping
  equity and the base-return history.
- **Retired HF testnet runner:** the old 70/30 carry-event `engine.py`, `config.py`,
  `state.py`, `cli.py`, dashboard, `scripts/run_hf_testnet.py`, dashboard script, config example
  and runbook were removed. `src/hf/live/` now only contains reusable infrastructure:
  `binance_futures.py` (USD-M REST adapter), `data_store.py` (1h kline cache) and
  `selection.py` (VWAP-dip event selection state machine). These are the intended base for the
  Phase-2 13-factor executors.
- Tests: `tests/test_factor_live_shadow.py` plus retained
  `tests/test_hf_live_futures.py` / `tests/test_hf_live_selection.py`.

### Visualization Layer (`src/visualization/`)

- `src/benchmarks.py` — fetches SPY/QQQ/DIA daily closes from the Nasdaq public quote API,
  caches them under `data/benchmarks/`, and computes buy-and-hold return, CAGR, and max
  drawdown for the backtest window. DIA is the Dow Jones proxy. Failures omit the section.
- `Visualizer` class composed via mixins (`equity`, `price_signals`, `monthly`, `comparison`,
  `report`).
- `VisualizerBase` in `_base.py` provides the `_save_figure()` helper.
- `html_report.py` — standalone `HTMLReportGenerator` for single-strategy and comparison reports
  (used by `run_backtest.py`). Both report types include an optional buy-and-hold benchmark
  table for SPY/QQQ/DIA; pass `benchmarks=` explicitly or let `run_backtest.py` fetch them.
- Constants in `_constants.py` (figure sizes, DPI, color thresholds).

## Test Organization

- `tests/test_crypto_trading.py` — core data fetcher, strategy, backtest, end-to-end pipeline.
- `tests/test_historical_data.py` — historical pagination and page-boundary regression tests.
- `tests/test_execution_correctness.py` — causal next-open fills, gap-aware exits, actual-inventory
  sizing, forced-exit accounting.
- `tests/test_metrics.py` — shared Sharpe/CAGR/volatility/drawdown definitions and engine mapping.
- `tests/test_backtest_validation.py` — engine parameter, cost-config, and market-data validation.
- `tests/test_extended.py` — extended strategy coverage and HTML report rendering.
- `tests/test_risk_management.py` — min holding, daily cap, stop-loss, drawdown breaker,
  consecutive-loss cooldown, cost analysis, reset behavior.
- `tests/test_run_backtest.py` — CLI configuration, strategy creation, profile propagation.
- `tests/test_optimization_data.py` — OHLCV validation, cadence, chronological splits, fingerprints.
- `tests/test_strategy_optimization.py` — 12-strategy search, adoption guards, profile identity.
- `tests/test_momentum_objective.py` — search bounds, suggestions, composite loss, Pareto logic.
- `tests/test_momentum_evaluator.py` — fold/holdout evaluation and worker behavior.
- `tests/test_momentum_grid_search.py` — Momentum grid-search CLI and stability logic.
- `tests/test_momentum_bayesian_cli.py` — Bayesian CLI orchestration and resume semantics.
- `tests/test_momentum_report.py` — holdout comparison and report artifacts.
- `tests/test_optuna_study.py` — study persistence, interruption, ownership, stale-trial recovery.
- `tests/test_overlays.py` — trend-filter masking and volatility-target entry/trim sizing.
- `tests/test_trailing_stop.py` — ATR trailing-stop ratcheting, opt-in defaults, time stops.
- `tests/test_walk_forward.py` — window contiguity, train-only selection, stitched artifacts.
- `tests/test_benchmarks.py` — benchmark parsing, returns/drawdown, failure omission, HTML card.
- `tests/test_perp_momentum.py` — long-only perp selection, costs/funding, period metrics,
  and trade attribution.
- `tests/test_perp_walk_forward.py` — rolling fold generation and summary math.
- `tests/test_core_satellite_blend.py` — core/satellite blend math and allocation search.
- `tests/test_perp_universe.py` — monthly volume ranking, listing exclusion, and mask application.
- `tests/test_hf_core.py` — HF data/funding alignment, causal backtest costs, ranked/buffered
  weights, beta hedge and sleeve blending.
- `tests/test_contract_backtest.py` — margin-aware contract engine: next-open weights, signed
  positions, fees/slippage/funding signs, intrabar/gap stops, trailing stops, reentry blocks,
  isolated/cross liquidation, margin rejection, mixed margin modes, and input validation.
- `tests/test_turtle.py` — Turtle N/breakout/stop values, long and short units, 0.5N adds,
  shared portfolio cap, System 2 windows, contract-engine stop integration, invalid inputs.
- `tests/test_factor_zoo.py` — nine factor names, prefix-causality for every builder, finite
  weights/gross limits, carry neutrality and weekly refresh, Keltner/range state transitions,
  low-beta long-only constraints.
- `tests/test_factor_portfolio.py` — ten-sleeve contract, OLS/max-Sharpe equivalence, bounded
  weights, daily-rebalance turnover cost, Turtle return-blend loader.
- `tests/test_factor_optimizer.py` — shrinkage covariance, ERC risk contributions, capped cluster
  max Sharpe, bootstrap weights, walk-forward folds, dynamic turnover cost, causal vol target,
  CPCV and DSR diagnostics.
- `tests/test_hf_event_carry.py` — VWAP-dip event weights, trend mask causality, walk-forward
  folds and carry/event blend validation.
- `tests/test_hf_live.py` — combined testnet engine with fake spot/futures venues: carry/event
  entry, hold expiry, kill switch, daily-loss halt, flatten, state, spot cap, CLI
  check/account/gate, and dashboard snapshot/HTTP tests.
- `tests/test_hf_live_futures.py` — futures adapter signatures, kline pagination, account
  fallbacks, order payloads, error handling (mock HTTP).
- `tests/test_hf_live_selection.py` — kline cache/incremental update, causal selection,
  entry/hold/cap weighting and trend filter.
- `tests/test_live_exchange.py` — Binance/OKX signatures, candle parsing, paper fills.
- `tests/test_live_config.py` — config validation and the live-mode safety gate.
- `tests/test_live_risk.py` — stop, notional, daily-loss, drawdown, stale-data checks.
- `tests/test_live_engine.py` — scripted buy/sell/stop/daily-loss engine cycles.

## Key Conventions

- Black formatter (line-length=100), full type hints, Google-style docstrings. Config in
  `pyproject.toml`.
- **All comments, docstrings, and log messages in English only — no Chinese.** (`README.md` is the
  exception: it is a bilingual project introduction. Write new documentation in English.)
- Strategy signals: 1 (buy), -1 (sell), 0 (hold); -2 marks forced exits. Use event-based signals.
- Risk controls are part of the strategy identity. Do not change their settings to make a backtest
  look better; re-validate instead.
- `run_backtest.py` defaults to no account-level breaker or loss cooldown; the single-trade 5%
  stop, minimum holding period, and daily trade cap remain active.
- Backtest logs as JSON in `logs/`, charts and HTML reports in `results/`, both gitignored.
- `config/settings.yaml` configures the real-time fetcher only; `run_backtest.py` does not read it.
- `run_backtest.py --compare` compares strategies for one coin; `--coin all --compare`
  repeats the comparison for BTC/ETH/SOL.

## Known Limitations

- The built-in spot `src/backtest.py` engine is long/flat only: no short selling, leverage,
  funding, or margin/liquidation modeling. The separate `src/perp_backtest/` engine supports those
  features for linear perpetual contracts; see its documented approximations (all-taker fills,
  flat margin rates, conservative cross-liquidation stress assumption, no ADL/insurance fund).
- Rolling walk-forward selection exists, but there is no purged cross-validation or
  multiple-testing correction; the single fixed holdout is still retrospective evidence.
- No portfolio layer (multi-strategy capital allocation, correlation, risk budgeting).
- No live execution, order state machine, exchange reconciliation, or paper-trading harness.
- Optimized base parameters exist only for BTC/1h; ETH/SOL 1h keep generic Momentum base params but use the validated trend/volatility overlay.
- Grid and Martingale remain research-only, high-risk strategies.
- The default Momentum trend/volatility overlay has low statistical power on BTC (about 21
  round trips over 5 years), so its five-year improvement should be treated as provisional.
- A 3–4x ATR trailing stop cut exposure to roughly 2.5–20% and underperformed the fixed stop;
  it is available as an opt-in research feature, not a recommended default.
- Benchmark references are price returns without dividends; DIA is an ETF proxy for the Dow,
  not the index itself. Benchmark availability depends on the external Nasdaq quote API.
- The Turtle strategy is a research implementation, not a validated live allocation. Its
  default BTC/ETH/SOL Universe at 1%-per-unit sizing, 12-unit cap and 5x cross margin produced
  roughly 70-75% annualized volatility and -64% to -75% max drawdown over 2020-01 -> 2026-11;
  the optional 20-perp universe at the same settings reached about 100% volatility and -92%
  drawdown. The three-major default was selected in-sample. See `TURTLE_STRATEGY.md`.
- The live layer is spot-only, one symbol per process, and checks stops at poll granularity.
  It has no WebSocket execution, exchange-side bracket orders, or portfolio layer.
- `src/perp/` is a long-only research backtester. It does not model margin, liquidation,
  borrow, or exchange order execution; there is no perp live execution path yet.
- Phase 2 adds per-symbol expansion (`src/factor_live/targets.py`) and pure order planning
  (`src/factor_live/orders.py`) plus `scripts/run_factor_targets.py` and
  `scripts/run_factor_testnet.py`. The full 13-sleeve path now includes the spot carry legs
  (spot and USD-M testnet use separate key pairs; `.env` is auto-loaded); `--no-spot-carry`
  gives the USD-M-only alternative. It nets all sleeves before ordering, applies exchange
  lot/minNotional filters, and is read-only unless `--once --execute` is passed. No testnet API
  keys were configured in the session, so the real submit path has not been exercised; tests
  cover the planner. The event target snapshot is currently taken at the decision close
  (23:00 UTC); a full hourly event-tick loop still needs to be added.

## Network Configuration (restricted regions)

Binance is geo-blocked (HTTP 451) in some regions. OKX is the recommended fallback (no proxy needed):

```bash
# OKX as data source
python run_backtest.py --source okx --coin btc --strategy ma_cross --no-viz

# Or set as default
export CRYPTO_DATA_SOURCE=okx
```

Proxy-based access to Binance:

```bash
export CRYPTO_PROXY=http://127.0.0.1:7890     # HTTP/HTTPS/SOCKS5
export HTTPS_PROXY=http://127.0.0.1:7890      # Standard env var also supported
export CRYPTO_BINANCE_BASE=https://api1.binance.com/api/v3   # Mirror endpoint
export CRYPTO_WS_BASE=wss://stream.binance.com:443
export CRYPTO_DISABLE_SSL=1                    # Not for production
```

The fetcher auto-detects an unreachable proxy and falls back to direct connection.


### Factor live scheduler (2026-12-20)

- `scripts/refresh_factor_live_data.py` incrementally refreshes 1h klines and funding
  caches (closed bars only); `--event-only --skip-funding` updates the 20 event perps.
- `scripts/run_factor_live_scheduler.py` runs hourly event ticks at :02 UTC and a full
  daily rebuild/optimizer/shadow/target/execute cycle at 00:05 UTC. It holds a file lock
  and stores its last processed dates in
  `data/live/factor13_shadow/scheduler_state.json`; log:
  `logs/factor13_scheduler.log`.
- `scripts/refresh_p_top30_factor.py` is the tracked copy of the P top-30 rebuild pipeline;
  the scheduler uses it before rebuilding factor P equity.
- `scripts/run_factor_testnet.py` auto-loads `.env` (spot and futures testnet key pairs),
  nets symbol targets, respects exchange lot/minNotional filters, and only submits with
  `--once --execute`.


### Factor live dashboard (2026-12-20)

- `src/factor_live/dashboard.py` builds the read-only snapshot from account clients and
  local shadow/order/scheduler files; `scripts/run_factor_dashboard.py` serves the HTML
  and cached `/api/snapshot` JSON at `http://127.0.0.1:8765/` by default.
- It shows USD-M positions vs targets, spot carry holdings, margin/equity, funding,
  recent orders, scheduler health and log tail. PID:
  `data/live/factor13_shadow/dashboard.pid`.
