# Turtle Trading Strategy Factor

Added 2026-12-17. The strategy is implemented in `src/perp_backtest/turtle.py`
and runs through the margin-aware `ContractBacktestEngine` from the previous
engine change. Its target weights and absolute stop prices are causal: a signal
is evaluated at the close of daily bar `t` and the engine acts at the open of
`t + 1`.

> **Default factor universe (2026-12-18):** `BTCUSDT, ETHUSDT, SOLUSDT`, with
> 1% equity risk per unit, 4 units per symbol and the shared 12-unit portfolio
> cap. `scripts/backtest_turtle.py` uses this universe by default and runs both
> System 1 (20/10, winner filter) and System 2 (55/20, no filter). Use
> `--symbols all` for the broader 20-perp research universe. This is now the
> default Turtle strategy factor; it is still a high-risk research strategy,
> not a live-trading recommendation.

## Rules implemented

### System 1: 20/10 with winner filter (default)

- **Entry:** close breaks above the previous 20-day high (long), or below the
  previous 20-day low (short). The channel excludes the current bar.
- **Exit / stop:** the active protective level is the tighter of (a) 2N from the
  most recent unit's entry and (b) the previous 10-day low for longs / 10-day
  high for shorts. This combines the original hard stop and 10-day channel exit.
- **Winner filter (approximation):** after a profitable completed trade in one
  direction, skip the next same-direction 20-day breakout. The skipped
  breakout is not followed virtually to update the filter; this is the main
  simplification versus the full original Turtle "virtual trade" filter.

### System 2: 55/20, no filter

- **Entry:** close breaks above the previous 55-day high or below the previous
  55-day low.
- **Exit / stop:** previous 20-day low/high or 2N from the most recent unit's
  entry, whichever is tighter. No winner filter.

### Shared sizing and execution

- **N:** 20-day true-range average. The first N is the simple mean of the first
  20 true ranges, then `N = (19 * previous N + today's true range) / 20`.
- **One unit:** `risk_per_unit * price / N` of equity. With
  `risk_per_unit = 0.01`, a 1N move changes account equity by about 1%; the
  2N stop risks about 2% of equity per unit. Quantity is
  `0.01 * previous_equity / N`.
- **Pyramiding:** add one unit after a favorable close of `0.5N` from the most
  recent unit entry, up to **4 units per symbol**. Each added unit is sized
  with current N and its entry becomes the anchor for the new 2N stop, moving
  the overall stop up.
- **Portfolio cap:** a shared cap of **12 concurrent units across all symbols**
  (original Turtle portfolio limit). Additions to existing winners have
  priority; remaining slots go to new breakouts in input-symbol order. This is
  deterministic but is not the original correlated-market grouping rule.
- **Shorts:** enabled. `TurtleConfig(allow_short=False)` gives the long-only
  variant.
- **Unit weights:** the engine uses `rebalance_policy="on_change"`: a piecewise
  constant target weight is held as an actual quantity and is not rebalanced
  every bar for price drift. Trades happen on entry, unit add, stop/channel
  exit, or a target-weight change.

## Backtest setup

- **Default universe:** `TURTLE_DEFAULT_UNIVERSE = (BTCUSDT, ETHUSDT, SOLUSDT)`.
  The `--symbols all` comparison uses the 20 `CANDIDATES` USDⓈ-M perps from the
  HF research. The default three-major choice was selected after seeing the
  same in-sample backtest, so it is not an unbiased out-of-sample selection.
- **Data:** Binance hourly archive caches resampled to UTC daily bars,
  2020-01-01 -> 2026-11-30. The public archive has a five-day hole in 2022 for
  some alts; the last observed OHLC is carried forward across at most five days.
  Symbols are not filled before listing. This is a current-universe backtest,
  so survivor/liquidity selection is a caveat.
- **Signals:** only completed daily OHLC. The first signal can occur after the
  required Donchian/ATR warm-up. Breakouts and adds are daily-close confirmed
  rather than intraday stop-order fills; the contract engine fills at the next
  daily open.
- **Funding:** the three 8h funding settlements in each UTC day are summed and
  charged to the position held into that daily close. This is a daily
  approximation of intraday settlement timing.
- **Engine:** initial capital $10,000; 5x cross margin; flat maintenance margin
  rate 0.5%; taker fee 5 bps; slippage 2 bps; liquidation fee 5 bps.
- **No stop-loss percentage from `ContractBacktestConfig`:** the strategy's
  own stop-price schedule is passed explicitly to the engine and is active
  intrabar (gap-through fills use the daily open).

Reproduce:

```bash
# Default Turtle factor: BTC/ETH/SOL, 1% risk per unit, both systems
python scripts/backtest_turtle.py

# Broader research universe (20 perps), kept as a comparison
python scripts/backtest_turtle.py --symbols all --prefix turtle_all20

# Half-risk variant
python scripts/backtest_turtle.py --risk-per-unit 0.005 --prefix turtle_half_risk
```

The script writes `results/turtle_{s1,s2}_*`: equity, fills, weights, stops,
liquidations, rejections, and a summary JSON.

## Results

All numbers are net of fees, slippage, and funding, over the full 2020-01-01 ->
2026-11-30 sample with $10,000 initial capital. Daily bars.

### Default Turtle factor: BTC/ETH/SOL, 1% risk per unit

| Metric | System 1 (20/10, filter) | System 2 (55/20, no filter) |
|---|---:|---:|
| Total return | +2,798.82% | +3,931.07% |
| CAGR | 62.66% | 70.60% |
| Annual volatility | 69.96% | 74.57% |
| Sharpe | 1.04 | 1.09 |
| Maximum drawdown | -75.39% | -63.85% |
| Average / max gross leverage | 0.66x / 3.19x | 0.64x / 3.45x |
| Average / max margin utilization | 13.2% / 63.9% | 12.9% / 69.1% |
| Fills | 738 | 437 |
| Liquidations / rejected orders | 0 / 0 | 0 / 0 |
| Trading fees | $22,851.78 | $21,361.80 |
| Funding paid | $119,957.74 | $206,648.09 |
| Slippage cost (diagnostic) | $9,140.76 | $8,544.78 |

**Main reading for the default:** returns and Sharpe are much better than the
broad 20-perp universe, but this is a concentrated three-major portfolio with
high volatility and deep drawdowns (roughly 64-75%, and about 70-75% annual
volatility). The default is a factor choice for further research, not a
levered, live-ready allocation. Funding and transaction costs are large in
dollar terms because the account compounds to a much higher equity base.

### Broad research universe: 20 perps (non-default), 1% risk per unit

| Metric | System 1 (20/10, filter) | System 2 (55/20, no filter) |
|---|---:|---:|
| Total return | +111.79% | +697.28% |
| CAGR | 11.45% | 34.98% |
| Annual volatility | 102.83% | 101.77% |
| Sharpe | 0.61 | 0.80 |
| Maximum drawdown | -92.09% | -91.30% |
| Average / max gross leverage | 1.39x / 4.23x | 1.22x / 4.04x |
| Average / max margin utilization | 27.8% / 84.6% | 24.5% / 80.7% |
| Fills | 2,382 | 1,273 |
| Liquidations / rejected orders | 0 / 0 | 0 / 0 |
| Trading fees | $8,435.75 | $4,141.47 |
| Funding paid | $41,726.57 | $40,464.69 |
| Slippage cost (diagnostic) | $3,374.30 | $1,656.60 |

**Main reading:** the mechanics run and the 12-unit cap works (0 liquidations,
0 rejected orders, max margin 84.6%), but the classic 1%-per-unit sizing on
this correlated crypto universe is still extremely risky: about 100% annual
volatility and a >90% peak-to-trough drawdown for both systems. Total returns
are positive, but the path is not suitable as a live default. Funding costs are
large because the strategy is mostly long in a positive-funding market.

Yearly returns show how path-dependent this is:

| Year | System 1 | System 2 |
|---|---:|---:|
| 2021 | +98.7% | +102.5% |
| 2022 | -25.3% | -36.6% |
| 2023 | +115.7% | +45.8% |
| 2024 | -37.1% | -44.3% |
| 2025 | -73.5% | +67.5% |
| 2026 to Nov | +81.6% | +165.5% |

2020 is a partial warm-up year and is not shown as a clean calendar return.

### Risk and universe variants

| Variant | System | Total return | CAGR | Annual vol | Sharpe | Max DD |
|---|---|---:|---:|---:|---:|---:|
| 20 perps, 0.5% risk/unit | S1 | +259.68% | 20.32% | 55.08% | 0.61 | -61.16% |
| 20 perps, 0.5% risk/unit | S2 | +571.69% | 31.68% | 57.27% | 0.77 | -66.87% |

Halving unit risk on the broad universe lowers dollar drawdowns but not Sharpe,
because leverage and correlation remain high. The defaults now select the
three-major universe; its drawdowns are still 64-75%. None of these rows is a
recommendation to go live.

## Files

- `src/perp_backtest/turtle.py` — `TurtleConfig`, `TurtlePlan`,
  `build_turtle_plan`.
- `scripts/backtest_turtle.py` — daily data preparation and backtest runner.
- `tests/test_turtle.py` — ATR/breakout/2N stop, short side, pyramiding,
  channel stop, engine integration, System 2, cap and validation tests.
- `src/perp_backtest/engine.py` — explicit `stop_prices` schedules and
  `RebalancePolicy.ON_CHANGE` added to support this strategy.
- Results: `results/turtle_summary.json` and `results/turtle_{s1,s2}_*` now
  contain the default BTC/ETH/SOL factor; `results/turtle_all20_*` keeps the
  earlier broad-universe run; `results/turtle_half_risk_*` is the sensitivity.

## Known differences from the original rules

1. Daily close-confirmed breakout entries at the **next open** replace intraday
   stop orders at the channel level. The same applies to unit additions.
2. The System 1 winner filter is a one-shot skip after the last completed
   winning trade, not the full virtual-breakout bookkeeping of the original.
3. N uses the original Wilder recursion after a simple first-window seed.
4. The portfolio cap is a simple global 12-unit limit; original Turtle also
   limited correlated-market groups and direction-specific exposure.
5. Daily bars and summed daily funding approximate intraday funding events.
6. No contract-size rounding, exchange minimum notional, taxes, borrow, or
   capacity/impact model. All perps are assumed equally tradable on the current
   universe; the default three-major universe was selected in-sample.
