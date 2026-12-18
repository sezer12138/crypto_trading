# Perpetual Contract Backtest Engine

`src/perp_backtest/` is an event-driven backtester for linear, USDT-margined
perpetual contracts. It is a separate engine from the spot long/flat backtester
and is intended for research that needs short exposure, leverage, margin,
liquidations, funding, or intrabar stop fills.

It is a simulation model, not an exchange emulator. The exact accounting rules
and the remaining approximations are documented below.

## Engine map

The repository keeps the engines below separate on purpose. Existing research
results should stay reproducible with the engine that produced them.

| Engine | Entry point | Exposure | Costs and margin |
|---|---|---|---|
| Core spot long/flat | `src/backtest.py` → `BacktestEngine` | Long or flat, one spot asset; no leverage | Commission and slippage; optional protective stops. No funding or liquidation. Used by the 13 built-in spot strategies and `run_backtest.py`. |
| Perp momentum research | `src/perp/momentum.py` → `run_perp_momentum_backtest` | Long-only cross-sectional perpetual basket; configurable gross leverage | Fees, slippage, and funding on a close-to-close vectorized path. No margin call, liquidation, or intrabar fills. |
| HF weight research | `src/hf/backtest.py` → `run_portfolio` | Signed target weights; negative weights are shorts; gross can exceed 1 | Fees, slippage, funding, turnover. No explicit margin, liquidation, or intrabar fills. Used by the HF carry/event report. |
| **Contract engine** | **`src/perp_backtest/` → `ContractBacktestEngine`** | **Long/short linear perps; per-symbol leverage, isolated or cross margin** | **Taker fees, slippage, funding, liquidation fees, initial/maintenance margin, intrabar stop and liquidation fills.** |

`src/perp_backtest/` does not import `backtest.BacktestEngine` or change the
spot engine. The HF and momentum engines remain unchanged so their published
research results can be reproduced.

## Package layout

```text
src/perp_backtest/
├── __init__.py       public exports
├── config.py         ContractSpec, MarginMode, and ContractBacktestConfig
├── accounting.py     isolated maintenance/liquidation formulas
├── engine.py         validation, position ledger, and the bar event loop
├── turtle.py         Donchian/ATR Turtle signal, weight and stop generator
└── result.py         ContractBacktestResult and result column schemas
```

The only shared code is the performance-metric helper in `src/metrics.py`.

## Quick start

```python
import sys
sys.path.insert(0, "src")

from perp_backtest import (
    ContractBacktestConfig,
    ContractBacktestEngine,
    ContractSpec,
    MarginMode,
)

# Each frame needs lowercase open/high/low/close columns and a DatetimeIndex.
# All symbols must use the same timezone (UTC here).
btc = ...   # pd.DataFrame(index=utc_hourly_index, columns=["open", "high", "low", "close"])
eth = ...

# Signed target notional / account equity at the close of t.
# Executes at the open of t + 1. Stocks, numbers, and fractional leverage are allowed.
target_weights = ...  # pd.DataFrame(index=utc_hourly_index, columns=["BTCUSDT", "ETHUSDT"])

# Funding rate per settlement bar. Positive means longs pay shorts.
funding = ...         # pd.DataFrame(index=utc_hourly_index, columns=["BTCUSDT", "ETHUSDT"])

engine = ContractBacktestEngine(
    config=ContractBacktestConfig(
        initial_capital=100_000.0,
        fee_rate=0.0005,              # taker fee, 5 bps
        slippage_rate=0.0002,         # adverse fill movement, 2 bps
        liquidation_fee_rate=0.001,   # additional liquidation penalty
        stop_loss_pct=None,           # optional per-position stop, e.g. 0.05
        trailing_stop_pct=None,       # optional trailing stop, e.g. 0.05
    ),
    default_spec=ContractSpec(
        leverage=3.0,
        maintenance_margin_rate=0.005,  # flat 0.5% maintenance requirement
        margin_mode=MarginMode.ISOLATED,
        # Optional per-symbol cost override; omitted fields use the account config.
        # fee_rate=0.001, slippage_rate=0.0002,
    ),
    specs={
        # Optional per-symbol overrides. Mixed isolated and cross accounts are allowed.
        "ETHUSDT": ContractSpec(
            leverage=2.0,
            maintenance_margin_rate=0.005,
            margin_mode=MarginMode.CROSS,
        ),
    },
)

result = engine.run(
    ohlcv={"BTCUSDT": btc, "ETHUSDT": eth},
    target_weights=target_weights,
    funding=funding,
)

print(result.summary())
print(result.metrics)
print(result.fills.tail())
```

`run_contract_backtest(...)` is a convenience wrapper with the same keyword
arguments for single-run use.

### Input contract

- `ohlcv`: mapping `symbol -> DataFrame`; required columns are `open`, `high`,
  `low`, and `close` (case-insensitive). Values must be strictly positive and
  internally consistent. Timestamps are sorted; duplicate timestamps are
  rejected. Frames may start on different dates; the union index is used.
  Entirely missing rows are allowed only while the symbol has no position and
  its target weight is zero. A partial OHLC row, or missing data while a
  position or non-zero target exists, raises `ValueError`.
- `target_weights`: numeric DataFrame indexed by time. Columns are symbols.
  Missing symbol columns and NaN values are treated as a zero target. Values
  must be finite. Positive weights are long, negative weights are short.
  A weight is a signed **target notional / account equity** at the close of that
  bar. It is not a fraction of initial capital. The target quantity is
  `weight * previous_equity / next_open`. Targets are rebalanced every bar and
  the first bar's weights cannot be filled because there is no prior close.
- `funding`: optional DataFrame or mapping `symbol -> Series`; values are
  decimal funding rates. The row timestamp is the settlement timestamp. Missing
  rows/symbols and NaN are zero. The rate at the close of bar `t` is applied to
  the position still held at that close: `funding_cost = signed_qty * close * rate`.
  A positive rate costs a long and pays a short.

Target weights can exceed 1.0 (for example `2.0` at 3x leverage), but each
opening/increase must pass the initial-margin check. An order that would not is
rejected as a whole and recorded in `result.rejections` with
`reason="insufficient_margin"`. Reductions and closes are always allowed.

`rebalance_policy="target"` (the default) enforces target weights with actual
quantities at every bar. Price moves therefore create small weight drift and
generate rebalancing fills even when the target-weight row is unchanged. This
is intentional realistic accounting: the vectorized
`hf.backtest.run_portfolio` charges turnover only when the weight vector
changes and implicitly assumes frictionless drift rebalancing.

`rebalance_policy="on_change"` instead compares each row with the previous
decision row and trades only when the target weight changes. A constant target
then becomes a held quantity and is allowed to drift with price. This is
appropriate for unit-based strategies such as Turtle, where opening a unit,
adding a unit and exiting are discrete events. Changing from `target` to
`on_change` materially changes turnover and is not a cosmetic switch.

## Accounting model

- **Quantity** is signed base-currency units. A positive quantity is long and
  a negative quantity is short.
- **Unrealized PnL** is `quantity * (mark_price - average_entry_price)`.
- **Average entry price** includes the slippage-adjusted fill price. Adding to a
  position updates the weighted average; a flip closes the old side first and
  opens the new side at the new fill.
- **Equity** at a bar close is wallet cash plus isolated collateral plus
  unrealized PnL on all open positions. Wallet cash excludes collateral assigned
  to isolated positions.
- **Realized PnL** is credited/debited when a position is reduced or closed. A
  reduced isolated position keeps its remaining collateral in its bucket until
  it is fully closed or liquidated.

### Costs

Every normal rebalance and stop-triggered exit is treated as a market/taker
order:

- Fill price: buy `reference_price * (1 + slippage_rate)`, sell
  `reference_price * (1 - slippage_rate)`.
- Trading fee: `abs(quantity) * fill_price * fee_rate`.
- Per-symbol overrides: `ContractSpec.fee_rate` and
  `ContractSpec.slippage_rate` replace the account-level values for that
  symbol (for example, a 1x spot-book proxy with 10 bps fee and zero funding).
- Liquidation fill: the same slippage and taker fee **plus**
  `abs(quantity) * fill_price * liquidation_fee_rate`.
- Funding: as defined above, paid from the position's isolated bucket or the
  shared cross wallet.

`result.trading_fees` contains all taker fees (normal and liquidation fills),
`result.liquidation_fees` contains the extra liquidation penalty,
`result.funding_cost` is positive when paid (negative is a rebate), and
`result.slippage_cost` is a diagnostic estimate. Slippage is already embedded
in fill prices and equity, so do not subtract `slippage_cost` again.

### Margin, leverage, and liquidation

All margins are flat rates, not exchange tier tables. For a position with
notional `abs(quantity) * mark_price`:

- Initial margin = notional / `leverage`.
- Maintenance margin = notional * `maintenance_margin_rate`.
- `ContractSpec` requires `0 < maintenance_margin_rate < 1 / leverage`.

**Isolated mode.** Opening or increasing a position transfers enough collateral
from the wallet to bring its isolated equity up to the initial-margin
requirement (including the fee and slippage of the new fill). Its equity is
`isolated_margin + quantity * (price - entry_price)`. The isolated liquidation
price is calculated in `accounting.py`; for a long:
`(q * entry - isolated_margin) / (q * (1 - mmr))`, and for a short:
`(q * entry + isolated_margin) / (q * (1 + mmr))`, where `q = abs(quantity)`.
The bucket is liquidated when its equity is at or below its maintenance
requirement. A gap below/above that price fills at the bar open, not at the
theoretical liquidation price. Any collateral left after the forced fill is
returned to the wallet. Losses cannot exceed the isolated bucket; any negative
remainder is clamped to zero and counted in `insurance_shortfall`.

**Cross mode.** All cross positions share the wallet and its unrealized PnL.
The available margin for adding risk is roughly
`cross_equity - sum(notional / leverage)`; the exact check also includes the
new fill's fee and slippage. If cross equity is at or below the sum of
maintenance requirements, **all** cross positions are liquidated together.
Isolated positions and their collateral are unaffected. Both margin modes can
coexist in one run via per-symbol `specs`.

Cross-margin liquidation has one unavoidable OHLC limitation: there is no
single intrabar path for multiple assets. After intrabar stops, the engine marks
every cross position at its own adverse extreme for the bar (low for a long,
high for a short) as if those extremes happened simultaneously. If the account
would fail under that stress, all cross positions are closed at those prices
with slippage and fees. This is deliberately conservative: it can liquidate
earlier and at worse prices than a path-ordered exchange would. Use intraday
bars and the isolated mode when you need a tighter per-position model. See
**Limitations** below.

### Intrabar event order

For each bar after the first, the engine applies events in this order:

1. Check required data for open positions and non-zero targets.
2. At the open, liquidate positions already below maintenance.
3. At the open, execute gap-through protective stops.
4. Rebalance toward the previous close's target weights: reductions first, then
   increases that pass the initial-margin check.
5. Check intrabar protective stops against the bar low/high.
6. Check intrabar liquidations against the bar low/high.
7. Update trailing stops from the completed bar's high/low (active next bar).
8. Settle funding at the close.
9. Re-check maintenance at the close after funding; liquidate if breached.
10. Mark equity, exposures, margin usage, and positions at the close.

This ordering is deterministic. It is still an OHLC approximation: when both
adverse and favourable extremes occur in one bar, the engine has no tick order
to distinguish their sequence. Stops are checked before intrabar liquidation
and gap liquidation is checked before gap stops.

### Protective stops

In addition to the percentage stops in `ContractBacktestConfig`, an explicit
absolute stop schedule can be passed as ``stop_prices`` to `run()` or
`run_contract_backtest()`. `stop_prices.loc[t, symbol]` is the level for the
position held from the close at `t` into bar `t + 1`; NaN/0 means no stop. It is
independent of `rebalance_policy` and cannot be combined with
`stop_loss_pct`/`trailing_stop_pct` in the same run. The Turtle strategy uses
this to carry its 2N and channel stops.

`ContractBacktestConfig.stop_loss_pct` sets a stop at a fixed percentage from
the average entry. `trailing_stop_pct` adds a stop based on the best high since
entry for longs (or best low for shorts). If multiple stop candidates exist,
the tighter one is active. Adding to a position can tighten its stop but never
loosens it.

For a long stop at `S`, a bar with `low <= S` triggers a sell. If the bar opens
below `S`, the reference price is the open (gap-aware); otherwise it is `S`.
The sell fill is `reference * (1 - slippage_rate)` and the normal taker fee is
charged. Short stops mirror this using the bar high and the open gap. Stops
close the whole position in one fill. They are not partial exits.

After a stop exit, that direction is blocked until the requested target becomes
zero or flips sign. This prevents a strategy that keeps saying "still long" from
instantly re-entering after its stop. Set `allow_reentry_after_stop=True` to
disable the block. `allow_reentry_after_liquidation` does the same for forced
liquidations. With both flags false (the default), the next target must be a
fresh direction.

### Funding

Funding is supplied by the caller; the engine does not compute a premium or a
funding rate from order-book data. A non-zero rate is charged at the close of
its bar against the position still open after stops/liquidations. Because
funding is a cash flow rather than a fee, a negative rate is a rebate. Funding
can push an isolated bucket or the cross account below maintenance; the close
check in step 9 handles that case. Funding intervals, rate caps, and exchange
settlement rules are not inferred.

## Results

`ContractBacktestResult` contains:

| Field | Meaning |
|---|---|
| `equity`, `returns` | Mark-to-market account equity and simple periodic returns. |
| `positions` | Signed base quantity per symbol at each close. |
| `weights` | Actual close exposure weight `qty * close / equity` per symbol. |
| `gross_exposure`, `net_exposure` | Sum of absolute and signed notional. |
| `margin_used`, `maintenance_margin` | Isolated collateral plus cross initial margin, and total maintenance requirement at the close. |
| `funding_cost`, `funding_by_symbol` | Positive when paid, negative when received. |
| `trading_fees`, `liquidation_fees`, `slippage_cost` | Explicit fee ledgers and diagnostic slippage. |
| `turnover` | Filled notional per bar. |
| `fills` | Every fill: timestamp, side, quantity, price, reference price, notional, fees, slippage, realized PnL, qty/entry after, margin mode, reason. Reasons are `rebalance`, `stop_loss`, or `liquidation`. |
| `rejections` | Margin-rejected target increases with requested/current quantity. |
| `liquidations` | Subset of `fills` with reason `liquidation`. |
| `metrics`, `yearly`, `monthly` | Summary statistics and calendar returns. |
| `config`, `specs`, `insurance_shortfall` | Run configuration and tiny-account/shortfall accounting. |

Important metrics include `total_return_pct`, `cagr_pct`, `annual_vol_pct`,
`sharpe`, `sortino`, `max_drawdown_pct`, `calmar`, `avg_gross_leverage`,
`max_gross_leverage`, `avg_margin_utilization`, `max_margin_utilization`,
`total_trading_fees`, `total_liquidation_fees`, `total_funding_cost`,
`total_slippage_cost`, `liquidation_count`, `stop_exit_count`,
`rejected_order_count`, and `insurance_shortfall`.

## Limits and not-modelled behavior

- No limit/maker orders, maker rebates, order-book depth, queue position, or
  partial fills. All fills are full-size taker fills.
- Realized PnL and excess collateral stay in an isolated position's bucket;
  the engine does not automatically withdraw excess isolated margin to the
  wallet. Only a full close or liquidation releases that bucket.
- Slippage is a linear fraction of the reference price, not a function of size
  or volatility. There is no separate bid/ask spread or market-impact curve.
- One OHLC series per market; no separate mark/index price, premium, basis,
  settlement-price auction, or intra-bar tick sequence.
- Flat maintenance margin instead of exchange risk-tier schedules. No margin
  ratio table, cross-margin borrowing cost, portfolio-margin offset, or
  spot/perp netting.
- No automatic deleveraging, partial liquidation, liquidation auction, or
  exchange insurance-fund mechanics. When a forced fill would make an isolated
  bucket or cross wallet negative, the engine floors it at zero and records the
  difference in `insurance_shortfall`.
- No inverse/coin-margined contracts, options, spot borrow, taxes, or
  liquidation engine latency. Funding is a supplied rate, not endogenously
  determined.
- Cross liquidation uses the conservative simultaneous-adverse-extreme test
  described above. It is intentionally not a path-exact model.
- All timestamp alignment follows exact pandas indexes. The engine does not
  interpolate missing candles or timezone-convert across sources.
- `stop_loss_pct` and `trailing_stop_pct` are engine-level defaults applied to
  all positions. For strategy-specific stops (for example a Turtle `2N` stop),
  compute those levels in the strategy and either express them through a
  target-weight/stop layer or extend the engine with an explicit stop-price
  input. The current release does not accept arbitrary per-bar stop prices.

## Verification

```bash
python -m pytest tests/test_contract_backtest.py -q
python -m pytest tests/ -q
```

`tests/test_contract_backtest.py` covers next-open execution, long and short
round trips, fees/slippage/funding signs, stop-loss gap fills, trailing-stop
ratcheting, reentry blocking, isolated liquidation, cross liquidation, margin
rejection, mixed margin modes, union-index alignment, and invalid inputs.

## Relationship to the existing HF engine

The HF carry/event report was produced with the vectorized
`hf.backtest.run_portfolio` weight engine. That engine applies funding and
costs on weights without modeling margin or intrabar events. It remains the
correct engine for reproducing the existing HF numbers.

For a margin-aware rerun, feed its target-weight matrix and funding matrix to
`ContractBacktestEngine`. Expect results to differ: the contract engine fills at
the next open, requires initial margin, rejects over-levered increases, and
charges liquidation fees and slippage. Do not silently substitute it for the
published HF results.
