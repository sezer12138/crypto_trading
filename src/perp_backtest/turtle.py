"""Classic Turtle Trading signal generation for linear perpetual contracts.

The module produces a target-weight schedule and an absolute stop-price
schedule for :class:`ContractBacktestEngine`.  It deliberately does not run
its own P&L ledger: fills, fees, funding, margin, slippage, and liquidation
remain the responsibility of the shared contract engine.

Default is Turtle System 1 (20-day breakout / 10-day exit, one winner filter).
Use :meth:`TurtleConfig.system2` for the 55-day breakout / 20-day exit system.
Both systems use the same 20-day N (ATR), 1%-of-equity risk per unit, 0.5N
pyramiding, and 2N stop rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd

from .engine import _prepare_ohlcv

TURTLE_DEFAULT_UNIVERSE = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


@dataclass(frozen=True)
class TurtleConfig:
    """Parameters for one Turtle system.

    Args:
        entry_window: Donchian entry lookback (20 for System 1, 55 for System 2).
        exit_window: Opposite-channel exit lookback (10 for S1, 20 for S2).
        atr_window: Lookback for N, the true-range average (20).
        max_units: Maximum pyramided units per symbol (4 in the original rules).
        risk_per_unit: Fraction of equity lost by a 1N adverse move.  One unit is
            sized so a 1N move costs this fraction; a 2N stop costs twice it.
        stop_atr: Protective stop distance in multiples of N (2.0).
        add_atr: Favorable price move in multiples of N that triggers the next
            unit (0.5).
        allow_short: Whether downward breakouts open shorts.
        skip_previous_winner: Approximate System 1 filter: after a profitable
            completed trade in one direction, skip the next same-direction
            breakout.  System 2 must set this false.
        max_portfolio_units: Global cap on concurrently open units across all
            symbols (12 = the original Turtle portfolio limit).  When a cap is
            hit, new entries/additions are skipped in input-symbol order.
            ``None`` disables the portfolio cap.
    """

    entry_window: int = 20
    exit_window: int = 10
    atr_window: int = 20
    max_units: int = 4
    risk_per_unit: float = 0.01
    stop_atr: float = 2.0
    add_atr: float = 0.5
    allow_short: bool = True
    skip_previous_winner: bool = True
    max_portfolio_units: Optional[int] = 12

    def __post_init__(self) -> None:
        for name in ("entry_window", "exit_window", "atr_window", "max_units"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.entry_window < 2 or self.exit_window < 2:
            raise ValueError("entry_window and exit_window must be at least 2")
        if not math.isfinite(self.risk_per_unit) or not 0.0 < self.risk_per_unit < 1.0:
            raise ValueError("risk_per_unit must be in (0, 1)")
        for name in ("stop_atr", "add_atr"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.max_portfolio_units is not None and (
            not isinstance(self.max_portfolio_units, (int, np.integer))
            or self.max_portfolio_units < 1
        ):
            raise ValueError("max_portfolio_units must be a positive integer or None")

    @classmethod
    def system1(cls) -> "TurtleConfig":
        """The original 20-day entry / 10-day exit system with the filter on."""
        return cls()

    @classmethod
    def system2(cls) -> "TurtleConfig":
        """The original 55-day entry / 20-day exit system without the filter."""
        return cls(entry_window=55, exit_window=20, skip_previous_winner=False)


@dataclass
class TurtlePlan:
    """Causal target weights and stop levels for the contract engine."""

    target_weights: pd.DataFrame
    stop_prices: pd.DataFrame
    atr: pd.DataFrame
    entry_high: pd.DataFrame
    entry_low: pd.DataFrame
    exit_high: pd.DataFrame
    exit_low: pd.DataFrame
    units: pd.DataFrame
    config: TurtleConfig

    def latest_state(self, timestamp: pd.Timestamp) -> pd.Series:
        """Return target weights at one timestamp (useful for inspection)."""
        return self.target_weights.loc[timestamp]


def _true_range(frame: pd.DataFrame) -> pd.Series:
    high = frame["high"]
    low = frame["low"]
    prev_close = frame["close"].shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return ranges.astype(float)


def _wilder_atr(frame: pd.DataFrame, window: int) -> pd.Series:
    """Turtle N: first window simple mean, then N=(19*prev+TR)/20."""
    tr = _true_range(frame).to_numpy(dtype=float)
    result = np.full(len(tr), np.nan, dtype=float)
    if len(tr) < window:
        return pd.Series(result, index=frame.index, name="atr")
    window_slice = tr[:window]
    if not np.isfinite(window_slice).all():
        return pd.Series(result, index=frame.index, name="atr")
    result[window - 1] = float(np.mean(window_slice))
    for index in range(window, len(tr)):
        if not np.isfinite(tr[index]):
            result[index] = np.nan
        else:
            result[index] = (result[index - 1] * (window - 1) + tr[index]) / window
    return pd.Series(result, index=frame.index, name="atr")


def _cross_above(left: pd.Series, right: pd.Series) -> pd.Series:
    return (left > right) & (left.shift(1) <= right.shift(1))


def _cross_below(left: pd.Series, right: pd.Series) -> pd.Series:
    return (left < right) & (left.shift(1) >= right.shift(1))


def _stop_for_next(
    direction: int,
    entry_price: float,
    n_value: float,
    exit_channel: float,
    stop_atr: float,
) -> float:
    hard_stop = entry_price - direction * stop_atr * n_value
    if not np.isfinite(exit_channel):
        return hard_stop
    if direction > 0:
        return max(hard_stop, float(exit_channel))
    return min(hard_stop, float(exit_channel))


@dataclass
class _TurtleState:
    """Mutable Turtle position state for one symbol."""

    direction: int = 0
    units: int = 0
    weight_magnitude: float = 0.0
    average_entry: float = 0.0
    last_entry: float = float("nan")
    last_n: float = float("nan")
    active_stop: float = float("nan")
    skip_long: bool = False
    skip_short: bool = False

    def clear_position(self) -> None:
        self.direction = 0
        self.units = 0
        self.weight_magnitude = 0.0
        self.average_entry = 0.0
        self.last_entry = float("nan")
        self.last_n = float("nan")
        self.active_stop = float("nan")


def _simulate_portfolio(
    data: Mapping[str, pd.DataFrame],
    index: pd.DatetimeIndex,
    symbols: list[str],
    config: TurtleConfig,
    indicators: Mapping[str, Mapping[str, pd.Series]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Simulate all symbols in calendar order with a shared unit-budget cap."""
    n = len(index)
    opens = {symbol: data[symbol]["open"].to_numpy(dtype=float) for symbol in symbols}
    highs = {symbol: data[symbol]["high"].to_numpy(dtype=float) for symbol in symbols}
    lows = {symbol: data[symbol]["low"].to_numpy(dtype=float) for symbol in symbols}
    closes = {symbol: data[symbol]["close"].to_numpy(dtype=float) for symbol in symbols}
    atr = {symbol: indicators[symbol]["atr"].to_numpy(dtype=float) for symbol in symbols}
    exit_low = {symbol: indicators[symbol]["exit_low"].to_numpy(dtype=float) for symbol in symbols}
    exit_high = {
        symbol: indicators[symbol]["exit_high"].to_numpy(dtype=float) for symbol in symbols
    }
    long_breakout = {}
    short_breakout = {}
    start_index = {}
    for symbol in symbols:
        long_breakout[symbol] = _cross_above(
            data[symbol]["close"], indicators[symbol]["entry_high"]
        ).to_numpy(dtype=bool)
        short_breakout[symbol] = _cross_below(
            data[symbol]["close"], indicators[symbol]["entry_low"]
        ).to_numpy(dtype=bool)
        start_index[symbol] = int(np.argmax(np.isfinite(opens[symbol])))

    weights = {symbol: np.zeros(n, dtype=float) for symbol in symbols}
    stops = {symbol: np.full(n, np.nan, dtype=float) for symbol in symbols}
    unit_counts = {symbol: np.zeros(n, dtype=float) for symbol in symbols}
    states = {symbol: _TurtleState() for symbol in symbols}

    for t in range(n):
        stopped_this_bar = set()
        # Protective/channel stops use this bar's OHLC; gaps fill at the open.
        for symbol in symbols:
            state = states[symbol]
            if t < start_index[symbol] or state.direction == 0:
                continue
            if state.direction > 0:
                hit = lows[symbol][t] <= state.active_stop
                exit_reference = min(opens[symbol][t], state.active_stop)
            else:
                hit = highs[symbol][t] >= state.active_stop
                exit_reference = max(opens[symbol][t], state.active_stop)
            if not hit:
                continue
            closed_direction = state.direction
            if (
                config.skip_previous_winner
                and (exit_reference - state.average_entry) * closed_direction > 0.0
            ):
                if closed_direction > 0:
                    state.skip_long = True
                else:
                    state.skip_short = True
            state.clear_position()
            stopped_this_bar.add(symbol)

        if t < n - 1:
            total_units = sum(state.units for state in states.values())

            # Existing winners get priority for the shared unit budget.
            for symbol in symbols:
                state = states[symbol]
                if t < start_index[symbol] or state.direction == 0:
                    continue
                if state.units >= config.max_units:
                    continue
                atr_t = atr[symbol][t]
                if not np.isfinite(atr_t) or atr_t <= 0.0:
                    continue
                trigger = state.last_entry + state.direction * config.add_atr * state.last_n
                if (closes[symbol][t] - trigger) * state.direction < 0.0:
                    continue
                if (
                    config.max_portfolio_units is not None
                    and total_units >= config.max_portfolio_units
                ):
                    continue
                entry_reference = opens[symbol][t + 1]
                unit_weight = config.risk_per_unit * entry_reference / atr_t
                old_magnitude = state.weight_magnitude
                state.weight_magnitude += unit_weight
                state.average_entry = (
                    state.average_entry * old_magnitude + entry_reference * unit_weight
                ) / state.weight_magnitude
                state.units += 1
                state.last_entry = entry_reference
                state.last_n = atr_t
                total_units += 1

            # New breakouts consume any remaining unit slots in input-symbol order.
            for symbol in symbols:
                state = states[symbol]
                if t < start_index[symbol] or symbol in stopped_this_bar:
                    continue
                if state.direction != 0:
                    continue
                long_signal = bool(long_breakout[symbol][t])
                short_signal = bool(short_breakout[symbol][t])
                side = 0
                if long_signal and not short_signal:
                    side = 1
                elif short_signal and not long_signal:
                    side = -1 if config.allow_short else 0
                if side == 0:
                    continue
                atr_t = atr[symbol][t]
                if not np.isfinite(atr_t) or atr_t <= 0.0:
                    continue
                if side > 0 and state.skip_long:
                    state.skip_long = False
                    continue
                if side < 0 and state.skip_short:
                    state.skip_short = False
                    continue
                if (
                    config.max_portfolio_units is not None
                    and total_units >= config.max_portfolio_units
                ):
                    continue
                entry_reference = opens[symbol][t + 1]
                unit_weight = config.risk_per_unit * entry_reference / atr_t
                state.direction = side
                state.units = 1
                state.weight_magnitude = unit_weight
                state.average_entry = entry_reference
                state.last_entry = entry_reference
                state.last_n = atr_t
                total_units += 1

            # Refresh stops for all still-open positions using information at t.
            for symbol in symbols:
                state = states[symbol]
                if state.direction == 0:
                    continue
                exit_channel = (
                    exit_low[symbol][t + 1] if state.direction > 0 else exit_high[symbol][t + 1]
                )
                state.active_stop = _stop_for_next(
                    state.direction,
                    state.last_entry,
                    state.last_n,
                    exit_channel,
                    config.stop_atr,
                )

        for symbol in symbols:
            state = states[symbol]
            weights[symbol][t] = state.direction * state.weight_magnitude
            unit_counts[symbol][t] = state.units
            if state.direction != 0:
                stops[symbol][t] = state.active_stop

    return weights, stops, unit_counts


def build_turtle_plan(
    ohlcv: Mapping[str, pd.DataFrame],
    config: Optional[TurtleConfig] = None,
) -> TurtlePlan:
    """Build causal Turtle target weights and stop prices.

    Signals are evaluated at each bar's close and executed by
    ``ContractBacktestEngine`` at the next open.  A breakout is confirmed by a
    close beyond the prior channel; unit additions are also close-confirmed.
    Stops and channel exits use the next bar's OHLC path.

    Each frame must have complete OHLC data once its history starts.  Leading
    all-NaN rows (a symbol listed later) are allowed; fill interior gaps before
    calling this function.
    """
    config = config or TurtleConfig()
    data, index, symbols = _prepare_ohlcv(ohlcv)
    indicator_frames: Dict[str, Dict[str, pd.Series]] = {}

    for symbol in symbols:
        frame = data[symbol]
        valid = frame["open"].notna().to_numpy()
        if not valid.any():
            raise ValueError(f"{symbol}: no OHLC data")
        first = int(np.argmax(valid))
        if not valid[first:].all():
            raise ValueError(
                f"{symbol}: missing OHLC after listing; fill or trim interior gaps first"
            )
        frame = frame.iloc[first:]
        atr = _wilder_atr(frame, config.atr_window)
        entry_high = frame["high"].rolling(config.entry_window).max().shift(1)
        entry_low = frame["low"].rolling(config.entry_window).min().shift(1)
        exit_high = frame["high"].rolling(config.exit_window).max().shift(1)
        exit_low = frame["low"].rolling(config.exit_window).min().shift(1)
        indicator_frames[symbol] = {
            "atr": atr.reindex(index),
            "entry_high": entry_high.reindex(index),
            "entry_low": entry_low.reindex(index),
            "exit_high": exit_high.reindex(index),
            "exit_low": exit_low.reindex(index),
        }

    weights, stops, unit_counts = _simulate_portfolio(
        data, index, symbols, config, indicator_frames
    )

    def _panel(key: str) -> pd.DataFrame:
        result = pd.DataFrame(
            {symbol: indicator_frames[symbol][key] for symbol in symbols}, index=index
        )
        result.columns = list(symbols)
        return result

    def _array_panel(values: Mapping[str, np.ndarray]) -> pd.DataFrame:
        return pd.DataFrame(values, index=index)

    return TurtlePlan(
        target_weights=_array_panel(weights),
        stop_prices=_array_panel(stops),
        atr=_panel("atr"),
        entry_high=_panel("entry_high"),
        entry_low=_panel("entry_low"),
        exit_high=_panel("exit_high"),
        exit_low=_panel("exit_low"),
        units=_array_panel(unit_counts),
        config=config,
    )


__all__ = ["TURTLE_DEFAULT_UNIVERSE", "TurtleConfig", "TurtlePlan", "build_turtle_plan"]
