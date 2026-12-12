"""Tests for ATR trailing stops and maximum holding-period exits."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from backtest import BacktestEngine, FORCED_SELL_SIGNAL


class IdentityStrategy:
    """Strategy that passes through a precomputed signal column."""

    def __init__(self):
        self.name = "IdentityStrategy"

    def generate_signals(self, df):
        return df


def _frame(prices, signals, atr=2.0):
    index = pd.date_range("2024-01-01", periods=len(prices), freq="h")
    return pd.DataFrame(
        {
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": 1000,
            "atr": [atr] * len(prices),
            "signal": signals,
        },
        index=index,
    )


def test_atr_trailing_stop_ratchets_and_exits_on_reversal():
    prices = [100.0] * 3 + [100.0 + 2.0 * (i - 3) for i in range(3, 19)] + [128.0, 126.0, 124.0]
    signals = [0] * len(prices)
    signals[2] = 1
    df = _frame(prices, signals)

    engine = BacktestEngine(
        initial_capital=10_000,
        min_holding_bars=0,
        drawdown_breaker_enabled=False,
        loss_cooldown_enabled=False,
        use_atr_trailing_stop=True,
        atr_trailing_multiplier=3.0,
    )
    result = engine.run_backtest(df, IdentityStrategy(), coin="TEST")

    sells = [trade for trade in result.trades if trade.action == "sell"]
    assert len(sells) == 1
    assert sells[0].strategy_signal == FORCED_SELL_SIGNAL
    assert sells[0].timestamp == df.index[21]
    # Peak close 130 minus 3 x ATR(2) = 124; slippage moves the fill slightly lower.
    assert sells[0].price == pytest.approx(124.0 * (1 - engine.slippage), rel=1e-6)


def test_atr_trailing_stop_does_not_exit_on_early_noise():
    prices = [100.0, 100.0, 100.0, 101.0, 99.0, 102.0, 103.0]
    signals = [0, 0, 1, 0, 0, 0, 0]
    df = _frame(prices, signals)

    engine = BacktestEngine(
        initial_capital=10_000,
        min_holding_bars=0,
        drawdown_breaker_enabled=False,
        loss_cooldown_enabled=False,
        use_atr_trailing_stop=True,
        atr_trailing_multiplier=3.0,
    )
    result = engine.run_backtest(df, IdentityStrategy(), coin="TEST")

    sells = [trade for trade in result.trades if trade.action == "sell"]
    # Only the end-of-data liquidation closes the position; the trailing stop is not hit.
    assert len(sells) == 1
    assert sells[0].timestamp == df.index[-1]


def test_max_holding_bars_forces_exit_at_next_open():
    prices = [100.0] * 20
    signals = [0] * 20
    signals[2] = 1
    df = _frame(prices, signals)

    engine = BacktestEngine(
        initial_capital=10_000,
        min_holding_bars=100,
        max_trades_per_day=100,
        drawdown_breaker_enabled=False,
        loss_cooldown_enabled=False,
        max_holding_bars=5,
    )
    result = engine.run_backtest(df, IdentityStrategy(), coin="TEST")

    sells = [trade for trade in result.trades if trade.action == "sell"]
    assert len(sells) == 1
    assert sells[0].timestamp == df.index[8]  # entry at bar 3 + 5 bars
    assert sells[0].strategy_signal == FORCED_SELL_SIGNAL
    assert engine.position == 0


def test_trailing_and_time_stops_are_opt_in():
    engine = BacktestEngine()

    assert engine.use_atr_trailing_stop is False
    assert engine.max_holding_bars == 0
    assert engine.atr_trailing_multiplier == 3.0


def test_invalid_trailing_configuration_is_rejected():
    with pytest.raises(ValueError):
        BacktestEngine(atr_trailing_multiplier=0)
    with pytest.raises(ValueError):
        BacktestEngine(max_holding_bars=-1)
