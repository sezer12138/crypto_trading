"""Input validation tests for the main BacktestEngine."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backtest import BacktestEngine  # noqa: E402
from hf.backtest import CostConfig, run_portfolio  # noqa: E402
from perp.momentum import PerpBacktestConfig  # noqa: E402


class IdentityStrategy:
    name = "Identity"

    def generate_signals(self, df):
        return df


def _make_df(prices=(100.0, 100.0, 100.0), signals=(1, 0, 0)):
    index = pd.date_range("2024-01-01", periods=len(prices), freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": [1000.0] * len(prices),
            "signal": signals,
        },
        index=index,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial_capital": 0.0},
        {"initial_capital": -100.0},
        {"commission_rate": -0.001},
        {"commission_rate": 1.0},
        {"slippage": -0.001},
        {"slippage": 1.0},
        {"position_size": 0.0},
        {"position_size": 1.01},
        {"min_holding_bars": -1},
        {"max_trades_per_day": -1},
        {"stop_loss_pct": 0.0},
        {"stop_loss_pct": 1.1},
        {"max_drawdown_pct": 0.0},
        {"max_drawdown_pct": 1.1},
        {"atr_stop_loss_multiplier": 0.0},
        {"atr_trailing_multiplier": 0.0},
        {"max_consecutive_losses": 0},
        {"consecutive_loss_cooldown": -1},
        {"breaker_cooldown_bars": -1},
        {"max_holding_bars": -1},
    ],
)
def test_invalid_engine_parameters_are_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        BacktestEngine(**kwargs)


def test_input_index_must_be_datetime_and_sorted_and_unique() -> None:
    df = _make_df()
    bad_index = df.copy()
    bad_index.index = pd.RangeIndex(len(bad_index))
    with pytest.raises(ValueError, match="DatetimeIndex"):
        BacktestEngine().run_backtest(bad_index, IdentityStrategy())

    unsorted = df.iloc[::-1].copy()
    with pytest.raises(ValueError, match="ascending"):
        BacktestEngine().run_backtest(unsorted, IdentityStrategy())

    duplicate_index = df.copy()
    duplicate_index.index = pd.DatetimeIndex([df.index[0], df.index[0], df.index[1]])
    with pytest.raises(ValueError, match="duplicate"):
        BacktestEngine().run_backtest(duplicate_index, IdentityStrategy())


def test_invalid_high_low_prices_are_rejected() -> None:
    negative_low = _make_df()
    negative_low["low"] = [-1.0, 100.0, 100.0]
    with pytest.raises(ValueError, match="low prices"):
        BacktestEngine().run_backtest(negative_low, IdentityStrategy())

    inverted = _make_df()
    inverted["high"] = [90.0, 100.0, 100.0]
    inverted["low"] = [100.0, 100.0, 100.0]
    with pytest.raises(ValueError, match="high prices"):
        BacktestEngine().run_backtest(inverted, IdentityStrategy())


def test_missing_signal_values_are_rejected() -> None:
    df = _make_df()
    df.loc[df.index[0], "signal"] = None
    with pytest.raises(ValueError, match="signal"):
        BacktestEngine().run_backtest(df, IdentityStrategy())


def test_hf_cost_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="fee_rate"):
        CostConfig(fee_rate=-0.001, slippage=0.0)
    with pytest.raises(ValueError, match="slippage"):
        CostConfig(fee_rate=0.0, slippage=1.0)


def test_hf_portfolio_rejects_invalid_data_and_capital() -> None:
    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    closes = pd.DataFrame({"A": [100.0, 101.0, 102.0]}, index=index)
    weights = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=index)
    with pytest.raises(ValueError, match="initial_capital"):
        run_portfolio(closes, weights, initial_capital=0.0)

    duplicate = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC").append(
        pd.date_range("2024-01-01", periods=1, freq="D", tz="UTC")
    )
    bad_closes = pd.DataFrame({"A": [100.0, 101.0, 102.0]}, index=duplicate)
    bad_weights = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=duplicate)
    with pytest.raises(ValueError, match="duplicate"):
        run_portfolio(bad_closes, bad_weights)


def test_perp_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="initial_capital"):
        PerpBacktestConfig(initial_capital=0.0).validate()
    with pytest.raises(ValueError, match="trend_window"):
        PerpBacktestConfig(trend_window=0).validate()
    with pytest.raises(ValueError, match="vol_lookback"):
        PerpBacktestConfig(vol_lookback=0).validate()
    with pytest.raises(ValueError, match="portfolio_target_vol"):
        PerpBacktestConfig(portfolio_target_vol=-0.1).validate()
