"""Tests for the Turtle Trading strategy plan and its contract-engine adapter."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp_backtest import (  # noqa: E402
    TURTLE_DEFAULT_UNIVERSE,
    ContractBacktestConfig,
    ContractBacktestEngine,
    ContractSpec,
    MarginMode,
    RebalancePolicy,
    TurtleConfig,
    build_turtle_plan,
)


def test_turtle_default_factor_universe_is_three_majors():
    assert TURTLE_DEFAULT_UNIVERSE == ("BTCUSDT", "ETHUSDT", "SOLUSDT")


def _index(periods: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", periods=periods, freq="D", tz="UTC")


def _flat_frame(periods: int = 36) -> pd.DataFrame:
    index = _index(periods)
    close = np.full(periods, 100.0)
    return pd.DataFrame(
        {
            "open": close.copy(),
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
        },
        index=index,
    )


def _long_breakout_frame() -> pd.DataFrame:
    """25 flat bars, then a close above the prior 20-day high."""
    frame = _flat_frame()
    frame.iloc[25] = [100.0, 110.0, 99.0, 110.0]  # open, high, low, close
    frame.iloc[26] = [110.0, 111.0, 109.0, 110.0]
    frame.iloc[27:] = [110.0, 111.0, 109.0, 110.0]
    return frame


def _short_breakout_frame() -> pd.DataFrame:
    frame = _flat_frame()
    frame.iloc[25] = [100.0, 100.0, 89.0, 90.0]
    frame.iloc[26] = [90.0, 91.0, 89.0, 90.0]
    frame.iloc[27:] = [90.0, 91.0, 89.0, 90.0]
    return frame


def test_turtle_n_and_long_breakout_entry_and_2n_stop():
    frame = _long_breakout_frame()
    plan = build_turtle_plan({"X": frame}, TurtleConfig.system1())

    # N is the 20-day Wilder-smoothed true range: 2.0 at the flat warmup,
    # then (19 * 2 + 11) / 20 = 2.45 on the breakout day.
    assert plan.atr.iloc[19, 0] == pytest.approx(2.0)
    assert plan.atr.iloc[25, 0] == pytest.approx(2.45)
    assert plan.entry_high.iloc[25, 0] == pytest.approx(101.0)
    assert plan.target_weights.iloc[24, 0] == pytest.approx(0.0)
    # One unit: 1% equity / N when entry reference is next open at 110.
    assert plan.target_weights.iloc[25, 0] == pytest.approx(0.01 * 110.0 / 2.45)
    assert plan.stop_prices.iloc[25, 0] == pytest.approx(110.0 - 2.0 * 2.45)
    assert plan.target_weights.iloc[26, 0] == pytest.approx(0.01 * 110.0 / 2.45)


def test_turtle_short_breakout_uses_symmetric_2n_stop_and_allow_short_switch():
    frame = _short_breakout_frame()
    plan = build_turtle_plan({"X": frame}, TurtleConfig.system1())

    assert plan.target_weights.iloc[25, 0] == pytest.approx(-0.01 * 90.0 / 2.45)
    assert plan.stop_prices.iloc[25, 0] == pytest.approx(90.0 + 2.0 * 2.45)
    assert plan.target_weights.iloc[26, 0] < 0.0

    long_only = build_turtle_plan({"X": frame}, TurtleConfig(allow_short=False))
    assert long_only.target_weights.abs().to_numpy().sum() == pytest.approx(0.0)


def test_turtle_adds_units_at_half_n_and_moves_stop_up():
    frame = _long_breakout_frame()
    frame.iloc[26] = [110.0, 116.0, 109.0, 115.0]
    frame.iloc[27] = [115.0, 121.0, 114.0, 120.0]
    frame.iloc[28:] = [120.0, 121.0, 119.0, 120.0]
    plan = build_turtle_plan({"X": frame}, TurtleConfig(max_units=4))

    first_weight = plan.target_weights.iloc[25, 0]
    second_weight = plan.target_weights.iloc[26, 0]
    assert second_weight > first_weight
    assert second_weight == pytest.approx(
        first_weight + 0.01 * frame.iloc[27]["open"] / plan.atr.iloc[26, 0]
    )
    assert plan.stop_prices.iloc[26, 0] > plan.stop_prices.iloc[25, 0]
    # A one-unit cap must not add to a winner.
    capped = build_turtle_plan({"X": frame}, TurtleConfig(max_units=1))
    assert capped.target_weights.iloc[26, 0] == pytest.approx(first_weight)


def test_turtle_intrabar_stop_exit_is_executed_by_contract_engine():
    frame = _long_breakout_frame()
    frame.iloc[26] = [110.0, 110.0, 104.0, 108.0]
    plan = build_turtle_plan({"X": frame}, TurtleConfig.system1())
    assert plan.target_weights.iloc[25, 0] > 0.0
    assert plan.target_weights.iloc[26, 0] == pytest.approx(0.0)
    assert np.isnan(plan.stop_prices.iloc[26, 0])

    engine_config = ContractBacktestConfig(
        initial_capital=10_000.0,
        fee_rate=0.0,
        slippage_rate=0.0,
        liquidation_fee_rate=0.0,
        rebalance_policy=RebalancePolicy.ON_CHANGE,
    )
    engine = ContractBacktestEngine(
        config=engine_config,
        default_spec=ContractSpec(
            leverage=3.0,
            maintenance_margin_rate=0.005,
            margin_mode=MarginMode.CROSS,
        ),
    )
    result = engine.run({"X": frame}, plan.target_weights, stop_prices=plan.stop_prices)

    assert list(result.fills["reason"]) == ["rebalance", "stop_loss"]
    assert result.fills.iloc[1]["timestamp"] == frame.index[26]
    assert result.fills.iloc[1]["reference_price"] == pytest.approx(105.1)
    assert result.positions.iloc[-1, 0] == pytest.approx(0.0)
    assert result.metrics["stop_exit_count"] == 1


def test_turtle_system2_uses_55_and_20_windows_without_filter():
    config = TurtleConfig.system2()
    assert (config.entry_window, config.exit_window) == (55, 20)
    assert config.skip_previous_winner is False
    frame = _flat_frame(80)
    frame.iloc[60] = [100.0, 110.0, 99.0, 110.0]
    frame.iloc[61:] = [110.0, 111.0, 109.0, 110.0]
    plan = build_turtle_plan({"X": frame}, config)
    assert plan.target_weights.iloc[59, 0] == pytest.approx(0.0)
    assert plan.target_weights.iloc[60, 0] > 0.0


def test_turtle_portfolio_unit_cap_is_shared_across_symbols_in_input_order():
    frame = _long_breakout_frame()
    limited = build_turtle_plan(
        {"A": frame.copy(), "B": frame.copy()},
        TurtleConfig(max_portfolio_units=1),
    )
    unlimited = build_turtle_plan(
        {"A": frame.copy(), "B": frame.copy()},
        TurtleConfig(max_portfolio_units=None),
    )

    assert limited.target_weights.loc[frame.index[25], "A"] > 0.0
    assert limited.target_weights["B"].abs().sum() == pytest.approx(0.0)
    assert limited.units.sum(axis=1).max() == pytest.approx(1.0)
    assert unlimited.target_weights["A"].abs().sum() > 0.0
    assert unlimited.target_weights["B"].abs().sum() > 0.0
    assert unlimited.units.sum(axis=1).max() == pytest.approx(2.0)


def test_turtle_rejects_invalid_config_and_interior_gaps():
    with pytest.raises(ValueError):
        TurtleConfig(entry_window=1)
    with pytest.raises(ValueError):
        TurtleConfig(risk_per_unit=0.0)
    with pytest.raises(ValueError):
        TurtleConfig(stop_atr=0.0)

    frame = _flat_frame()
    frame.iloc[22] = [np.nan] * 4
    with pytest.raises(ValueError, match="missing OHLC"):
        build_turtle_plan({"X": frame})
