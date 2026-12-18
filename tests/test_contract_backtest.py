"""Tests for the margin-aware linear perpetual-futures backtest engine."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp_backtest import (  # noqa: E402
    ContractBacktestConfig,
    ContractBacktestEngine,
    ContractSpec,
    MarginMode,
    RebalancePolicy,
    isolated_liquidation_price,
    isolated_maintenance_margin,
    run_contract_backtest,
)


def _index(periods: int = 3) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", periods=periods, freq="h", tz="UTC")


def _frame(
    opens: list[float],
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    closes: list[float] | None = None,
    index: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    index = _index(len(opens)) if index is None else index
    highs = opens if highs is None else highs
    lows = opens if lows is None else lows
    closes = opens if closes is None else closes
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=index)


def _zero_cost_config(**overrides) -> ContractBacktestConfig:
    values = {
        "initial_capital": 1000.0,
        "fee_rate": 0.0,
        "slippage_rate": 0.0,
        "liquidation_fee_rate": 0.0,
    }
    values.update(overrides)
    return ContractBacktestConfig(**values)


def _isolated(leverage: float = 2.0, mmr: float = 0.005) -> ContractSpec:
    return ContractSpec(
        leverage=leverage,
        maintenance_margin_rate=mmr,
        margin_mode=MarginMode.ISOLATED,
    )


def _cross(leverage: float = 5.0, mmr: float = 0.005) -> ContractSpec:
    return ContractSpec(
        leverage=leverage,
        maintenance_margin_rate=mmr,
        margin_mode=MarginMode.CROSS,
    )


def test_long_round_trip_uses_next_open_and_charges_fees_and_slippage():
    index = _index(3)
    frame = _frame(
        opens=[100.0, 100.0, 110.0],
        highs=[100.0, 111.0, 111.0],
        lows=[100.0, 99.0, 109.0],
        closes=[100.0, 110.0, 110.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [1.0, 0.0, 0.0]}, index=index)
    config = ContractBacktestConfig(
        initial_capital=1000.0,
        fee_rate=0.001,
        slippage_rate=0.001,
    )

    result = run_contract_backtest({"BTC": frame}, weights, config=config)

    assert result.positions.loc[index[0], "BTC"] == pytest.approx(0.0)
    assert result.positions.loc[index[1], "BTC"] == pytest.approx(10.0)
    assert result.positions.loc[index[2], "BTC"] == pytest.approx(0.0)

    assert len(result.fills) == 2
    entry, exit_ = result.fills.iloc[0], result.fills.iloc[1]
    assert entry["timestamp"] == index[1]
    assert entry["side"] == "buy"
    assert entry["quantity"] == pytest.approx(10.0)
    assert entry["price"] == pytest.approx(100.1)
    assert exit_["timestamp"] == index[2]
    assert exit_["side"] == "sell"
    assert exit_["price"] == pytest.approx(109.89)

    assert result.equity.iloc[0] == pytest.approx(1000.0)
    assert result.equity.iloc[1] == pytest.approx(1097.999)
    assert result.equity.iloc[2] == pytest.approx(1095.8001)
    assert result.metrics["total_trading_fees"] == pytest.approx(2.0999)
    assert result.metrics["total_slippage_cost"] == pytest.approx(2.1)
    assert result.metrics["total_funding_cost"] == pytest.approx(0.0)
    assert result.metrics["liquidation_count"] == 0
    assert result.metrics["total_return_pct"] == pytest.approx(9.58001)


def test_short_position_profits_when_price_falls_and_receives_positive_funding():
    index = _index(3)
    frame = _frame(
        opens=[100.0, 100.0, 98.0],
        highs=[100.0, 101.0, 99.0],
        lows=[100.0, 98.0, 97.0],
        closes=[100.0, 98.0, 98.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [-1.0, 0.0, 0.0]}, index=index)
    funding = pd.DataFrame({"BTC": [0.0, 0.001, 0.0]}, index=index)

    result = run_contract_backtest(
        {"BTC": frame}, weights, funding=funding, config=_zero_cost_config()
    )

    assert result.positions.loc[index[1], "BTC"] == pytest.approx(-10.0)
    assert result.fills.iloc[0]["side"] == "sell"
    assert result.fills.iloc[0]["price"] == pytest.approx(100.0)
    # A short position receives positive funding: -10 * 98 * 0.001 = -0.98 cost.
    assert result.funding_cost.iloc[1] == pytest.approx(-0.98)
    assert result.funding_by_symbol.loc[index[1], "BTC"] == pytest.approx(-0.98)
    assert result.equity.iloc[1] == pytest.approx(1020.98)
    assert result.equity.iloc[2] == pytest.approx(1020.98)
    assert result.metrics["total_funding_cost"] == pytest.approx(-0.98)


def test_contract_spec_can_override_fee_and_slippage_per_symbol():
    index = _index(2)
    frame = _frame(opens=[100.0, 100.0], index=index)
    weights = pd.DataFrame({"BTC": [1.0, 0.0]}, index=index)
    config = ContractBacktestConfig(
        initial_capital=1000.0,
        fee_rate=0.001,
        slippage_rate=0.001,
    )
    spec = ContractSpec(
        leverage=2.0,
        maintenance_margin_rate=0.005,
        margin_mode=MarginMode.ISOLATED,
        fee_rate=0.002,
        slippage_rate=0.01,
    )

    result = run_contract_backtest({"BTC": frame}, weights, config=config, default_spec=spec)

    entry = result.fills.iloc[0]
    assert entry["price"] == pytest.approx(101.0)
    assert entry["trading_fee"] == pytest.approx(10.0 * 101.0 * 0.002)
    assert entry["slippage_cost"] == pytest.approx(10.0)


def test_long_position_pays_positive_funding():
    index = _index(3)
    frame = _frame(
        opens=[100.0, 100.0, 110.0],
        highs=[100.0, 110.0, 110.0],
        lows=[100.0, 99.0, 109.0],
        closes=[100.0, 110.0, 110.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [1.0, 0.0, 0.0]}, index=index)
    funding = pd.DataFrame({"BTC": [0.0, 0.001, 0.0]}, index=index)

    result = run_contract_backtest(
        {"BTC": frame}, weights, funding=funding, config=_zero_cost_config()
    )

    # 10 units marked at 110 pay 10 * 110 * 0.001 = 1.10 at the bar-1 close.
    assert result.funding_cost.iloc[1] == pytest.approx(1.10)
    assert result.equity.iloc[1] == pytest.approx(1098.9)
    assert result.equity.iloc[2] == pytest.approx(1098.9)


def test_intrabar_stop_fills_at_stop_and_blocks_same_direction_reentry():
    index = _index(6)
    frame = _frame(
        opens=[100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        highs=[100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        lows=[100.0, 94.0, 99.0, 99.0, 99.0, 99.0],
        closes=[100.0, 98.0, 100.0, 100.0, 100.0, 100.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [1.0, 1.0, 1.0, 0.0, 1.0, 1.0]}, index=index)

    result = run_contract_backtest(
        {"BTC": frame},
        weights,
        config=_zero_cost_config(stop_loss_pct=0.05),
    )

    assert len(result.fills) == 3
    assert list(result.fills["reason"]) == ["rebalance", "stop_loss", "rebalance"]
    assert result.fills.iloc[1]["timestamp"] == index[1]
    assert result.fills.iloc[1]["reference_price"] == pytest.approx(95.0)
    assert result.fills.iloc[1]["price"] == pytest.approx(95.0)
    assert result.fills.iloc[1]["realized_pnl"] == pytest.approx(-50.0)
    assert result.fills.iloc[2]["timestamp"] == index[5]
    assert result.fills.iloc[2]["quantity"] == pytest.approx(9.5)
    assert result.metrics["stop_exit_count"] == 1
    assert result.positions.loc[index[2], "BTC"] == pytest.approx(0.0)
    assert result.positions.loc[index[3], "BTC"] == pytest.approx(0.0)


@pytest.mark.parametrize("allow_reentry", [False, True])
def test_stop_reentry_policy(allow_reentry):
    index = _index(3)
    frame = _frame(
        opens=[100.0, 100.0, 100.0],
        highs=[100.0, 100.0, 100.0],
        lows=[100.0, 94.0, 99.0],
        closes=[100.0, 98.0, 100.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [1.0, 1.0, 1.0]}, index=index)
    config = _zero_cost_config(stop_loss_pct=0.05, allow_reentry_after_stop=allow_reentry)

    result = run_contract_backtest({"BTC": frame}, weights, config=config)

    if allow_reentry:
        assert list(result.fills["reason"]) == ["rebalance", "stop_loss", "rebalance"]
        assert result.positions.iloc[-1, 0] == pytest.approx(9.5)
    else:
        assert list(result.fills["reason"]) == ["rebalance", "stop_loss"]
        assert result.positions.iloc[-1, 0] == pytest.approx(0.0)


def test_gap_through_stop_fills_at_open_with_slippage():
    index = _index(3)
    frame = _frame(
        opens=[100.0, 100.0, 90.0],
        highs=[100.0, 101.0, 92.0],
        lows=[100.0, 99.0, 88.0],
        closes=[100.0, 100.0, 91.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [1.0, 1.0, 0.0]}, index=index)
    config = ContractBacktestConfig(
        initial_capital=1000.0,
        fee_rate=0.001,
        slippage_rate=0.001,
        stop_loss_pct=0.05,
    )

    result = run_contract_backtest({"BTC": frame}, weights, config=config)

    stop_fill = result.fills.iloc[1]
    assert stop_fill["reason"] == "stop_loss"
    assert stop_fill["timestamp"] == index[2]
    assert stop_fill["reference_price"] == pytest.approx(90.0)
    assert stop_fill["price"] == pytest.approx(90.0 * 0.999)
    assert stop_fill["price"] < 95.0
    assert result.positions.iloc[-1, 0] == pytest.approx(0.0)
    assert result.metrics["stop_exit_count"] == 1


def test_trailing_stop_ratchets_from_bar_extremes_for_next_bar():
    index = _index(4)
    frame = _frame(
        opens=[100.0, 100.0, 110.0, 105.0],
        highs=[100.0, 110.0, 115.0, 106.0],
        lows=[100.0, 100.0, 100.0, 103.0],
        closes=[100.0, 110.0, 105.0, 104.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [1.0, 1.0, 1.0, 0.0]}, index=index)

    result = run_contract_backtest(
        {"BTC": frame},
        weights,
        config=_zero_cost_config(trailing_stop_pct=0.10),
    )

    assert len(result.fills) == 2
    assert result.fills.iloc[1]["reason"] == "stop_loss"
    assert result.fills.iloc[1]["timestamp"] == index[3]
    # Highest high is 115, so the stop for the next bar is 115 * 0.90 = 103.5.
    assert result.fills.iloc[1]["reference_price"] == pytest.approx(103.5)
    assert result.fills.iloc[1]["price"] == pytest.approx(103.5)
    assert result.equity.iloc[-1] == pytest.approx(1035.0)


def test_explicit_stop_price_schedule_is_active_on_the_next_bar():
    index = _index(2)
    frame = _frame(
        opens=[100.0, 100.0],
        highs=[100.0, 100.0],
        lows=[100.0, 94.0],
        closes=[100.0, 98.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [1.0, 0.0]}, index=index)
    stops = pd.DataFrame({"BTC": [95.0, np.nan]}, index=index)

    result = run_contract_backtest(
        {"BTC": frame},
        weights,
        config=_zero_cost_config(),
        stop_prices=stops,
    )

    assert len(result.fills) == 2
    assert result.fills.iloc[1]["reason"] == "stop_loss"
    assert result.fills.iloc[1]["timestamp"] == index[1]
    assert result.fills.iloc[1]["reference_price"] == pytest.approx(95.0)
    assert result.positions.iloc[-1, 0] == pytest.approx(0.0)


def test_explicit_stops_cannot_be_combined_with_percentage_stop_config():
    index = _index(2)
    frame = _frame(opens=[100.0, 100.0], index=index)
    weights = pd.DataFrame({"BTC": [1.0, 0.0]}, index=index)
    stops = pd.DataFrame({"BTC": [95.0, np.nan]}, index=index)
    with pytest.raises(ValueError, match="stop_prices"):
        run_contract_backtest(
            {"BTC": frame},
            weights,
            config=_zero_cost_config(stop_loss_pct=0.05),
            stop_prices=stops,
        )


def test_rebalance_on_target_change_lets_constant_target_weights_drift():
    index = _index(4)
    frame = _frame(
        opens=[100.0, 100.0, 120.0, 120.0],
        highs=[100.0, 121.0, 121.0, 120.0],
        lows=[100.0, 99.0, 118.0, 119.0],
        closes=[100.0, 120.0, 120.0, 120.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [0.5, 0.5, 0.0, 0.0]}, index=index)

    always = run_contract_backtest({"BTC": frame}, weights, config=_zero_cost_config())
    on_change = run_contract_backtest(
        {"BTC": frame},
        weights,
        config=_zero_cost_config(rebalance_policy=RebalancePolicy.ON_CHANGE),
    )

    assert len(always.fills) == 3
    assert len(on_change.fills) == 2
    assert on_change.positions.iloc[2, 0] == pytest.approx(5.0)
    assert on_change.positions.iloc[3, 0] == pytest.approx(0.0)
    assert on_change.equity.iloc[-1] == pytest.approx(1100.0)
    assert always.equity.iloc[-1] == pytest.approx(1100.0)


def test_isolated_liquidation_price_formula():
    price = isolated_liquidation_price(10.0, 100.0, 500.0, 0.005)
    assert price == pytest.approx((10.0 * 100.0 - 500.0) / (10.0 * (1.0 - 0.005)))
    assert price == pytest.approx(50.2512562814)
    short_price = isolated_liquidation_price(-10.0, 100.0, 500.0, 0.005)
    assert short_price == pytest.approx((10.0 * 100.0 + 500.0) / (10.0 * 1.005))
    assert isolated_maintenance_margin(-10.0, 80.0, 0.005) == pytest.approx(4.0)


def test_isolated_liquidation_triggers_on_intrabar_low_and_releases_remainder():
    index = _index(2)
    frame = _frame(
        opens=[100.0, 100.0],
        highs=[100.0, 100.0],
        lows=[100.0, 49.0],
        closes=[100.0, 60.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [1.0, 0.0]}, index=index)

    result = run_contract_backtest(
        {"BTC": frame}, weights, config=_zero_cost_config(), default_spec=_isolated()
    )

    liquidation = result.liquidations
    assert len(liquidation) == 1
    assert liquidation.iloc[0]["reason"] == "liquidation"
    assert liquidation.iloc[0]["timestamp"] == index[1]
    expected_price = (10.0 * 100.0 - 500.0) / (10.0 * (1.0 - 0.005))
    assert liquidation.iloc[0]["price"] == pytest.approx(expected_price)
    assert liquidation.iloc[0]["reference_price"] == pytest.approx(expected_price)
    assert result.metrics["liquidation_count"] == 1
    assert result.positions.iloc[-1, 0] == pytest.approx(0.0)
    assert result.insurance_shortfall == pytest.approx(0.0)
    # Equity after liquidation is the initial wallet plus the remaining isolated margin.
    assert result.equity.iloc[-1] == pytest.approx(502.5125628141)


def test_isolated_gap_liquidation_fills_at_open_and_blocks_reentry():
    index = _index(3)
    frame = _frame(
        opens=[100.0, 100.0, 30.0],
        highs=[100.0, 100.0, 31.0],
        lows=[100.0, 100.0, 30.0],
        closes=[100.0, 100.0, 30.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [1.0, 1.0, 1.0]}, index=index)
    config = _zero_cost_config(slippage_rate=0.001)

    result = run_contract_backtest(
        {"BTC": frame},
        weights,
        config=config,
        default_spec=_isolated(),
    )

    liquidation = result.liquidations
    assert len(liquidation) == 1
    assert liquidation.iloc[0]["timestamp"] == index[2]
    assert liquidation.iloc[0]["reference_price"] == pytest.approx(30.0)
    assert liquidation.iloc[0]["price"] == pytest.approx(30.0 * 0.999)
    assert result.metrics["liquidation_count"] == 1
    assert result.positions.iloc[-1, 0] == pytest.approx(0.0)
    # The still-long target does not reopen the liquidated direction.
    assert len(result.fills) == 2


def test_liquidation_charges_trading_fee_liquidation_fee_and_slippage():
    index = _index(2)
    frame = _frame(
        opens=[100.0, 100.0],
        highs=[100.0, 100.0],
        lows=[100.0, 49.0],
        closes=[100.0, 60.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [1.0, 0.0]}, index=index)
    config = ContractBacktestConfig(
        initial_capital=1000.0,
        fee_rate=0.001,
        slippage_rate=0.001,
        liquidation_fee_rate=0.002,
    )

    result = run_contract_backtest({"BTC": frame}, weights, config=config, default_spec=_isolated())

    liquidation = result.liquidations.iloc[0]
    assert liquidation["liquidation_fee"] == pytest.approx(liquidation["notional"] * 0.002)
    assert liquidation["trading_fee"] == pytest.approx(liquidation["notional"] * 0.001)
    assert liquidation["slippage_cost"] > 0.0
    assert result.metrics["total_liquidation_fees"] > 0.0
    assert result.metrics["total_trading_fees"] > 0.0
    assert result.metrics["total_slippage_cost"] > 0.0
    assert result.metrics["liquidation_count"] == 1
    assert result.insurance_shortfall == pytest.approx(0.0)


def test_cross_liquidation_liquidates_all_cross_positions():
    index = _index(3)
    a = _frame(
        opens=[100.0, 100.0, 100.0],
        highs=[100.0, 100.0, 100.0],
        lows=[100.0, 100.0, 50.0],
        closes=[100.0, 100.0, 50.0],
        index=index,
    )
    b = _frame(
        opens=[100.0, 100.0, 100.0],
        highs=[100.0, 100.0, 100.0],
        lows=[100.0, 100.0, 100.0],
        closes=[100.0, 100.0, 100.0],
        index=index,
    )
    weights = pd.DataFrame({"A": [2.0, 2.0, 2.0], "B": [2.0, 2.0, 2.0]}, index=index)

    result = run_contract_backtest(
        {"A": a, "B": b},
        weights,
        config=_zero_cost_config(),
        default_spec=_cross(leverage=5.0),
    )

    assert list(result.positions.loc[index[1]]) == pytest.approx([20.0, 20.0])
    assert list(result.positions.loc[index[2]]) == pytest.approx([0.0, 0.0])
    assert set(result.liquidations["symbol"]) == {"A", "B"}
    assert result.metrics["liquidation_count"] == 2
    assert result.equity.iloc[-1] == pytest.approx(0.0)
    assert result.insurance_shortfall == pytest.approx(0.0)


def test_cross_margin_rejects_order_that_exceeds_initial_margin():
    index = _index(2)
    frame = _frame(opens=[100.0, 100.0], index=index)
    weights = pd.DataFrame({"BTC": [3.0, 3.0]}, index=index)

    result = run_contract_backtest(
        {"BTC": frame},
        weights,
        config=_zero_cost_config(),
        default_spec=_cross(leverage=2.0),
    )

    assert result.fills.empty
    assert len(result.rejections) == 1
    rejection = result.rejections.iloc[0]
    assert rejection["reason"] == "insufficient_margin"
    assert rejection["requested_quantity"] == pytest.approx(30.0)
    assert result.positions.iloc[-1, 0] == pytest.approx(0.0)
    assert result.equity.iloc[-1] == pytest.approx(1000.0)
    assert result.metrics["rejected_order_count"] == 1


def test_funding_at_close_can_trigger_liquidation():
    index = _index(2)
    frame = _frame(
        opens=[100.0, 100.0],
        highs=[101.0, 100.0],
        lows=[99.0, 100.0],
        closes=[100.0, 100.0],
        index=index,
    )
    weights = pd.DataFrame({"BTC": [1.0, 0.0]}, index=index)
    funding = pd.DataFrame({"BTC": [0.0, 0.5]}, index=index)

    result = run_contract_backtest(
        {"BTC": frame},
        weights,
        funding=funding,
        config=_zero_cost_config(),
        default_spec=_isolated(),
    )

    assert result.funding_cost.iloc[1] == pytest.approx(500.0)
    assert result.equity.iloc[-1] == pytest.approx(500.0)
    assert result.metrics["liquidation_count"] == 1
    assert result.fills.iloc[-1]["reason"] == "liquidation"
    assert result.positions.iloc[-1, 0] == pytest.approx(0.0)


def test_isolated_and_cross_positions_keep_separate_margin_buckets():
    index = _index(3)
    a = _frame(
        opens=[100.0, 100.0, 100.0],
        highs=[100.0, 100.0, 100.0],
        lows=[100.0, 100.0, 100.0],
        closes=[100.0, 100.0, 100.0],
        index=index,
    )
    b = _frame(
        opens=[100.0, 100.0, 100.0],
        highs=[100.0, 100.0, 100.0],
        lows=[100.0, 100.0, 40.0],
        closes=[100.0, 100.0, 40.0],
        index=index,
    )
    weights = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]}, index=index)
    engine = ContractBacktestEngine(
        config=_zero_cost_config(),
        default_spec=_cross(leverage=2.0),
        specs={"B": _isolated(leverage=2.0)},
    )

    result = engine.run({"A": a, "B": b}, weights)

    assert result.positions.loc[index[1], "A"] == pytest.approx(5.0)
    assert result.positions.loc[index[1], "B"] == pytest.approx(5.0)
    # B is liquidated; the cross-margin A position survives.
    assert set(result.liquidations["symbol"]) == {"B"}
    assert result.positions.loc[index[2], "A"] == pytest.approx(5.0)
    assert result.positions.loc[index[2], "B"] == pytest.approx(0.0)
    assert result.metrics["liquidation_count"] == 1
    assert result.equity.iloc[-1] < 1000.0


def test_flat_target_has_no_fills_and_no_costs():
    index = _index(3)
    frame = _frame(opens=[100.0, 101.0, 102.0], index=index)
    weights = pd.DataFrame({"BTC": [0.0, 0.0, 0.0]}, index=index)

    result = run_contract_backtest({"BTC": frame}, weights, config=_zero_cost_config())

    assert result.fills.empty
    assert result.equity.eq(1000.0).all()
    assert result.metrics["total_trading_fees"] == 0.0
    assert result.metrics["total_funding_cost"] == 0.0


def test_invalid_specs_and_inputs_are_rejected():
    with pytest.raises(ValueError):
        ContractSpec(leverage=0.5)
    with pytest.raises(ValueError):
        ContractSpec(leverage=10.0, maintenance_margin_rate=0.2)
    with pytest.raises(ValueError):
        ContractBacktestConfig(fee_rate=-0.1)
    with pytest.raises(ValueError):
        ContractBacktestConfig(stop_loss_pct=1.0)

    index = _index(2)
    bad_ohlc = pd.DataFrame(
        {
            "open": [100.0, 100.0],
            "high": [99.0, 100.0],
            "low": [90.0, 99.0],
            "close": [100.0, 100.0],
        },
        index=index,
    )
    weights = pd.DataFrame({"BTC": [0.0, 0.0]}, index=index)
    with pytest.raises(ValueError, match="high"):
        run_contract_backtest({"BTC": bad_ohlc}, weights, config=_zero_cost_config())


def test_input_frames_are_aligned_on_union_index_and_missing_bars_are_checked():
    index = _index(4)
    btc = _frame(opens=[100.0, 100.0, 100.0, 100.0], index=index)
    # ETH starts one bar later; its target is zero before it has data.
    eth = _frame(opens=[200.0, 200.0, 200.0], index=index[1:])
    weights = pd.DataFrame({"BTC": [0.0, 0.5, 0.5, 0.0], "ETH": [0.0, 0.5, 0.5, 0.0]}, index=index)

    result = run_contract_backtest({"BTC": btc, "ETH": eth}, weights, config=_zero_cost_config())

    assert len(result.positions) == 4
    assert result.positions["ETH"].iloc[0] == pytest.approx(0.0)
    assert result.positions["ETH"].iloc[1] == pytest.approx(0.0)
    assert result.positions["ETH"].iloc[2] > 0.0
    assert result.positions["ETH"].iloc[3] > 0.0

    eth_later = _frame(opens=[200.0, 200.0], index=index[2:])
    invalid_weights = pd.DataFrame({"ETH": [0.5, 0.0, 0.0, 0.0]}, index=index)
    with pytest.raises(ValueError, match="no OHLC"):
        run_contract_backtest(
            {"BTC": btc, "ETH": eth_later}, invalid_weights, config=_zero_cost_config()
        )


def test_zero_weight_with_missing_data_does_not_create_nan_positions():
    index = _index(4)
    btc = _frame(opens=[100.0, 100.0, 100.0, 100.0], index=index)
    eth = _frame(opens=[200.0, 200.0], index=index[2:])
    weights = pd.DataFrame({"BTC": [0.5, 0.5, 0.5, 0.0], "ETH": [0.0, 0.0, 0.0, 0.0]}, index=index)

    result = run_contract_backtest({"BTC": btc, "ETH": eth}, weights, config=_zero_cost_config())

    assert result.positions.notna().all().all()
    assert result.positions["ETH"].abs().sum() == pytest.approx(0.0)
    assert result.equity.notna().all()
    assert list(result.fills["symbol"].unique()) == ["BTC"]


def test_funding_is_finite_and_configurable_with_dataframe_input():
    index = _index(2)
    frame = _frame(opens=[100.0, 100.0], index=index)
    weights = pd.DataFrame({"BTC": [0.0, 0.0]}, index=index)
    funding = pd.DataFrame({"BTC": [0.0001, np.nan]}, index=index)
    result = run_contract_backtest(
        {"BTC": frame}, weights, funding=funding, config=_zero_cost_config()
    )
    assert result.funding_cost.sum() == pytest.approx(0.0)


def test_contract_engine_is_exported_from_the_perp_package():
    from perp import ContractBacktestEngine as PerpContractBacktestEngine

    assert PerpContractBacktestEngine is ContractBacktestEngine
