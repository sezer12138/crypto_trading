"""Tests for netting/min-notional USD-M order planning."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from factor_live.orders import plan_rebalance, truncate_quantity  # noqa: E402
from live.models import Instrument  # noqa: E402


def _inst(symbol: str, min_notional: float = 5.0) -> Instrument:
    return Instrument(symbol, symbol[:-4], "USDT", 0.01, 0.01, min_notional)


def test_truncate_quantity_rounds_toward_zero() -> None:
    assert truncate_quantity(1.239, 0.01) == pytest.approx(1.23)
    assert truncate_quantity(-1.239, 0.01) == pytest.approx(-1.23)


def test_plan_rebalance_nets_once_per_symbol_and_closes_positions() -> None:
    plan = plan_rebalance(
        {"BTCUSDT": 0.20, "ETHUSDT": -0.10},
        equity=10_000,
        marks={"BTCUSDT": 100.0, "ETHUSDT": 50.0, "SOLUSDT": 10.0},
        instruments={
            "BTCUSDT": _inst("BTCUSDT"),
            "ETHUSDT": _inst("ETHUSDT"),
            "SOLUSDT": _inst("SOLUSDT"),
        },
        current_positions={"BTCUSDT": 5.0, "ETHUSDT": 0.0, "SOLUSDT": 2.0},
        max_gross_leverage=4.0,
    )
    by_symbol = {order.symbol: order for order in plan.orders}
    assert len(by_symbol) == len(plan.orders)
    assert by_symbol["BTCUSDT"].side == "BUY"
    assert by_symbol["BTCUSDT"].target_qty == pytest.approx(20.0)
    assert by_symbol["ETHUSDT"].side == "SELL"
    assert by_symbol["SOLUSDT"].quantity == pytest.approx(2.0)


def test_min_notional_is_skipped_not_renormalised() -> None:
    plan = plan_rebalance(
        {"BTCUSDT": 0.001, "ETHUSDT": 0.2},
        equity=10_000,
        marks={"BTCUSDT": 100.0, "ETHUSDT": 50.0},
        instruments={"BTCUSDT": _inst("BTCUSDT", 50.0), "ETHUSDT": _inst("ETHUSDT", 5.0)},
    )
    assert [order.symbol for order in plan.orders] == ["ETHUSDT"]
    assert plan.skipped[0]["symbol"] == "BTCUSDT"
    assert plan.skipped[0]["reason"] == "below_min_notional"
    assert plan.target_gross == pytest.approx(0.201)


def test_max_gross_scales_all_targets_uniformly() -> None:
    plan = plan_rebalance(
        {"BTCUSDT": 0.3, "ETHUSDT": -0.3},
        equity=10_000,
        marks={"BTCUSDT": 100.0, "ETHUSDT": 50.0},
        instruments={"BTCUSDT": _inst("BTCUSDT"), "ETHUSDT": _inst("ETHUSDT")},
        max_gross_leverage=0.3,
    )
    assert plan.risk_scale == pytest.approx(0.5)
    assert plan.target_gross == pytest.approx(0.3)


def test_missing_mark_fails_the_symbol_closed() -> None:
    plan = plan_rebalance(
        {"BTCUSDT": 0.1},
        equity=10_000,
        marks={},
        instruments={"BTCUSDT": _inst("BTCUSDT")},
    )
    assert plan.orders == []
    assert plan.skipped[0]["reason"] == "missing_mark_price"


def test_symbol_targets_are_aggregated_and_omit_spot_carry() -> None:
    from factor_live.shadow import DEFAULT_RESULTS_DIR, load_default_config, ordered_base_weights
    from factor_live.targets import expand_symbol_targets

    returns_path = DEFAULT_RESULTS_DIR / "factor_portfolio_optimized_13_returns.csv"
    assert returns_path.exists(), "13-factor returns evidence is required"
    last_date = pd.read_csv(returns_path, index_col=0, parse_dates=True).index.max()
    base = ordered_base_weights(load_default_config()) * 1.5
    plan = expand_symbol_targets(
        base,
        last_date,
        include_spot_carry=False,
        include_momentum=False,
        include_event=False,
    )
    weights = plan["futures_weights"]
    assert weights.index.is_unique
    assert "SPOTBTC" not in weights.index and "SPOTETH" not in weights.index
    assert plan["diagnostics"]["futures_gross"] > 0
    assert "spot_perp_carry" in plan["skipped"]

    full = expand_symbol_targets(
        base,
        last_date,
        include_spot_carry=True,
        include_momentum=False,
        include_event=False,
    )
    assert set(full["spot_weights"].index) == {"BTCUSDT", "ETHUSDT"}
    assert full["spot_weights"].abs().sum() > 0
