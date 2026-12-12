"""Tests for composable trend-filter and volatility-target strategy overlays."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from strategies._base import PortfolioState, TradingStrategy
from strategies._helpers import forward_fill_position
from strategies.overlays import TrendFilterOverlay, VolatilityTargetOverlay


class ScriptedStrategy(TradingStrategy):
    """Strategy that returns a fixed signal list for deterministic overlay tests."""

    def __init__(self, signals):
        super().__init__("Scripted")
        self._signals = signals

    def generate_signals(self, df):
        df = df.copy()
        df["signal"] = self._signals
        return forward_fill_position(df)


def _make_df(closes, **columns):
    index = pd.date_range("2024-01-01", periods=len(closes), freq="h")
    data = {
        "open": closes,
        "high": closes,
        "low": closes,
        "close": closes,
        "volume": 1000,
    }
    data.update(columns)
    return pd.DataFrame(data, index=index)


def _state(cash, quantity, cost_basis=0.0):
    return PortfolioState(cash=cash, quantity=quantity, cost_basis=cost_basis, entry_count=1)


def test_trend_filter_masks_buys_below_regime():
    df = _make_df([100, 101, 102, 103, 104, 105], trend_3=[False, False, False, True, True, True])
    overlay = TrendFilterOverlay(ScriptedStrategy([0, 1, 0, 1, -1, 0]), window=3)

    result = overlay.generate_signals(df)

    assert result["signal"].tolist() == [0, 0, 0, 1, -1, 0]


def test_trend_filter_exits_are_never_blocked():
    df = _make_df([100, 99, 98, 97], trend_2=[True, True, True, True])
    overlay = TrendFilterOverlay(ScriptedStrategy([1, 0, -1, 0]), window=2)

    result = overlay.generate_signals(df)

    assert result["signal"].tolist() == [1, 0, -1, 0]


def test_trend_filter_requires_full_window_without_precomputed_column():
    df = _make_df([100, 101, 102, 103, 104, 105])
    overlay = TrendFilterOverlay(ScriptedStrategy([0, 1, 0, 0, 0, 1]), window=3)

    result = overlay.generate_signals(df)

    # Bar 1 has no completed 3-bar mean and bar 5 is above the rising mean.
    assert result.loc[result.index[1], "signal"] == 0
    assert result.loc[result.index[5], "signal"] == 1


def test_volatility_target_sizes_entry_from_target_weight():
    df = _make_df([100.0] * 6, vol_3=[0.20] * 6)
    overlay = VolatilityTargetOverlay(
        ScriptedStrategy([0, 1, 0, 0, 0, 0]),
        target_vol=0.20,
        lookback=3,
        vol_column="vol_3",
        max_weight=0.95,
    )
    overlay.generate_signals(df)

    order = overlay.generate_order(
        df.iloc[1], df.iloc[0], _state(cash=10_000, quantity=0), bar_index=1
    )

    assert order is not None
    assert order.signal == 1
    assert order.quantity == pytest.approx(95.0)


def test_volatility_target_trims_when_weight_exceeds_target_band():
    df = _make_df([100.0] * 6, vol_3=[0.20, 0.20, 0.20, 0.40, 0.40, 0.40])
    overlay = VolatilityTargetOverlay(
        ScriptedStrategy([0, 1, 0, 0, 0, 0]),
        target_vol=0.20,
        lookback=3,
        vol_column="vol_3",
        max_weight=0.95,
        rebalance_band=0.10,
    )
    overlay.generate_signals(df)

    order = overlay.generate_order(
        df.iloc[3], df.iloc[2], _state(cash=500, quantity=95, cost_basis=9_500), bar_index=3
    )

    assert order is not None
    assert order.signal == -1
    assert order.quantity == pytest.approx(45.0)


def test_volatility_target_does_not_trim_inside_band():
    df = _make_df([100.0] * 6, vol_3=[0.20] * 6)
    overlay = VolatilityTargetOverlay(
        ScriptedStrategy([0, 1, 0, 0, 0, 0]),
        target_vol=0.20,
        lookback=3,
        vol_column="vol_3",
        max_weight=0.95,
        rebalance_band=0.10,
    )
    overlay.generate_signals(df)

    order = overlay.generate_order(
        df.iloc[3], df.iloc[2], _state(cash=500, quantity=95, cost_basis=9_500), bar_index=3
    )

    assert order is None


def test_volatility_target_full_exit_has_no_quantity():
    df = _make_df([100.0] * 6, vol_3=[0.20] * 6)
    overlay = VolatilityTargetOverlay(
        ScriptedStrategy([0, 1, 0, 0, -1, 0]),
        target_vol=0.20,
        lookback=3,
        vol_column="vol_3",
    )
    overlay.generate_signals(df)

    order = overlay.generate_order(
        df.iloc[4], df.iloc[3], _state(cash=500, quantity=95, cost_basis=9_500), bar_index=4
    )

    assert order is not None
    assert order.signal == -1
    assert order.quantity is None


def test_volatility_target_skips_entry_during_warmup():
    df = _make_df([100.0] * 6, vol_3=[np.nan] * 6)
    overlay = VolatilityTargetOverlay(
        ScriptedStrategy([0, 1, 0, 0, 0, 0]),
        target_vol=0.20,
        lookback=3,
        vol_column="vol_3",
    )
    overlay.generate_signals(df)

    order = overlay.generate_order(
        df.iloc[1], df.iloc[0], _state(cash=10_000, quantity=0), bar_index=1
    )

    assert order is None


def test_overlay_names_describe_composition():
    base = ScriptedStrategy([0, 0, 0, 0, 0, 0])
    trend = TrendFilterOverlay(base, window=1500)
    vol = VolatilityTargetOverlay(trend, target_vol=0.20)

    assert trend.name == "Scripted+TrendFilter1500"
    assert vol.name == "Scripted+TrendFilter1500+VolTarget20%"
