"""Tests for monthly dynamic universe selection and masking."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from perp.momentum import PerpBacktestConfig, run_perp_momentum_backtest
from perp.universe import build_dynamic_universe, expand_universe_mask


def _synthetic_prices():
    index = pd.date_range("2024-01-01", periods=120, freq="1D", tz="UTC")
    prices = {}
    for symbol, volume in (("A", 100.0), ("B", 50.0), ("C", 1.0)):
        prices[symbol] = pd.DataFrame({"close": 100.0, "volume": volume}, index=index)
    prices["D"] = pd.DataFrame({"close": 100.0, "volume": 1000.0}, index=index[-10:])
    return prices


def test_dynamic_universe_ranks_by_volume_and_excludes_new_listing():
    mask = build_dynamic_universe(_synthetic_prices(), top_n=2, lookback_days=30)

    after_warmup = mask.loc[mask.index >= pd.Timestamp("2024-02-01", tz="UTC")]
    assert after_warmup["A"].all()
    assert after_warmup["B"].all()
    assert not after_warmup["C"].any()
    assert not after_warmup["D"].any()


def test_expand_mask_forward_fills_to_intraday():
    mask = build_dynamic_universe(_synthetic_prices(), top_n=2, lookback_days=30)
    index = pd.date_range("2024-02-01", periods=48, freq="1h", tz="UTC")
    expanded = expand_universe_mask(mask, index)

    assert expanded.shape == (48, 4)
    assert expanded["A"].all()
    assert not expanded["D"].any()


def test_universe_mask_zeroes_excluded_asset():
    index = pd.date_range("2024-01-01", periods=500, freq="4h", tz="UTC")
    up = 100.0 * np.exp(np.linspace(0.0, 0.6, 500))
    down = 100.0 * np.exp(np.linspace(0.0, -0.6, 500))
    prices = {
        "AAAUSDT": pd.DataFrame({"close": up}, index=index),
        "BBBUSDT": pd.DataFrame({"close": down}, index=index),
    }
    mask = pd.DataFrame({"AAAUSDT": True, "BBBUSDT": False}, index=index)
    config = PerpBacktestConfig(
        roc_period=4,
        momentum_period=3,
        threshold=0.002,
        trend_window=50,
        vol_lookback=30,
        mode="ts",
        fee_rate=0.0,
        slippage=0.0,
    )
    result = run_perp_momentum_backtest(prices, {}, config, universe_mask=mask)

    assert result.weights["BBBUSDT"].abs().sum() == 0.0
    assert result.weights["AAAUSDT"].abs().sum() > 0.0


def test_stability_buffer_and_min_hold():
    index = pd.date_range("2024-01-01", periods=120, freq="1D", tz="UTC")

    def frame(volume_by_month):
        volume = np.empty(len(index))
        for month, value in enumerate(volume_by_month, start=1):
            mask = index.month == month
            volume[mask] = value
        return pd.DataFrame({"close": 100.0, "volume": volume}, index=index)

    prices = {
        "A": frame([100, 80, 70, 60]),
        "B": frame([90, 100, 90, 80]),
        "C": frame([80, 90, 100, 100]),
        "D": frame([70, 70, 80, 90]),
    }
    mask = build_dynamic_universe(
        prices,
        top_n=1,
        lookback_days=30,
        min_history_days=30,
        entry_rank=1,
        exit_rank=2,
        min_hold_months=2,
    )
    feb = mask.loc[pd.Timestamp("2024-02-01", tz="UTC")]
    mar = mask.loc[pd.Timestamp("2024-03-01", tz="UTC")]
    apr = mask.loc[pd.Timestamp("2024-04-01", tz="UTC")]

    assert feb["A"]
    assert mar["A"]  # rank fell outside exit_rank, but min hold not reached
    assert not apr["A"]  # min hold completed and rank remains outside exit_rank
    assert apr["C"]  # new top-ranked name enters
