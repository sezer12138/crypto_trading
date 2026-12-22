"""Tests for the carry-anchored VWAP-dip event strategy helpers."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.event_carry import (  # noqa: E402
    _combine_returns,
    build_event_weights,
    make_walk_forward_folds,
    trend_mask,
    validation_window,
    vwap_deviation,
)


def test_vwap_deviation_is_causal():
    index = pd.date_range("2024-01-01", periods=30, freq="1h", tz="UTC")
    closes = pd.DataFrame({"A": 100.0 + np.arange(30)}, index=index)
    volumes = pd.DataFrame({"A": 1.0}, index=index)
    dev = vwap_deviation(closes, volumes, 4)
    changed = closes.copy()
    changed.iloc[20:] = 500.0
    dev_changed = vwap_deviation(changed, volumes, 4)
    # Values up to the change must be identical.
    pd.testing.assert_series_equal(dev["A"].iloc[:20], dev_changed["A"].iloc[:20])


def test_build_event_weights_entry_delay_and_cap():
    index = pd.date_range("2024-01-01", periods=20, freq="1h", tz="UTC")
    dev = pd.DataFrame({"A": 0.0, "B": 0.0}, index=index)
    dev.iloc[5] = [-0.05, -0.05]
    dev.iloc[6] = [-0.05, -0.05]
    weights, raw = build_event_weights(dev, threshold=0.03, hold=3, max_weight=0.4)
    # The crossing event fires at bar 5 (not bar 6, where the condition persists).
    assert raw.loc[index[5], "A"] == 1.0
    assert raw.loc[index[6], "A"] == 0.0
    # Weight at bar 5 applies to bar 6 return; active for hold=3 bars (5,6,7).
    assert weights.loc[index[4], "A"] == 0.0
    assert weights.loc[index[5], "A"] == pytest.approx(0.4)
    assert weights.loc[index[7], "A"] == pytest.approx(0.4)
    assert weights.loc[index[8], "A"] == 0.0

    delayed, raw_delayed = build_event_weights(
        dev, threshold=0.03, hold=3, max_weight=0.4, entry_delay=1
    )
    assert raw_delayed.loc[index[6], "A"] == 1.0
    assert delayed.loc[index[5], "A"] == 0.0
    assert delayed.loc[index[6], "A"] == pytest.approx(0.4)


def test_build_event_weights_trend_mask_blocks_entries():
    index = pd.date_range("2024-01-01", periods=20, freq="1h", tz="UTC")
    dev = pd.DataFrame({"A": 0.0, "B": 0.0}, index=index)
    dev.iloc[5] = [-0.05, -0.05]
    mask = pd.Series(False, index=index)
    weights, raw = build_event_weights(dev, threshold=0.03, hold=3, max_weight=0.4, mask=mask)
    assert raw.sum().sum() == 0.0
    assert weights.sum().sum() == 0.0


def test_trend_mask_uses_only_past_data():
    index = pd.date_range("2024-01-01", periods=2600, freq="1h", tz="UTC")
    btc = pd.Series(np.linspace(100.0, 200.0, len(index)), index=index)
    mask = trend_mask(btc, "ema2400")
    changed = btc.copy()
    changed.iloc[2000:] = 1.0
    mask_changed = trend_mask(changed, "ema2400")
    pd.testing.assert_series_equal(mask.iloc[:2000], mask_changed.iloc[:2000])


def test_walk_forward_folds_are_contiguous_and_ordered():
    index = pd.date_range("2019-01-01", "2027-01-01", freq="1h", tz="UTC")
    folds = make_walk_forward_folds(index, train_months=12, val_months=6, test_months=6)
    assert len(folds) > 3
    previous_test_end = None
    for val_start, test_start, test_end in folds:
        assert val_start < test_start < test_end
        assert 180 <= (test_start - val_start).days <= 185  # ~6 months
        if previous_test_end is not None:
            assert test_start == previous_test_end
        previous_test_end = test_end


def test_validation_window_excludes_first_test_bar():
    index = pd.date_range("2024-01-01", periods=8, freq="D", tz="UTC")
    returns = pd.Series(np.arange(8.0), index=index)
    window = validation_window(returns, index[0], index[5])
    assert list(window.index) == list(index[:5])
    assert index[5] not in window.index


def test_combine_returns_requires_unit_weights_and_blends():
    index = pd.date_range("2024-01-01", periods=20, freq="D", tz="UTC")
    carry = pd.Series(0.001, index=index)
    event = pd.Series(0.0, index=index)
    frame = _combine_returns(carry, event, 0.7, 0.3)
    assert frame["combined"].iloc[0] == pytest.approx(0.0007)
    with pytest.raises(ValueError):
        _combine_returns(carry, event, 0.7, 0.4)
