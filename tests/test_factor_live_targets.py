"""Tests for historical sleeve-target alignment."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from factor_live.targets import combine_internal_targets  # noqa: E402


def test_combined_targets_use_next_day_allocation():
    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    internal = {
        "A": pd.DataFrame({"X": [1.0, 1.0, 0.0]}, index=index),
        "B": pd.DataFrame({"Y": [1.0, 1.0, 1.0]}, index=index),
    }
    allocation = pd.DataFrame(
        {"A": [0.1, 0.2, 0.3], "B": [0.9, 0.8, 0.7]},
        index=index,
    )
    combined = combine_internal_targets(internal, allocation)
    assert combined.loc[index[0], "X"] == 0.2
    assert combined.loc[index[0], "Y"] == 0.8
    assert combined.loc[index[1], "X"] == 0.3
    assert combined.loc[index[1], "Y"] == 0.7
    assert combined.loc[index[2], "Y"] == 0.7


def test_combined_targets_do_not_forward_fill_missing_internal_weight():
    index = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    internal = {
        "A": pd.DataFrame({"X": [1.0, 0.0]}, index=index),
        "B": pd.DataFrame({"Y": [0.0, 1.0]}, index=index),
    }
    allocation = pd.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]}, index=index)
    combined = combine_internal_targets(internal, allocation)
    assert combined.loc[index[1], "Y"] == 0.5
    assert combined.loc[index[1], "X"] == 0.0
