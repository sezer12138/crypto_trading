"""Tests for rolling walk-forward window generation and summary math."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import walk_forward_perp_xs_rolling as wf


def test_generate_folds_is_contiguous():
    start = pd.Timestamp("2021-12-14", tz="UTC")
    end = pd.Timestamp("2026-12-13", tz="UTC")
    folds = wf.generate_folds(start, end, 2, 6, 6, 6)

    assert len(folds) == 5
    for fold in folds:
        assert fold["train_end"] == fold["train_start"] + pd.DateOffset(years=2)
        assert fold["validation_end"] == fold["train_end"] + pd.DateOffset(months=6)
        assert fold["test_end"] <= end
    for previous, current in zip(folds, folds[1:]):
        assert current["train_start"] == previous["train_start"] + pd.DateOffset(months=6)
        assert current["validation_end"] == previous["test_end"]


def test_summarize_matches_compound_return():
    index = pd.date_range("2024-01-01", periods=100, freq="4h", tz="UTC")
    returns = pd.Series(np.linspace(-0.002, 0.003, 100), index=index)
    weights = pd.DataFrame({"BTC": np.full(100, 0.1)}, index=index)
    costs = pd.Series(0.0001, index=index)
    funding = pd.Series(0.00001, index=index)

    metrics = wf.summarize(returns, weights, costs, funding)

    expected = ((1.0 + returns).prod() - 1.0) * 100.0
    assert metrics["total_return_pct"] == pytest.approx(expected)
    assert metrics["bars"] == 100
    assert np.isfinite(metrics["sharpe_ratio"])
