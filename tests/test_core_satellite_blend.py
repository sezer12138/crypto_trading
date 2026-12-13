"""Tests for the core/satellite blend math and allocation search."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import blend_core_satellite as blend


def test_blend_returns_uses_satellite_weight():
    index = pd.date_range("2024-01-01", periods=50, freq="1D", tz="UTC")
    core = pd.Series(np.linspace(-0.01, 0.02, 50), index=index)
    satellite = pd.Series(np.linspace(0.01, -0.005, 50), index=index)

    blended = blend.blend_returns(core, satellite, 0.6)

    expected = 0.4 * core + 0.6 * satellite
    pd.testing.assert_series_equal(blended, expected)


def test_metrics_and_search_are_consistent():
    index = pd.date_range("2024-01-01", periods=200, freq="1D", tz="UTC")
    core = pd.Series(np.sin(np.arange(200) / 9.0) * 0.01, index=index)
    satellite = pd.Series(np.cos(np.arange(200) / 11.0) * 0.005, index=index)

    table = blend.search(core, satellite, 0.1)

    assert table["satellite_weight"].iloc[0] == pytest.approx(0.0)
    assert table["satellite_weight"].iloc[-1] == pytest.approx(1.0)
    assert len(table) == 11
    assert np.isfinite(table["sharpe_ratio"]).all()
    assert (table["annual_vol_pct"] > 0).all()
