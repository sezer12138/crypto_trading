"""Tests for the independent short sleeve."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from perp.short_sleeve import ShortSleeveConfig, run_short_sleeve


def _frame(close):
    index = pd.date_range("2024-01-01", periods=len(close), freq="4h", tz="UTC")
    return pd.DataFrame({"close": close, "high": close}, index=index)


def test_short_sleeve_enters_downtrend_and_uses_stop():
    index = pd.date_range("2024-01-01", periods=700, freq="4h", tz="UTC")
    down = 100.0 * np.exp(np.linspace(0.0, -0.7, 700))
    up = 100.0 * np.exp(np.linspace(0.0, 0.7, 700))
    # Force a large adverse jump to exercise the stop.
    down[600:] = down[599] * 1.20
    prices = {"AAAUSDT": _frame(down), "BBBUSDT": _frame(up)}
    closes = pd.concat({s: f["close"] for s, f in prices.items()}, axis=1)
    mask = pd.DataFrame(True, index=closes.index, columns=closes.columns)
    config = ShortSleeveConfig(
        threshold=0.002,
        stop_loss_pct=0.05,
        max_hold_bars=42,
        use_regime=False,
        short_gross=0.25,
        n_short=1,
        fee_rate=0.0,
        slippage=0.0,
    )
    result = run_short_sleeve(prices, {}, mask, config)

    assert not result.trades.empty
    assert result.trades["symbol"].eq("AAAUSDT").any()
    assert (result.trades["reason"] == "stop").any()
    assert np.isfinite(result.metrics["annual_return_pct"])
