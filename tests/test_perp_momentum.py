"""Tests for the multi-asset long/short perp Momentum research backtest."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from perp.momentum import PerpBacktestConfig, run_perp_momentum_backtest


def _prices(periods=500):
    index = pd.date_range("2024-01-01", periods=periods, freq="4h", tz="UTC")
    up = 100.0 * np.exp(np.linspace(0.0, 0.6, periods))
    down = 100.0 * np.exp(np.linspace(0.0, -0.6, periods))
    return {
        "AAAUSDT": pd.DataFrame({"close": up}, index=index),
        "BBBUSDT": pd.DataFrame({"close": down}, index=index),
    }


def _config(**overrides):
    base = dict(
        roc_period=4,
        momentum_period=3,
        threshold=0.002,
        trend_window=50,
        vol_lookback=30,
        target_vol=0.30,
        max_asset_weight=0.50,
        gross_leverage=1.0,
        fee_rate=0.0,
        slippage=0.0,
        mode="ts",
    )
    base.update(overrides)
    return PerpBacktestConfig(**base)


def test_time_series_goes_long_up_and_short_down():
    result = run_perp_momentum_backtest(_prices(), {}, _config())

    assert result.weights["AAAUSDT"].iloc[-1] > 0
    assert result.weights["BBBUSDT"].iloc[-1] < 0
    assert result.equity.iloc[-1] > result.config.initial_capital
    assert result.metrics["avg_gross_exposure"] > 0


def test_costs_and_funding_reduce_returns():
    prices = _prices()
    free = run_perp_momentum_backtest(prices, {}, _config())
    funding = {
        "AAAUSDT": pd.Series(0.001, index=prices["AAAUSDT"].index),
        "BBBUSDT": pd.Series(0.0, index=prices["BBBUSDT"].index),
    }
    costly = run_perp_momentum_backtest(prices, funding, _config(fee_rate=0.005, slippage=0.002))

    assert costly.equity.iloc[-1] < free.equity.iloc[-1]
    assert costly.metrics["fee_drag_pct"] > 0
    assert costly.metrics["funding_drag_pct"] > 0


def test_cross_sectional_selects_top_and_bottom():
    index = pd.date_range("2024-01-01", periods=500, freq="4h", tz="UTC")
    prices = {
        "A": pd.DataFrame({"close": 100 * np.exp(np.linspace(0, 0.8, 500))}, index=index),
        "B": pd.DataFrame({"close": 100 * np.exp(np.linspace(0, 0.3, 500))}, index=index),
        "C": pd.DataFrame({"close": 100 * np.exp(np.linspace(0, -0.3, 500))}, index=index),
        "D": pd.DataFrame({"close": 100 * np.exp(np.linspace(0, -0.8, 500))}, index=index),
    }
    config = _config(
        mode="xs",
        n_long=1,
        n_short=1,
        threshold=0.001,
        portfolio_target_vol=0.0,
        rebalance_every=1,
    )
    result = run_perp_momentum_backtest(prices, {}, config)

    assert result.weights["A"].iloc[-1] > 0
    assert result.weights["D"].iloc[-1] < 0
    assert abs(result.weights["B"].iloc[-1]) < 1e-9
    assert abs(result.weights["C"].iloc[-1]) < 1e-9


def test_metrics_are_finite():
    result = run_perp_momentum_backtest(_prices(), {}, _config())
    for key in ("total_return_pct", "sharpe_ratio", "max_drawdown_pct", "annual_vol_pct"):
        assert np.isfinite(result.metrics[key])


def test_portfolio_vol_target_respects_gross_cap():
    prices = _prices()
    config = _config(
        gross_leverage=0.5,
        portfolio_target_vol=0.50,
        target_vol=0.30,
        max_asset_weight=0.50,
    )
    result = run_perp_momentum_backtest(prices, {}, config)
    gross = result.weights.abs().sum(axis=1)
    assert gross.max() <= 0.5 + 1e-12


def test_metrics_for_period_matches_equity_slice():
    from perp.momentum import metrics_for_period

    result = run_perp_momentum_backtest(_prices(), {}, _config())
    start = result.equity.index[100]
    end = result.equity.index[-1]
    metrics = metrics_for_period(result, start, end)
    sliced = result.equity.loc[start:end]
    expected = (sliced.iloc[-1] / sliced.iloc[0] - 1.0) * 100.0
    assert metrics["total_return_pct"] == pytest.approx(expected)
    assert metrics["bars"] == len(sliced)


def test_trade_attribution_sums_to_asset_pnl():
    from perp.attribution import concentration_stats, extract_trades

    result = run_perp_momentum_backtest(_prices(), {}, _config())
    trades = extract_trades(result)

    assert not trades.empty
    expected = result.pnl_by_asset.sum().sum() * result.config.initial_capital
    assert trades["pnl_usdt"].sum() == pytest.approx(expected)
    stats = concentration_stats(trades)
    assert stats["trades"] == len(trades)
    assert np.isfinite(stats["top5_share_pct"])


def test_short_selection_ignores_ineligible_names():
    index = pd.date_range("2024-01-01", periods=500, freq="4h", tz="UTC")
    prices = {}
    for i in range(10):
        close = 100.0 * np.ones(500)
        if i == 0:
            close = 100.0 * np.exp(np.linspace(0.0, 0.8, 500))
        elif i == 9:
            close = 100.0 * np.exp(np.linspace(0.0, -0.8, 500))
        prices[f"A{i}"] = pd.DataFrame({"close": close}, index=index)
    config = PerpBacktestConfig(
        roc_period=4,
        momentum_period=3,
        threshold=0.002,
        trend_window=50,
        vol_lookback=30,
        mode="xs",
        n_long=1,
        n_short=1,
        target_vol=0.30,
        max_asset_weight=0.50,
        fee_rate=0.0,
        slippage=0.0,
    )
    result = run_perp_momentum_backtest(prices, {}, config)

    assert result.weights["A0"].iloc[-1] > 0
    assert result.weights["A9"].iloc[-1] < 0
