"""Tests for shared performance metrics used by every backtest engine."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backtest import BacktestResult  # noqa: E402
from metrics import (  # noqa: E402
    infer_periods_per_year,
    max_drawdown_from_equity,
    performance_metrics,
    periodic_risk_free_rate,
    sharpe_ratio,
)


def test_infer_periods_per_year() -> None:
    hourly = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
    daily = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    assert infer_periods_per_year(hourly) == pytest.approx(365.0 * 24.0)
    assert infer_periods_per_year(daily) == pytest.approx(365.0)
    assert infer_periods_per_year(pd.DatetimeIndex([])) == 0.0


def test_performance_metrics_matches_standard_definitions() -> None:
    returns = pd.Series(
        [0.01, -0.02, 0.03, -0.01],
        index=pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC"),
    )
    result = performance_metrics(returns, periods_per_year=365.0, risk_free_rate=0.0)
    equity = (1.0 + returns).cumprod()
    total = equity.iloc[-1] - 1.0
    cagr = (1.0 + total) ** (365.0 / len(returns)) - 1.0
    vol = returns.std() * math.sqrt(365.0)
    sharpe = returns.mean() / returns.std() * math.sqrt(365.0)
    downside = returns[returns < 0]
    sortino = returns.mean() / downside.std() * math.sqrt(365.0)
    drawdown = (equity / equity.cummax() - 1.0).min()
    calmar = cagr / abs(drawdown)

    assert result["total_return_pct"] == pytest.approx(total * 100.0)
    assert result["cagr_pct"] == pytest.approx(cagr * 100.0)
    assert result["annual_vol_pct"] == pytest.approx(vol * 100.0)
    assert result["sharpe"] == pytest.approx(sharpe)
    assert result["sortino"] == pytest.approx(sortino)
    assert result["max_drawdown_pct"] == pytest.approx(drawdown * 100.0)
    assert result["calmar"] == pytest.approx(calmar)
    assert result["periods"] == 4


def test_performance_metrics_uses_periodic_risk_free_rate() -> None:
    returns = pd.Series(
        [0.01, -0.02, 0.03, -0.01],
        index=pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC"),
    )
    annual_rf = 0.05
    result = performance_metrics(returns, periods_per_year=365.0, risk_free_rate=annual_rf)
    rf_period = periodic_risk_free_rate(annual_rf, 365.0)
    assert rf_period == pytest.approx((1.0 + annual_rf) ** (1.0 / 365.0) - 1.0)
    expected = (returns - rf_period).mean() / returns.std() * math.sqrt(365.0)
    assert result["sharpe"] == pytest.approx(expected)


def test_sharpe_ratio_handles_degenerate_series() -> None:
    assert sharpe_ratio(pd.Series([0.0, 0.0, 0.0])) == 0.0
    assert sharpe_ratio(pd.Series([0.01])) == 0.0


def test_max_drawdown_starts_from_initial_equity() -> None:
    equity = pd.Series([900.0, 950.0, 1000.0])
    assert max_drawdown_from_equity(equity, starting_equity=1000.0) == pytest.approx(-0.10)
    assert max_drawdown_from_equity(equity) == pytest.approx(0.0)


def test_backtest_result_uses_shared_sharpe_definition() -> None:
    index = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    returns = pd.Series([0.01, -0.02, 0.03, -0.01], index=index)
    equity = 1000.0 * (1.0 + returns).cumprod()
    result = BacktestResult(
        daily_returns=returns,
        equity_curve=equity,
        initial_capital=1000.0,
    )

    metrics = result.calculate_metrics()
    expected = performance_metrics(
        returns,
        periods_per_year=365.0,
        risk_free_rate=0.0,
        equity=equity,
        starting_equity=1000.0,
    )

    assert metrics["sharpe_ratio"] == pytest.approx(round(expected["sharpe"], 2))
    assert metrics["annual_return_pct"] == pytest.approx(round(expected["cagr_pct"], 2))
    assert metrics["volatility_pct"] == pytest.approx(round(expected["annual_vol_pct"], 2))
    assert metrics["max_drawdown_pct"] == pytest.approx(round(expected["max_drawdown_pct"], 2))
