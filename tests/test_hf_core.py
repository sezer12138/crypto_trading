"""Tests for the HF research toolkit (data alignment, backtest, signals, blend)."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.backtest import CostConfig, period_metrics, run_portfolio  # noqa: E402
from hf.data import funding_matrix  # noqa: E402
from hf.portfolio import (
    align_returns,
    grid_blend_weights,
    rolling_blend,
    series_metrics,
)  # noqa: E402
from hf.signals import (  # noqa: E402
    beta_hedged_weights,
    buffered_rank_target_weights,
    rank_target_weights,
    rolling_beta,
)


def _prices(values: dict[str, list[float]], freq: str = "1h") -> pd.DataFrame:
    index = pd.date_range(
        "2024-01-01", periods=len(next(iter(values.values()))), freq=freq, tz="UTC"
    )
    return pd.DataFrame(values, index=index, dtype=float)


def test_run_portfolio_uses_lagged_weights_and_charges_costs():
    closes = _prices({"A": [100.0, 110.0, 121.0, 121.0]})
    weights = pd.DataFrame({"A": [1.0, 1.0, 0.0, 0.0]}, index=closes.index)
    result = run_portfolio(closes, weights, cost=CostConfig(0.01, 0.0))
    # Return on bar 1 (10%) is earned by weight decided at bar 0.
    assert result.gross_returns.iloc[1] == pytest.approx(0.10)
    # Entering at the close of bar 0 is charged at the start of bar 1.
    assert result.costs.iloc[1] == pytest.approx(0.01)
    # Bar 2 return is zero because bar 1's weight was already zero? No: w[1]=1,
    # so bar 2 earns 10%, and w[2]=0 means bar 3 earns 0.
    assert result.gross_returns.iloc[2] == pytest.approx(0.10)
    assert result.gross_returns.iloc[3] == pytest.approx(0.0)
    # Exiting at the close of bar 1 is charged at the start of bar 2.
    assert result.costs.iloc[2] == pytest.approx(0.0)
    assert result.costs.iloc[3] == pytest.approx(0.01)


def test_short_leg_receives_positive_funding():
    index = pd.date_range("2024-01-01", periods=3, freq="1h", tz="UTC")
    closes = pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=index)
    weights = pd.DataFrame({"A": [-1.0, -1.0, -1.0]}, index=index)
    funding = pd.DataFrame({"A": [0.0, 0.001, 0.0]}, index=index)
    result = run_portfolio(closes, weights, funding=funding, cost=CostConfig(0.0, 0.0))
    # Short one unit earns 0.1% at the settlement bar.
    assert result.funding_cost.iloc[1] == pytest.approx(-0.001)
    assert result.returns.iloc[1] == pytest.approx(0.001)


def test_rank_target_weights_is_causal_and_equal_weight():
    index = pd.date_range("2024-01-01", periods=4, freq="1h", tz="UTC")
    signal = pd.DataFrame(
        {"A": [1.0, 4.0, 1.0, 1.0], "B": [2.0, 3.0, 2.0, 2.0], "C": [3.0, 2.0, 3.0, 3.0]},
        index=index,
    )
    weights = rank_target_weights(signal, n_long=2, n_short=0, rebalance_every=1)
    # At bar 0, A is weakest and B/C are top 2.
    assert weights.loc[index[0], "A"] == 0.0
    assert weights.loc[index[0], "B"] == pytest.approx(0.5)
    # At bar 1, A is strongest; ranking uses bar-1 values only.
    assert weights.loc[index[1], "A"] == pytest.approx(0.5)
    assert weights.loc[index[1], "C"] == 0.0


def test_buffered_weights_reduce_turnover():
    rng = np.random.default_rng(7)
    index = pd.date_range("2024-01-01", periods=300, freq="1h", tz="UTC")
    signal = pd.DataFrame(rng.standard_normal((300, 6)), index=index, columns=list("ABCDEF"))
    plain = rank_target_weights(signal, n_long=2, n_short=0, rebalance_every=1)
    buffered = buffered_rank_target_weights(
        signal, n_long=2, n_short=0, entry_rank=2, exit_rank=4, rebalance_every=1
    )
    plain_turnover = plain.diff().abs().sum().sum()
    buffered_turnover = buffered.diff().abs().sum().sum()
    assert buffered_turnover <= plain_turnover


def test_buffered_weights_long_short_direction():
    index = pd.date_range("2024-01-01", periods=2, freq="1h", tz="UTC")
    signal = pd.DataFrame(
        {"A": [1.0, 1.0], "B": [2.0, 2.0], "C": [3.0, 3.0], "D": [4.0, 4.0]},
        index=index,
    )
    weights = buffered_rank_target_weights(
        signal, n_long=1, n_short=1, entry_rank=1, exit_rank=2, rebalance_every=1
    )
    assert weights.loc[index[0], "D"] == pytest.approx(0.5)
    assert weights.loc[index[0], "A"] == pytest.approx(-0.5)
    assert weights.loc[index[0]].abs().sum() == pytest.approx(1.0)


def test_rolling_beta_and_hedge():
    rng = np.random.default_rng(11)
    index = pd.date_range("2024-01-01", periods=200, freq="1h", tz="UTC")
    market = pd.Series(rng.standard_normal(200) * 0.01, index=index, name="BTC")
    asset = 2.0 * market + pd.Series(rng.standard_normal(200) * 0.001, index=index)
    returns = pd.DataFrame({"BTC": market, "ALT": asset})
    betas = rolling_beta(returns, market, lookback=50, min_periods=20)
    assert betas["ALT"].iloc[-1] == pytest.approx(2.0, abs=0.2)
    weights = pd.DataFrame({"ALT": 0.5, "BTC": 0.0}, index=index)
    hedged = beta_hedged_weights(weights, betas, "BTC")
    hedge = hedged["BTC"].iloc[-1]
    assert hedge == pytest.approx(-0.5 * betas["ALT"].iloc[-1], rel=0.05)


def test_funding_matrix_zeros_non_settlement_bars(tmp_path):
    cache = tmp_path / "historical"
    cache.mkdir()
    funding = pd.DataFrame(
        {"funding_rate": [0.0001, 0.0002]},
        index=pd.to_datetime(["2024-01-01 00:00:00+00:00", "2024-01-01 08:00:00+00:00"]),
    )
    funding.to_csv(cache / "funding_TESTUSDT_30d.csv")
    index = pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC")
    matrix = funding_matrix(["TESTUSDT"], index, 30, cache)
    nonzero = matrix[matrix["TESTUSDT"] != 0.0]["TESTUSDT"]
    assert len(nonzero) == 2
    assert nonzero.index[0] == pd.Timestamp("2024-01-01 00:00:00+00:00")
    assert nonzero.iloc[0] == pytest.approx(0.0001)


def test_portfolio_blend_and_rolling_weights():
    rng = np.random.default_rng(3)
    index = pd.date_range("2023-01-01", periods=400, freq="1D", tz="UTC")
    r1 = pd.Series(rng.normal(0.001, 0.01, 400), index=index, name="A")
    r2 = pd.Series(rng.normal(0.0002, 0.002, 400), index=index, name="B")
    returns = align_returns({"A": r1, "B": r2})
    weights, metrics = grid_blend_weights(returns, step=0.25)
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    assert metrics["sharpe"] > 0
    blended, weights_df = rolling_blend(returns, lookback_days=120, rebalance_days=30, step=0.25)
    assert len(weights_df) > 0
    assert blended.notna().all()
    stats = series_metrics(blended.dropna())
    assert math.isfinite(stats["sharpe"])


def test_period_metrics_rebases_subperiod():
    rng = np.random.default_rng(5)
    index = pd.date_range("2024-01-01", periods=200, freq="1h", tz="UTC")
    closes = pd.DataFrame(
        {"A": 100.0 * (1.0 + rng.normal(0.0005, 0.01, 200)).cumprod()}, index=index
    )
    weights = pd.DataFrame({"A": 1.0}, index=index)
    result = run_portfolio(closes, weights, cost=CostConfig(0.0, 0.0))
    sub = period_metrics(result, index[50], index[150])
    expected = result.equity.loc[index[150]] / result.equity.loc[index[50]] - 1.0
    assert sub["total_return_pct"] == pytest.approx(expected * 100.0, rel=1e-6)
