"""Tests for the Quandora factor reconstruction and cross-sectional backtest."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quandora.backtest import (  # noqa: E402
    apply_holding_period,
    forward_returns,
    ic_summary,
    overlapping_horizon_sharpe,
    portfolio_returns,
    rank_ic,
    residualize_cross_section,
    rolling_adv,
    select_universe,
    target_weights,
)
from quandora.data import _parse_month_zip, months_between  # noqa: E402
from quandora.factor import (  # noqa: E402
    FactorConfig,
    aggregate_hourly_to_daily,
    compute_factor_panels,
    compute_symbol_factor,
    large_order_crowding_flow,
)


def _synthetic_hourly(days: int = 130, symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT")) -> dict:
    rng = np.random.default_rng(42)
    index = pd.date_range("2022-01-01", periods=days * 24, freq="h", tz="UTC")
    frames = {}
    for i, symbol in enumerate(symbols):
        returns = rng.normal(0.0002 + i * 0.00005, 0.008, len(index))
        close = 100.0 * (1.0 + i * 0.2) * np.exp(np.cumsum(returns))
        volume = rng.lognormal(mean=10.0, sigma=0.4, size=len(index))
        quote_volume = volume * close
        taker_share = np.clip(0.5 + rng.normal(0.0, 0.05, len(index)), 0.1, 0.9)
        frames[symbol] = pd.DataFrame(
            {
                "open": close * 0.999,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": volume,
                "quote_volume": quote_volume,
                "trades": 1000.0,
                "taker_buy_base": volume * taker_share,
                "taker_buy_quote": quote_volume * taker_share,
            },
            index=index,
        )
    return frames


def _constant_flow_hourly(days: int = 60) -> pd.DataFrame:
    index = pd.date_range("2022-01-01", periods=days * 24, freq="h", tz="UTC")
    # Daily volume repeats with a 7-day cycle: MA7 equals MA28, so activity is
    # exactly zero while the bag-of-orders buy share stays constant.
    pattern = [100.0, 110.0, 90.0, 105.0, 95.0, 115.0, 85.0]
    daily_volume = np.array([pattern[i % 7] for i in range(days)])
    volume = np.repeat(daily_volume, 24) / 24.0
    volume = pd.Series(volume, index=index)
    return pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": volume,
            "quote_volume": volume * 100.0,
            "trades": 10.0,
            "taker_buy_base": volume * 0.6,
            "taker_buy_quote": volume * 100.0 * 0.6,
        },
        index=index,
    )


def test_part_constant_flow_and_zero_activity():
    frame = _constant_flow_hourly(days=60)
    factors = compute_symbol_factor(frame, FactorConfig())
    # Flow = 0.20, activity = 0 -> weight = 0.5 -> P = 0.10 after warmup.
    assert factors["P"].iloc[-1] == pytest.approx(0.10, abs=1e-12)


def test_large_order_flow_uses_daily_quantile():
    index = pd.date_range("2022-01-01", periods=24, freq="h", tz="UTC")
    quote = pd.Series(100.0, index=index)
    quote.iloc[-1] = 1000.0
    buy = pd.Series(50.0, index=index)
    buy.iloc[-1] = 100.0
    frame = pd.DataFrame(
        {
            "quote_volume": quote,
            "taker_buy_quote": buy,
        },
        index=index,
    )
    flow = large_order_crowding_flow(frame, quantile=0.90)
    expected = 100.0 / 1250.0 - 900.0 / 2050.0
    assert flow.iloc[0] == pytest.approx(expected, rel=1e-9)
    # Partial days are dropped.
    assert large_order_crowding_flow(frame.iloc[:-1], quantile=0.90).empty


def test_aggregate_drops_incomplete_days():
    frame = _constant_flow_hourly(days=3).iloc[1:]  # first day has only 23 hours
    daily = aggregate_hourly_to_daily(frame)
    assert len(daily) == 2
    assert (daily.index.minute == 0).all()


def test_alpha_matches_component_formula():
    hourly = _synthetic_hourly(days=130)["BTCUSDT"]
    factors = compute_symbol_factor(hourly, FactorConfig())
    row = factors.dropna().iloc[-1]
    expected = (np.tanh(10.0 * row["P"]) + row["T"] - np.tanh(10.0 * row["L"])) / 3.0
    assert row["alpha"] == pytest.approx(expected, rel=1e-12)


def test_factor_is_causal():
    hourly = _synthetic_hourly(days=130)["BTCUSDT"].copy()
    config = FactorConfig()
    base = compute_symbol_factor(hourly, config)
    altered = hourly.copy()
    last_day = altered.index.floor("D") == altered.index.max().floor("D")
    altered.loc[last_day, ["close", "volume", "taker_buy_base", "quote_volume"]] *= 3.0
    changed = compute_symbol_factor(altered, config)
    cutoff = hourly.index.max().floor("D")
    columns = ["P", "T", "L", "alpha"]
    pd.testing.assert_frame_equal(
        base.loc[base.index < cutoff, columns],
        changed.loc[changed.index < cutoff, columns],
    )


def test_kurtosis_modes_change_tail_component():
    hourly = _synthetic_hourly(days=130)["BTCUSDT"]
    excess = compute_symbol_factor(hourly, FactorConfig(kurtosis_mode="excess"))
    raw = compute_symbol_factor(hourly, FactorConfig(kurtosis_mode="raw"))
    assert not excess["T"].dropna().equals(raw["T"].dropna())
    with pytest.raises(ValueError):
        compute_symbol_factor(hourly, FactorConfig(kurtosis_mode="unknown"))


def test_factor_panels_align_symbols():
    hourly = _synthetic_hourly(days=130)
    panels = compute_factor_panels(hourly)
    assert panels.alpha.shape[1] == 3
    assert panels.close.index.equals(panels.alpha.index)
    assert panels.alpha.dropna().shape[0] > 0


def test_target_weights_are_dollar_neutral_and_respect_universe():
    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    columns = list("ABCDE")
    signal = pd.DataFrame([[5.0, 4.0, 3.0, 2.0, 1.0]] * 3, index=index, columns=columns)
    close = pd.DataFrame(100.0, index=index, columns=columns)
    membership = pd.DataFrame(True, index=index, columns=columns)
    weights = target_weights(signal, membership, close, quantile=0.2, min_names=5)
    row = weights.iloc[0]
    assert row["A"] == pytest.approx(0.5)
    assert row["E"] == pytest.approx(-0.5)
    assert row.sum() == pytest.approx(0.0)
    assert row.abs().sum() == pytest.approx(1.0)

    membership["A"] = False
    restricted = target_weights(signal, membership, close, quantile=0.2, min_names=4)
    assert restricted.iloc[0]["A"] == 0.0
    assert restricted.iloc[0].abs().sum() == pytest.approx(1.0)


def test_target_weights_require_min_names():
    index = pd.date_range("2024-01-01", periods=1, freq="D", tz="UTC")
    signal = pd.DataFrame([[2.0, 1.0]], index=index, columns=["A", "B"])
    close = pd.DataFrame(100.0, index=index, columns=["A", "B"])
    membership = pd.DataFrame(True, index=index, columns=["A", "B"])
    weights = target_weights(signal, membership, close, min_names=3)
    assert weights.to_numpy().sum() == 0.0


def test_portfolio_returns_lag_weights_and_charge_costs():
    index = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    close = pd.DataFrame({"A": [100.0, 110.0, 121.0, 121.0]}, index=index)
    weights = pd.DataFrame({"A": [1.0, 1.0, 0.0, 0.0]}, index=index)
    returns = close.pct_change(fill_method=None)
    result = portfolio_returns(weights, returns, cost_per_side=0.01)
    assert result["gross"].iloc[1] == pytest.approx(0.10)
    assert result["net"].iloc[1] == pytest.approx(0.09)
    assert result["net"].iloc[2] == pytest.approx(0.10)
    assert result["net"].iloc[3] == pytest.approx(-0.01)


def test_universe_selection_is_point_in_time():
    index = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    columns = list("ABCDE")
    adv = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0, 0.5]] * 3 + [[0.1, 2.0, 3.0, 4.0, 100.0]] * 2,
        index=index,
        columns=columns,
    )
    close = pd.DataFrame(1.0, index=index, columns=columns)
    members = select_universe(adv, close, size=2, refresh_days=2, min_names=1)
    # At the first refresh D and C are the largest two.
    assert set(members.iloc[0][members.iloc[0]].index) == {"C", "D"}
    # A future ADV spike of E must not leak into earlier membership.
    assert not members.iloc[0]["E"]
    # After the next refresh E is eligible and enters the universe.
    assert members.iloc[4]["E"]


def test_rank_ic_perfect_and_inverse():
    index = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    columns = list("ABCD")
    signal = pd.DataFrame(
        [[4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0]], index=index, columns=columns
    )
    forward = signal.copy()
    membership = pd.DataFrame(True, index=index, columns=columns)
    ic = rank_ic(signal, forward, membership, min_names=2)
    assert ic.dropna().tolist() == pytest.approx([1.0, 1.0])
    inverse = rank_ic(signal, -forward, membership, min_names=2)
    assert inverse.dropna().tolist() == pytest.approx([-1.0, -1.0])


def test_residualizing_on_momentum_removes_exposure():
    rng = np.random.default_rng(7)
    index = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    columns = list("ABCDEFGHIJ")
    control = pd.DataFrame(rng.normal(size=(5, 10)), index=index, columns=columns)
    signal = control + pd.DataFrame(rng.normal(size=(5, 10)), index=index, columns=columns)
    membership = pd.DataFrame(True, index=index, columns=columns)
    residual = residualize_cross_section(signal, control, membership, min_names=5)
    control_rank = control.where(membership).rank(axis=1)
    for date in index:
        x = control_rank.loc[date].to_numpy()
        y = residual.loc[date].to_numpy()
        assert abs(np.corrcoef(x, y)[0, 1]) < 1e-9


def test_holding_period_keeps_targets_between_rebalances():
    index = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    weights = pd.DataFrame({"A": [1.0, 0.0, -1.0, 1.0, 0.0]}, index=index)
    held = apply_holding_period(weights, holding_days=2)
    assert held["A"].tolist() == [1.0, 1.0, -1.0, -1.0, 0.0]


def test_ic_summary_and_forward_returns():
    index = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
    close = pd.DataFrame({"A": np.arange(1.0, 11.0) * 10.0}, index=index)
    fwd = forward_returns(close, 2)
    assert fwd["A"].iloc[0] == pytest.approx(30.0 / 10.0 - 1.0)
    assert fwd["A"].iloc[-2:].isna().all()
    summary = ic_summary(pd.Series([0.1, 0.2, -0.1, 0.05]), horizon=7)
    assert summary["mean"] == pytest.approx(0.0625)
    assert summary["win_rate"] == pytest.approx(0.75)


def test_parse_month_zip_handles_header_and_headerless(tmp_path):
    raw = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
    headerless = "1640995200000,1,2,0.5,1.5,10,1640998799999,15,3,6,9,0\n"
    for content in (raw + headerless, headerless):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("TESTUSDT-1h-2022-01.csv", content)
        frame = _parse_month_zip(buffer.getvalue())
        assert list(frame.columns) == [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
        ]
        assert frame.iloc[0]["close"] == pytest.approx(1.5)
        assert frame.index[0] == pd.Timestamp("2022-01-01", tz="UTC")


def test_overlapping_horizon_sharpe_compares_annualizations():
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0.001, 0.01, 500))
    stats = overlapping_horizon_sharpe(returns, horizon=7)
    assert stats["observations"] == 500 - 7
    assert np.isfinite(stats["overlapping_naive_sharpe"])
    assert np.isfinite(stats["overlapping_horizon_annualized_sharpe"])
    assert stats["overlapping_naive_sharpe"] > stats["overlapping_horizon_annualized_sharpe"]


def test_months_between():
    assert months_between("2024-01", "2024-03") == ["2024-01", "2024-02", "2024-03"]
    assert months_between("2024-12", "2025-01") == ["2024-12", "2025-01"]
