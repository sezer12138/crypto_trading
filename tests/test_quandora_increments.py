"""Tests for funding/OI crowding factors and the walk-forward combination."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quandora.aux_data import QuandoraAuxFetcher, load_funding_panel, load_oi_panel  # noqa: E402
from quandora.aux_factors import (  # noqa: E402
    CrowdingConfig,
    funding_crowding,
    interaction_crowding,
    oi_crowding,
)
from quandora.backtest import portfolio_returns  # noqa: E402
from quandora.walkforward import (  # noqa: E402
    WalkForwardConfig,
    build_walk_forward_signal,
    composite_signal,
    cross_sectional_rank_pct,
    make_walk_forward_folds,
    select_lambda,
)


def test_funding_and_oi_crowding_are_bounded_and_causal():
    index = pd.date_range("2022-01-01", periods=80, freq="D", tz="UTC")
    rng = np.random.default_rng(4)
    funding = pd.DataFrame({"A": rng.normal(0.0001, 0.00005, len(index))}, index=index)
    oi = pd.DataFrame(
        {"A": 1_000_000.0 * np.exp(np.cumsum(rng.normal(0.001, 0.01, len(index))))},
        index=index,
    )
    config = CrowdingConfig(window=30)
    fund_c = funding_crowding(funding, config)
    oi_c = oi_crowding(oi, config)
    assert fund_c.dropna().abs().max().max() <= 1.0 + 1e-12
    assert oi_c.dropna().abs().max().max() <= 1.0 + 1e-12
    # No future information should affect earlier values.
    altered = oi.copy()
    altered.iloc[-1] *= 10.0
    altered_c = oi_crowding(altered, config)
    pd.testing.assert_frame_equal(oi_c.iloc[:-1], altered_c.iloc[:-1])
    interaction = interaction_crowding(fund_c, oi_c)
    assert interaction.shape == funding.shape


def test_funding_crowding_detects_high_positive_funding():
    index = pd.date_range("2022-01-01", periods=60, freq="D", tz="UTC")
    funding = pd.DataFrame({"A": np.zeros(len(index)), "B": np.zeros(len(index))}, index=index)
    funding.loc[index[-1], "B"] = 0.01
    crowd = funding_crowding(funding, CrowdingConfig(window=30))
    assert crowd.loc[index[-1], "B"] > 0.99
    assert abs(crowd.loc[index[-1], "A"]) < 1e-12 or np.isnan(crowd.loc[index[-1], "A"])


def test_funding_rate_is_a_short_positive_cashflow():
    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    close = pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=index)
    funding = pd.DataFrame({"A": [0.0, 0.001, 0.0]}, index=index)
    long = portfolio_returns(
        pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=index),
        close.pct_change(fill_method=None),
        cost_per_side=0.0,
        funding=funding,
    )
    short = portfolio_returns(
        pd.DataFrame({"A": [-1.0, -1.0, -1.0]}, index=index),
        close.pct_change(fill_method=None),
        cost_per_side=0.0,
        funding=funding,
    )
    assert long["net"].iloc[1] == pytest.approx(-0.001)
    assert short["net"].iloc[1] == pytest.approx(0.001)


def test_walk_forward_folds_are_chronological():
    index = pd.date_range("2020-06-01", "2026-09-30", freq="D", tz="UTC")
    folds = make_walk_forward_folds(index, WalkForwardConfig(first_test_start="2022-01-01"))
    assert len(folds) >= 5
    assert folds[0].train_start == pd.Timestamp("2021-01-01", tz="UTC")
    assert folds[0].test_start == pd.Timestamp("2022-01-01", tz="UTC")
    for previous, current in zip(folds, folds[1:]):
        assert current.train_start < current.test_start
        assert current.test_start >= previous.test_start
        assert current.test_end > current.test_start
    assert folds[-1].test_end <= pd.Timestamp("2026-10-01", tz="UTC")


def test_rank_percentile_is_cross_sectional():
    index = pd.date_range("2024-01-01", periods=1, freq="D", tz="UTC")
    signal = pd.DataFrame([[4.0, 2.0, 8.0, np.nan]], index=index, columns=list("ABCD"))
    eligibility = pd.DataFrame([[True, True, True, True]], index=index, columns=list("ABCD"))
    ranks = cross_sectional_rank_pct(signal, eligibility)
    assert ranks.iloc[0]["A"] == pytest.approx(2.0 / 3.0)
    assert ranks.iloc[0]["C"] == pytest.approx(1.0)
    assert np.isnan(ranks.iloc[0]["D"])


def test_select_lambda_uses_only_training_returns():
    rng = np.random.default_rng(11)
    index = pd.date_range("2024-01-01", periods=200, freq="D", tz="UTC")
    columns = list("ABCDEFGHIJ")
    rank_p = pd.DataFrame(rng.uniform(size=(200, 10)), index=index, columns=columns)
    rank_c = pd.DataFrame(rng.uniform(size=(200, 10)), index=index, columns=columns)
    forward = pd.DataFrame(rng.normal(size=(200, 10)), index=index, columns=columns)
    eligibility = pd.DataFrame(True, index=index, columns=columns)
    config = WalkForwardConfig(
        first_test_start="2024-07-01", lambdas=(0.0, 0.5, 1.0, 1.5), forward_horizon=7
    )
    train_start = pd.Timestamp("2024-01-01", tz="UTC")
    train_end = pd.Timestamp("2024-07-01", tz="UTC")
    lam, scores = select_lambda(
        rank_p, rank_c, forward, eligibility, train_start, train_end, config
    )
    assert lam in config.lambdas
    # Returns whose 7-day horizon ends after the train boundary must not change
    # the selection.
    altered = forward.copy()
    boundary = train_end - pd.Timedelta(days=7)
    altered.loc[altered.index > boundary] *= -5.0
    lam2, _ = select_lambda(rank_p, rank_c, altered, eligibility, train_start, train_end, config)
    assert lam == lam2


def test_build_walk_forward_signal_only_populates_test_windows():
    index = pd.date_range("2020-06-01", "2024-12-31", freq="D", tz="UTC")
    columns = list("ABCDEFGHIJ")
    rng = np.random.default_rng(3)
    rank_p = pd.DataFrame(rng.uniform(size=(len(index), 10)), index=index, columns=columns)
    rank_c = pd.DataFrame(rng.uniform(size=(len(index), 10)), index=index, columns=columns)
    forward = pd.DataFrame(rng.normal(size=(len(index), 10)), index=index, columns=columns)
    eligibility = pd.DataFrame(True, index=index, columns=columns)
    config = WalkForwardConfig(
        first_test_start="2022-01-01",
        lambdas=(0.0, 0.5, 1.0),
        forward_horizon=7,
    )
    folds = make_walk_forward_folds(index, config)
    signal, log = build_walk_forward_signal(rank_p, rank_c, forward, eligibility, folds, config)
    assert len(log) == len(folds)
    assert signal.loc[:"2021-12-31"].isna().all().all()
    for fold in folds:
        test_slice = signal.loc[fold.test_start : fold.test_end - pd.Timedelta(days=1)]
        assert test_slice.notna().sum().sum() > 0
    # Compare one test window against the direct composite of its selected lambda.
    first = folds[0]
    first_lam = log[0]["selected_lambda"]
    expected = composite_signal(rank_p, rank_c, first_lam).loc[
        first.test_start : first.test_end - pd.Timedelta(days=1)
    ]
    pd.testing.assert_frame_equal(
        signal.loc[first.test_start : first.test_end - pd.Timedelta(days=1)], expected
    )


def test_aux_fetcher_reduces_five_minute_oi_and_funding(tmp_path):
    import pyarrow  # noqa: F401  # parquet engine dependency

    oi_times = pd.to_datetime(
        [
            "2024-01-01 00:00",
            "2024-01-01 23:55",
            "2024-01-02 00:00",
            "2024-01-02 23:55",
        ]
    )
    oi_raw = pd.DataFrame(
        {
            "time": oi_times,
            "open_interest_value": [10.0, 20.0, 30.0, 40.0],
        }
    )
    funding_raw = pd.DataFrame(
        {
            "funding_time": pd.to_datetime(
                [
                    "2024-01-01 00:00",
                    "2024-01-01 08:00",
                    "2024-01-01 16:00",
                    "2024-01-02 00:00",
                ]
            ),
            "rate": [0.001, 0.002, 0.003, -0.001],
        }
    )
    oi_path = tmp_path / "BTCUSDT_metrics.parquet"
    funding_path = tmp_path / "BTCUSDT_funding.parquet"
    oi_raw.to_parquet(oi_path)
    funding_raw.to_parquet(funding_path)

    oi_daily = QuandoraAuxFetcher._daily_oi(oi_path)
    funding_daily = QuandoraAuxFetcher._daily_funding(funding_path)
    assert oi_daily.shape[0] == 2
    assert oi_daily["oi_value"].iloc[0] == pytest.approx(20.0)
    assert oi_daily["oi_value"].iloc[1] == pytest.approx(40.0)
    assert funding_daily["funding_rate_sum"].iloc[0] == pytest.approx(0.006)
    assert funding_daily["funding_events"].iloc[0] == 3
    assert funding_daily["funding_rate_sum"].iloc[1] == pytest.approx(-0.001)


def test_load_aux_panels_aligns_symbols(tmp_path):
    funding_dir = tmp_path / "funding_daily"
    oi_dir = tmp_path / "oi_daily"
    funding_dir.mkdir()
    oi_dir.mkdir()
    pd.DataFrame(
        {"funding_rate_sum": [0.0003, 0.0004]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True),
    ).to_csv(funding_dir / "AAAUSDT.csv")
    pd.DataFrame(
        {"oi_value": [100.0, 110.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True),
    ).to_csv(oi_dir / "AAAUSDT.csv")
    funding = load_funding_panel(["AAAUSDT", "BBBUSDT"], cache_dir=tmp_path)
    oi = load_oi_panel(["AAAUSDT", "BBBUSDT"], cache_dir=tmp_path)
    assert list(funding.columns) == ["AAAUSDT"]
    assert list(oi.columns) == ["AAAUSDT"]
    assert funding.iloc[-1, 0] == pytest.approx(0.0004)
    assert oi.iloc[-1, 0] == pytest.approx(110.0)
