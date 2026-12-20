"""Tests for the factor-return loader and legacy linear-regression portfolio."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp_backtest.factor_portfolio import (  # noqa: E402
    DEFAULT_FACTOR_PORTFOLIO_NAMES,
    DEFAULT_PORTFOLIO_METHOD,
    EXTENDED_FACTOR_PORTFOLIO_NAMES,
    FACTOR_PORTFOLIO_NAMES,
    LEGACY_PORTFOLIO_METHOD,
    MOMENTUM_FACTOR,
    fit_bounded_sharpe_weights,
    fit_ols_weights,
    load_factor_returns,
    load_default_portfolio_weights,
    load_legacy_portfolio_weights,
    simulate_daily_rebalanced_portfolio,
)
from perp_backtest.factor_optimizer import (  # noqa: E402
    DEFAULT_CLUSTER_CAPS,
    DEFAULT_CLUSTER_RISK_CAPS,
    DEFAULT_FACTOR_CLUSTERS,
)


def _returns(periods: int = 240, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    means = np.array([0.0004, 0.0002, 0.0001, 0.0003])
    cov = np.array(
        [
            [0.0004, 0.0001, 0.00005, 0.0001],
            [0.0001, 0.0003, 0.00005, 0.0001],
            [0.00005, 0.00005, 0.0002, 0.00005],
            [0.0001, 0.0001, 0.00005, 0.0003],
        ]
    )
    return pd.DataFrame(
        rng.multivariate_normal(means, cov, size=periods),
        index=pd.date_range("2020-01-01", periods=periods, freq="D", tz="UTC"),
        columns=["A", "B", "C", "D"],
    )


def test_factor_portfolio_has_ten_unique_sleeves():
    assert len(FACTOR_PORTFOLIO_NAMES) == 10
    assert len(set(FACTOR_PORTFOLIO_NAMES)) == 10
    assert FACTOR_PORTFOLIO_NAMES[0] == "turtle"


def test_committed_default_weights_are_valid_and_complete():
    weights = load_default_portfolio_weights()
    assert list(weights.index) == list(DEFAULT_FACTOR_PORTFOLIO_NAMES)
    assert abs(weights.sum() - 1.0) < 1e-9
    assert (weights >= 0).all()
    for cluster, names in DEFAULT_FACTOR_CLUSTERS.items():
        assert weights[list(names)].sum() <= DEFAULT_CLUSTER_CAPS[cluster] + 1e-7
    assert DEFAULT_PORTFOLIO_METHOD == "walk_forward_cluster_risk_cap_alt_alpha_vol_target"

    legacy = load_legacy_portfolio_weights()
    assert list(legacy.index) == list(FACTOR_PORTFOLIO_NAMES)
    assert abs(legacy.sum() - 1.0) < 1e-9
    assert (legacy >= 0.01 - 1e-12).all()
    assert (legacy <= 0.50 + 1e-12).all()
    assert LEGACY_PORTFOLIO_METHOD == "bounded_recommended"


def test_committed_default_config_declares_the_alt_alpha_risk_caps():
    import yaml

    config = yaml.safe_load((PROJECT_ROOT / "config" / "factor_portfolio_default.yaml").read_text())
    assert config["cluster_risk_caps"] == DEFAULT_CLUSTER_RISK_CAPS
    assert config["cluster_caps"] == DEFAULT_CLUSTER_CAPS
    assert set(config["weights"]) == set(DEFAULT_FACTOR_PORTFOLIO_NAMES)
    assert config["method"] == DEFAULT_PORTFOLIO_METHOD


def test_ols_weights_match_max_sharpe_direction():
    returns = _returns()
    weights = fit_ols_weights(returns)
    mean = returns.mean().to_numpy()
    covariance = returns.cov().to_numpy()
    analytic = np.linalg.solve(covariance, mean)
    analytic = analytic / analytic.sum()
    np.testing.assert_allclose(weights.to_numpy(), analytic, rtol=1e-10, atol=1e-12)
    assert abs(weights.sum() - 1.0) < 1e-12


def test_bounded_weights_include_all_sleeves_and_sum_to_one():
    returns = _returns()
    weights = fit_bounded_sharpe_weights(returns, lower=0.05, upper=0.40, iterations=2000)
    assert (weights >= 0.05 - 1e-10).all()
    assert (weights <= 0.40 + 1e-10).all()
    assert abs(weights.sum() - 1.0) < 1e-9


def test_daily_rebalance_charges_turnover_cost_after_drift():
    index = pd.date_range("2020-01-01", periods=2, freq="D", tz="UTC")
    returns = pd.DataFrame({"A": [0.10, 0.0], "B": [0.0, 0.0]}, index=index)
    weights = pd.Series({"A": 0.5, "B": 0.5})
    net, turnover = simulate_daily_rebalanced_portfolio(returns, weights, cost_bps=10.0)
    assert np.isclose(net.iloc[0], 0.05)
    expected_turnover = abs(0.5 - 0.5 * 1.10 / 1.05) + abs(0.5 - 0.5 / 1.05)
    assert np.isclose(turnover.iloc[1], expected_turnover)
    assert np.isclose(net.iloc[1], -expected_turnover * 10.0 / 10_000.0)


def test_load_factor_returns_builds_turtle_average(tmp_path):
    index = pd.date_range("2020-01-01", periods=4, freq="D", tz="UTC")
    for name, multiplier in [("turtle_s1", 1.0), ("turtle_s2", 2.0)]:
        pd.DataFrame(
            {"equity": [100, 100 * (1 + 0.01 * multiplier), 100, 100]}, index=index
        ).to_csv(tmp_path / f"{name}_equity.csv")
    for name in FACTOR_PORTFOLIO_NAMES[1:]:
        pd.DataFrame({"equity": [100, 100, 100, 100]}, index=index).to_csv(
            tmp_path / f"factor_zoo_{name}_equity.csv"
        )
    returns = load_factor_returns(tmp_path)
    assert list(returns.columns) == list(FACTOR_PORTFOLIO_NAMES)
    assert np.isclose(returns["turtle"].iloc[1], 0.5 * (0.01 + 0.02))
    pd.DataFrame({"equity": [100, 100, 101, 101]}, index=index).to_csv(
        tmp_path / "factor_momentum_equity.csv"
    )
    extended = load_factor_returns(tmp_path, include_momentum=True)
    assert list(extended.columns) == list(EXTENDED_FACTOR_PORTFOLIO_NAMES)
    assert extended[MOMENTUM_FACTOR].iloc[2] > 0.0
    pd.DataFrame({"equity": [100, 100, 101, 101]}, index=index).to_csv(
        tmp_path / "factor_p_top30_equity.csv"
    )
    pd.DataFrame({"equity": [100, 100, 100, 102]}, index=index).to_csv(
        tmp_path / "factor_vwap_event_equity.csv"
    )
    default13 = load_factor_returns(
        tmp_path, include_momentum=True, include_alt_alpha=True
    )
    assert list(default13.columns) == list(DEFAULT_FACTOR_PORTFOLIO_NAMES)
    assert default13["p_top30"].iloc[2] > 0.0
    assert default13["vwap_event"].iloc[3] > 0.0
