"""Tests for the cluster-risk-budget walk-forward optimizer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp_backtest.factor_optimizer import (  # noqa: E402
    CLUSTER_CAPS,
    DEFAULT_CLUSTER_RISK_CAPS,
    FACTOR_CLUSTERS,
    apply_causal_volatility_target,
    bootstrap_cluster_weights,
    capped_max_sharpe,
    capped_max_sharpe_with_risk_caps,
    cluster_max_sharpe_weights,
    cpcv_cluster_validation,
    deflated_sharpe_ratio,
    erc_weights,
    ledoit_wolf_covariance,
    project_capped_simplex,
    risk_contribution_shares,
    simulate_dynamic_weights,
    walk_forward_folds,
)


def _returns(periods: int = 360, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = [name for names in FACTOR_CLUSTERS.values() for name in names]
    means = rng.uniform(0.00005, 0.0005, len(names))
    cov = np.diag(rng.uniform(0.0002, 0.003, len(names)))
    cov += 0.0001
    values = rng.multivariate_normal(means, cov, size=periods)
    return pd.DataFrame(
        values,
        index=pd.date_range("2020-01-01", periods=periods, freq="D", tz="UTC"),
        columns=names,
    )


def test_ledoit_wolf_covariance_is_valid_and_shrinks_toward_identity():
    returns = _returns(periods=80)
    covariance, shrinkage = ledoit_wolf_covariance(returns)
    assert 0.0 <= shrinkage <= 1.0
    assert np.allclose(covariance, covariance.T)
    assert np.linalg.eigvalsh(covariance).min() >= -1e-12
    assert covariance.shape == (len(returns.columns), len(returns.columns))


def test_erc_equalises_risk_contributions():
    returns = _returns()
    covariance = np.cov(returns.to_numpy(), rowvar=False)
    weights = erc_weights(covariance)
    contributions = weights * (covariance @ weights)
    assert abs(weights.sum() - 1.0) < 1e-12
    assert (weights > 0).all()
    assert np.allclose(contributions, contributions.mean(), rtol=1e-5, atol=1e-10)


def test_capped_max_sharpe_and_cluster_caps():
    returns = _returns()
    caps = np.array([0.5, 0.5, 0.25, 0.10])
    weights = cluster_max_sharpe_weights(returns)
    assert abs(weights.sum() - 1.0) < 1e-8
    assert (weights >= -1e-12).all()
    for cluster, names in FACTOR_CLUSTERS.items():
        assert weights[list(names)].sum() <= CLUSTER_CAPS[cluster] + 1e-7

    covariance = np.cov(returns.iloc[:, :4].to_numpy(), rowvar=False)
    mean = returns.iloc[:, :4].mean().to_numpy()
    raw = capped_max_sharpe(mean, covariance, caps)
    assert abs(raw.sum() - 1.0) < 1e-10
    assert (raw <= caps + 1e-10).all()
    projected = project_capped_simplex(np.ones(4), caps)
    assert abs(projected.sum() - 1.0) < 1e-10
    assert (projected <= caps + 1e-10).all()


def test_risk_cap_solver_binds_a_concentrated_component():
    mean = np.array([0.10, 0.01, 0.01])
    covariance = np.diag([1.0, 0.1, 0.1])
    weights = capped_max_sharpe_with_risk_caps(
        mean,
        covariance,
        np.ones(3),
        np.array([0.20, np.inf, np.inf]),
    )
    shares = risk_contribution_shares(weights, covariance)
    assert shares[0] <= 0.20 + 1e-6
    assert abs(weights.sum() - 1.0) < 1e-8


def test_default_13_cluster_risk_caps_include_reversal_flow():
    assert DEFAULT_CLUSTER_RISK_CAPS["reversal_flow"] == 0.25
    assert DEFAULT_CLUSTER_RISK_CAPS["trend"] == 0.45
    assert DEFAULT_CLUSTER_RISK_CAPS["p_top30"] == 0.20
    assert DEFAULT_CLUSTER_RISK_CAPS["vwap_event"] == 0.20


def test_bootstrap_cluster_weights_are_valid_and_stable_shape():
    returns = _returns(periods=200)
    weights = bootstrap_cluster_weights(returns, n_boot=5, block_length=20, seed=1)
    assert list(weights.index) == list(returns.columns)
    assert abs(weights.sum() - 1.0) < 1e-9
    assert (weights >= 0).all()


def test_walk_forward_folds_are_expanding_and_non_overlapping():
    index = pd.date_range("2020-01-01", "2026-11-30", freq="D", tz="UTC")
    folds = walk_forward_folds(index, first_test="2022-01-01", step_months=6)
    assert len(folds) == 10
    assert folds[0].test_start == pd.Timestamp("2022-01-01", tz="UTC")
    assert folds[0].train_start == index.min()
    assert folds[-1].test_end == index.max()
    for fold in folds:
        assert fold.train_end < fold.test_start
        assert fold.test_start <= fold.test_end
        assert fold.train_start == index.min()  # expanding


def test_dynamic_weights_charge_turnover_cost():
    index = pd.date_range("2020-01-01", periods=3, freq="D", tz="UTC")
    returns = pd.DataFrame({"A": [0.0, 0.0, 0.0], "B": [0.0, 0.0, 0.0]}, index=index)
    targets = pd.DataFrame([[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]], index=index, columns=["A", "B"])
    net, turnover = simulate_dynamic_weights(returns, targets, cost_bps=10.0)
    assert np.isclose(turnover.iloc[2], 1.0)
    assert np.isclose(net.iloc[2], -0.001)


def test_volatility_target_scale_is_causal_and_bounded():
    returns = _returns(periods=180)
    targets = pd.DataFrame(1.0 / returns.shape[1], index=returns.index, columns=returns.columns)
    net, turnover, scale, base = apply_causal_volatility_target(
        returns, targets, target_vol=0.10, lookback=60
    )
    assert np.allclose(scale.iloc[:60], 1.0)
    assert (scale >= 0.5).all() and (scale <= 1.5).all()
    assert len(net) == len(base)
    assert (turnover >= 0).all()


def test_deflated_sharpe_and_cpcv_diagnostics():
    returns = _returns(periods=360)
    strategy = returns.mean(axis=1) - 0.0001
    dsr = deflated_sharpe_ratio(strategy, n_trials=20)
    assert set(dsr) >= {"z_stat", "p_value", "daily_sharpe", "n_obs"}
    assert 0.0 <= dsr["p_value"] <= 1.0
    assert 0.0 <= dsr["psr_vs_zero"] <= 1.0

    cpcv = cpcv_cluster_validation(
        returns, n_blocks=3, n_test_blocks=1, purged_days=2, cost_bps=5.0
    )
    assert cpcv["n_paths"] == 3
    assert 0.0 <= cpcv["fraction_positive"] <= 1.0
    assert cpcv["min_sharpe"] <= cpcv["median_sharpe"] <= cpcv["max_sharpe"]
