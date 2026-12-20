"""Tests for the risk-budget and alternative-allocator factor optimizer v2."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp_backtest.factor_optimizer import (  # noqa: E402
    CLUSTER_CAPS,
    FACTOR_CLUSTERS,
    CLUSTER_RISK_CAPS,
    apply_causal_volatility_target,
    cluster_max_sharpe_weights,
    ledoit_wolf_covariance,
)
from perp_backtest.factor_optimizer_v2 import (  # noqa: E402
    TREND_MECHANISM_GROUPS,
    _cluster_components,
    apply_causal_volatility_target_with_band,
    bootstrap_cluster_weights_v2,
    build_walk_forward_weights_v2,
    capped_max_sharpe_with_risk_caps,
    cluster_weights_v2,
    risk_contribution_shares,
    risk_parity_weights,
)
from perp_backtest.factor_optimizer import walk_forward_folds  # noqa: E402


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


def test_risk_contribution_shares_sum_to_one():
    covariance = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.01]])
    weights = np.array([0.5, 0.3, 0.2])
    shares = risk_contribution_shares(weights, covariance)
    assert np.isclose(shares.sum(), 1.0)
    assert np.isclose(shares[0], 0.5 * (covariance @ weights)[0] / (weights @ covariance @ weights))


def test_risk_capped_max_sharpe_respects_weight_and_risk_caps():
    returns = _returns()
    covariance, _ = ledoit_wolf_covariance(returns.iloc[:, :4])
    mean = returns.iloc[:, :4].mean().to_numpy()
    caps = np.array([0.5, 0.5, 0.25, 0.10])
    risk_caps = np.array([np.inf, 0.30, np.inf, np.inf])
    weights = capped_max_sharpe_with_risk_caps(mean, covariance, caps, risk_caps)
    assert np.isclose(weights.sum(), 1.0)
    assert (weights >= -1e-10).all()
    assert (weights <= caps + 1e-8).all()
    assert risk_contribution_shares(weights, covariance)[1] <= 0.30 + 1e-5


def test_risk_parity_is_capped_and_sums_to_one():
    covariance = np.array(
        [
            [0.04, 0.01, 0.0, 0.0],
            [0.01, 0.09, 0.02, 0.0],
            [0.0, 0.02, 0.01, 0.0],
            [0.0, 0.0, 0.0, 0.02],
        ]
    )
    caps = np.array([0.5, 0.5, 0.25, 0.10])
    weights = risk_parity_weights(covariance, caps)
    assert np.isclose(weights.sum(), 1.0)
    assert (weights >= -1e-10).all()
    assert (weights <= caps + 1e-8).all()


def test_v2_riskcap_reproduces_the_canonical_default():
    returns = _returns()
    current = cluster_max_sharpe_weights(returns)
    v2 = cluster_weights_v2(returns, method="max_sharpe", risk_caps=CLUSTER_RISK_CAPS)
    assert np.allclose(v2.to_numpy(), current.to_numpy(), atol=1e-10)
    legacy = cluster_max_sharpe_weights(returns, risk_caps={})
    assert np.allclose(legacy.to_numpy(), cluster_weights_v2(returns).to_numpy(), atol=1e-10)


def test_v2_risk_cap_changes_weights_and_respects_risk_budget():
    returns = _returns(periods=720, seed=3)
    current = cluster_weights_v2(returns, method="max_sharpe")
    capped = cluster_weights_v2(returns, method="max_sharpe", risk_caps={"trend": 0.35})
    assert np.isclose(capped.sum(), 1.0)
    assert (capped >= -1e-10).all()
    assert not np.allclose(current.to_numpy(), capped.to_numpy())
    cluster_panel, _, _ = _cluster_components(returns, FACTOR_CLUSTERS, None)
    covariance, _ = ledoit_wolf_covariance(cluster_panel)
    cluster_weights = np.array(
        [capped[list(FACTOR_CLUSTERS[name])].sum() for name in FACTOR_CLUSTERS]
    )
    assert risk_contribution_shares(cluster_weights, covariance)[1] <= 0.35 + 1e-5


def test_trend_mechanism_groups_and_method_average_produce_valid_weights():
    returns = _returns()
    grouped = cluster_weights_v2(returns, method="max_sharpe", trend_groups=TREND_MECHANISM_GROUPS)
    averaged = cluster_weights_v2(returns, method="method_average")
    assert np.isclose(grouped.sum(), 1.0)
    assert np.isclose(averaged.sum(), 1.0)
    assert (grouped >= -1e-10).all()
    assert (averaged >= -1e-10).all()
    for cluster, names in FACTOR_CLUSTERS.items():
        assert grouped[list(names)].sum() <= CLUSTER_CAPS[cluster] + 1e-7


def test_bootstrap_and_walk_forward_v2_are_valid_and_causal():
    returns = _returns(periods=400, seed=1)
    weights = bootstrap_cluster_weights_v2(returns.iloc[:300], n_boot=2, block_length=20, seed=1)
    assert np.isclose(weights.sum(), 1.0)
    folds = walk_forward_folds(returns.index, first_test="2020-06-01", step_months=2)
    wf = build_walk_forward_weights_v2(
        returns, folds, bootstrap=False, method="max_sharpe", risk_caps={"trend": 0.45}
    )
    first = folds[0]
    assert np.isclose(wf.loc[first.test_start : first.test_end].iloc[0].sum(), 1.0)
    assert wf.loc[: first.train_start - pd.Timedelta(days=1)].isna().all().all()


def test_vol_target_band_zero_reproduces_base_implementation():
    returns = _returns(periods=200)
    targets = pd.DataFrame(1.0 / returns.shape[1], index=returns.index, columns=returns.columns)
    base_net, base_turnover, base_scale, _ = apply_causal_volatility_target(
        returns, targets, target_vol=0.10, lookback=60
    )
    band_net, band_turnover, band_scale = apply_causal_volatility_target_with_band(
        returns, targets, target_vol=0.10, lookback=60, scale_update_band=0.0
    )
    assert np.allclose(base_net.to_numpy(), band_net.to_numpy())
    assert np.allclose(base_turnover.to_numpy(), band_turnover.to_numpy())
    assert np.allclose(base_scale.to_numpy(), band_scale.to_numpy())
