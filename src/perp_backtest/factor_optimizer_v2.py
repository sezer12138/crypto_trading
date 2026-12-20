"""Research extensions for the eleven-factor portfolio optimizer.

The promoted default (``factor_optimizer.py``) already includes the trend
cluster's 45% risk-contribution cap.  This module keeps the additional
portfolio-construction experiments used during that selection:

* optional **trend mechanism groups** (slow trend, breakout, momentum) with
  within-group ERC and group-level ERC;
* alternative cluster allocators (capped risk parity, inverse volatility and
  an average of methods);
* optional standard-error shrinkage of cluster expected returns;
* a volatility-target variant with a scale no-trade band.

All functions are causal when used inside the existing walk-forward loop: they
only read the training slice passed to them.  ``scripts/optimize_factor_portfolio_v2.py``
compares these variants on the refetched 2026-12-19 factor panel.
"""

from __future__ import annotations


import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .factor_optimizer import (
    CLUSTER_CAPS,
    FACTOR_CLUSTERS,
    capped_max_sharpe_with_risk_caps,
    erc_weights,
    ledoit_wolf_covariance,
    project_capped_simplex,
    risk_contribution_shares,
    simulate_dynamic_weights,
)

TREND_MECHANISM_GROUPS: dict[str, tuple[str, ...]] = {
    "slow": (
        "turtle",
        "quality_momentum_lowvol",
        "regime_trend_blend",
        "multihorizon_trend",
    ),
    "breakout": ("keltner_breakout", "range_expansion"),
    "momentum": ("dual_momentum", "momentum"),
}


def risk_parity_weights(covariance: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Equal-risk cluster weights subject to the cluster weight caps (ERC)."""
    covariance = np.asarray(covariance, dtype=float)
    caps = np.asarray(caps, dtype=float)
    p = covariance.shape[0]
    target = 1.0 / p

    def risk_shares(weights: np.ndarray) -> np.ndarray:
        return risk_contribution_shares(weights, covariance)

    def objective(weights: np.ndarray) -> float:
        shares = risk_shares(weights)
        return float(np.sum((shares - target) ** 2))

    def objective_jac(weights: np.ndarray) -> np.ndarray:
        shares = risk_shares(weights)
        cw = covariance @ weights
        variance = float(weights @ cw)
        # Jacobian of the risk-share vector: J[i, k] = d share_i / d w_k.
        jacobian = (
            np.eye(p) * cw.reshape(-1, 1) + weights.reshape(-1, 1) * covariance
        ) / variance - shares.reshape(-1, 1) * 2.0 * cw.reshape(1, -1) / variance
        return 2.0 * jacobian.T @ (shares - target)

    starts = [
        project_capped_simplex(erc_weights(covariance), caps),
        project_capped_simplex(np.full(p, 1.0 / p), caps),
    ]
    solutions = []
    for start in starts:
        result = minimize(
            objective,
            start,
            jac=objective_jac,
            method="SLSQP",
            bounds=[(0.0, float(cap)) for cap in caps],
            constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}],
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        if result.success:
            weights = np.clip(result.x, 0.0, caps)
            weights = weights / weights.sum()
            solutions.append((objective(weights), weights))
    if not solutions:
        raise RuntimeError("capped risk-parity solver did not converge")
    solutions.sort(key=lambda item: item[0])
    return solutions[0][1]


def inverse_volatility_weights(covariance: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Inverse-volatility cluster weights projected onto the same caps."""
    covariance = np.asarray(covariance, dtype=float)
    vols = np.sqrt(np.diag(covariance))
    raw = 1.0 / vols
    raw = raw / raw.sum()
    return project_capped_simplex(raw, np.asarray(caps, dtype=float))


def _cluster_components(
    returns: pd.DataFrame,
    clusters: dict[str, tuple[str, ...]],
    trend_groups: dict[str, tuple[str, ...]] | None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute cluster return panels and within-cluster weights.

    With ``trend_groups`` supplied, the trend cluster first gets equal risk
    allocation across mechanism groups (ERC), and each group is split among
    its sleeves by ERC again.
    """
    cluster_returns = {}
    within: dict[str, np.ndarray] = {}
    for cluster, names in clusters.items():
        names = list(names)
        sub = returns[names]
        if cluster == "trend" and trend_groups:
            group_weights: list[np.ndarray] = []
            group_returns = []
            for group_names in trend_groups.values():
                group_names = list(group_names)
                group_sub = returns[group_names]
                if len(group_names) == 1:
                    group_w = np.ones(1)
                else:
                    group_cov, _ = ledoit_wolf_covariance(group_sub)
                    group_w = erc_weights(group_cov)
                group_weights.append(group_w)
                group_returns.append(group_sub.to_numpy() @ group_w)
            group_panel = np.column_stack(group_returns)
            group_cov, _ = ledoit_wolf_covariance(pd.DataFrame(group_panel))
            group_alloc = erc_weights(group_cov)
            positions = {name: i for i, name in enumerate(names)}
            ew = np.zeros(len(names), dtype=float)
            for group_index, (group_names, group_w) in enumerate(
                zip(trend_groups.values(), group_weights)
            ):
                for name, inner in zip(group_names, group_w):
                    ew[positions[name]] = float(group_alloc[group_index] * inner)
            within[cluster] = ew
            cluster_returns[cluster] = sub.to_numpy() @ ew
        else:
            if len(names) == 1:
                ew = np.ones(1)
            else:
                covariance, _ = ledoit_wolf_covariance(sub)
                ew = erc_weights(covariance)
            within[cluster] = ew
            cluster_returns[cluster] = sub.to_numpy() @ ew
    panel = pd.DataFrame(cluster_returns)
    panel = panel[[name for name in clusters]]
    return panel, within, {k: v for k, v in within.items()}


def cluster_weights_v2(
    returns: pd.DataFrame,
    *,
    clusters: dict[str, tuple[str, ...]] | None = None,
    caps: dict[str, float] | None = None,
    method: str = "max_sharpe",
    risk_caps: dict[str, float] | None = None,
    trend_groups: dict[str, tuple[str, ...]] | None = None,
    mean_shrink_se: float = 0.0,
) -> pd.Series:
    """Fit cluster and sleeve weights with the second-generation options.

    ``method`` is one of ``max_sharpe``, ``risk_parity``, ``inverse_vol`` or
    ``method_average``.  ``risk_caps`` maps a cluster name to a maximum risk
    contribution share and applies to the max-Sharpe component only.
    ``mean_shrink_se`` subtracts this many standard errors from each cluster's
    sample mean before the max-Sharpe step (0 disables it).
    """
    clusters = FACTOR_CLUSTERS if clusters is None else clusters
    caps = CLUSTER_CAPS if caps is None else caps
    order = tuple(clusters)
    if any(set(clusters[name]) - set(returns.columns) for name in order):
        raise ValueError("returns do not contain every cluster sleeve")
    valid_methods = {"max_sharpe", "risk_parity", "inverse_vol", "method_average"}
    if method not in valid_methods:
        raise ValueError(f"unknown method: {method}")

    cluster_panel, within, _ = _cluster_components(returns, clusters, trend_groups)
    covariance, _ = ledoit_wolf_covariance(cluster_panel)
    mean = cluster_panel.mean(axis=0).to_numpy(dtype=float)
    cap_array = np.array([caps[name] for name in order], dtype=float)
    if mean_shrink_se:
        standard_error = np.sqrt(np.diag(covariance) / len(cluster_panel))
        mean = mean - float(mean_shrink_se) * standard_error
    risk_array = None
    if risk_caps:
        risk_array = np.array([risk_caps.get(name, np.inf) for name in order], dtype=float)

    def max_sharpe_weights() -> np.ndarray:
        return capped_max_sharpe_with_risk_caps(mean, covariance, cap_array, risk_array)

    if method == "max_sharpe":
        cluster_weight = max_sharpe_weights()
    elif method == "risk_parity":
        cluster_weight = risk_parity_weights(covariance, cap_array)
    elif method == "inverse_vol":
        cluster_weight = inverse_volatility_weights(covariance, cap_array)
    else:
        candidates = [
            max_sharpe_weights(),
            risk_parity_weights(covariance, cap_array),
            inverse_volatility_weights(covariance, cap_array),
        ]
        cluster_weight = np.mean(candidates, axis=0)
        cluster_weight = project_capped_simplex(cluster_weight, cap_array)

    result = pd.Series(0.0, index=returns.columns)
    for j, cluster in enumerate(order):
        result[list(clusters[cluster])] = float(cluster_weight[j]) * within[cluster]
    return result


def bootstrap_cluster_weights_v2(
    returns: pd.DataFrame,
    *,
    n_boot: int = 100,
    block_length: int = 20,
    seed: int = 42,
    clusters: dict[str, tuple[str, ...]] | None = None,
    caps: dict[str, float] | None = None,
    method: str = "max_sharpe",
    risk_caps: dict[str, float] | None = None,
    trend_groups: dict[str, tuple[str, ...]] | None = None,
    mean_shrink_se: float = 0.0,
) -> pd.Series:
    """Circular block-bootstrap average of the v2 cluster weights."""
    clusters = FACTOR_CLUSTERS if clusters is None else clusters
    caps = CLUSTER_CAPS if caps is None else caps
    if n_boot < 1 or block_length < 1:
        raise ValueError("n_boot and block_length must be positive")
    rng = np.random.default_rng(seed)
    n = len(returns)
    blocks = int(np.ceil(n / block_length))
    samples = []
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=blocks)
        indices = np.concatenate([(start + np.arange(block_length)) % n for start in starts])[:n]
        samples.append(
            cluster_weights_v2(
                returns.iloc[indices],
                clusters=clusters,
                caps=caps,
                method=method,
                risk_caps=risk_caps,
                trend_groups=trend_groups,
                mean_shrink_se=mean_shrink_se,
            )
        )
    result = pd.concat(samples, axis=1).mean(axis=1)
    return result / result.sum()


def build_walk_forward_weights_v2(
    returns: pd.DataFrame,
    folds,
    *,
    bootstrap: bool = True,
    n_boot: int = 100,
    block_length: int = 20,
    seed: int = 42,
    clusters: dict[str, tuple[str, ...]] | None = None,
    caps: dict[str, float] | None = None,
    method: str = "max_sharpe",
    risk_caps: dict[str, float] | None = None,
    trend_groups: dict[str, tuple[str, ...]] | None = None,
    mean_shrink_se: float = 0.0,
) -> pd.DataFrame:
    """Fit each fold on its training rows and freeze the test-window weights."""
    clusters = FACTOR_CLUSTERS if clusters is None else clusters
    caps = CLUSTER_CAPS if caps is None else caps
    weights = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    for fold_number, fold in enumerate(folds):
        train = returns.loc[fold.train_start : fold.train_end]
        if bootstrap:
            fitted = bootstrap_cluster_weights_v2(
                train,
                n_boot=n_boot,
                block_length=block_length,
                seed=seed + fold_number,
                clusters=clusters,
                caps=caps,
                method=method,
                risk_caps=risk_caps,
                trend_groups=trend_groups,
                mean_shrink_se=mean_shrink_se,
            )
        else:
            fitted = cluster_weights_v2(
                train,
                clusters=clusters,
                caps=caps,
                method=method,
                risk_caps=risk_caps,
                trend_groups=trend_groups,
                mean_shrink_se=mean_shrink_se,
            )
        weights.loc[fold.test_start : fold.test_end] = fitted.to_numpy()
    return weights


def apply_causal_volatility_target_with_band(
    returns: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    target_vol: float = 0.10,
    lookback: int = 60,
    lower_scale: float = 0.5,
    upper_scale: float = 1.5,
    scale_update_band: float = 0.0,
    scale_update_every: int = 1,
    cost_bps: float = 5.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Causal volatility target with a no-trade band on the exposure scale.

    ``scale_update_band=0`` and ``scale_update_every=1`` reproduce the base
    implementation.  The band is relative: scale changes smaller than this
    fraction of the current scale are ignored.  ``scale_update_every`` limits
    updates to every N-th row.
    """
    if target_vol <= 0 or lookback < 2 or lower_scale <= 0 or upper_scale < lower_scale:
        raise ValueError("invalid volatility-target parameters")
    if scale_update_band < 0 or scale_update_every < 1:
        raise ValueError("invalid scale-update parameters")
    mask = target_weights.notna().any(axis=1)
    if not mask.any():
        raise ValueError("target_weights has no active rows")
    start = mask[mask].index.min()
    tw = target_weights.loc[start:]
    rr = returns.loc[start:]
    base_net, _ = simulate_dynamic_weights(rr, tw, cost_bps=cost_bps)
    realized = base_net.rolling(lookback, min_periods=lookback).std() * np.sqrt(365.0)
    raw = (target_vol / realized).clip(lower_scale, upper_scale).shift(1).fillna(1.0)
    raw_values = raw.to_numpy(dtype=float)
    smooth = np.ones(len(raw_values), dtype=float)
    current = 1.0
    for i, target in enumerate(raw_values):
        if i % scale_update_every == 0 and abs(target / current - 1.0) > scale_update_band:
            current = float(target)
        smooth[i] = current
    scale = pd.Series(smooth, index=tw.index, name="scale")
    net, turnover = simulate_dynamic_weights(rr, tw.mul(scale, axis=0), cost_bps=cost_bps)
    return net, turnover, scale


__all__ = [
    "TREND_MECHANISM_GROUPS",
    "apply_causal_volatility_target_with_band",
    "bootstrap_cluster_weights_v2",
    "build_walk_forward_weights_v2",
    "capped_max_sharpe_with_risk_caps",
    "cluster_weights_v2",
    "inverse_volatility_weights",
    "risk_contribution_shares",
    "risk_parity_weights",
]
