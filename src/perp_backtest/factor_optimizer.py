"""Robust portfolio construction for the eleven-factor core plus alt-alpha sleeves.

The design follows four layers:

1. cluster risk budgets: carry, trend (including Momentum), reversal/flow, low-beta
   and the optional P top-30 / VWAP-dip event clusters, plus caps on their
   contribution to portfolio variance;
2. Ledoit-Wolf covariance shrinkage, within-cluster ERC, and capped max Sharpe;
3. circular block-bootstrap averaging of the fitted weights;
4. causal walk-forward weights and optional portfolio volatility targeting.

Weights are fitted only on the training window of each walk-forward fold.  No
weight uses returns at or after the test date.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from hf.portfolio import series_metrics

FACTOR_CLUSTERS: dict[str, tuple[str, ...]] = {
    "carry": ("spot_perp_carry",),
    "trend": (
        "turtle",
        "quality_momentum_lowvol",
        "regime_trend_blend",
        "multihorizon_trend",
        "keltner_breakout",
        "dual_momentum",
        "range_expansion",
        "momentum",
    ),
    "reversal_flow": ("triple_reversion_flow",),
    "low_beta": ("low_beta_trend",),
}
CLUSTER_ORDER = tuple(FACTOR_CLUSTERS)
# Maximum cluster weights.  Carry is intentionally capped at 50%; the other
# caps prevent a single cluster from taking over the remaining budget.
CLUSTER_CAPS = {"carry": 0.50, "trend": 0.50, "reversal_flow": 0.25, "low_beta": 0.10}
# Core-cluster risk caps: the 2026-12-20 (pre-alt-alpha) default.
CLUSTER_RISK_CAPS = {"trend": 0.45}

# The current default adds two research-validated alpha sleeves in separate
# clusters.  Keep the original eleven-factor constants above intact for the
# historical reports and research scripts.
ALT_ALPHA_CLUSTERS: dict[str, tuple[str, ...]] = {
    "p_top30": ("p_top30",),
    "vwap_event": ("vwap_event",),
}
DEFAULT_FACTOR_CLUSTERS = {**FACTOR_CLUSTERS, **ALT_ALPHA_CLUSTERS}
DEFAULT_CLUSTER_CAPS = {
    **CLUSTER_CAPS,
    "p_top30": 0.20,
    "vwap_event": 0.20,
}
DEFAULT_CLUSTER_RISK_CAPS = {
    **CLUSTER_RISK_CAPS,
    # The 2026-12-21 review found that reversal_flow consumed about 39% of
    # portfolio variance at a 19% weight and had no risk cap.  This is a risk
    # control change, not an alpha or sleeve-parameter change.
    "reversal_flow": 0.25,
    "p_top30": 0.20,
    "vwap_event": 0.20,
}


def ledoit_wolf_covariance(returns: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf linear shrinkage toward the scaled-identity target."""
    x = returns.to_numpy(dtype=float)
    n, p = x.shape
    if n < 2 or p < 1:
        raise ValueError("need at least two observations")
    centered = x - x.mean(axis=0)
    sample = centered.T @ centered / n
    mu = float(np.trace(sample) / p)
    delta = float(np.sum((sample - mu * np.eye(p)) ** 2) / p)
    x2 = centered**2
    beta = 0.0
    for i in range(p):
        for j in range(p):
            beta += float(np.sum(x2[:, i] * x2[:, j]))
    beta = (beta / n - float(np.sum(sample**2))) / (n * p)
    shrinkage = float(np.clip(beta / delta, 0.0, 1.0)) if delta > 0 else 0.0
    shrunk = (1.0 - shrinkage) * sample + shrinkage * mu * np.eye(p)
    return shrunk, shrinkage


def erc_weights(covariance: np.ndarray, max_iter: int = 200, tol: float = 1e-10) -> np.ndarray:
    """Equal-risk-contribution weights via the convex log-barrier problem.

    Minimizing ``0.5 w'Cw - sum(log(w))`` gives ``w_i (Cw)_i`` equal for all
    assets; normalizing those weights produces the ERC allocation.
    """
    covariance = np.asarray(covariance, dtype=float)
    p = covariance.shape[0]
    if p == 1:
        return np.ones(1)
    diagonal = np.diag(covariance)
    if np.any(diagonal <= 0) or not np.isfinite(diagonal).all():
        raise ValueError("ERC requires positive variances")
    weights = 1.0 / np.sqrt(diagonal)
    weights /= weights.sum()
    for _ in range(max_iter):
        gradient = covariance @ weights - 1.0 / weights
        if np.linalg.norm(gradient) < tol:
            break
        hessian = covariance + np.diag(1.0 / weights**2)
        direction = np.linalg.solve(hessian, -gradient)
        step = 1.0
        objective = 0.5 * weights @ covariance @ weights - np.log(weights).sum()
        while np.any(weights + step * direction <= 0):
            step *= 0.5
        while (
            0.5 * (weights + step * direction) @ covariance @ (weights + step * direction)
            - np.log(weights + step * direction).sum()
            > objective
        ):
            step *= 0.5
        weights = weights + step * direction
    return weights / weights.sum()


def project_capped_simplex(values: np.ndarray, caps: np.ndarray, lower: float = 0.0) -> np.ndarray:
    """Project a vector onto ``lower <= w_i <= caps_i`` and ``sum(w) == 1``."""
    values = np.asarray(values, dtype=float)
    caps = np.asarray(caps, dtype=float)
    if caps.shape != values.shape:
        raise ValueError("caps and values must have the same shape")
    if lower * len(values) > 1.0 or caps.sum() < 1.0:
        raise ValueError("infeasible box simplex")
    lo = float(values.min() - caps.max() - 1.0)
    hi = float(values.max() - lower + 1.0)
    for _ in range(100):
        tau = (lo + hi) / 2.0
        projected = np.clip(values - tau, lower, caps)
        if projected.sum() > 1.0:
            lo = tau
        else:
            hi = tau
    return np.clip(values - (lo + hi) / 2.0, lower, caps)


def risk_contribution_shares(weights: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Return each component's share of total variance (may be negative)."""
    w = np.asarray(weights, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    variance = float(w @ cov @ w)
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("portfolio variance must be positive")
    return w * (cov @ w) / variance


def _risk_contribution_and_gradient(
    weights: np.ndarray, covariance: np.ndarray, index: int
) -> tuple[float, np.ndarray]:
    """One cluster's risk share and its gradient with respect to weights."""
    w = weights
    cov = covariance
    cw = cov @ w
    variance = float(w @ cw)
    share = float(w[index] * cw[index] / variance)
    gradient = (
        np.eye(len(w))[index] * cw[index] + w[index] * cov[:, index]
    ) / variance - share * 2.0 * cw / variance
    return share, gradient


def _risk_cap_starts(
    baseline: np.ndarray,
    caps: np.ndarray,
    cap_indices: list[int],
) -> list[np.ndarray]:
    """Deterministic starting points for the constrained solver."""
    starts = [baseline, project_capped_simplex(np.full(len(baseline), 1.0 / len(baseline)), caps)]
    for index in cap_indices:
        start = np.zeros(len(baseline), dtype=float)
        other = [j for j in range(len(baseline)) if j != index]
        start[other] = caps[other]
        remaining = 1.0 - start[other].sum()
        if 0.0 <= remaining <= caps[index]:
            start[index] = remaining
            starts.append(start)
    return starts


def capped_max_sharpe_with_risk_caps(
    mean: np.ndarray,
    covariance: np.ndarray,
    caps: np.ndarray,
    risk_caps: np.ndarray | list[float] | None = None,
    *,
    max_iter: int = 1000,
) -> np.ndarray:
    """Max Sharpe subject to weight caps and upper bounds on risk shares.

    ``risk_caps`` has one entry per cluster.  ``np.inf`` means no cap.  The
    solver starts at the ordinary capped max-Sharpe weight and only invokes
    SLSQP when at least one risk cap is violated.
    """
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    caps = np.asarray(caps, dtype=float)
    baseline = capped_max_sharpe(mean, covariance, caps)
    if risk_caps is None:
        return baseline

    risk_caps_array = np.asarray(risk_caps, dtype=float)
    if risk_caps_array.shape != (len(mean),):
        raise ValueError("risk_caps must have one entry per cluster")
    shares = risk_contribution_shares(baseline, covariance)
    if np.all(shares <= risk_caps_array + 1e-9):
        return baseline

    p = len(mean)
    indices = [i for i, cap in enumerate(risk_caps_array) if np.isfinite(cap)]

    def negative_sharpe(weights: np.ndarray) -> float:
        vol = math.sqrt(float(weights @ covariance @ weights))
        return -float(weights @ mean) / vol

    def negative_sharpe_jac(weights: np.ndarray) -> np.ndarray:
        vol = math.sqrt(float(weights @ covariance @ weights))
        cw = covariance @ weights
        return -(mean / vol - float(weights @ mean) * cw / vol**3)

    constraints: list[dict] = [
        {"type": "eq", "fun": lambda w: float(w.sum() - 1.0), "jac": lambda w: np.ones(p)}
    ]
    for index in indices:
        cap = float(risk_caps_array[index])

        def cap_fun(weights: np.ndarray, index: int = index, cap: float = cap) -> float:
            share, _ = _risk_contribution_and_gradient(weights, covariance, index)
            return cap - share

        def cap_jac(weights: np.ndarray, index: int = index) -> np.ndarray:
            _, gradient = _risk_contribution_and_gradient(weights, covariance, index)
            return -gradient

        constraints.append({"type": "ineq", "fun": cap_fun, "jac": cap_jac})

    feasible: list[tuple[float, np.ndarray]] = []

    def try_start(start: np.ndarray) -> None:
        result = minimize(
            negative_sharpe,
            start,
            jac=negative_sharpe_jac,
            method="SLSQP",
            bounds=[(0.0, float(cap)) for cap in caps],
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": max_iter},
        )
        if not result.success:
            return
        weights = np.clip(result.x, 0.0, caps)
        weights = weights / weights.sum()
        achieved = risk_contribution_shares(weights, covariance)
        if np.all(achieved <= risk_caps_array + 1e-6):
            feasible.append((negative_sharpe(weights), weights))

    for start in _risk_cap_starts(baseline, caps, indices):
        try_start(start)

    # SLSQP can miss a feasible point when the max-Sharpe baseline sits at a
    # weight cap and the risk-share constraint is highly nonlinear.  Add a
    # deterministic set of projected random starts only on that failure path.
    # The seed is fixed so the weight fit remains reproducible.
    if not feasible:
        rng = np.random.default_rng(20261221)
        for _ in range(64):
            raw = rng.random(p) * caps
            try_start(project_capped_simplex(raw, caps))
            if feasible:
                break

    if not feasible:
        raise RuntimeError("risk-capped max-Sharpe solver did not find a feasible solution")
    feasible.sort(key=lambda item: item[0])
    return feasible[0][1]


def capped_max_sharpe(
    mean: np.ndarray,
    covariance: np.ndarray,
    caps: np.ndarray,
    *,
    max_iter: int = 500,
) -> np.ndarray:
    """Max Sharpe long-only weights with per-component upper caps."""
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    caps = np.asarray(caps, dtype=float)
    weights = project_capped_simplex(np.full(len(mean), 1.0 / len(mean)), caps)
    best = weights.copy()
    best_sharpe = float(weights @ mean / np.sqrt(weights @ covariance @ weights))
    step = 0.2
    for _ in range(max_iter):
        vol = float(np.sqrt(weights @ covariance @ weights))
        gradient = mean / vol - (weights @ mean) * (covariance @ weights) / vol**3
        norm = float(np.linalg.norm(gradient))
        if norm == 0:
            break
        candidate = project_capped_simplex(weights + step * gradient / norm, caps)
        sharpe = float(candidate @ mean / np.sqrt(candidate @ covariance @ candidate))
        if sharpe > best_sharpe:
            weights = candidate
            best_sharpe = sharpe
            best = candidate.copy()
            step = min(step * 1.2, 1.0)
        else:
            step *= 0.5
            if step < 1e-8:
                break
    return best


def cluster_max_sharpe_weights(
    returns: pd.DataFrame,
    *,
    clusters: dict[str, tuple[str, ...]] | None = None,
    caps: dict[str, float] | None = None,
    risk_caps: dict[str, float] | None = CLUSTER_RISK_CAPS,
) -> pd.Series:
    """Within-cluster ERC then capped cluster max-Sharpe, using shrunk covariances.

    The default also caps each cluster's risk-contribution share (trend 45%).
    Pass ``risk_caps={}`` to recover the pre-promotion weight-only optimizer.
    """
    clusters = FACTOR_CLUSTERS if clusters is None else clusters
    caps = CLUSTER_CAPS if caps is None else caps
    order = tuple(clusters)
    missing = [name for name in order if not set(clusters[name]).issubset(returns.columns)]
    if missing:
        raise ValueError(f"missing clusters: {missing}")
    within: dict[str, np.ndarray] = {}
    cluster_returns = []
    for cluster in order:
        names = list(clusters[cluster])
        sub = returns[names]
        if len(names) == 1:
            ew = np.ones(1)
        else:
            covariance, _ = ledoit_wolf_covariance(sub)
            ew = erc_weights(covariance)
        within[cluster] = ew
        cluster_returns.append(sub.to_numpy() @ ew)
    cluster_panel = np.column_stack(cluster_returns)
    covariance, _ = ledoit_wolf_covariance(pd.DataFrame(cluster_panel))
    mean = cluster_panel.mean(axis=0)
    cap_array = np.array([caps[name] for name in order], dtype=float)
    if risk_caps:
        risk_array = np.array([risk_caps.get(name, np.inf) for name in order], dtype=float)
        cluster_weights = capped_max_sharpe_with_risk_caps(mean, covariance, cap_array, risk_array)
    else:
        cluster_weights = capped_max_sharpe(mean, covariance, cap_array)
    weights = pd.Series(0.0, index=returns.columns)
    for cluster, cluster_weight in zip(order, cluster_weights):
        for name, inner in zip(clusters[cluster], within[cluster]):
            weights[name] = float(cluster_weight * inner)
    return weights


def bootstrap_cluster_weights(
    returns: pd.DataFrame,
    *,
    n_boot: int = 100,
    block_length: int = 20,
    seed: int = 42,
    clusters: dict[str, tuple[str, ...]] | None = None,
    caps: dict[str, float] | None = None,
    risk_caps: dict[str, float] | None = CLUSTER_RISK_CAPS,
) -> pd.Series:
    """Circular block-bootstrap average of the cluster weights."""
    if n_boot < 1 or block_length < 1:
        raise ValueError("n_boot and block_length must be positive")
    rng = np.random.default_rng(seed)
    n = len(returns)
    blocks = int(np.ceil(n / block_length))
    samples = []
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=blocks)
        indices = np.concatenate([(start + np.arange(block_length)) % n for start in starts])[:n]
        weights = cluster_max_sharpe_weights(
            returns.iloc[indices],
            clusters=clusters,
            caps=caps,
            risk_caps=risk_caps,
        )
        samples.append(weights)
    return pd.concat(samples, axis=1).mean(axis=1).pipe(lambda s: s / s.sum())


@dataclass(frozen=True)
class WalkForwardFold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def walk_forward_folds(
    index: pd.DatetimeIndex,
    *,
    first_test: str = "2022-01-01",
    step_months: int = 6,
    window_years: float | None = None,
) -> list[WalkForwardFold]:
    """Calendar half-year walk-forward folds (expanding by default)."""
    first_test_ts = pd.Timestamp(first_test, tz=index.tz)
    folds: list[WalkForwardFold] = []
    start = first_test_ts
    while start <= index.max():
        test_end = min(
            start + pd.DateOffset(months=step_months) - pd.Timedelta(days=1), index.max()
        )
        train_end = start - pd.Timedelta(days=1)
        if window_years is None:
            train_start = index.min()
        else:
            train_start = train_end - pd.DateOffset(years=window_years) + pd.Timedelta(days=1)
            train_start = max(train_start, index.min())
        if train_start <= train_end:
            folds.append(
                WalkForwardFold(
                    pd.Timestamp(train_start),
                    pd.Timestamp(train_end),
                    pd.Timestamp(start),
                    pd.Timestamp(test_end),
                )
            )
        start = start + pd.DateOffset(months=step_months)
    return folds


def build_walk_forward_weights(
    returns: pd.DataFrame,
    folds: list[WalkForwardFold],
    *,
    bootstrap: bool = False,
    n_boot: int = 100,
    block_length: int = 20,
    seed: int = 42,
    clusters: dict[str, tuple[str, ...]] | None = None,
    caps: dict[str, float] | None = None,
    risk_caps: dict[str, float] | None = CLUSTER_RISK_CAPS,
) -> pd.DataFrame:
    """Fit each fold on its training rows and write the frozen test-period weights."""
    weights = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    for fold_number, fold in enumerate(folds):
        train = returns.loc[fold.train_start : fold.train_end]
        if bootstrap:
            fitted = bootstrap_cluster_weights(
                train,
                n_boot=n_boot,
                block_length=block_length,
                seed=seed + fold_number,
                clusters=clusters,
                caps=caps,
                risk_caps=risk_caps,
            )
        else:
            fitted = cluster_max_sharpe_weights(
                train,
                clusters=clusters,
                caps=caps,
                risk_caps=risk_caps,
            )
        weights.loc[fold.test_start : fold.test_end] = fitted.to_numpy()
    return weights


def simulate_dynamic_weights(
    returns: pd.DataFrame, target_weights: pd.DataFrame, *, cost_bps: float = 5.0
) -> tuple[pd.Series, pd.Series]:
    """Daily-rebalance a time-varying target-weight schedule, charging turnover."""
    mask = target_weights.notna().any(axis=1)
    if not mask.any():
        raise ValueError("target_weights has no active rows")
    start = mask[mask].index.min()
    r = returns.loc[start:].to_numpy(dtype=float)
    targets = target_weights.loc[start:].ffill().to_numpy(dtype=float)
    if not np.isfinite(targets).all():
        raise ValueError("target_weights contains missing values after the first date")
    actual = targets[0].copy()
    net = np.zeros(len(r))
    turnover = np.zeros(len(r))
    for i in range(len(r)):
        if i > 0:
            turnover[i] = float(np.abs(targets[i] - actual).sum())
            actual = targets[i].copy()
        gross = float(actual @ r[i])
        cost = turnover[i] * cost_bps / 10_000.0
        net[i] = gross - cost
        if 1.0 + net[i] <= 0:
            raise ValueError("portfolio equity became non-positive")
        actual = actual * (1.0 + r[i]) / (1.0 + net[i])
    index = returns.loc[start:].index
    return pd.Series(net, index=index, name="net_return"), pd.Series(
        turnover, index=index, name="weight_turnover"
    )


def apply_causal_volatility_target(
    returns: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    target_vol: float = 0.10,
    lookback: int = 60,
    lower_scale: float = 0.5,
    upper_scale: float = 1.5,
    cost_bps: float = 5.0,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Scale daily target weights by trailing realised volatility, causally.

    Returns ``(net_returns, turnover, scale, base_net_returns)``.  The scale on
    date t is computed from returns through t-1 only; the first ``lookback``
    rows use scale 1.
    """
    base_net, base_turnover = simulate_dynamic_weights(returns, target_weights, cost_bps=cost_bps)
    realized = base_net.rolling(lookback, min_periods=lookback).std() * np.sqrt(365.0)
    scale = (target_vol / realized).clip(lower_scale, upper_scale).shift(1).fillna(1.0)
    scaled_targets = target_weights.mul(scale, axis=0)
    net, turnover = simulate_dynamic_weights(returns, scaled_targets, cost_bps=cost_bps)
    return net, turnover, scale, base_net


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def deflated_sharpe_ratio(returns: pd.Series, *, n_trials: int = 100) -> dict[str, float]:
    """Probabilistic / deflated Sharpe diagnostics on daily returns.

    The DSR benchmark is the expected maximum Sharpe under the null across
    ``n_trials`` trials (Bailey & López de Prado).  ``n_trials`` is an
    assumption: it should be the number of independent variants screened.
    Returns are per-period (daily) Sharpe, skewness and raw kurtosis.
    """
    series = pd.Series(returns).dropna()
    n = len(series)
    if n < 3:
        raise ValueError("need at least three returns")
    sr = float(series.mean() / series.std(ddof=1))
    skew = float(series.skew())
    kurtosis = float(series.kurtosis() + 3.0)  # pandas gives excess kurtosis
    if n_trials <= 1:
        sr_zero = 0.0
    else:
        log_n = math.log(n_trials)
        z = math.sqrt(2.0 * log_n)
        e_z_max = z - (math.log(log_n) + math.log(4.0 * math.pi)) / (2.0 * z)
        sr_zero = e_z_max / math.sqrt(n - 1)
    se = math.sqrt(
        max(
            (1.0 - skew * sr + ((kurtosis - 1.0) / 4.0) * sr * sr) / (n - 1),
            1e-12,
        )
    )
    z_stat = (sr - sr_zero) / se
    return {
        "n_obs": int(n),
        "daily_sharpe": sr,
        "annualised_sharpe": float(sr * math.sqrt(365.0)),
        "skewness": skew,
        "kurtosis": kurtosis,
        "n_trials": int(n_trials),
        "null_benchmark_daily_sharpe": float(sr_zero),
        "z_stat": float(z_stat),
        "p_value": float(1.0 - _normal_cdf(z_stat)),
        "psr_vs_zero": float(_normal_cdf(sr * math.sqrt(n - 1) / se)),
    }


def cpcv_cluster_validation(
    returns: pd.DataFrame,
    *,
    n_blocks: int = 6,
    n_test_blocks: int = 2,
    purged_days: int = 5,
    cost_bps: float = 5.0,
    clusters: dict[str, tuple[str, ...]] | None = None,
    caps: dict[str, float] | None = None,
    risk_caps: dict[str, float] | None = CLUSTER_RISK_CAPS,
) -> dict:
    """Combinatorial purged cross-validation for the cluster allocation.

    The full sample is split into contiguous blocks.  Each combination of
    ``n_test_blocks`` blocks is held out, a small purge removes adjacent
    training days, the remaining blocks are used to fit weights, and the test
    blocks are evaluated separately.  This is a cross-validation diagnostic,
    not a chronological trading record (walk-forward is the latter).
    """
    if n_test_blocks >= n_blocks or n_test_blocks < 1:
        raise ValueError("need 0 < n_test_blocks < n_blocks")
    positions = list(np.array_split(np.arange(len(returns)), n_blocks))
    rows = []
    for combo in itertools.combinations(range(n_blocks), n_test_blocks):
        test_positions = set().union(*(set(positions[i].tolist()) for i in combo))
        train_positions = set(range(len(returns))) - test_positions
        for block_index in combo:
            block = positions[block_index]
            for offset in range(1, purged_days + 1):
                if int(block[0]) - offset >= 0:
                    train_positions.discard(int(block[0]) - offset)
                if int(block[-1]) + offset < len(returns):
                    train_positions.discard(int(block[-1]) + offset)
        train = returns.iloc[sorted(train_positions)]
        weights = cluster_max_sharpe_weights(
            train,
            clusters=clusters,
            caps=caps,
            risk_caps=risk_caps,
        )
        parts = []
        for block_index in combo:
            block = returns.iloc[positions[block_index]]
            target = pd.DataFrame(
                np.tile(weights.to_numpy(), (len(block), 1)),
                index=block.index,
                columns=returns.columns,
            )
            net, _ = simulate_dynamic_weights(block, target, cost_bps=cost_bps)
            parts.append(net)
        path = pd.concat(parts)
        m = series_metrics(path)
        rows.append(
            {
                "test_blocks": list(combo),
                "sharpe": float(m["sharpe"]),
                "cagr_pct": float(m["cagr_pct"]),
                "max_drawdown_pct": float(m["max_drawdown_pct"]),
            }
        )
    sharpes = np.array([row["sharpe"] for row in rows])
    return {
        "n_blocks": n_blocks,
        "n_test_blocks": n_test_blocks,
        "purged_days": purged_days,
        "n_paths": len(rows),
        "mean_sharpe": float(sharpes.mean()),
        "median_sharpe": float(np.median(sharpes)),
        "min_sharpe": float(sharpes.min()),
        "max_sharpe": float(sharpes.max()),
        "p25_sharpe": float(np.quantile(sharpes, 0.25)),
        "p75_sharpe": float(np.quantile(sharpes, 0.75)),
        "fraction_positive": float((sharpes > 0).mean()),
        "paths": rows,
    }


__all__ = [
    "ALT_ALPHA_CLUSTERS",
    "CLUSTER_CAPS",
    "CLUSTER_ORDER",
    "CLUSTER_RISK_CAPS",
    "DEFAULT_CLUSTER_CAPS",
    "DEFAULT_CLUSTER_RISK_CAPS",
    "DEFAULT_FACTOR_CLUSTERS",
    "FACTOR_CLUSTERS",
    "WalkForwardFold",
    "apply_causal_volatility_target",
    "bootstrap_cluster_weights",
    "build_walk_forward_weights",
    "capped_max_sharpe",
    "capped_max_sharpe_with_risk_caps",
    "cluster_max_sharpe_weights",
    "cpcv_cluster_validation",
    "deflated_sharpe_ratio",
    "erc_weights",
    "ledoit_wolf_covariance",
    "project_capped_simplex",
    "risk_contribution_shares",
    "simulate_dynamic_weights",
    "walk_forward_folds",
]
