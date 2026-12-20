"""Linear-regression combination of the Turtle factor and the nine factor-zoo factors.

The ten factor sleeves are:

* ``turtle``: equal-weight daily return blend of the two default Turtle
  systems (System 1 and System 2);
* the nine builders in :mod:`perp_backtest.factor_zoo`.

The current default is the optimized eleven-factor walk-forward portfolio in
``factor_optimizer.py``.  This module supplies its factor-return loading and
retains the previous ten-factor linear-regression model as the legacy baseline.
The built-in spot ``MomentumStrategy`` return series is appended with
``load_factor_returns(..., include_momentum=True)``.

The portfolio weights are fitted on the development period only
(2020-01-01 -> 2023-12-31) and then frozen for the holdout period
(2024-01-01 -> 2026-11-30).

OLS formulation used here
-------------------------
With daily factor returns ``X`` and a vector of ones ``y``, no-intercept OLS
solves::

    min_w ||X w - 1||^2

The normal equation gives ``w proportional to (X'X)^-1 X'1``.  Since
``X'1 = mean(X)`` and ``X'X = covariance + mean mean'``, the resulting weight
direction is the same as the maximum-Sharpe linear combination
``covariance^-1 mean``.  This is therefore an OLS regression that yields a
Sharpe-optimal linear blend.  The unconstrained OLS solution is reported as
the pure regression optimum, but it puts almost all capital into the
spot-perp carry sleeve.  A box-constrained version of the same Sharpe
objective (all ten factors included, 1% minimum, 50% maximum) is the
legacy diversified baseline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TURTLE_FACTOR = "turtle"
MOMENTUM_FACTOR = "momentum"
FACTOR_ZOO_NAMES = (
    "spot_perp_carry",
    "triple_reversion_flow",
    "quality_momentum_lowvol",
    "regime_trend_blend",
    "low_beta_trend",
    "multihorizon_trend",
    "keltner_breakout",
    "dual_momentum",
    "range_expansion",
)
FACTOR_PORTFOLIO_NAMES = (TURTLE_FACTOR, *FACTOR_ZOO_NAMES)
EXTENDED_FACTOR_PORTFOLIO_NAMES = (*FACTOR_PORTFOLIO_NAMES, MOMENTUM_FACTOR)
P_TOP30_FACTOR = "p_top30"
VWAP_EVENT_FACTOR = "vwap_event"
ALT_ALPHA_FACTOR_NAMES = (P_TOP30_FACTOR, VWAP_EVENT_FACTOR)
DEFAULT_FACTOR_PORTFOLIO_NAMES = (
    *EXTENDED_FACTOR_PORTFOLIO_NAMES,
    *ALT_ALPHA_FACTOR_NAMES,
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PORTFOLIO_CONFIG = PROJECT_ROOT / "config" / "factor_portfolio_default.yaml"
LEGACY_PORTFOLIO_CONFIG = PROJECT_ROOT / "config" / "factor_portfolio_legacy_10.yaml"
DEFAULT_PORTFOLIO_METHOD = "walk_forward_cluster_risk_cap_alt_alpha_vol_target"
LEGACY_PORTFOLIO_METHOD = "bounded_recommended"


def load_momentum_factor_returns(results_dir: str | Path) -> pd.Series:
    """Load the built-in Momentum sleeve's daily return stream."""
    results_dir = Path(results_dir)
    equity = pd.read_csv(
        results_dir / "factor_momentum_equity.csv", index_col=0, parse_dates=True
    ).iloc[:, 0]
    return equity.pct_change().fillna(0.0).rename(MOMENTUM_FACTOR)


def load_alt_alpha_returns(results_dir: str | Path) -> pd.DataFrame:
    """Load the P top-30 and VWAP-dip event daily net-return sleeves."""
    results_dir = Path(results_dir)
    columns = {}
    for name, filename in (
        (P_TOP30_FACTOR, "factor_p_top30_equity.csv"),
        (VWAP_EVENT_FACTOR, "factor_vwap_event_equity.csv"),
    ):
        equity = pd.read_csv(results_dir / filename, index_col=0, parse_dates=True).iloc[:, 0]
        if not isinstance(equity.index, pd.DatetimeIndex):
            equity.index = pd.to_datetime(equity.index, utc=True)
        columns[name] = equity.pct_change().fillna(0.0)
    return pd.DataFrame(columns)


def load_factor_returns(
    results_dir: str | Path,
    *,
    include_momentum: bool = False,
    include_alt_alpha: bool = False,
) -> pd.DataFrame:
    """Load the daily factor return streams from saved equity curves."""
    results_dir = Path(results_dir)
    returns: dict[str, pd.Series] = {}

    # Turtle is one factor: the default two-system ensemble.
    s1 = pd.read_csv(results_dir / "turtle_s1_equity.csv", index_col=0, parse_dates=True).iloc[:, 0]
    s2 = pd.read_csv(results_dir / "turtle_s2_equity.csv", index_col=0, parse_dates=True).iloc[:, 0]
    if not s1.index.equals(s2.index):
        raise ValueError("Turtle System 1 and System 2 equity indices differ")
    returns[TURTLE_FACTOR] = 0.5 * (s1.pct_change().fillna(0.0) + s2.pct_change().fillna(0.0))

    for name in FACTOR_ZOO_NAMES:
        equity = pd.read_csv(
            results_dir / f"factor_zoo_{name}_equity.csv", index_col=0, parse_dates=True
        ).iloc[:, 0]
        returns[name] = equity.pct_change().fillna(0.0)

    frame = pd.DataFrame(returns)
    if frame.isna().any().any():
        raise ValueError("factor return panel contains missing values")
    if include_momentum:
        momentum = load_momentum_factor_returns(results_dir)
        if not momentum.index.equals(frame.index):
            raise ValueError("Momentum factor index does not match the factor-zoo index")
        frame[MOMENTUM_FACTOR] = momentum
    if include_alt_alpha:
        # Both candidate series start after the 11-factor panel; inner join keeps
        # only dates where every default sleeve is live.
        frame = frame.join(load_alt_alpha_returns(results_dir), how="inner").dropna()
    return frame


def _load_weights(path: str | Path, names: tuple[str, ...], label: str) -> pd.Series:
    import yaml

    payload = yaml.safe_load(Path(path).read_text())
    weights = pd.Series(payload["weights"], dtype=float).reindex(names)
    if weights.isna().any():
        raise ValueError(f"{label} portfolio weights do not cover all factor sleeves")
    if abs(float(weights.sum()) - 1.0) > 1e-8:
        raise ValueError(f"{label} portfolio weights must sum to one")
    if (weights < 0).any():
        raise ValueError(f"{label} portfolio weights must be non-negative")
    return weights


def load_default_portfolio_weights(
    path: str | Path = DEFAULT_PORTFOLIO_CONFIG,
) -> pd.Series:
    """Load the current 13-factor default base weights (before volatility scaling)."""
    return _load_weights(path, DEFAULT_FACTOR_PORTFOLIO_NAMES, "default").rename("default")


def load_legacy_portfolio_weights(
    path: str | Path = LEGACY_PORTFOLIO_CONFIG,
) -> pd.Series:
    """Load the frozen legacy ten-factor 1%-50% constrained weights."""
    return _load_weights(path, FACTOR_PORTFOLIO_NAMES, "legacy").rename("legacy")


def fit_ols_weights(returns: pd.DataFrame) -> pd.Series:
    """No-intercept OLS of a constant target on factor returns, sum-normalised.

    This is the maximum-Sharpe linear-combination direction.  It may assign
    negative weights and is therefore the diagnostic/unconstrained solution,
    not the recommended long-only allocation.
    """
    x = returns.to_numpy(dtype=float)
    weights = np.linalg.lstsq(x, np.ones(len(x)), rcond=None)[0]
    total = weights.sum()
    if abs(total) < 1e-12:
        raise ValueError("OLS weights sum to zero")
    weights = weights / total
    return pd.Series(weights, index=returns.columns, name="ols_unconstrained")


def _project_box_simplex(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Project onto ``lower <= w <= upper`` and ``sum(w) == 1``."""
    lo = float(values.min() - upper - 1.0)
    hi = float(values.max() - lower + 1.0)
    for _ in range(100):
        tau = (lo + hi) / 2.0
        projected = np.clip(values - tau, lower, upper)
        if projected.sum() > 1.0:
            lo = tau
        else:
            hi = tau
    return np.clip(values - (lo + hi) / 2.0, lower, upper)


def fit_bounded_sharpe_weights(
    returns: pd.DataFrame,
    *,
    lower: float = 0.01,
    upper: float = 0.50,
    iterations: int = 25_000,
    initial_step: float = 0.01,
) -> pd.Series:
    """Maximise Sharpe over a bounded long-only simplex for the legacy baseline.

    This is the same linear-combination objective as the OLS solution, with
    practical constraints: all ten factors are included (>= lower), no single
    factor exceeds ``upper``, and weights sum to one.  Projected gradient
    ascent is deterministic and starts from equal weights.
    """
    if len(returns.columns) < 2:
        raise ValueError("need at least two factors")
    if lower < 0 or upper <= lower:
        raise ValueError("require 0 <= lower < upper")
    if lower * len(returns.columns) > 1.0 or upper * len(returns.columns) < 1.0:
        raise ValueError("bounds cannot sum to one")

    mean = returns.mean().to_numpy(dtype=float)
    covariance = returns.cov().to_numpy(dtype=float)
    count = len(mean)
    weights = _project_box_simplex(np.full(count, 1.0 / count), lower, upper)
    best = weights.copy()
    best_sharpe = float(weights @ mean / np.sqrt(weights @ covariance @ weights))

    for iteration in range(iterations):
        variance = float(weights @ covariance @ weights)
        vol = np.sqrt(variance)
        gradient = mean / vol - (weights @ mean) * (covariance @ weights) / variance**1.5
        step = initial_step / (1.0 + iteration / 2_000.0)
        weights = _project_box_simplex(weights + step * gradient, lower, upper)
        sharpe = float(weights @ mean / np.sqrt(weights @ covariance @ weights))
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best = weights.copy()

    return pd.Series(best, index=returns.columns, name="bounded")


def simulate_daily_rebalanced_portfolio(
    returns: pd.DataFrame,
    weights: pd.Series | np.ndarray,
    *,
    cost_bps: float = 5.0,
) -> tuple[pd.Series, pd.Series]:
    """Daily-rebalance a factor sleeve portfolio and charge allocation turnover.

    Factor returns already include each factor's own trading costs.  This
    function adds a 5 bps (configurable) cost on factor-allocation turnover
    needed to reset drifting sleeve weights back to the fixed target.
    Initial allocation is assumed to happen at the first close with no extra
    charge.  Returns are daily close-to-close.
    """
    values = returns.to_numpy(dtype=float)
    target = np.asarray(weights, dtype=float)
    actual = target.copy()
    net = np.zeros(len(values))
    turnover = np.zeros(len(values))
    for i in range(len(values)):
        if i > 0:
            turnover[i] = float(np.abs(target - actual).sum())
            actual = target.copy()
        gross_return = float(actual @ values[i])
        cost = turnover[i] * cost_bps / 10_000.0
        net[i] = gross_return - cost
        denominator = 1.0 + net[i]
        if denominator <= 0:
            raise ValueError("portfolio equity became non-positive")
        actual = actual * (1.0 + values[i]) / denominator
    return (
        pd.Series(net, index=returns.index, name="portfolio_return"),
        pd.Series(turnover, index=returns.index, name="weight_turnover"),
    )


__all__ = [
    "ALT_ALPHA_FACTOR_NAMES",
    "DEFAULT_FACTOR_PORTFOLIO_NAMES",
    "DEFAULT_PORTFOLIO_CONFIG",
    "DEFAULT_PORTFOLIO_METHOD",
    "P_TOP30_FACTOR",
    "VWAP_EVENT_FACTOR",
    "LEGACY_PORTFOLIO_CONFIG",
    "LEGACY_PORTFOLIO_METHOD",
    "EXTENDED_FACTOR_PORTFOLIO_NAMES",
    "FACTOR_PORTFOLIO_NAMES",
    "FACTOR_ZOO_NAMES",
    "TURTLE_FACTOR",
    "MOMENTUM_FACTOR",
    "fit_bounded_sharpe_weights",
    "fit_ols_weights",
    "load_alt_alpha_returns",
    "load_factor_returns",
    "load_momentum_factor_returns",
    "load_default_portfolio_weights",
    "load_legacy_portfolio_weights",
    "simulate_daily_rebalanced_portfolio",
]
