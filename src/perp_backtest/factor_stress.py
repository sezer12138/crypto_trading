"""Risk-budget diagnostics and deterministic stress scenarios for factor sleeves.

The functions in this module operate on sleeve-level daily net returns.  They
are deliberately separate from the return optimizer: stress analysis must not
change the frozen alpha rules or refit weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StressScenario:
    """A deterministic path of additive sleeve return shocks."""

    name: str
    description: str
    daily_shocks: dict[str, tuple[tuple[float, int], ...]]
    horizon_days: int = 60


def downside_covariance(returns: pd.DataFrame, target: float = 0.0) -> pd.DataFrame:
    """Second-moment covariance of negative sleeve deviations.

    Positive deviations are set to zero, so the result is a positive
    semidefinite downside covariance matrix rather than a conventional sample
    covariance.  It is a diagnostic, not a return-forecasting model.
    """

    frame = returns.astype(float).fillna(0.0)
    negative = (frame - target).clip(upper=0.0)
    covariance = negative.T @ negative / max(len(negative), 1)
    return pd.DataFrame(covariance, index=frame.columns, columns=frame.columns)


def stress_covariance(
    returns: pd.DataFrame,
    portfolio_returns: pd.Series,
    *,
    quantile: float = 0.10,
) -> pd.DataFrame:
    """Sample covariance on the worst ``quantile`` of portfolio days."""

    frame = returns.astype(float).fillna(0.0)
    portfolio = portfolio_returns.reindex(frame.index).astype(float).fillna(0.0)
    threshold = float(portfolio.quantile(quantile))
    mask = portfolio <= threshold
    if int(mask.sum()) < max(10, 2 * frame.shape[1]):
        raise ValueError("not enough stress observations for covariance estimation")
    return frame.loc[mask].cov()


def risk_contribution_shares(weights: pd.Series, covariance: pd.DataFrame) -> pd.Series:
    """Return each sleeve's signed share of total variance."""

    w = weights.reindex(covariance.index).fillna(0.0).astype(float)
    cov = covariance.reindex(index=w.index, columns=w.index).astype(float)
    variance = float(w.to_numpy() @ cov.to_numpy() @ w.to_numpy())
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("portfolio variance must be positive")
    shares = w * (cov @ w) / variance
    return shares.rename("risk_share")


def default_stress_scenarios(*, horizon_days: int = 60) -> list[StressScenario]:
    """Return the review scenarios used for the 13-factor candidate."""

    return [
        StressScenario(
            name="funding_reversal",
            description="Carry earns -10 bp/day for the full horizon instead of positive funding.",
            daily_shocks={"spot_perp_carry": ((-0.0010, horizon_days),)},
            horizon_days=horizon_days,
        ),
        StressScenario(
            name="basis_blowout",
            description="One-day 5% adverse basis move in the spot-perp carry sleeve.",
            daily_shocks={"spot_perp_carry": ((-0.05, 1),)},
            horizon_days=5,
        ),
        StressScenario(
            name="alt_crash",
            description=(
                "One-day 10% shock to P top-30, VWAP event and triple reversal/flow."
            ),
            daily_shocks={
                "p_top30": ((-0.10, 1),),
                "vwap_event": ((-0.10, 1),),
                "triple_reversion_flow": ((-0.10, 1),),
            },
            horizon_days=5,
        ),
        StressScenario(
            name="vwap_stop_streak",
            description="VWAP event loses 3% per day for five consecutive days.",
            daily_shocks={"vwap_event": ((-0.03, 5),)},
            horizon_days=10,
        ),
        StressScenario(
            name="combined",
            description=(
                "Negative carry, a one-day alt crash and a five-day VWAP stop streak."
            ),
            daily_shocks={
                "spot_perp_carry": ((-0.0010, horizon_days),),
                "p_top30": ((-0.10, 1),),
                "vwap_event": ((-0.10, 1), (-0.03, 5)),
                "triple_reversion_flow": ((-0.10, 1),),
            },
            horizon_days=horizon_days,
        ),
    ]


def apply_stress_scenarios(
    weights: pd.Series,
    scenarios: list[StressScenario] | None = None,
) -> pd.DataFrame:
    """Apply sleeve shocks to effective weights and return loss diagnostics."""

    effective = weights.astype(float).fillna(0.0)
    rows = []
    for scenario in scenarios or default_stress_scenarios():
        sleeve_returns = np.zeros((scenario.horizon_days, len(effective)), dtype=float)
        columns = list(effective.index)
        for sleeve, shocks in scenario.daily_shocks.items():
            if sleeve not in effective.index:
                raise ValueError(f"stress scenario references unknown sleeve: {sleeve}")
            for shock, days in shocks:
                sleeve_returns[
                    : min(days, scenario.horizon_days), columns.index(sleeve)
                ] += shock
        portfolio = sleeve_returns @ effective.to_numpy()
        equity = np.concatenate([[1.0], np.cumprod(1.0 + portfolio)])
        drawdown = equity / np.maximum.accumulate(equity) - 1.0
        rows.append(
            {
                "scenario": scenario.name,
                "description": scenario.description,
                "horizon_days": scenario.horizon_days,
                "cumulative_return_pct": float((equity[-1] - 1.0) * 100.0),
                "worst_day_pct": float(portfolio.min() * 100.0),
                "max_drawdown_pct": float(drawdown.min() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def stress_report(
    returns: pd.DataFrame,
    weights: pd.Series,
    *,
    quantile: float = 0.10,
) -> dict[str, object]:
    """Build risk-budget and deterministic-scenario diagnostics."""

    aligned = returns.reindex(columns=weights.index).astype(float).fillna(0.0)
    portfolio = aligned @ weights.astype(float)
    base_cov = aligned.cov()
    down_cov = downside_covariance(aligned)
    stressed_cov = stress_covariance(aligned, portfolio, quantile=quantile)
    return {
        "weights": {name: float(value) for name, value in weights.items()},
        "risk_shares": {
            "sample_covariance": {
                name: float(value)
                for name, value in risk_contribution_shares(weights, base_cov).items()
            },
            "downside_covariance": {
                name: float(value)
                for name, value in risk_contribution_shares(weights, down_cov).items()
            },
            "worst_portfolio_days_covariance": {
                name: float(value)
                for name, value in risk_contribution_shares(weights, stressed_cov).items()
            },
        },
        "scenario_results": apply_stress_scenarios(weights).to_dict(orient="records"),
    }
