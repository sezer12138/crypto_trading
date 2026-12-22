"""Tests for the deterministic factor stress diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp_backtest.factor_stress import (  # noqa: E402
    StressScenario,
    apply_stress_scenarios,
    downside_covariance,
    risk_contribution_shares,
    stress_report,
)


def _returns(rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    index = pd.date_range("2024-01-01", periods=rows, freq="D", tz="UTC")
    return pd.DataFrame(
        rng.normal(0.0, 0.01, size=(rows, 3)),
        index=index,
        columns=["A", "B", "C"],
    )


def test_downside_covariance_and_risk_shares_are_well_formed():
    returns = _returns()
    covariance = downside_covariance(returns)
    assert covariance.shape == (3, 3)
    assert np.linalg.eigvalsh(covariance.to_numpy()).min() >= -1e-12
    shares = risk_contribution_shares(pd.Series([0.4, 0.3, 0.3], index=returns.columns), covariance)
    assert abs(float(shares.sum()) - 1.0) < 1e-10


def test_stress_report_contains_all_required_budgets():
    returns = _returns()
    names = ["spot_perp_carry", "p_top30", "vwap_event", "triple_reversion_flow"]
    returns["D"] = 0.0
    returns.columns = names
    weights = pd.Series([0.5, 0.2, 0.2, 0.1], index=names)
    report = stress_report(returns, weights)
    assert set(report["risk_shares"]) == {
        "sample_covariance",
        "downside_covariance",
        "worst_portfolio_days_covariance",
    }
    names = {row["scenario"] for row in report["scenario_results"]}
    assert {"funding_reversal", "basis_blowout", "alt_crash", "vwap_stop_streak", "combined"} <= names


def test_deterministic_shock_has_expected_loss():
    weights = pd.Series({"A": 1.0, "B": 0.0})
    scenario = StressScenario(
        name="test",
        description="one-day 10% shock",
        daily_shocks={"A": ((-0.10, 1),)},
        horizon_days=2,
    )
    result = apply_stress_scenarios(weights, [scenario]).iloc[0]
    assert np.isclose(result["cumulative_return_pct"], -10.0)
    assert np.isclose(result["worst_day_pct"], -10.0)
    assert np.isclose(result["max_drawdown_pct"], -10.0)


def test_overlapping_shocks_are_additive():
    weights = pd.Series({"A": 1.0})
    scenario = StressScenario(
        name="overlap",
        description="two shocks on the same sleeve",
        daily_shocks={"A": ((-0.10, 1), (-0.03, 3))},
        horizon_days=3,
    )
    result = apply_stress_scenarios(weights, [scenario]).iloc[0]
    expected = (1.0 - 0.13) * (1.0 - 0.03) * (1.0 - 0.03) - 1.0
    assert np.isclose(result["cumulative_return_pct"], expected * 100.0)
