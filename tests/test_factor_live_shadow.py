"""Tests for the allocation-level 13-factor shadow runner."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from factor_live.shadow import (  # noqa: E402
    DEFAULT_RESULTS_DIR,
    FactorShadowState,
    advance_shadow,
    causal_vol_scale,
    latest_fold_window,
    roll_shadow_to_new_fold,
    scale_from_history,
    validate_last_fold,
)

RETURNS_FILE = DEFAULT_RESULTS_DIR / "factor_portfolio_optimized_13_returns.csv"


def test_causal_vol_scale_matches_shifted_rolling_formula() -> None:
    returns = pd.Series(np.linspace(-0.01, 0.02, 100))
    got = causal_vol_scale(returns, target_vol=0.1, lookback=20, lower_scale=0.5, upper_scale=1.5)
    expected = (
        (0.1 / (returns.rolling(20, min_periods=20).std() * np.sqrt(365.0)))
        .clip(0.5, 1.5)
        .shift(1)
        .fillna(1.0)
    )
    pd.testing.assert_series_equal(got, expected)


def test_scale_from_history_uses_only_trailing_lookback() -> None:
    values = [0.01] * 20 + [0.001] * 20
    first = scale_from_history(
        values, target_vol=0.1, lookback=20, lower_scale=0.5, upper_scale=1.5
    )
    assert first == 1.5
    assert (
        scale_from_history(
            [0.01] * 19, target_vol=0.1, lookback=20, lower_scale=0.5, upper_scale=1.5
        )
        == 1.0
    )


def test_latest_fold_window_rejects_expired_fold() -> None:
    summary = {
        "folds": [{"test": ["2026-07-01", "2026-12-19"]}],
        "method": {"walk_forward": {"step_months": 6}},
    }
    assert latest_fold_window(summary, "2026-12-19")[0].date().isoformat() == "2026-07-01"
    with pytest.raises(ValueError, match="fold expired"):
        latest_fold_window(summary, "2027-01-02")


def test_advance_shadow_marks_next_day_and_is_idempotent(tmp_path: Path) -> None:
    dates = pd.date_range("2026-01-01", periods=3, tz="UTC")
    columns = ["a", "b"]
    panel = pd.DataFrame(
        [[0.0, 0.0], [0.01, -0.02], [0.03, 0.01]],
        index=dates,
        columns=columns,
    )
    config = {
        "allocation_cost_bps": 5.0,
        "volatility_target": {
            "target_vol": 0.1,
            "lookback": 60,
            "lower_scale": 0.5,
            "upper_scale": 1.5,
        },
    }
    state = FactorShadowState(
        last_mark_date="2026-01-01",
        last_decision_date="2026-01-01",
        next_target_date="2026-01-02",
        fold_start="2026-01-01",
        fold_end_exclusive="2026-01-04",
        equity=10_000.0,
        peak_equity=10_000.0,
        base_weights={"a": 0.5, "b": 0.5},
        target_weights={"a": 0.75, "b": 0.75},
        holdings_weights={"a": 0.75, "b": 0.75},
        base_return_history=[{"date": f"2025-11-{day:02d}", "return": 0.0} for day in range(1, 9)]
        + [{"date": "2025-12-31", "return": 0.0}] * 52,
        last_scale=1.5,
    )
    state = advance_shadow(
        state,
        factor_returns=panel.loc[[dates[1]]],
        config=config,
        state_dir=tmp_path,
    )
    expected_gross = 0.75 * 0.01 + 0.75 * -0.02
    assert state.equity == pytest.approx(10_000 * (1 + expected_gross))
    assert state.last_mark_date == "2026-01-02"
    assert state.next_target_date == "2026-01-03"
    assert (tmp_path / "ledger.csv").exists()
    assert (tmp_path / "decisions" / "decision_2026-01-02.json").exists()

    # Re-running with no newer date must not change equity or the pending target.
    saved_equity = state.equity
    saved_target = dict(state.target_weights)
    again = advance_shadow(
        state,
        factor_returns=panel.loc[[dates[1]]],
        config=config,
        state_dir=tmp_path,
    )
    assert again.equity == saved_equity
    assert again.target_weights == saved_target


@pytest.mark.skipif(not RETURNS_FILE.exists(), reason="local 13-factor results not available")
def test_last_fold_shadow_targets_match_published_backtest() -> None:
    result = validate_last_fold(state_dir=None)
    assert result["ok"] is True
    assert result["n_days"] == 172
    assert result["checks"]["max_abs_return_diff"] < 1e-9


def test_shadow_stops_at_fold_end_then_rolls_with_new_fold(tmp_path: Path) -> None:
    dates = pd.date_range("2026-01-01", periods=3, tz="UTC")
    panel = pd.DataFrame(
        [[0.0, 0.0], [0.01, -0.02], [0.03, 0.01]],
        index=dates,
        columns=["a", "b"],
    )
    config = {
        "allocation_cost_bps": 5.0,
        "volatility_target": {
            "target_vol": 0.1,
            "lookback": 60,
            "lower_scale": 0.5,
            "upper_scale": 1.5,
        },
    }
    state = FactorShadowState(
        last_mark_date="2026-01-02",
        last_decision_date="2026-01-02",
        next_target_date="2026-01-03",
        fold_start="2026-01-01",
        fold_end_exclusive="2026-01-04",
        equity=10_000.0,
        peak_equity=10_000.0,
        base_weights={"a": 0.5, "b": 0.5},
        target_weights={"a": 0.5, "b": 0.5},
        holdings_weights={"a": 0.5, "b": 0.5},
        base_return_history=[{"date": "2025-12-31", "return": 0.0}] * 60,
    )
    state = advance_shadow(
        state, factor_returns=panel.loc[[dates[2]]], config=config, state_dir=tmp_path
    )
    assert state.needs_refit is True
    assert state.next_target_date is None
    assert state.target_weights == {}
    assert state.last_mark_date == "2026-01-03"

    new_config = {**config, "weights": {"a": 0.4, "b": 0.6}}
    # The rollover validator uses the same ordered cluster map as the real config.
    new_config["clusters"] = {"all": ["a", "b"]}
    summary = {
        "folds": [{"test": ["2026-01-04", "2026-01-10"]}],
        "method": {"walk_forward": {"step_months": 6}},
    }
    state = roll_shadow_to_new_fold(state, config=new_config, summary=summary, state_dir=tmp_path)
    assert state.needs_refit is False
    assert state.fold_start == "2026-01-04"
    assert state.next_target_date == "2026-01-04"
    assert state.base_weights == {"a": 0.4, "b": 0.6}
