"""Tests for rolling walk-forward windows, train-only selection, and artifacts."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from optimization import walk_forward as wf


def _data(rows=200):
    index = pd.date_range("2024-01-01", periods=rows, freq="h")
    return pd.DataFrame({"close": 100.0}, index=index)


def test_rolling_windows_are_contiguous_and_cover_expected_folds():
    windows = wf.rolling_windows(200, 60, 30, 30)

    assert len(windows) == 4
    assert windows[0].train_start == 0
    for previous, current in zip(windows, windows[1:]):
        assert previous.test_end == current.test_start
        assert previous.train_start + 30 == current.train_start
    assert windows[-1].test_end <= 200


def test_rolling_windows_reject_impossible_configuration():
    with pytest.raises(ValueError):
        wf.rolling_windows(50, 40, 20, 10)
    with pytest.raises(ValueError):
        wf.rolling_windows(100, 0, 20, 10)


def test_score_penalizes_missing_round_trips_and_drawdown():
    active = [{"annual_return_pct": 10.0, "max_drawdown_pct": -5.0, "total_round_trips": 2}] * 3
    idle = [{"annual_return_pct": 10.0, "max_drawdown_pct": -5.0, "total_round_trips": 0}] * 3
    risky = [{"annual_return_pct": 10.0, "max_drawdown_pct": -40.0, "total_round_trips": 2}] * 3

    assert wf.score_folds(active, min_round_trips=1) == pytest.approx(10.0)
    assert wf.score_folds(idle, min_round_trips=1) < wf.score_folds(active)
    assert wf.score_folds(risky, min_round_trips=1) < wf.score_folds(active)


def _fake_daily(rate):
    index = pd.date_range("2024-01-01", periods=30, freq="D")
    return pd.Series(rate / 100 / 30, index=index)


def test_selection_never_reads_test_metrics(monkeypatch):
    train_rates = {"train_good": 50.0, "test_good": -50.0, "baseline": 0.0}
    test_rates = {"train_good": -50.0, "test_good": 50.0, "baseline": 0.0}

    def fake_evaluate(data, candidate, capital, defaults):
        is_test = len(data) == 30
        rate = (test_rates if is_test else train_rates)[candidate.name]
        metrics = {
            "total_return_pct": rate / 10,
            "annual_return_pct": rate,
            "max_drawdown_pct": -10.0,
            "total_round_trips": 3,
            "sharpe_ratio": rate / 100,
        }
        return SimpleNamespace(metrics=metrics, daily=_fake_daily(rate))

    monkeypatch.setattr(wf, "_evaluate", fake_evaluate)
    monkeypatch.setattr(wf, "daily_returns", lambda result: result.daily)

    data = _data()
    candidates = [
        wf.Candidate("train_good", lambda: None),
        wf.Candidate("test_good", lambda: None),
    ]
    baseline = wf.Candidate("baseline", lambda: None)
    evidence = wf.run_walk_forward(data, candidates, baseline, wf.rolling_windows(200, 60, 30, 30))

    assert [fold.selected for fold in evidence["folds"]] == ["train_good"] * 4
    assert all(fold.selected_metrics["annual_return_pct"] == -50.0 for fold in evidence["folds"])
    assert evidence["baseline_summary"]["annual_return_pct"] == 0.0


def test_outputs_are_written_for_each_fold(tmp_path, monkeypatch):
    def fake_evaluate(data, candidate, capital, defaults):
        metrics = {
            "total_return_pct": 2.0,
            "annual_return_pct": 8.0,
            "max_drawdown_pct": -10.0,
            "total_round_trips": 2,
            "sharpe_ratio": 0.5,
        }
        return SimpleNamespace(metrics=metrics, daily=_fake_daily(8.0))

    monkeypatch.setattr(wf, "_evaluate", fake_evaluate)
    monkeypatch.setattr(wf, "daily_returns", lambda result: result.daily)

    data = _data()
    evidence = wf.run_walk_forward(
        data,
        [wf.Candidate("candidate", lambda: None)],
        wf.Candidate("baseline", lambda: None),
        wf.rolling_windows(200, 60, 30, 30),
    )
    evidence["identity"] = {
        "coin": "btc",
        "interval": "1h",
        "train_days": 60,
        "test_days": 30,
        "step_days": 30,
    }
    evidence["candidates"] = ["candidate"]
    evidence["data"] = data

    wf.write_outputs(tmp_path, evidence)

    assert (tmp_path / "folds.csv").exists()
    assert (tmp_path / "oos_daily.csv").exists()
    assert (tmp_path / "results.json").exists()
    assert "Momentum Walk-Forward" in (tmp_path / "report.html").read_text()
