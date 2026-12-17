"""Rolling walk-forward evaluation with train-only candidate selection.

The harness is deliberately independent of any particular strategy. Callers provide
candidate factories and optional engine overrides; this module owns window slicing,
train scoring, out-of-sample stitching, and report artifacts.

Selection never reads the test window. Each candidate is scored on chronological
sub-folds inside the training window; the selected candidate is then evaluated once
on the following test window.
"""

from dataclasses import dataclass, field
import html
import json
import logging
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from backtest import BacktestEngine
from metrics import performance_metrics

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Candidate:
    """Named strategy factory plus optional backtest engine overrides."""

    name: str
    factory: Callable[[], Any]
    engine_kwargs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Window:
    """Positional train/test boundaries for one walk-forward fold."""

    train_start: int
    train_end: int
    test_start: int
    test_end: int


@dataclass
class FoldResult:
    """Selected candidate, train score, and frozen out-of-sample test result."""

    fold: int
    window: Window
    selected: str
    train_score: float | None
    selected_metrics: dict[str, float]
    selected_daily: pd.Series
    baseline_metrics: dict[str, float]
    baseline_daily: pd.Series


def rolling_windows(rows: int, train_bars: int, test_bars: int, step_bars: int) -> list[Window]:
    """Build contiguous rolling windows and reject impossible configurations."""
    if min(train_bars, test_bars, step_bars) <= 0:
        raise ValueError("Window sizes must be positive")
    if train_bars + test_bars > rows:
        raise ValueError("Not enough rows for one train/test window")
    windows: list[Window] = []
    train_start = 0
    while train_start + train_bars + test_bars <= rows:
        windows.append(
            Window(
                train_start=train_start,
                train_end=train_start + train_bars,
                test_start=train_start + train_bars,
                test_end=train_start + train_bars + test_bars,
            )
        )
        train_start += step_bars
    return windows


def score_folds(metrics: Sequence[Mapping[str, float]], min_round_trips: int = 1) -> float:
    """Reward typical return, penalize instability, drawdown, and inactivity."""
    if not metrics:
        return float("-inf")
    returns = np.array([metric["annual_return_pct"] for metric in metrics], dtype=float)
    drawdown = max(abs(metric["max_drawdown_pct"]) for metric in metrics)
    missing = sum(max(0, min_round_trips - int(metric["total_round_trips"])) for metric in metrics)
    return float(
        np.median(returns) - 0.5 * np.std(returns) - 2 * max(0, drawdown - 25) - 10 * missing
    )


def daily_returns(result) -> pd.Series:
    """Convert an equity curve to daily returns."""
    daily = result.equity_curve.resample("1D").last().dropna()
    return daily.pct_change().dropna()


def summarize_daily(returns: pd.Series) -> dict[str, float]:
    """Summarize a return series with the same annualization used by the engine."""
    if len(returns) < 2:
        return {
            "total_return_pct": 0.0,
            "annual_return_pct": 0.0,
            "volatility_pct": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
        }
    performance = performance_metrics(
        returns,
        periods_per_year=365.0,
        risk_free_rate=0.0,
    )
    if not performance:
        return {
            "total_return_pct": 0.0,
            "annual_return_pct": 0.0,
            "volatility_pct": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
        }
    return {
        "total_return_pct": round(performance["total_return_pct"], 2),
        "annual_return_pct": round(performance["cagr_pct"], 2),
        "volatility_pct": round(performance["annual_vol_pct"], 2),
        "sharpe_ratio": round(performance["sharpe"], 2),
        "max_drawdown_pct": round(performance["max_drawdown_pct"], 2),
    }


def _evaluate(
    data: pd.DataFrame,
    candidate: Candidate,
    capital: float,
    engine_defaults: Mapping[str, Any],
) -> Any:
    kwargs = dict(engine_defaults)
    kwargs.update(candidate.engine_kwargs)
    engine = BacktestEngine(initial_capital=capital, **kwargs)
    return engine.run_backtest(data, candidate.factory(), coin=candidate.name)


def _sub_fold_bounds(rows: int, count: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, rows, count + 1).astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(count)]


def run_walk_forward(
    data: pd.DataFrame,
    candidates: Sequence[Candidate],
    baseline: Candidate,
    windows: Sequence[Window],
    capital: float = 10_000.0,
    engine_defaults: Mapping[str, Any] | None = None,
    train_subfolds: int = 3,
    min_round_trips: int = 1,
) -> dict[str, Any]:
    """Select on each train window, then evaluate once on the following test window."""
    if not candidates:
        raise ValueError("At least one candidate is required")
    defaults = {
        "commission_rate": 0.001,
        "slippage": 0.001,
        "position_size": 0.95,
        "min_holding_bars": 5,
        "max_trades_per_day": 6,
        "stop_loss_pct": 0.05,
        "drawdown_breaker_enabled": False,
        "loss_cooldown_enabled": False,
    }
    defaults.update(engine_defaults or {})

    previous_level = logging.getLogger("backtest").level
    logging.getLogger("backtest").setLevel(logging.ERROR)
    folds: list[FoldResult] = []
    try:
        for index, window in enumerate(windows):
            train = data.iloc[window.train_start : window.train_end]
            test = data.iloc[window.test_start : window.test_end]
            sub_bounds = _sub_fold_bounds(len(train), train_subfolds)

            best_candidate = baseline
            best_score = float("-inf")
            for candidate in candidates:
                sub_metrics = []
                for start, end in sub_bounds:
                    result = _evaluate(train.iloc[start:end], candidate, capital, defaults)
                    sub_metrics.append(result.metrics)
                active = all(
                    int(metric.get("total_round_trips", 0)) >= min_round_trips
                    for metric in sub_metrics
                )
                score = (
                    score_folds(sub_metrics, min_round_trips=min_round_trips)
                    if active
                    else float("-inf")
                )
                if score > best_score:
                    best_candidate, best_score = candidate, score

            selected_result = _evaluate(test, best_candidate, capital, defaults)
            baseline_result = _evaluate(test, baseline, capital, defaults)
            folds.append(
                FoldResult(
                    fold=index + 1,
                    window=window,
                    selected=best_candidate.name,
                    train_score=(round(best_score, 2) if math.isfinite(best_score) else None),
                    selected_metrics=dict(selected_result.metrics),
                    selected_daily=daily_returns(selected_result),
                    baseline_metrics=dict(baseline_result.metrics),
                    baseline_daily=daily_returns(baseline_result),
                )
            )
            LOGGER.info(
                "Fold %s: selected %s (train score %.2f) | test %.2f%% | baseline %.2f%%",
                index + 1,
                best_candidate.name,
                best_score,
                selected_result.metrics.get("total_return_pct", 0),
                baseline_result.metrics.get("total_return_pct", 0),
            )
    finally:
        logging.getLogger("backtest").setLevel(previous_level)

    selected_daily = pd.concat([fold.selected_daily for fold in folds]).sort_index()
    baseline_daily = pd.concat([fold.baseline_daily for fold in folds]).sort_index()
    selected_daily = selected_daily[~selected_daily.index.duplicated(keep="last")]
    baseline_daily = baseline_daily[~baseline_daily.index.duplicated(keep="last")]
    selection_counts: dict[str, int] = {}
    for fold in folds:
        selection_counts[fold.selected] = selection_counts.get(fold.selected, 0) + 1

    return {
        "folds": folds,
        "selected_daily": selected_daily,
        "baseline_daily": baseline_daily,
        "selected_summary": summarize_daily(selected_daily),
        "baseline_summary": summarize_daily(baseline_daily),
        "selection_counts": selection_counts,
        "selected_round_trips": sum(
            int(fold.selected_metrics.get("total_round_trips", 0)) for fold in folds
        ),
        "baseline_round_trips": sum(
            int(fold.baseline_metrics.get("total_round_trips", 0)) for fold in folds
        ),
    }


def _score_text(value: float | None) -> str:
    """Format a possibly unavailable train score for HTML output."""
    return "n/a" if value is None else f"{value:.2f}"


def write_outputs(output: Path, evidence: Mapping[str, Any]) -> None:
    """Write fold CSV, OOS returns, machine-readable evidence, and an HTML report."""
    output.mkdir(parents=True, exist_ok=True)
    folds: list[FoldResult] = list(evidence["folds"])

    fold_rows = []
    for fold in folds:
        selected = fold.selected_metrics
        baseline = fold.baseline_metrics
        fold_rows.append(
            {
                "fold": fold.fold,
                "train_start": str(evidence["data"].index[fold.window.train_start]),
                "train_end": str(evidence["data"].index[fold.window.train_end - 1]),
                "test_start": str(evidence["data"].index[fold.window.test_start]),
                "test_end": str(evidence["data"].index[fold.window.test_end - 1]),
                "selected": fold.selected,
                "train_score": fold.train_score,
                "test_return_pct": selected.get("total_return_pct", 0),
                "test_annual_pct": selected.get("annual_return_pct", 0),
                "test_sharpe": selected.get("sharpe_ratio", 0),
                "test_max_drawdown_pct": selected.get("max_drawdown_pct", 0),
                "test_round_trips": selected.get("total_round_trips", 0),
                "baseline_return_pct": baseline.get("total_return_pct", 0),
                "baseline_sharpe": baseline.get("sharpe_ratio", 0),
                "baseline_round_trips": baseline.get("total_round_trips", 0),
            }
        )
    pd.DataFrame(fold_rows).to_csv(output / "folds.csv", index=False)

    pd.DataFrame(
        {
            "selected_return": evidence["selected_daily"],
            "baseline_return": evidence["baseline_daily"],
        }
    ).to_csv(output / "oos_daily.csv")

    payload = {
        "identity": evidence["identity"],
        "candidates": evidence["candidates"],
        "folds": fold_rows,
        "selected_summary": evidence["selected_summary"],
        "baseline_summary": evidence["baseline_summary"],
        "selection_counts": evidence["selection_counts"],
        "selected_round_trips": evidence["selected_round_trips"],
        "baseline_round_trips": evidence["baseline_round_trips"],
    }
    (output / "results.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )

    rows = "".join(
        f"<tr><td>{row['fold']}</td><td>{html.escape(row['test_start'])}</td>"
        f"<td>{html.escape(row['selected'])}</td><td>{_score_text(row['train_score'])}</td>"
        f"<td>{row['test_return_pct']:.2f}%</td><td>{row['test_sharpe']:.2f}</td>"
        f"<td>{row['test_max_drawdown_pct']:.2f}%</td><td>{row['test_round_trips']}</td>"
        f"<td>{row['baseline_return_pct']:.2f}%</td><td>{row['baseline_round_trips']}</td></tr>"
        for row in fold_rows
    )
    selected = evidence["selected_summary"]
    baseline = evidence["baseline_summary"]
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Momentum Walk-Forward</title>
<style>body{{font:15px system-ui;background:#111827;color:#e5e7eb;padding:28px}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:10px;border:1px solid #374151;text-align:right}}
th{{background:#1f2937}}td:nth-child(3){{text-align:left}}a{{color:#60a5fa}}</style>
<h1>Momentum Walk-Forward Evaluation</h1>
<p>{html.escape(evidence['identity']['coin'].upper())} / {html.escape(evidence['identity']['interval'])} |
train {evidence['identity']['train_days']}d, test {evidence['identity']['test_days']}d,
step {evidence['identity']['step_days']}d | {len(folds)} folds | costs included</p>
<p>Selection uses three chronological sub-folds inside each training window; the test window is
evaluated once with a frozen candidate. The baseline is the fixed 16/12/5.5% configuration.</p>
<table><thead><tr><th>Fold</th><th>Test start</th><th>Selected</th><th>Train score</th>
<th>Test return</th><th>Test Sharpe</th><th>Test drawdown</th><th>Test round trips</th>
<th>Baseline return</th><th>Baseline round trips</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Stitched out-of-sample</h2>
<table><thead><tr><th>Series</th><th>Total return</th><th>CAGR</th><th>Volatility</th><th>Sharpe</th><th>Max drawdown</th></tr></thead>
<tbody><tr><td>Adaptive selection</td><td>{selected['total_return_pct']:.2f}%</td><td>{selected['annual_return_pct']:.2f}%</td><td>{selected['volatility_pct']:.2f}%</td><td>{selected['sharpe_ratio']:.2f}</td><td>{selected['max_drawdown_pct']:.2f}%</td></tr>
<tr><td>Fixed baseline</td><td>{baseline['total_return_pct']:.2f}%</td><td>{baseline['annual_return_pct']:.2f}%</td><td>{baseline['volatility_pct']:.2f}%</td><td>{baseline['sharpe_ratio']:.2f}</td><td>{baseline['max_drawdown_pct']:.2f}%</td></tr></tbody></table>
<p>Selected round trips: {evidence['selected_round_trips']} | baseline: {evidence['baseline_round_trips']}.
Selections: {html.escape(json.dumps(evidence['selection_counts']))}. This is a diagnostic:
a two-year sample with roughly one trade per month cannot establish statistical significance.</p>
<p><a href="folds.csv">folds.csv</a> | <a href="oos_daily.csv">oos_daily.csv</a> |
<a href="results.json">results.json</a></p></html>"""
    (output / "report.html").write_text(document, encoding="utf-8")
