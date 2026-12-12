"""Tests for benchmark parsing, returns, caching, and HTML rendering."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import benchmarks
from visualization.html_report import HTMLReportGenerator


def _history(prices, start="2024-01-01"):
    index = pd.date_range(start, periods=len(prices), freq="D")
    return pd.DataFrame({"close": prices}, index=index)


def test_parse_rows_accepts_dollar_and_comma_prices():
    rows = [
        {"date": "01/03/2024", "close": "$101.50"},
        {"date": "01/02/2024", "close": "100.00"},
    ]

    parsed = benchmarks._parse_rows(rows)

    assert parsed.index.is_monotonic_increasing
    assert parsed["close"].tolist() == [100.0, 101.5]


def test_summarize_computes_total_cagr_and_drawdown():
    history = _history([100.0, 120.0, 90.0, 110.0], start="2024-01-01")

    summary = benchmarks._summarize(
        history,
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-04"),
        "SPY",
        "S&P 500 (SPY)",
    )

    assert summary["total_return_pct"] == pytest.approx(10.0)
    assert summary["max_drawdown_pct"] == pytest.approx(-25.0)
    assert summary["start_date"] == "2024-01-01"
    assert summary["end_date"] == "2024-01-04"


def test_load_benchmark_references_uses_fetch(monkeypatch):
    benchmarks.CACHE.clear()

    def fake_fetch(symbol, assetclass, start, end, cache_dir):
        return _history([100.0, 110.0])

    monkeypatch.setattr(benchmarks, "_fetch_history", fake_fetch)

    results = benchmarks.load_benchmark_references(
        pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")
    )

    assert [item["symbol"] for item in results] == ["SPY", "QQQ", "DIA"]
    assert all(item["total_return_pct"] == pytest.approx(10.0) for item in results)
    benchmarks.CACHE.clear()


def test_load_benchmark_references_omits_failures(monkeypatch):
    benchmarks.CACHE.clear()

    def fake_fetch(symbol, assetclass, start, end, cache_dir):
        if symbol == "QQQ":
            raise ValueError("unavailable")
        return _history([100.0, 105.0])

    monkeypatch.setattr(benchmarks, "_fetch_history", fake_fetch)

    results = benchmarks.load_benchmark_references(
        pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")
    )

    assert [item["symbol"] for item in results] == ["SPY", "DIA"]
    benchmarks.CACHE.clear()


def test_benchmark_card_renders_and_omits_empty_list():
    generator = HTMLReportGenerator()
    card = generator._build_benchmark_card(
        [
            {
                "symbol": "SPY",
                "name": "S&P 500 (SPY)",
                "total_return_pct": 60.75,
                "annual_return_pct": 9.97,
                "max_drawdown_pct": -25.36,
                "start_date": "2021-11-16",
                "end_date": "2026-11-13",
            }
        ]
    )

    assert "Benchmark Reference" in card
    assert "S&amp;P 500 (SPY)" in card
    assert "60.75%" in card
    assert generator._build_benchmark_card([]) == ""


def test_comparison_report_includes_benchmark_section(tmp_path):
    from types import SimpleNamespace

    result = SimpleNamespace(
        metrics={
            "total_return_pct": 10.0,
            "annual_return_pct": 5.0,
            "sharpe_ratio": 1.0,
            "max_drawdown_pct": -5.0,
            "win_rate_pct": 50.0,
            "total_trades": 2,
            "total_round_trips": 1,
            "profit_factor": 2.0,
            "market_exposure_pct": 50.0,
            "buy_hold_return_pct": 3.0,
            "trades_per_month": 1.0,
            "volatility_pct": 10.0,
            "average_win_pct": 5.0,
            "average_loss_pct": -2.0,
            "median_holding_hours": 10.0,
            "cost_drag_pct": 1.0,
            "total_cost": 100.0,
            "blocked_entry_orders": 0,
            "deferred_exit_bars": 0,
        },
        trades=[],
        equity_curve=pd.Series([10000.0, 11000.0], index=pd.date_range("2024-01-01", periods=2)),
        execution_mode="next_open",
    )
    output = tmp_path / "comparison.html"

    HTMLReportGenerator().generate_comparison_report(
        results={"momentum": result},
        coin="btc",
        days=5,
        interval="1h",
        capital=10000.0,
        output_path=str(output),
        benchmarks=[
            {
                "symbol": "SPY",
                "name": "S&P 500 (SPY)",
                "total_return_pct": 60.0,
                "annual_return_pct": 9.0,
                "max_drawdown_pct": -25.0,
                "start_date": "2021-01-01",
                "end_date": "2026-01-01",
            }
        ],
    )

    document = output.read_text()
    assert "Benchmark Reference" in document
    assert "S&amp;P 500 (SPY)" in document
