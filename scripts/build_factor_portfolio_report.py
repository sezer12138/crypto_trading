#!/usr/bin/env python3
"""Build the five-year HTML/Markdown report for the default ten-factor portfolio.

The default is the bounded 1%-50% linear-regression combination from
``config/factor_portfolio_default.yaml``.  The report uses the saved
after-cost daily equity series produced by ``scripts/backtest_factor_portfolio.py``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest.factor_portfolio import (  # noqa: E402
    DEFAULT_PORTFOLIO_METHOD,
    FACTOR_PORTFOLIO_NAMES,
    load_default_portfolio_weights,
    load_factor_returns,
)

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "tmp" / "mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _window(equity: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = equity.index.max().normalize()
    start = end - pd.DateOffset(years=5) + pd.Timedelta(days=1)
    return start, end


def _metrics(returns: pd.Series) -> dict:
    out = dict(series_metrics(returns))
    out["calmar"] = (
        float(out["cagr_pct"] / abs(out["max_drawdown_pct"]))
        if out.get("max_drawdown_pct", 0) != 0
        else None
    )
    return out


def _png(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=135, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _equity_chart(returns_window: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    labels = {
        "bounded_recommended": "Default bounded 10-factor",
        "ols_unconstrained": "OLS unconstrained (97.4% carry)",
        "equal_weight": "Equal weight",
    }
    colors = {
        "bounded_recommended": "#0b6e99",
        "ols_unconstrained": "#d95f02",
        "equal_weight": "#7570b3",
    }
    for method in ("bounded_recommended", "ols_unconstrained", "equal_weight"):
        wealth = (1.0 + returns_window[method]).cumprod() * 10_000.0
        ax.plot(wealth.index, wealth, label=labels[method], color=colors[method], linewidth=1.7)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $10,000 (log scale)")
    ax.set_title("Five-year equity curves (daily, after allocation cost)")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    return _png(fig)


def _drawdown_chart(returns: pd.Series) -> str:
    wealth = (1.0 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.fill_between(drawdown.index, drawdown * 100.0, 0.0, color="#c0392b", alpha=0.35)
    ax.plot(drawdown.index, drawdown * 100.0, color="#922b21", linewidth=1.0)
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("Default bounded ten-factor portfolio — drawdown")
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    return _png(fig)


def _weights_chart(weights: pd.Series) -> str:
    ordered = weights.sort_values()
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.barh(ordered.index, ordered.to_numpy() * 100.0, color="#0b6e99")
    ax.set_xlabel("Portfolio weight (%)")
    ax.set_title("Default ten-factor portfolio weights")
    ax.grid(axis="x", alpha=0.2)
    return _png(fig)


def _monthly_table(returns: pd.Series) -> str:
    monthly = (1.0 + returns).resample("ME").prod() - 1.0
    table = monthly.to_frame("ret")
    table["year"] = table.index.year
    table["month"] = table.index.month
    pivot = table.pivot(index="year", columns="month", values="ret") * 100.0
    rows = []
    for year, row in pivot.iterrows():
        cells = []
        for month in range(1, 13):
            value = row.get(month, np.nan)
            if pd.isna(value):
                cells.append("<td class='na'></td>")
                continue
            color = (
                f"rgba(22,160,80,{min(abs(value) / 20.0, 0.75):.2f})"
                if value >= 0
                else f"rgba(192,57,43,{min(abs(value) / 20.0, 0.75):.2f})"
            )
            cells.append(f"<td style='background:{color}'>{value:+.1f}</td>")
        rows.append(f"<tr><th>{year}</th>{''.join(cells)}</tr>")
    header = "<tr><th>Year</th>" + "".join(f"<th>{m}</th>" for m in range(1, 13)) + "</tr>"
    return "<table class='heatmap'>" + header + "".join(rows) + "</table>"


def _format_metric(value: float, suffix: str = "", digits: int = 2) -> str:
    return f"{value:.{digits}f}{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--html-out", default=None)
    parser.add_argument("--md-out", default=None)
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    html_out = Path(args.html_out or results_dir / "factor_portfolio_5y_report.html")
    md_out = Path(args.md_out or PROJECT_ROOT / "FACTOR_PORTFOLIO_5Y_REPORT.md")

    equity = pd.read_csv(results_dir / "factor_portfolio_equity.csv", index_col=0, parse_dates=True)
    returns = equity.pct_change().dropna()
    start, end = _window(equity)
    window = returns.loc[start:end]
    default_returns = window[DEFAULT_PORTFOLIO_METHOD]
    metrics = _metrics(default_returns)
    weights = load_default_portfolio_weights()
    factor_returns = load_factor_returns(results_dir).loc[start:end]
    weighted = factor_returns.mul(weights, axis=1)

    factor_rows = []
    for name in FACTOR_PORTFOLIO_NAMES:
        factor_rows.append(
            {
                "name": name,
                "weight": float(weights[name]),
                "standalone_sharpe": float(
                    factor_returns[name].mean() / factor_returns[name].std() * np.sqrt(365.0)
                ),
                "contribution": float(weighted[name].sum() * 100.0),
            }
        )

    yearly = []
    for year, group in default_returns.groupby(default_returns.index.year):
        yearly.append(
            {
                "year": int(year),
                "days": int(len(group)),
                "return_pct": float(((1.0 + group).prod() - 1.0) * 100.0),
                "sharpe": float(group.mean() / group.std() * np.sqrt(365.0)),
                "max_dd_pct": float(
                    (((1.0 + group).cumprod() / (1.0 + group).cumprod().cummax() - 1.0).min())
                    * 100.0
                ),
            }
        )

    comparison = {}
    for method in ("bounded_recommended", "ols_unconstrained", "equal_weight"):
        comparison[method] = _metrics(window[method])

    summary = {
        "default_method": DEFAULT_PORTFOLIO_METHOD,
        "window": [str(start.date()), str(end.date())],
        "days": int(len(default_returns)),
        "metrics": metrics,
        "yearly": yearly,
        "factors": factor_rows,
        "comparison": comparison,
    }
    (results_dir / "factor_portfolio_5y_summary.json").write_text(json.dumps(summary, indent=2))

    equity_chart = _equity_chart(window)
    drawdown_chart = _drawdown_chart(default_returns)
    weights_chart = _weights_chart(weights)
    monthly_html = _monthly_table(default_returns)

    metric_cards = "".join(
        f"<div class='card'><div class='label'>{label}</div><div class='value'>{value}</div></div>"
        for label, value in [
            ("Sharpe", _format_metric(metrics["sharpe"])),
            ("CAGR", _format_metric(metrics["cagr_pct"], "%")),
            ("Annual vol", _format_metric(metrics["annual_vol_pct"], "%")),
            ("Max drawdown", _format_metric(metrics["max_drawdown_pct"], "%")),
            ("Total return", _format_metric(metrics["total_return_pct"], "%")),
            ("Calmar", _format_metric(metrics.get("calmar", 0.0))),
        ]
    )

    yearly_html = "".join(
        f"<tr><td>{row['year']}</td><td>{row['days']}</td>"
        f"<td>{row['return_pct']:+.2f}%</td><td>{row['sharpe']:.2f}</td>"
        f"<td>{row['max_dd_pct']:.2f}%</td></tr>"
        for row in yearly
    )
    factors_html = "".join(
        f"<tr><td>{row['name']}</td><td>{row['weight'] * 100:.2f}%</td>"
        f"<td>{row['standalone_sharpe']:.2f}</td><td>{row['contribution']:+.2f}%</td></tr>"
        for row in factor_rows
    )
    comparison_html = "".join(
        f"<tr><td>{name}</td><td>{m['sharpe']:.2f}</td><td>{m['cagr_pct']:.2f}%</td>"
        f"<td>{m['annual_vol_pct']:.2f}%</td><td>{m['max_drawdown_pct']:.2f}%</td>"
        f"<td>{m['total_return_pct']:.2f}%</td></tr>"
        for name, m in comparison.items()
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Default Ten-Factor Portfolio — Five-Year Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0;
  background: #f5f7fa; color: #1f2937; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 36px 28px 64px; background: white; }}
h1 {{ margin: 0 0 8px; font-size: 30px; }}
h2 {{ margin-top: 36px; border-bottom: 1px solid #d9e1ea; padding-bottom: 7px; }}
.sub {{ color: #5b6b7c; margin-bottom: 24px; }}
.cards {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 20px 0 28px; }}
.card {{ min-width: 130px; padding: 14px 18px; border: 1px solid #d8e1eb; border-radius: 10px;
  background: #f8fbff; }}
.label {{ color: #64748b; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
.value {{ font-size: 25px; font-weight: 650; margin-top: 4px; }}
img {{ width: 100%; height: auto; border: 1px solid #e3e8ef; border-radius: 8px; }}
table {{ border-collapse: collapse; width: 100%; margin: 14px 0 22px; font-size: 14px; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid #e4e9ef; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ background: #eef4f9; }}
.heatmap td, .heatmap th {{ padding: 5px 7px; font-size: 12px; text-align: center; }}
.heatmap td:first-child {{ text-align: left; }}
.heatmap .na {{ background: #f4f5f7; }}
.note {{ background: #fff8e6; border-left: 4px solid #e0a800; padding: 14px 18px;
  border-radius: 4px; margin: 18px 0; }}
.small {{ color: #64748b; font-size: 13px; }}
code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; }}
</style>
</head>
<body>
<main>
<h1>Default Ten-Factor Linear-Regression Portfolio</h1>
<div class="sub">Five-year historical backtest · {start.date()} to {end.date()} ·
{len(default_returns)} daily observations · after 5 bps allocation-turnover cost</div>
<div class="note"><b>Default strategy:</b> bounded 1%-50% ten-factor linear-regression portfolio
from <code>config/factor_portfolio_default.yaml</code>. Weights were fitted on
2020-01-01 → 2023-12-31 and frozen for the rest of the sample. This five-year window includes
part of the fitting period (2021-12 → 2023-12) and the OOS period (2024 → 2026); it is not a
purely out-of-sample report. The 2024-01-01 → 2026-11-30 OOS Sharpe is 1.66.</div>
<div class="cards">{metric_cards}</div>
<h2>Equity and drawdown</h2>
<img src="data:image/png;base64,{equity_chart}" alt="Equity curves">
<p class="small">The default bounded portfolio is shown with the unconstrained OLS diagnostic
and an equal-weight ten-factor benchmark. All series use saved after-cost daily returns.</p>
<img src="data:image/png;base64,{drawdown_chart}" alt="Drawdown">
<h2>Yearly returns</h2>
<table><thead><tr><th>Year</th><th>Days</th><th>Return</th><th>Sharpe</th><th>Max DD</th></tr></thead>
<tbody>{yearly_html}</tbody></table>
<p class="small">2021 contains only December because the window starts on 2021-12-01.</p>
<h2>Monthly returns (%)</h2>
{monthly_html}
<h2>Default weights</h2>
<img src="data:image/png;base64,{weights_chart}" alt="Default weights">
<table><thead><tr><th>Factor</th><th>Weight</th><th>Standalone 5y Sharpe</th>
<th>Weighted contribution (sum daily w*r, %)</th></tr></thead>
<tbody>{factors_html}</tbody></table>
<h2>Method comparison over the same five-year window</h2>
<table><thead><tr><th>Method</th><th>Sharpe</th><th>CAGR</th><th>Vol</th><th>Max DD</th>
<th>Total return</th></tr></thead><tbody>{comparison_html}</tbody></table>
<h2>Method and caveats</h2>
<ul>
<li>Weights: no-intercept OLS of a constant target on daily factor returns, then a
long-only box constraint (1% minimum, 50% maximum, sum 1) on the same Sharpe objective.</li>
<li>Portfolio: fund-of-factors across ten daily sleeve return streams; daily rebalance to fixed
weights with a 5 bps charge on allocation turnover. Each factor sleeve already includes its own
fees, slippage and funding.</li>
<li>Turtle is one factor here: equal-weight daily return of System 1 and System 2.</li>
<li>Five-year numbers are not a clean holdout: the window starts inside the 2020-2023 fit period.
The clean 2024-2026 OOS Sharpe is 1.66, lower than the five-year 1.73.</li>
<li>The carry sleeve uses daily marks; HF's own numbers show carry Sharpe is much lower when
marked hourly. Underlying factors were selected after many configurations; not a live
recommendation.</li>
</ul>
<p class="small">Generated by <code>scripts/build_factor_portfolio_report.py</code>.
See <code>FACTOR_PORTFOLIO_REPORT.md</code> for the full methodology.</p>
</main>
</body></html>
"""
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(html)

    md = (
        f"""# Default Ten-Factor Portfolio — Five-Year Backtest Report

Window: **{start.date()} → {end.date()}** ({len(default_returns)} daily observations).
Default strategy: `bounded_recommended` from `config/factor_portfolio_default.yaml`.
All numbers are after the 5 bps daily allocation-turnover cost.

| Metric | Value |
|---|---:|
| Sharpe | {metrics['sharpe']:.2f} |
| CAGR | {metrics['cagr_pct']:.2f}% |
| Annual volatility | {metrics['annual_vol_pct']:.2f}% |
| Maximum drawdown | {metrics['max_drawdown_pct']:.2f}% |
| Total return | {metrics['total_return_pct']:.2f}% |
| Calmar | {metrics.get('calmar', 0):.2f} |

[Interactive five-year HTML report](results/factor_portfolio_5y_report.html)

## Yearly returns

| Year | Days | Return | Sharpe | Max DD |
|---|---:|---:|---:|---:|
"""
        + "\n".join(
            f"| {r['year']} | {r['days']} | {r['return_pct']:+.2f}% | {r['sharpe']:.2f} | {r['max_dd_pct']:.2f}% |"
            for r in yearly
        )
        + f"""

2021 contains only December because the window starts on 2021-12-01.

## Default weights and five-year factor diagnostics

| Factor | Weight | Standalone 5y Sharpe | Weighted contribution (sum daily w*r, %) |
|---|---:|---:|---:|
"""
        + "\n".join(
            f"| `{r['name']}` | {r['weight'] * 100:.2f}% | {r['standalone_sharpe']:.2f} | {r['contribution']:+.2f}% |"
            for r in factor_rows
        )
        + f"""

## Method comparison over the same window

| Method | Sharpe | CAGR | Vol | Max DD | Total return |
|---|---:|---:|---:|---:|---:|
"""
        + "\n".join(
            f"| {name} | {m['sharpe']:.2f} | {m['cagr_pct']:.2f}% | {m['annual_vol_pct']:.2f}% | {m['max_drawdown_pct']:.2f}% | {m['total_return_pct']:.2f}% |"
            for name, m in comparison.items()
        )
        + """

## Important caveats

- The five-year window includes part of the 2020-2023 fitting period. It is not a clean
  out-of-sample report. The 2024-01-01 → 2026-11-30 OOS Sharpe is 1.66.
- The underlying ten factors were selected after a large number of configurations. This is
  retrospective research, not a live-performance forecast.
- `spot_perp_carry` uses daily marks. HF's own numbers show a much lower carry Sharpe under
  hourly marking.
- A full HTML version with equity, drawdown, weights, and monthly-return charts is at
  `results/factor_portfolio_5y_report.html`.
"""
    )
    md_out.write_text(md)
    print(f"Wrote {html_out} and {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
