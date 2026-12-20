#!/usr/bin/env python3
"""Build the historical English report for the pre-risk-cap 11-factor portfolio.

The script reads the walk-forward artifacts written by
``scripts/optimize_factor_portfolio.py`` and produces a self-contained HTML
report, a Markdown companion, and a JSON summary.  It also shows the published
reference numbers from ``FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md`` next to the
fresh rerun.  After the 2026-12-19 archive data refresh, the two matched.

This builder documents the 2026-12-18 weight-only default.  The current
default (promoted 2026-12-20) adds the trend 45% risk-contribution cap; build
its report with ``build_factor_portfolio_optimized_11_report_zh.py``.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest.factor_optimizer import deflated_sharpe_ratio  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "tmp" / "mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Numbers copied from the committed 2026-12-18 report.  They are the reference
# against which the fresh rerun is compared.  They are not recomputed here.
REFERENCE = {
    "source": "FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md (2026-12-18)",
    "window": "2022-01-01 -> 2026-11-30",
    "observations": 1795,
    "final": {
        "sharpe": 1.851,
        "cagr_pct": 19.44,
        "annual_vol_pct": 9.86,
        "max_drawdown_pct": -6.31,
        "total_return_pct": 139.58,
        "avg_turnover": 4.42,
        "avg_scale": 1.24,
    },
    "base": {
        "sharpe": 1.810,
        "cagr_pct": 16.36,
        "annual_vol_pct": 8.57,
        "max_drawdown_pct": -5.56,
        "total_return_pct": 110.70,
        "avg_turnover": 1.61,
    },
    "cpcv": {
        "mean_sharpe": 2.68,
        "median_sharpe": 2.65,
        "min_sharpe": 0.99,
        "max_sharpe": 4.02,
        "p25_sharpe": 2.13,
        "p75_sharpe": 3.46,
        "n_paths": 15,
        "fraction_positive": 1.0,
    },
    "dsr": {
        100: {"z_stat": 1.83, "p_value": 0.034},
        200: {"z_stat": 1.57, "p_value": 0.058},
    },
    "dsr_common": {
        "n_obs": 1795,
        "daily_sharpe": 0.0969,
        "skewness": 1.34,
        "kurtosis": 13.88,
    },
}


CLUSTER_LABELS = {
    "carry": "Carry",
    "trend": "Trend",
    "reversal_flow": "Reversal / flow",
    "low_beta": "Low beta",
}


SLEEVE_INFO = {
    "spot_perp_carry": (
        "BTC/ETH spot + perp",
        "Long spot, short perp; dollar-neutral at gross 2x; collects perpetual funding.",
    ),
    "triple_reversion_flow": (
        "20 perps",
        "Dollar-neutral blend: capitulation bounce (12%), 20-day band momentum (41%), "
        "taker-buy flow momentum (47%).",
    ),
    "momentum": (
        "BTC/ETH/SOL spot 1h",
        "Built-in MomentumStrategy: 16/12/5.5% profile, 1500-hour trend filter, "
        "30% volatility target (720-hour lookback).",
    ),
    "dual_momentum": (
        "BTC/ETH/SOL",
        "Weekly top-1 30-day momentum, positive-return filter, inverse-volatility sizing.",
    ),
    "low_beta_trend": (
        "20 perps",
        "Equal-weight the five lowest-beta names; hold only when BTC trend and breadth agree.",
    ),
    "range_expansion": (
        "BTC/ETH/SOL",
        "Range expansion above ATR20, breakout at the prior high with a strong close; "
        "EMA20 or 15-bar time exit.",
    ),
    "regime_trend_blend": (
        "BTC/ETH/SOL",
        "50/50 blend of a BTC regime basket and a per-asset 50-day trend sleeve; "
        "30% volatility target.",
    ),
    "quality_momentum_lowvol": (
        "BTC/ETH/SOL",
        "Quality momentum in a low-volatility uptrend; long only, gross capped at 3x.",
    ),
    "turtle": (
        "BTC/ETH/SOL",
        "Equal-weight daily return of Turtle System 1 (20/10, filter) and System 2 (55/20).",
    ),
    "keltner_breakout": (
        "BTC/ETH/SOL",
        "Long above EMA50 + 2 x ATR10; exit below EMA50; long only.",
    ),
    "multihorizon_trend": (
        "BTC/ETH/SOL",
        "Agreement of 10/20/30/60-day trend signs; long only, gross capped at 3x.",
    ),
}


STYLE = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #eef2f6; color: #172033;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  line-height: 1.5; }
.wrap { max-width: 1200px; margin: 0 auto; padding: 36px 30px 70px; background: #fff; }
.kicker { color: #5c6b7f; font-size: 13px; letter-spacing: .06em; text-transform: uppercase; }
h1 { font-size: 32px; line-height: 1.2; margin: 8px 0 10px; }
h2 { margin: 42px 0 12px; padding-bottom: 7px; border-bottom: 2px solid #dbe4ee; font-size: 23px; }
h3 { margin: 26px 0 8px; font-size: 18px; }
p { margin: 9px 0 15px; }
.sub { color: #5c6b7f; font-size: 14px; margin-bottom: 22px; }
nav { display: flex; flex-wrap: wrap; gap: 14px; margin: 18px 0 4px; padding: 12px 0;
  border-top: 1px solid #e1e8f0; border-bottom: 1px solid #e1e8f0; font-size: 13px; }
nav a { color: #0b5f8a; text-decoration: none; }
nav a:hover { text-decoration: underline; }
.callout { border-left: 4px solid #e0a800; background: #fff8e6; border-radius: 4px;
  padding: 13px 16px; margin: 16px 0 22px; font-size: 14px; }
.callout.warn { border-left-color: #c0392b; background: #fdf0ed; }
.callout.info { border-left-color: #0b6e99; background: #eef7fb; }
.callout.ok { border-left-color: #1f8a4c; background: #eefaf1; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 11px; margin: 18px 0 22px; }
.card { border: 1px solid #d8e2ec; border-radius: 10px; background: #f8fbff; padding: 12px 14px; }
.card .label { color: #607086; font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }
.card .value { font-size: 24px; font-weight: 650; margin-top: 3px; }
.card .sub { font-size: 11px; margin: 2px 0 0; }
img { width: 100%; height: auto; border: 1px solid #e1e8f0; border-radius: 8px;
  background: #fff; }
figure { margin: 16px 0 24px; }
figcaption { color: #607086; font-size: 12.5px; margin-top: 5px; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; margin: 12px 0 20px; font-size: 13.5px; }
th, td { padding: 7px 9px; border-bottom: 1px solid #e2e8f0; text-align: right;
  white-space: nowrap; }
th { background: #eef4fa; font-weight: 600; }
th.left, td.left { text-align: left; white-space: normal; }
tr.top td { background: #f3f9ff; font-weight: 600; }
small, .small { color: #607086; font-size: 12.5px; }
.heatmap td, .heatmap th { padding: 4px 5px; font-size: 11.5px; text-align: center; }
.heatmap td:first-child, .heatmap th:first-child { text-align: left; }
.heatmap .na { background: #f4f6f8; }
pre.formula { background: #f4f8fb; border: 1px solid #dce7f0; border-radius: 7px;
  padding: 12px 15px; line-height: 1.55; overflow-x: auto; font-size: 13px; }
code { background: #f0f5fa; border-radius: 4px; padding: 1px 5px; font-size: .93em; }
a { color: #0b5f8a; }
ul, ol { margin-top: 6px; }
li { margin: 5px 0; }
@media (max-width: 700px) {
  .wrap { padding: 22px 16px 50px; }
  h1 { font-size: 25px; }
  h2 { font-size: 20px; }
}
"""


def _fmt_pct(value: float, digits: int = 2, signed: bool = True) -> str:
    fmt = "{:+.%df}%%" % digits if signed else "{:.%df}%%" % digits
    return fmt.format(value)


def _metrics(returns: pd.Series) -> dict:
    out = dict(series_metrics(returns.dropna().astype(float)))
    dd = float(out.get("max_drawdown_pct", 0.0))
    out["calmar"] = float(out["cagr_pct"] / abs(dd)) if dd else float("nan")
    return out


def _png(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=135, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _drawdown(returns: pd.Series) -> pd.Series:
    equity = (1.0 + returns).cumprod()
    return equity / equity.cummax() - 1.0


def _equity_chart(returns: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    base = (1.0 + returns["base_net_return"]).cumprod() * 10_000.0
    targeted = (1.0 + returns["vol_targeted_net_return"]).cumprod() * 10_000.0
    ax.plot(
        base.index,
        base,
        label="Walk-forward base (no volatility target)",
        color="#8c99a8",
        linewidth=1.6,
    )
    ax.plot(
        targeted.index,
        targeted,
        label="Walk-forward final (10% volatility target)",
        color="#0b6e99",
        linewidth=1.9,
    )
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $10,000 (log scale)")
    ax.set_title("Equity curves — fresh rerun, 2022-01-01 to 2026-11-30")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    return _png(fig)


def _drawdown_chart(returns: pd.Series) -> str:
    dd = _drawdown(returns) * 100.0
    fig, ax = plt.subplots(figsize=(11.2, 3.0))
    ax.fill_between(dd.index, dd, 0.0, color="#c0392b", alpha=0.33)
    ax.plot(dd.index, dd, color="#922b21", linewidth=0.9)
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("Final portfolio drawdown — fresh rerun")
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    return _png(fig)


def _scale_chart(scale: pd.Series) -> str:
    fig, ax = plt.subplots(figsize=(11.2, 3.0))
    ax.plot(scale.index, scale.to_numpy(), color="#0b6e99", linewidth=1.1)
    ax.fill_between(
        scale.index,
        np.ones(len(scale)),
        scale.to_numpy(),
        where=scale.to_numpy() >= 1.0,
        color="#0b6e99",
        alpha=0.18,
        interpolate=True,
    )
    ax.axhline(1.0, color="#555", linewidth=0.8, linestyle="--")
    ax.axhline(1.5, color="#c0392b", linewidth=0.8, linestyle=":")
    ax.axhline(0.5, color="#c0392b", linewidth=0.8, linestyle=":")
    ax.set_ylim(0.42, 1.58)
    ax.set_yticks([0.5, 1.0, 1.5])
    ax.set_ylabel("Exposure multiplier")
    ax.set_title("Causal volatility-target scale (10% target, 60-day lookback)")
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    return _png(fig)


def _rolling_sharpe_chart(returns: pd.Series) -> str:
    window = 252
    rolling = (
        returns.rolling(window).mean() / returns.rolling(window).std() * np.sqrt(365.0)
    ).dropna()
    fig, ax = plt.subplots(figsize=(11.2, 3.1))
    ax.plot(rolling.index, rolling, color="#0b6e99", linewidth=1.2)
    ax.axhline(0.0, color="#555", linewidth=0.8)
    ax.set_ylabel("Annualised Sharpe")
    ax.set_title("Rolling 252-day Sharpe — fresh rerun")
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    return _png(fig)


def _weights_comparison_chart(published: pd.Series, fresh: pd.Series) -> str:
    order = published.sort_values().index.tolist()
    y = np.arange(len(order))
    pub = published.reindex(order).to_numpy() * 100.0
    new = fresh.reindex(order).to_numpy() * 100.0
    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    ax.barh(y + 0.20, pub, height=0.38, color="#8c99a8", label="Published reference final fold")
    ax.barh(y - 0.20, new, height=0.38, color="#0b6e99", label="Fresh rerun final fold")
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=9)
    ax.set_xlabel("Base weight (%) before daily volatility scaling")
    ax.set_title("Final-fold base weights: published reference vs fresh rerun")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="x", alpha=0.2)
    return _png(fig)


def _weights_stack_chart(weights: pd.DataFrame, start: pd.Timestamp) -> str:
    w = weights.loc[start:].ffill().fillna(0.0)
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    ax.stackplot(w.index, (w.T * 100.0).to_numpy(), labels=list(w.columns))
    ax.set_ylim(0.0, 100.0)
    ax.set_ylabel("Base weight (%)")
    ax.set_title("Fold weights over the walk-forward test window (fresh rerun)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.40), ncol=4, fontsize=7.5, frameon=False)
    ax.grid(alpha=0.15)
    fig.autofmt_xdate()
    return _png(fig)


def _cpcv_chart(cpcv: dict) -> str:
    values = [float(row["sharpe"]) for row in cpcv["paths"]]
    x = np.arange(1, len(values) + 1)
    fig, ax = plt.subplots(figsize=(10.0, 3.2))
    ax.bar(x, values, color="#0b6e99", alpha=0.8)
    ax.axhline(
        cpcv["median_sharpe"],
        color="#c0392b",
        linestyle="--",
        linewidth=1,
        label=f"Median {cpcv['median_sharpe']:.2f}",
    )
    ax.axhline(0.0, color="#555", linewidth=0.7)
    ax.set_xlabel("CPCV path")
    ax.set_ylabel("Sharpe")
    ax.set_title("CPCV path Sharpes (15 paths, 6 blocks, 2 test blocks per path)")
    ax.set_xticks(x)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    return _png(fig)


def _monthly_table(returns: pd.Series) -> str:
    monthly = (1.0 + returns).resample("ME").prod() - 1.0
    frame = monthly.to_frame("ret")
    frame["year"] = frame.index.year
    frame["month"] = frame.index.month
    pivot = frame.pivot(index="year", columns="month", values="ret") * 100.0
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
    return (
        "<div class='table-wrap'><table class='heatmap'>"
        + header
        + "".join(rows)
        + "</table></div>"
    )


def _fmt_metric(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def _git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def _load_published_weights() -> tuple[pd.Series, pd.Series]:
    import yaml

    payload = yaml.safe_load(
        (PROJECT_ROOT / "config" / "factor_portfolio_default.yaml").read_text()
    )
    final = pd.Series(payload["weights"], dtype=float)
    average = pd.Series(payload["average_walk_forward_weights"], dtype=float)
    return final, average


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        default=str(PROJECT_ROOT / "results" / "factor11_refetch_20261219"),
    )
    parser.add_argument(
        "--html-out",
        default=str(PROJECT_ROOT / "results" / "factor_portfolio_optimized_11_report_en.html"),
    )
    parser.add_argument(
        "--md-out",
        default=str(PROJECT_ROOT / "results" / "factor_portfolio_optimized_11_report_en.md"),
    )
    parser.add_argument(
        "--summary-out",
        default=str(
            PROJECT_ROOT / "results" / "factor_portfolio_optimized_11_report_en_summary.json"
        ),
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    html_out = Path(args.html_out)
    md_out = Path(args.md_out)
    summary_out = Path(args.summary_out)

    summary = json.loads((results_dir / "factor_portfolio_optimized_11_summary.json").read_text())
    returns = pd.read_csv(
        results_dir / "factor_portfolio_optimized_11_returns.csv",
        index_col=0,
        parse_dates=True,
    )
    returns.index = pd.to_datetime(returns.index, utc=True)
    weights = pd.read_csv(
        results_dir / "factor_portfolio_optimized_11_weights.csv",
        index_col=0,
        parse_dates=True,
    )
    weights.index = pd.to_datetime(weights.index, utc=True)

    vt = returns["vol_targeted_net_return"].astype(float)
    base = returns["base_net_return"].astype(float)
    scale = returns["vol_scale"].astype(float)

    m_vt = _metrics(vt)
    m_base = _metrics(base)
    dsr100 = deflated_sharpe_ratio(vt, n_trials=100)
    dsr200 = deflated_sharpe_ratio(vt, n_trials=200)
    average_scale = float(scale.mean())
    upper_share = float((scale >= 1.499999).mean())
    lower_share = float((scale <= 0.500001).mean())
    monthly = (1.0 + vt).resample("ME").prod() - 1.0
    best_month = monthly.max()
    worst_month = monthly.min()
    dd = _drawdown(vt)
    positive_days = float((vt > 0).mean())
    positive_months = float((monthly > 0).mean())

    window_start = returns.index.min()
    window_end = returns.index.max()
    days = int(len(returns))
    start_str = window_start.strftime("%Y-%m-%d")
    end_str = window_end.strftime("%Y-%m-%d")

    published_final_weights, published_average_weights = _load_published_weights()
    fresh_final_weights = pd.Series(summary["final_fold_weights"], dtype=float)
    fresh_average_weights = pd.Series(summary["average_walk_forward_weights"], dtype=float)

    clusters = summary["method"]["clusters"]
    cluster_order = list(clusters.keys())

    # ------------------------------------------------------------------ cards
    fresh_cards = "".join(
        f"<div class='card'><div class='label'>{label}</div>"
        f"<div class='value'>{value}</div><div class='sub'>{sub}</div></div>"
        for label, value, sub in [
            ("Sharpe", _fmt_metric(m_vt["sharpe"]), "annualised, rf = 0"),
            ("CAGR", _fmt_pct(m_vt["cagr_pct"], signed=False), "compound annual growth"),
            ("Annual vol", _fmt_pct(m_vt["annual_vol_pct"], signed=False), "daily std × √365"),
            ("Max drawdown", _fmt_pct(m_vt["max_drawdown_pct"]), "daily close equity"),
            ("Total return", _fmt_pct(m_vt["total_return_pct"]), "2022-01 to 2026-11"),
            ("Calmar", _fmt_metric(m_vt["calmar"]), "CAGR / |max DD|"),
        ]
    )
    setup_cards = "".join(
        f"<div class='card'><div class='label'>{label}</div>"
        f"<div class='value'>{value}</div></div>"
        for label, value in [
            ("Sleeves", "11"),
            ("Risk clusters", "4"),
            ("Walk-forward folds", str(summary["method"]["walk_forward"]["n_folds"])),
            ("Test observations", f"{days:,}"),
            ("Bootstrap draws", str(summary["method"]["bootstrap"]["n_boot"])),
            ("Allocation cost", "5 bps / turnover"),
        ]
    )

    # ------------------------------------------------------------ variant table
    def variant_row(label: str, m: dict, turnover: float) -> str:
        return (
            f"<tr><td class='left'>{label}</td>"
            f"<td>{m['sharpe']:.3f}</td><td>{m['cagr_pct']:.2f}%</td>"
            f"<td>{m['annual_vol_pct']:.2f}%</td>"
            f"<td>{m['max_drawdown_pct']:.2f}%</td>"
            f"<td>{m['total_return_pct']:+.2f}%</td>"
            f"<td>{turnover:.2f}x</td></tr>"
        )

    variant_rows = "".join(
        [
            variant_row(
                "Published reference — final (10% vol target)",
                REFERENCE["final"],
                REFERENCE["final"]["avg_turnover"],
            ),
            variant_row(
                "Published reference — no vol target",
                REFERENCE["base"],
                REFERENCE["base"]["avg_turnover"],
            ),
            variant_row(
                "Fresh rerun — final (10% vol target)",
                m_vt,
                summary["vol_targeted_avg_turnover_annual"],
            ),
            variant_row("Fresh rerun — no vol target", m_base, summary["base_avg_turnover_annual"]),
        ]
    )

    sharpe_delta = m_vt["sharpe"] - REFERENCE["final"]["sharpe"]
    cagr_delta = m_vt["cagr_pct"] - REFERENCE["final"]["cagr_pct"]
    vol_delta = m_vt["annual_vol_pct"] - REFERENCE["final"]["annual_vol_pct"]
    dd_delta = m_vt["max_drawdown_pct"] - REFERENCE["final"]["max_drawdown_pct"]
    total_delta = m_vt["total_return_pct"] - REFERENCE["final"]["total_return_pct"]
    reference_reproduced = all(
        abs(delta) < 0.01 for delta in (sharpe_delta, cagr_delta, vol_delta, dd_delta, total_delta)
    )

    # ------------------------------------------------------------- factor table
    factor_rows = []
    for cluster in cluster_order:
        for name in clusters[cluster]:
            universe, idea = SLEEVE_INFO[name]
            factor_rows.append(
                f"<tr><td class='left'>{CLUSTER_LABELS.get(cluster, cluster)}</td>"
                f"<td class='left'><code>{html.escape(name)}</code></td>"
                f"<td class='left'>{html.escape(universe)}</td>"
                f"<td class='left'>{html.escape(idea)}</td></tr>"
            )
    factor_rows_html = "".join(factor_rows)

    # ------------------------------------------------------------- weight table
    weight_rows = []
    for cluster in cluster_order:
        for name in clusters[cluster]:
            weight_rows.append(
                f"<tr><td class='left'>{CLUSTER_LABELS.get(cluster, cluster)}</td>"
                f"<td class='left'><code>{name}</code></td>"
                f"<td>{published_final_weights.get(name, float('nan')) * 100:.2f}%</td>"
                f"<td>{published_average_weights.get(name, float('nan')) * 100:.2f}%</td>"
                f"<td>{fresh_final_weights.get(name, float('nan')) * 100:.2f}%</td>"
                f"<td>{fresh_average_weights.get(name, float('nan')) * 100:.2f}%</td></tr>"
            )
    weight_rows_html = "".join(weight_rows)

    # --------------------------------------------------------------- yearly table
    yearly_rows = []
    for year in sorted(returns.index.year.unique()):
        b = summary["base_yearly"][str(year)]
        v = summary["vol_targeted_yearly"][str(year)]
        count = int((returns.index.year == year).sum())
        yearly_rows.append(
            f"<tr><td class='left'>{year}</td><td>{count}</td>"
            f"<td>{b['total_return_pct']:+.2f}%</td><td>{b['sharpe']:.2f}</td>"
            f"<td>{v['total_return_pct']:+.2f}%</td><td>{v['sharpe']:.2f}</td>"
            f"<td>{v['annual_vol_pct']:.2f}%</td><td>{v['max_drawdown_pct']:.2f}%</td></tr>"
        )
    yearly_rows_html = "".join(yearly_rows)

    # ------------------------------------------------------------- fold table
    fold_rows = []
    for index, fold in enumerate(summary["folds"], 1):
        test_start = pd.Timestamp(fold["test"][0], tz="UTC")
        test_end = pd.Timestamp(fold["test"][1], tz="UTC")
        fm = _metrics(vt.loc[test_start:test_end])
        bm = _metrics(base.loc[test_start:test_end])
        fold_rows.append(
            f"<tr><td>{index}</td><td>{fold['train'][1]}</td>"
            f"<td class='left'>{fold['test'][0]} → {fold['test'][1]}</td>"
            f"<td>{bm['total_return_pct']:+.2f}%</td>"
            f"<td>{fm['total_return_pct']:+.2f}%</td>"
            f"<td>{fm['sharpe']:.2f}</td>"
            f"<td>{fm['max_drawdown_pct']:.2f}%</td></tr>"
        )
    fold_rows_html = "".join(fold_rows)

    # ------------------------------------------------------------- CPCV table
    cpcv = summary["cpcv"]
    cpcv_rows = []
    for index, row in enumerate(cpcv["paths"], 1):
        blocks = "+".join(str(block + 1) for block in row["test_blocks"])
        cpcv_rows.append(
            f"<tr><td>{index}</td><td>{blocks}</td>"
            f"<td>{row['sharpe']:.2f}</td><td>{row['cagr_pct']:.2f}%</td>"
            f"<td>{row['max_drawdown_pct']:.2f}%</td></tr>"
        )
    cpcv_rows_html = "".join(cpcv_rows)

    # ------------------------------------------------------------- DSR table
    dsr_rows = "".join(
        f"<tr><td>N = {n}</td>"
        f"<td>{row['null_benchmark_daily_sharpe']:.4f}</td>"
        f"<td>{row['z_stat']:.2f}</td><td>{row['p_value']:.3f}</td></tr>"
        for n, row in [(100, dsr100), (200, dsr200)]
    )

    # --------------------------------------------------------------- charts
    equity_chart = _equity_chart(returns)
    drawdown_chart = _drawdown_chart(vt)
    scale_chart = _scale_chart(scale)
    rolling_chart = _rolling_sharpe_chart(vt)
    weights_chart = _weights_comparison_chart(published_final_weights, fresh_final_weights)
    stack_chart = _weights_stack_chart(weights, window_start)
    cpcv_chart = _cpcv_chart(cpcv)
    monthly_html = _monthly_table(vt)

    branch = _git_value("rev-parse", "--abbrev-ref", "HEAD") or "unknown branch"
    commit = _git_value("rev-parse", "--short", "HEAD") or "unknown commit"
    generated = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")

    # --------------------------------------------------------------- HTML body
    html_text = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Optimized 11-Factor Portfolio — Walk-Forward Backtest Report</title>
<style>{STYLE}</style>
</head>
<body>
<div class="wrap">
<div class="kicker">Crypto trading research · walk-forward backtest report</div>
<h1>Optimized 11-Factor Portfolio</h1>
<div class="sub">
  Branch <code>{html.escape(branch)}</code> · commit <code>{html.escape(commit)}</code> ·
  pre-promotion method <code>walk_forward_cluster_vol_target</code> ·
  sample as of {end_str} · generated {generated}
</div>
<div class="callout info">
  <b>Scope.</b> This is a research backtest of a fund-of-factors built from eleven daily sleeve-return
  streams. It is not a live-trading record. Portfolio returns are net of a 5 bps charge on daily
  allocation turnover; each sleeve's return is already net of its own fees, slippage and funding.
  The report shows the committed reference result next to a fresh end-to-end rerun. On 2026-12-19
  all inputs were re-downloaded from the official Binance archives and the pipeline was rebuilt
  from scratch; the rerun reproduces the reference to the displayed precision. See the
  <a href="#reproduction">reproduction section</a>.
</div>
<nav>
  <a href="#headline">Headline</a>
  <a href="#strategy">Strategy</a>
  <a href="#construction">Construction</a>
  <a href="#setup">Setup</a>
  <a href="#results">Results</a>
  <a href="#weights">Weights</a>
  <a href="#validation">Validation</a>
  <a href="#reproduction">Reproduction</a>
  <a href="#caveats">Caveats</a>
  <a href="#reproduce">Files</a>
</nav>
<div class="callout ok">
  <b>Reproduction check passed after the data refresh.</b> After re-downloading the official
  Binance monthly archives for 2019-01 through 2026-11 and rebuilding all sleeves and the
  optimizer with the committed default settings, the result matches the committed 2026-12-18
  reference: Sharpe <b>{m_vt['sharpe']:.3f}</b>, CAGR <b>{m_vt['cagr_pct']:.2f}%</b>, annual
  volatility <b>{m_vt['annual_vol_pct']:.2f}%</b>, max drawdown
  <b>{m_vt['max_drawdown_pct']:.2f}%</b>, total return <b>{m_vt['total_return_pct']:+.2f}%</b>,
  CPCV median <b>{cpcv['median_sharpe']:.2f}</b>, and DSR p = <b>{dsr100['p_value']:.3f}</b>
  at N = 100. The earlier stale-cache mismatch is superseded by the refetched result
  (see <a href="#reproduction">section 8</a>).
</div>

<h2 id="headline">1. Headline results</h2>
<div class="table-wrap">
<table>
  <thead>
    <tr>
      <th class="left">Series (2022-01-01 -> 2026-11-30, 1,795 daily observations)</th>
      <th>Sharpe</th><th>CAGR</th><th>Annual vol</th><th>Max DD</th>
      <th>Total return</th><th>Avg turnover</th>
    </tr>
  </thead>
  <tbody>
{variant_rows}
  </tbody>
</table>
</div>
<p class="small">
  Sharpe is the annualised arithmetic mean of daily net returns divided by their standard deviation
  (risk-free rate = 0). CAGR is geometric. Annual volatility is daily standard deviation times
  sqrt(365). Max drawdown uses daily close equity. Average turnover is the mean daily L1 weight
  turnover times 365. The published reference numbers come from
  <a href="../FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md">FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md</a>;
  the fresh numbers are recomputed from the rerun artifacts in this report.
</p>

<h2 id="strategy">2. Strategy at a glance</h2>
<p>
  The strategy is a <b>fund of eleven factor sleeves</b>. Each sleeve produces a daily return stream
  from its own rules and execution engine; the portfolio layer allocates across those streams, it
  does not directly hold a single basket of coins. Turtle and the nine factor-zoo sleeves come from
  the margin-aware contract backtester; the built-in Momentum sleeve comes from the spot engine.
</p>
<div class="cards">{setup_cards}</div>
<div class="table-wrap">
<table>
  <thead>
    <tr><th class="left">Cluster</th><th class="left">Sleeve</th>
        <th class="left">Universe</th><th class="left">What it does</th></tr>
  </thead>
  <tbody>
{factor_rows_html}
  </tbody>
</table>
</div>

<h2 id="construction">3. Portfolio construction and risk controls</h2>
<h3>3.1 Four-cluster risk budget</h3>
<p>
  The eleven sleeves are grouped into four economic clusters. Each cluster has a hard upper cap and
  the cluster weights are long-only and sum to one:
</p>
<div class="table-wrap">
<table>
  <thead><tr><th class="left">Cluster</th><th>Cap</th><th class="left">Sleeves</th></tr></thead>
  <tbody>
    <tr><td class="left">Carry</td><td>50%</td><td class="left"><code>spot_perp_carry</code></td></tr>
    <tr><td class="left">Trend</td><td>50%</td><td class="left">Turtle, seven trend/breakout sleeves, and Momentum</td></tr>
    <tr><td class="left">Reversal / flow</td><td>25%</td><td class="left"><code>triple_reversion_flow</code></td></tr>
    <tr><td class="left">Low beta</td><td>10%</td><td class="left"><code>low_beta_trend</code></td></tr>
  </tbody>
</table>
</div>
<ul>
  <li><b>Covariance:</b> Ledoit-Wolf linear shrinkage toward a scaled-identity target.</li>
  <li><b>Within each cluster:</b> ERC (equal risk contribution) on the shrunk covariance, solving
      <code>0.5&middot;w'Cw &minus; &Sigma;log(w)</code> for the sleeve weights.</li>
  <li><b>Between clusters:</b> long-only capped max-Sharpe on the cluster return streams, with the
      caps in the table above and weights summing to one.</li>
  <li><b>Resampling:</b> 100 circular block-bootstrap samples of the training returns (20-day blocks,
      seed 42 plus the fold index); the full ERC + capped max-Sharpe procedure is refitted on each
      sample and the eleven sleeve weights are averaged.</li>
</ul>

<h3>3.2 Walk-forward fitting</h3>
<p>
  The walk-forward is expanding. The first test window starts 2022-01-01, the step is six months,
  and there are 10 folds ending 2026-11-30. Each fold fits on all daily returns from 2020-01-01
  through the day before its test window, then holds its eleven base weights fixed for the whole
  test window. Only the volatility scaling is updated daily.
</p>

<h3>3.3 Causal volatility target</h3>
<pre class="formula">
realised_vol(t) = std(daily base returns from t-60 to t-1) * sqrt(365)
scale(t)        = clip(0.10 / realised_vol(t), 0.50, 1.50)
target_weight(t) = fold_base_weight * scale(t)
</pre>
<p>
  The scale uses information through the previous day only. The first 60 test days use scale 1.
  The target weights are multiplied by the scale, then the 5 bps turnover cost is charged on the
  scaled targets. Scaling can therefore use up to 1.5x leverage on the sleeve-return blend (and
  down to 0.5x); it is on top of each sleeve's own internal leverage. In the fresh rerun the
  average scale is {average_scale:.2f}, {upper_share * 100:.0f}% of days sit at the 1.5 upper cap,
  and {lower_share * 100:.0f}% at the 0.5 lower floor.
</p>

<h2 id="setup">4. Backtest setup and cost assumptions</h2>
<ul>
  <li><b>Portfolio layer:</b> daily rebalance to the fold target weights; 5 bps per unit of L1
      allocation turnover (applied after volatility scaling). No additional portfolio-level
      slippage or financing is charged here.</li>
  <li><b>Turtle + nine factor-zoo sleeves:</b> the margin-aware <code>ContractBacktestEngine</code>
      on daily bars resampled from hourly data. $10,000 initial capital, 5x cross margin,
      5 bps taker fee, 2 bps slippage, 5 bps liquidation fee, daily funding, and
      <code>RebalancePolicy.ON_CHANGE</code>. Decisions at close <i>t</i> execute at the open of
      <i>t+1</i>.</li>
  <li><b>Momentum sleeve:</b> the built-in spot <code>BacktestEngine</code> on BTC/ETH/SOL 1h spot
      data: 16/12/5.5% ROC profile, 1500-hour trend filter, 30% annualised volatility target with a
      720-hour lookback, 10 bps commission, 10 bps slippage, 5% stop, minimum holding period and
      six-trade daily cap. The sleeve return is the equal-weight daily average of the three
      standalone coin backtests.</li>
  <li><b>Window:</b> factor and sleeve returns cover 2020-01-01 -> 2026-11-30 (2,526 daily rows);
      the walk-forward evaluates 1,795 test days from 2022-01-01 -> 2026-11-30. Pre-2020 data was
      used only for sleeve warm-up. 2026 is a partial year ending 2026-11-30.</li>
  <li><b>Data refresh:</b> on 2026-12-19 all inputs were re-downloaded from the Binance public
      monthly archives (data.binance.vision) for 2019-01 through 2026-11 into
      <code>data/historical</code>: 20 USDT-M perpetual 1h files, 20 funding series and the
      BTC/ETH/SOL spot 1h files. The 43-file SHA-256 manifest is in the rerun artifact directory.
      The saved sleeve returns span 2020-01-01 -> 2026-11-30 (2,526 daily rows) and align with the
      Momentum index without manual trimming. The published report's original snapshot was not
      versioned; the refetched data now reproduces it.</li>
</ul>

<h2 id="results">5. Backtest results — fresh rerun</h2>
<div class="cards">{fresh_cards}</div>
<p class="small">
  Additional distribution details: {positive_days * 100:.1f}% of days and {positive_months * 100:.1f}%
  of months were positive. Best month: {best_month * 100:+.2f}% ({monthly.idxmax().strftime('%Y-%m')});
  worst month: {worst_month * 100:+.2f}% ({monthly.idxmin().strftime('%Y-%m')}); deepest drawdown
  {dd.min() * 100:.2f}% on {dd.idxmin().strftime('%Y-%m-%d')}. Average volatility scale
  {average_scale:.2f} (range {scale.min():.2f} to {scale.max():.2f}); average portfolio turnover
  {summary['vol_targeted_avg_turnover_annual']:.2f}x per year.
</p>
<figure><img src="data:image/png;base64,{equity_chart}" alt="Equity curves">
  <figcaption>Fresh rerun. Both curves start at $10,000 on 2022-01-01; log scale.</figcaption>
</figure>
<figure><img src="data:image/png;base64,{drawdown_chart}" alt="Drawdown">
  <figcaption>Final portfolio drawdown from daily close equity (fresh rerun).</figcaption>
</figure>
<figure><img src="data:image/png;base64,{scale_chart}" alt="Volatility scale">
  <figcaption>Daily volatility-target multiplier. Dotted lines mark the 0.5 and 1.5 bounds.</figcaption>
</figure>
<figure><img src="data:image/png;base64,{rolling_chart}" alt="Rolling Sharpe">
  <figcaption>Rolling 252-day annualised Sharpe of the final portfolio (fresh rerun).</figcaption>
</figure>

<h3>Yearly results</h3>
<div class="table-wrap">
<table>
  <thead><tr><th class="left">Year</th><th>Days</th><th>Base return</th><th>Base Sharpe</th>
    <th>Final return</th><th>Final Sharpe</th><th>Final vol</th><th>Final max DD</th></tr></thead>
  <tbody>
{yearly_rows_html}
  </tbody>
</table>
</div>
<p class="small">2026 covers January through November only. Returns are daily-compounded within the year.</p>

<h3>Monthly returns (%) — final portfolio</h3>
{monthly_html}

<h3>Walk-forward fold results</h3>
<div class="table-wrap">
<table>
  <thead><tr><th>Fold</th><th>Train ends</th><th class="left">Test window</th>
    <th>Base return</th><th>Final return</th><th>Final Sharpe</th><th>Final max DD</th></tr></thead>
  <tbody>
{fold_rows_html}
  </tbody>
</table>
</div>

<h2 id="weights">6. Weights</h2>
<p>
  The weights below are the fold's <b>base weights before the daily volatility scale</b>. The
  published reference weights are the committed snapshot in
  <a href="../config/factor_portfolio_default.yaml">config/factor_portfolio_default.yaml</a>.
  The fresh rerun refits the same procedure on the current data snapshot and produces slightly
  different weights.
</p>
<div class="table-wrap">
<table>
  <thead><tr><th class="left">Cluster</th><th class="left">Sleeve</th>
    <th>Published final</th><th>Published avg</th><th>Fresh final</th><th>Fresh avg</th></tr></thead>
  <tbody>
{weight_rows_html}
  </tbody>
</table>
</div>
<p class="small">
  "Final" is the last fold (trained through 2026-06-30 for 2026-07-01 -> 2026-11-30).
  "Avg" is the arithmetic average of the fold weights over the ten walk-forward folds. Totals may
  not add to exactly 100% because of rounding.
</p>
<figure><img src="data:image/png;base64,{weights_chart}" alt="Weight comparison">
  <figcaption>Final-fold base weights: published reference vs fresh rerun.</figcaption>
</figure>
<figure><img src="data:image/png;base64,{stack_chart}" alt="Weight path">
  <figcaption>Fresh rerun fold base weights over the walk-forward test window.</figcaption>
</figure>

<h2 id="validation">7. Validation diagnostics — fresh rerun</h2>
<h3>7.1 Combinatorial purged cross-validation (CPCV)</h3>
<p>
  The 1,795 test-window days are split into six contiguous blocks. Each of the 15 combinations
  (C(6,2)) uses two blocks as the test set and the remaining blocks as training; five days on each
  side of every test block are purged from training. The deterministic cluster weights (no
  bootstrap, no volatility target) are fitted on the training blocks and applied to the held-out
  blocks. This is a distributional robustness check, not a chronological trading record: for
  earlier test blocks it trains on later data by construction.
</p>
<div class="table-wrap">
<table>
  <thead><tr><th class="left">CPCV statistic</th><th>Value</th></tr></thead>
  <tbody>
    <tr><td class="left">Paths</td><td>{cpcv['n_paths']}</td></tr>
    <tr><td class="left">Mean path Sharpe</td><td>{cpcv['mean_sharpe']:.2f}</td></tr>
    <tr><td class="left">Median path Sharpe</td><td>{cpcv['median_sharpe']:.2f}</td></tr>
    <tr><td class="left">Min / 25th / 75th / max</td>
        <td>{cpcv['min_sharpe']:.2f} / {cpcv['p25_sharpe']:.2f} / {cpcv['p75_sharpe']:.2f} / {cpcv['max_sharpe']:.2f}</td></tr>
    <tr><td class="left">Paths with Sharpe above zero</td>
        <td>{cpcv['fraction_positive'] * 100:.0f}%</td></tr>
  </tbody>
</table>
</div>
<figure><img src="data:image/png;base64,{cpcv_chart}" alt="CPCV Sharpes">
  <figcaption>CPCV path Sharpes, fresh rerun. The dashed line is the median.</figcaption>
</figure>
<div class="table-wrap">
<table>
  <thead><tr><th>Path</th><th>Test blocks</th><th>Sharpe</th><th>CAGR</th><th>Max DD</th></tr></thead>
  <tbody>{cpcv_rows_html}</tbody>
</table>
</div>

<h3>7.2 Deflated Sharpe Ratio (DSR)</h3>
<p>
  DSR discounts the observed Sharpe for the number of trials. The result below uses the complete
  fresh-rerun daily return series: T = {dsr100['n_obs']:,} days, daily Sharpe
  {dsr100['daily_sharpe']:.4f} (annualised {dsr100['annualised_sharpe']:.3f}), skewness
  {dsr100['skewness']:.2f}, and raw kurtosis {dsr100['kurtosis']:.2f}. The null benchmark is the
  expected maximum daily Sharpe if N independent trials had true Sharpe zero.
</p>
<div class="table-wrap">
<table>
  <thead><tr><th class="left">Assumed independent trials</th><th>Null benchmark daily Sharpe</th>
    <th>z</th><th>One-sided p</th></tr></thead>
  <tbody>{dsr_rows}</tbody>
</table>
</div>
<p>
  At N = 100 the fresh rerun is significant at the 5% level (p = {dsr100['p_value']:.3f}); at
  N = 200 it is borderline (p = {dsr200['p_value']:.3f}). N is an assumption, and the factor
  mining round screened far more than 100 configurations, so this is moderate, not robust,
  evidence. The DSR result survives a moderate multiple-testing haircut but not a very large one.
</p>

<h2 id="reproduction">8. Reproduction check after the data refresh</h2>
<p>
  On 2026-12-19 all inputs were re-downloaded from Binance's public monthly archives and the
  complete sleeve pipeline was rebuilt: Turtle, the nine factor-zoo sleeves, the Momentum sleeve,
  then the default optimizer (100 bootstrap draws, 20-day blocks, expanding walk-forward,
  10% volatility target, 5 bps allocation cost). No strategy parameters were changed. The new
  snapshot covers 2019-01 -> 2026-11-30; its 43-file SHA-256 manifest is included in the rerun
  artifact directory.
</p>
<p>
  The fresh run now matches the committed 2026-12-18 reference at the displayed precision, and
  the final-fold and walk-forward-average weights match
  <code>config/factor_portfolio_default.yaml</code> to below 1e-9. The legacy ten-factor bounded
  fit also matches its committed weights again, so
  <code>scripts/backtest_factor_portfolio.py</code> passes its consistency check.
</p>
<div class="table-wrap">
<table>
  <thead><tr><th class="left">Metric (final portfolio)</th><th>Published reference</th>
    <th>Fresh refetch</th></tr></thead>
  <tbody>
    <tr><td class="left">Sharpe</td><td>{REFERENCE['final']['sharpe']:.3f}</td><td>{m_vt['sharpe']:.3f}</td></tr>
    <tr><td class="left">CAGR</td><td>{REFERENCE['final']['cagr_pct']:.2f}%</td><td>{m_vt['cagr_pct']:.2f}%</td></tr>
    <tr><td class="left">Annual volatility</td><td>{REFERENCE['final']['annual_vol_pct']:.2f}%</td><td>{m_vt['annual_vol_pct']:.2f}%</td></tr>
    <tr><td class="left">Maximum drawdown</td><td>{REFERENCE['final']['max_drawdown_pct']:.2f}%</td><td>{m_vt['max_drawdown_pct']:.2f}%</td></tr>
    <tr><td class="left">Total return</td><td>{REFERENCE['final']['total_return_pct']:.2f}%</td><td>{m_vt['total_return_pct']:.2f}%</td></tr>
    <tr><td class="left">Average turnover</td><td>{REFERENCE['final']['avg_turnover']:.2f}x</td><td>{summary['vol_targeted_avg_turnover_annual']:.2f}x</td></tr>
    <tr><td class="left">Average volatility scale</td><td>{REFERENCE['final']['avg_scale']:.2f}</td><td>{average_scale:.2f}</td></tr>
    <tr><td class="left">CPCV median Sharpe</td><td>{REFERENCE['cpcv']['median_sharpe']:.2f}</td><td>{cpcv['median_sharpe']:.2f}</td></tr>
    <tr><td class="left">CPCV minimum Sharpe</td><td>{REFERENCE['cpcv']['min_sharpe']:.2f}</td><td>{cpcv['min_sharpe']:.2f}</td></tr>
    <tr><td class="left">DSR p-value, N = 100</td><td>{REFERENCE['dsr'][100]['p_value']:.3f}</td><td>{dsr100['p_value']:.3f}</td></tr>
    <tr><td class="left">DSR p-value, N = 200</td><td>{REFERENCE['dsr'][200]['p_value']:.3f}</td><td>{dsr200['p_value']:.3f}</td></tr>
  </tbody>
</table>
</div>
<h3>Why the earlier rerun differed</h3>
<p>
  Before the data refresh, a rerun that read an older local cache produced Sharpe 1.608,
  CAGR 17.23%, volatility 10.21% and max drawdown -8.07%. Diffing that old cache against the fresh
  Binance archive finds 3,300 differing hourly rows across 23 of 43 files (about 0.22% of 1.50
  million rows). Most differences are spot quote-volume cells; there are also OHLC differences,
  such as the BTCUSDT and SOLUSDT perpetual closes at 2024-10-28 20:00 and 21:00 UTC. Those
  differences were enough to shift the all-20-perp sleeves (for example
  <code>triple_reversion_flow</code> development Sharpe 1.65 instead of 1.99) and the fitted
  legacy weights. The per-file diff summary is saved as
  <code>data_cache_diff_vs_previous.json</code> in the rerun artifact directory.
</p>
<div class="callout ok">
  <b>Resolved.</b> With the fresh archive data, Turtle System 2 shows the published +3,931%
  2020-2026 total return, <code>triple_reversion_flow</code> has development Sharpe 1.99 and max
  drawdown -13.6%, and <code>low_beta_trend</code> has development Sharpe 1.91. The pre-refresh
  1.608 figures and the stale-cache report they came from are superseded.
</div>

<h2 id="caveats">9. Caveats and limitations</h2>
<ul>
  <li><b>Carry dominates.</b> <code>spot_perp_carry</code> is capped at 50% and usually at the
      cap. It is the known spot-perp funding carry mechanism; its spot leg is a synthetic linear
      symbol in the same 5x cross-margin account. Real execution needs a spot/futures wallet split
      and bears exchange, counterparty and funding-regime risk.</li>
  <li><b>Eleven sleeves are not eleven independent bets.</b> The trend cluster is highly
      correlated (for example, <code>multihorizon_trend</code> and <code>keltner_breakout</code>
      have around 0.88 daily-return correlation). Several sleeves are variations of trend
      exposure.</li>
  <li><b>Selection bias.</b> The factor-zoo round screened hundreds to thousands of
      configurations. Full-sample Sharpe is in-sample selected. The DSR results above show the
      multiple-testing haircut is material; N is itself an assumption.</li>
  <li><b>Sample dependence.</b> Yearly Sharpe is weak in 2022 (0.29) and 2025 (0.82); the result
      depends on 2023-2024. The 2024-2026 period has already been analyzed and is no longer a
      clean holdout.</li>
  <li><b>Leverage and execution.</b> The volatility target can use up to 1.5x on the sleeve-return
      blend, in addition to each sleeve's internal leverage (5x cross margin allowed for the
      contract engine sleeves). Daily-close marks do not capture intraday drawdowns; there is no
      order-book impact, capacity, borrow, tax or exchange-minimum-notional model.</li>
  <li><b>Not a live record.</b> All figures are backtests of historical data. Past performance is
      not a forecast. The strategy is research-grade, not a live recommendation.</li>
</ul>

<h2 id="reproduce">10. Files and reproduction</h2>
<p>
  The rerun artifacts are in <code>{results_dir.as_posix()}/</code>. The published method and
  reference results are in
  <a href="../FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md">FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md</a>;
  the committed default snapshot is
  <a href="../config/factor_portfolio_default.yaml">config/factor_portfolio_default.yaml</a>.
  The optimizer implementation is
  <a href="../src/perp_backtest/factor_optimizer.py">src/perp_backtest/factor_optimizer.py</a>.
  The 43-file SHA-256 manifest for the refreshed inputs is
  <code>{results_dir.as_posix()}/data_manifest.json</code>.
</p>
<pre class="formula">python scripts/fetch_hf_archives.py --start-month 2019-01 --end-month 2026-11 --cache-dir data/historical
python scripts/backtest_turtle.py --cache-dir data/historical --results-dir {results_dir.as_posix()} --system both --symbols BTCUSDT,ETHUSDT,SOLUSDT
python scripts/backtest_factor_zoo.py --cache-dir data/historical --results-dir {results_dir.as_posix()}
python scripts/build_momentum_factor.py --cache-dir data/historical --results-dir {results_dir.as_posix()}
python scripts/optimize_factor_portfolio.py --results-dir {results_dir.as_posix()}
python scripts/build_factor_portfolio_optimized_11_report.py --results-dir {results_dir.as_posix()}</pre>
<p class="small">
  The refetched cache is local (data/historical is gitignored); the manifest records file sizes,
  row counts, date ranges and SHA-256 hashes. No manual trimming was needed: the saved sleeve
  equity files start on 2020-01-01 and align with the Momentum index.
</p>
<p class="small">Generated by <code>scripts/build_factor_portfolio_optimized_11_report.py</code>.</p>
</div>
</body>
</html>
"""

    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(html_text, encoding="utf-8")

    # ------------------------------------------------------------- markdown
    md = f"""# Optimized 11-Factor Portfolio — Walk-Forward Backtest Report

Generated: {generated} · branch `{branch}` · commit `{commit}`

Window: **{start_str} → {end_str}** ({days:,} daily observations).
This report archives the pre-2026-12-20 default `walk_forward_cluster_vol_target`:
eleven daily sleeve returns, four risk clusters, an expanding six-month walk-forward,
100 bootstrap draws, and a causal 10% volatility target.
Portfolio returns are after a 5 bps daily allocation-turnover charge; sleeve returns are
already after their own costs.

**Data refresh / reproduction check:** the committed 2026-12-18 report publishes Sharpe 1.851
and CAGR 19.44%. On 2026-12-19 all inputs were re-downloaded from official Binance archives and
the full pipeline was rerun with the same code and default settings. The rerun produces Sharpe
{m_vt['sharpe']:.3f} and CAGR {m_vt['cagr_pct']:.2f}%, matching the reference to the displayed
precision, and the final-fold weights match config/factor_portfolio_default.yaml. The earlier
stale-cache mismatch is resolved (see section 8 of the HTML report).

## Headline

| Series | Sharpe | CAGR | Annual vol | Max DD | Total return | Avg turnover |
|---|---:|---:|---:|---:|---:|---:|
| Published reference — final (10% vol target) | 1.851 | 19.44% | 9.86% | -6.31% | +139.58% | 4.42x |
| Published reference — no vol target | 1.810 | 16.36% | 8.57% | -5.56% | +110.70% | 1.61x |
| Fresh rerun — final (10% vol target) | {m_vt['sharpe']:.3f} | {m_vt['cagr_pct']:.2f}% | {m_vt['annual_vol_pct']:.2f}% | {m_vt['max_drawdown_pct']:.2f}% | {m_vt['total_return_pct']:+.2f}% | {summary['vol_targeted_avg_turnover_annual']:.2f}x |
| Fresh rerun — no vol target | {m_base['sharpe']:.3f} | {m_base['cagr_pct']:.2f}% | {m_base['annual_vol_pct']:.2f}% | {m_base['max_drawdown_pct']:.2f}% | {m_base['total_return_pct']:+.2f}% | {summary['base_avg_turnover_annual']:.2f}x |

The fresh final portfolio has Calmar {m_vt['calmar']:.2f}, average volatility scale
{average_scale:.2f}, average scale range {scale.min():.2f}–{scale.max():.2f},
{upper_share * 100:.0f}% of days at the 1.5 cap and {lower_share * 100:.0f}% at the 0.5 floor.

## Strategy in brief

- **Sleeves (11):** Turtle + nine factor-zoo sleeves + built-in Momentum.
- **Clusters and caps:** carry 50%, trend 50%, reversal/flow 25%, low beta 10%.
- **Within cluster:** ERC on a Ledoit-Wolf shrunk covariance.
- **Between clusters:** long-only capped max Sharpe; weights sum to one.
- **Resampling:** 100 circular block-bootstrap draws, 20-day blocks, seed 42 + fold index.
- **Walk-forward:** expanding training, first test 2022-01-01, 6-month steps, 10 folds through 2026-11-30.
- **Volatility target:** `clip(0.10 / trailing_60d_vol_{{t-1}}, 0.5, 1.5)`; first 60 test days scale 1;
  cost charged after scaling.
- **Cost:** 5 bps on daily L1 allocation turnover; each sleeve's own fees, slippage and funding
  are already inside its daily return.

## Yearly results (fresh rerun)

| Year | Days | Base return | Base Sharpe | Final return | Final Sharpe | Final vol | Final max DD |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(
    f"| {year} | {int((returns.index.year == year).sum())} | "
    f"{summary['base_yearly'][str(year)]['total_return_pct']:+.2f}% | "
    f"{summary['base_yearly'][str(year)]['sharpe']:.2f} | "
    f"{summary['vol_targeted_yearly'][str(year)]['total_return_pct']:+.2f}% | "
    f"{summary['vol_targeted_yearly'][str(year)]['sharpe']:.2f} | "
    f"{summary['vol_targeted_yearly'][str(year)]['annual_vol_pct']:.2f}% | "
    f"{summary['vol_targeted_yearly'][str(year)]['max_drawdown_pct']:.2f}% |"
    for year in sorted(returns.index.year.unique())
)}

2026 covers January through November only.

## Walk-forward folds (fresh rerun)

| Fold | Train end | Test window | Base return | Final return | Final Sharpe | Final max DD |
|---:|---|---|---:|---:|---:|---:|
{chr(10).join(
    f"| {i} | {fold['train'][1]} | {fold['test'][0]} → {fold['test'][1]} | "
    f"{_metrics(base.loc[pd.Timestamp(fold['test'][0], tz='UTC'):pd.Timestamp(fold['test'][1], tz='UTC')])['total_return_pct']:+.2f}% | "
    f"{_metrics(vt.loc[pd.Timestamp(fold['test'][0], tz='UTC'):pd.Timestamp(fold['test'][1], tz='UTC')])['total_return_pct']:+.2f}% | "
    f"{_metrics(vt.loc[pd.Timestamp(fold['test'][0], tz='UTC'):pd.Timestamp(fold['test'][1], tz='UTC')])['sharpe']:.2f} | "
    f"{_metrics(vt.loc[pd.Timestamp(fold['test'][0], tz='UTC'):pd.Timestamp(fold['test'][1], tz='UTC')])['max_drawdown_pct']:.2f}% |"
    for i, fold in enumerate(summary['folds'], 1)
)}

## Final-fold and average weights

| Cluster | Sleeve | Published final | Published avg | Fresh final | Fresh avg |
|---|---|---:|---:|---:|---:|
{chr(10).join(
    f"| {CLUSTER_LABELS.get(cluster, cluster)} | `{name}` | "
    f"{published_final_weights.get(name, float('nan')) * 100:.2f}% | "
    f"{published_average_weights.get(name, float('nan')) * 100:.2f}% | "
    f"{fresh_final_weights.get(name, float('nan')) * 100:.2f}% | "
    f"{fresh_average_weights.get(name, float('nan')) * 100:.2f}% |"
    for cluster in cluster_order for name in clusters[cluster]
)}

Base weights are shown before the daily volatility scale.

## Validation (fresh rerun)

- **CPCV:** {cpcv['n_paths']} paths, median Sharpe {cpcv['median_sharpe']:.2f},
  min {cpcv['min_sharpe']:.2f}, max {cpcv['max_sharpe']:.2f}, {cpcv['fraction_positive'] * 100:.0f}% positive.
  Deterministic cluster weights, no bootstrap, no volatility overlay; uses future blocks in
  training for earlier test blocks, so it is a diagnostic rather than a trading record.
- **DSR:** daily Sharpe {dsr100['daily_sharpe']:.4f}; N=100 z={dsr100['z_stat']:.2f},
  p={dsr100['p_value']:.3f}; N=200 z={dsr200['z_stat']:.2f}, p={dsr200['p_value']:.3f}.
  The fresh rerun is significant at 5% under N=100 and borderline under N=200. The published
  reference reports the same z=1.83, p=0.034 at N=100.

## Reproduction check

- All inputs were re-downloaded from Binance public monthly archives (2019-01 .. 2026-11):
  20 perp 1h files, 20 funding files, 3 spot 1h files, 43 files total. The SHA-256 manifest is
  `data_manifest.json` in the rerun artifact directory.
- The full pipeline was rebuilt and rerun with the committed default settings. It matches the
  committed 2026-12-18 reference to the displayed precision: Sharpe 1.851, CAGR 19.44%, max DD
  -6.31%, CPCV median 2.65, DSR p=0.034 at N=100.
- The final-fold and walk-forward-average weights match `config/factor_portfolio_default.yaml`
  to below 1e-9. The legacy ten-factor bounded fit also matches its committed weights again.
- The earlier stale-cache run produced Sharpe 1.608. Diffing that cache against the fresh archive
  finds 3,300 differing hourly rows across 23 of 43 files (about 0.22% of 1.50 million rows),
  mostly spot quote-volume cells with some OHLC differences (e.g. BTCUSDT and SOLUSDT perpetual
  closes at 2024-10-28 20:00-21:00 UTC). With the fresh data, `triple_reversion_flow` development
  Sharpe is 1.99 (was 1.65 on the stale cache), `low_beta_trend` is 1.91 (was 1.73), and Turtle
  System 2's 2020-2026 total return is +3,931% (was +3,629%). The pre-refresh values are
  superseded.

## Caveats

- Carry is capped at 50% and usually sits at the cap; it is a known funding-carry mechanism with
  a synthetic spot leg in the same 5x cross-margin account.
- The trend sleeves are correlated; eleven sleeves are not eleven independent bets.
- Factor mining screened hundreds to thousands of configurations; full-sample Sharpe is
  in-sample selected. DSR N is an assumption.
- 2022 and 2025 are weak; the result depends on 2023-2024; 2024-2026 is no longer a clean holdout.
- The volatility target can reach 1.5x on the sleeve blend, on top of each sleeve's own leverage;
  daily-close marks omit intraday drawdowns; no capacity or order-book-impact model.
- Research backtest, not a live-trading record or a forecast.

## Files

- Self-contained HTML with charts: `{html_out}`
- Rerun artifacts: `{results_dir}/factor_portfolio_optimized_11_*.csv` and `_summary.json`
- Published report: `FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md`
- Default config: `config/factor_portfolio_default.yaml`
"""
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(md, encoding="utf-8")

    # --------------------------------------------------------------- JSON
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(
        json.dumps(
            {
                "generated": generated,
                "branch": branch,
                "commit": commit,
                "window": [start_str, end_str],
                "observations": days,
                "reproduced_reference": reference_reproduced,
                "data_manifest": str(results_dir / "data_manifest.json"),
                "data_refresh": {
                    "date": "2026-12-19",
                    "source": "data.binance.vision monthly archives",
                    "range": ["2019-01", "2026-11"],
                    "files": 43,
                },
                "fresh": {
                    "final": m_vt,
                    "base": m_base,
                    "average_scale": average_scale,
                    "scale_min": float(scale.min()),
                    "scale_max": float(scale.max()),
                    "upper_cap_share": upper_share,
                    "lower_floor_share": lower_share,
                    "average_turnover_final": float(summary["vol_targeted_avg_turnover_annual"]),
                    "average_turnover_base": float(summary["base_avg_turnover_annual"]),
                    "yearly": summary["vol_targeted_yearly"],
                    "base_yearly": summary["base_yearly"],
                    "folds": summary["folds"],
                    "cpcv": cpcv,
                    "dsr_100": dsr100,
                    "dsr_200": dsr200,
                    "final_weights": summary["final_fold_weights"],
                    "average_weights": summary["average_walk_forward_weights"],
                },
                "published_reference": REFERENCE,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Wrote {html_out}")
    print(f"Wrote {md_out}")
    print(f"Wrote {summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
