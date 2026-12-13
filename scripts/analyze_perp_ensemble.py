#!/usr/bin/env python3
"""Analyze monthly PnL contribution and time concentration for an equity curve."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--equity",
        default="results/walk_forward_perp_xs_rolling_ensemble_oos_equity.csv",
    )
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--output-prefix", default="results/perp_ensemble_monthly")
    return parser.parse_args(argv)


def analyze(equity: pd.Series, initial_capital: float) -> tuple[pd.DataFrame, dict]:
    month_end = equity.resample("ME").last()
    monthly_returns = month_end.pct_change()
    monthly_returns.iloc[0] = month_end.iloc[0] / initial_capital - 1.0
    monthly_pnl = month_end.diff()
    monthly_pnl.iloc[0] = month_end.iloc[0] - initial_capital
    table = pd.DataFrame(
        {
            "return_pct": monthly_returns * 100.0,
            "pnl_usdt": monthly_pnl,
            "equity": month_end,
        }
    )
    total = float(equity.iloc[-1] - initial_capital)
    positive = monthly_pnl[monthly_pnl > 0]
    positive_sum = float(positive.sum())
    shares = positive / positive_sum if positive_sum > 0 else positive * 0.0
    hhi = float((shares**2).sum())
    stats = {
        "months": int(len(table)),
        "total_pnl_usdt": total,
        "positive_months_pct": float((monthly_returns > 0).mean() * 100.0),
        "best_month_pct": float(monthly_returns.max() * 100.0),
        "worst_month_pct": float(monthly_returns.min() * 100.0),
        "best_month_pnl_usdt": float(monthly_pnl.max()),
        "worst_month_pnl_usdt": float(monthly_pnl.min()),
        "top3_pnl_usdt": float(monthly_pnl.nlargest(3).sum()),
        "top5_pnl_usdt": float(monthly_pnl.nlargest(5).sum()),
        "top3_share_pct": (
            float(monthly_pnl.nlargest(3).sum() / total * 100.0) if total != 0 else 0.0
        ),
        "top5_share_pct": (
            float(monthly_pnl.nlargest(5).sum() / total * 100.0) if total != 0 else 0.0
        ),
        "top3_positive_share_pct": (
            float(monthly_pnl.nlargest(3).sum() / positive_sum * 100.0) if positive_sum > 0 else 0.0
        ),
        "top5_positive_share_pct": (
            float(monthly_pnl.nlargest(5).sum() / positive_sum * 100.0) if positive_sum > 0 else 0.0
        ),
        "hhi": hhi,
        "effective_months": 1.0 / hhi if hhi > 0 else 0.0,
        "max_drawdown_pct": float((equity / equity.cummax() - 1.0).min() * 100.0),
    }
    return table, stats


def main(argv=None) -> None:
    args = parse_arguments(argv)
    equity = pd.read_csv(args.equity, index_col=0, parse_dates=True).iloc[:, 0]
    table, stats = analyze(equity, args.initial_capital)
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(prefix.with_name(prefix.name + ".csv"))
    summary_path = prefix.with_name(prefix.name + ".json")
    summary_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(equity.index, equity.values, color="#1f77b4")
    axes[0].set_title("XS perp ensemble - equity")
    axes[0].set_ylabel("Equity (USDT)")
    axes[0].grid(alpha=0.2)
    axes[1].bar(table.index, table["return_pct"], width=20, color="#2ca02c", alpha=0.7)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Monthly return (%)")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    chart_path = prefix.with_name(prefix.name + ".png")
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    print(table.to_string())
    print(json.dumps(stats, indent=2))
    print(f"CSV:   {prefix.with_name(prefix.name + '.csv')}")
    print(f"Chart: {chart_path}")
    print(f"Stats: {summary_path}")


if __name__ == "__main__":
    main()
