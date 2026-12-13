#!/usr/bin/env python3
"""Blend two perp XS ensemble equity curves into a multi-timeframe portfolio."""

import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from analyze_perp_ensemble import analyze


def daily_returns(path: str) -> pd.Series:
    equity = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    return equity.resample("1D").last().pct_change().dropna()


def metrics(returns: pd.Series, initial_capital: float = 10_000.0) -> dict:
    equity = (1.0 + returns).cumprod()
    years = len(returns) / 365.0
    total = float(equity.iloc[-1] - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    vol = float(returns.std() * math.sqrt(365.0))
    sharpe = float(returns.mean() / returns.std() * math.sqrt(365.0)) if returns.std() > 0 else 0.0
    drawdown = float((equity / equity.cummax() - 1.0).min())
    return {
        "total_return_pct": total * 100.0,
        "annual_return_pct": cagr * 100.0,
        "annual_vol_pct": vol * 100.0,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": drawdown * 100.0,
        "days": int(len(returns)),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equity-a", required=True, help="First ensemble equity CSV")
    parser.add_argument("--equity-b", required=True, help="Second ensemble equity CSV")
    parser.add_argument("--weight-a", type=float, default=0.5)
    parser.add_argument("--output-prefix", default="results/perp_multi_timeframe")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    weight_a = args.weight_a
    if not 0.0 <= weight_a <= 1.0:
        raise SystemExit("weight-a must be between 0 and 1")
    returns_a = daily_returns(args.equity_a)
    returns_b = daily_returns(args.equity_b)
    index = returns_a.index.intersection(returns_b.index)
    returns_a = returns_a.loc[index]
    returns_b = returns_b.loc[index]
    blended = weight_a * returns_a + (1.0 - weight_a) * returns_b
    equity = (1.0 + blended).cumprod() * 10_000.0
    summary = metrics(blended)
    summary["weight_a"] = weight_a
    summary["correlation"] = float(returns_a.corr(returns_b))
    monthly, monthly_stats = analyze(equity, 10_000.0)

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    equity.to_csv(prefix.with_name(prefix.name + "_equity.csv"))
    blended.to_csv(prefix.with_name(prefix.name + "_returns.csv"))
    monthly.to_csv(prefix.with_name(prefix.name + "_monthly.csv"))
    summary_path = prefix.with_name(prefix.name + "_summary.json")
    summary_path.write_text(
        json.dumps({"performance": summary, "monthly": monthly_stats}, indent=2),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(equity.index, equity.values, color="#1f77b4")
    axes[0].set_title("4h + 1h XS ensemble blend")
    axes[0].set_ylabel("Equity (USDT)")
    axes[0].grid(alpha=0.2)
    axes[1].bar(monthly.index, monthly["return_pct"], width=20, color="#2ca02c", alpha=0.7)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Monthly return (%)")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    chart = prefix.with_name(prefix.name + ".png")
    fig.savefig(chart, dpi=150)
    plt.close(fig)

    print(json.dumps({"performance": summary, "monthly": monthly_stats}, indent=2))
    print(f"Equity:  {prefix.with_name(prefix.name + '_equity.csv')}")
    print(f"Chart:   {chart}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
