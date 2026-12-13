#!/usr/bin/env python3
"""Blend the 1h long-only Momentum core with the 4h+1h XS perp satellite."""

import argparse
import json
import logging
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backtest import BacktestEngine
from strategies.momentum_profiles import build_momentum_strategy

LOGGER = logging.getLogger("portfolio.blend")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-data", default="data/historical/btc_1h_1825d.csv")
    parser.add_argument("--satellite-equity", default="results/perp_mtf_1x_equity.csv")
    parser.add_argument("--satellite-2x-equity", default="results/perp_mtf_2x_equity.csv")
    parser.add_argument("--start", default="2024-06-15")
    parser.add_argument("--capital", type=float, default=10_000.0)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--recommended-weight", type=float, default=0.60)
    parser.add_argument("--output-prefix", default="results/core_satellite_blend")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def metrics(returns: pd.Series, initial_capital: float = 10_000.0) -> dict:
    equity = (1.0 + returns).cumprod()
    years = len(returns) / 365.0
    total = float(equity.iloc[-1] - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    vol = float(returns.std() * math.sqrt(365.0))
    sharpe = float(returns.mean() / returns.std() * math.sqrt(365.0)) if returns.std() > 0 else 0.0
    drawdown = float((equity / equity.cummax() - 1.0).min())
    calmar = cagr / abs(drawdown) if drawdown < 0 else 0.0
    return {
        "total_return_pct": total * 100.0,
        "annual_return_pct": cagr * 100.0,
        "annual_vol_pct": vol * 100.0,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": drawdown * 100.0,
        "calmar_ratio": calmar,
        "days": int(len(returns)),
        "final_equity": float(initial_capital * (1.0 + total)),
    }


def blend_returns(core: pd.Series, satellite: pd.Series, weight: float) -> pd.Series:
    return (1.0 - weight) * core + weight * satellite


def load_core_returns(data_path: str, start: pd.Timestamp) -> pd.Series:
    frame = pd.read_csv(data_path, index_col="timestamp", parse_dates=True)
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")
    engine = BacktestEngine(
        initial_capital=10_000.0,
        drawdown_breaker_enabled=False,
        loss_cooldown_enabled=False,
    )
    result = engine.run_backtest(frame, build_momentum_strategy("btc", "1h"), coin="BTC")
    daily = result.equity_curve.resample("1D").last().pct_change().dropna()
    return daily.loc[daily.index >= start]


def load_satellite_returns(path: str, start: pd.Timestamp) -> pd.Series:
    equity = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    daily = equity.resample("1D").last().pct_change().dropna()
    return daily.loc[daily.index >= start]


def search(core: pd.Series, satellite: pd.Series, step: float) -> pd.DataFrame:
    rows = []
    for weight in np.arange(0.0, 1.0 + step / 2.0, step):
        blended = blend_returns(core, satellite, float(weight))
        row = {"satellite_weight": float(weight), "core_weight": 1.0 - float(weight)}
        row.update(metrics(blended))
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    start = pd.Timestamp(args.start, tz="UTC")
    core = load_core_returns(args.core_data, start)
    satellite = load_satellite_returns(args.satellite_equity, start)
    index = core.index.intersection(satellite.index)
    core = core.loc[index]
    satellite = satellite.loc[index]
    if len(core) < 30:
        raise SystemExit("Not enough overlapping daily observations")
    satellite_2x = None
    if Path(args.satellite_2x_equity).exists():
        satellite_2x = load_satellite_returns(args.satellite_2x_equity, start).loc[index]

    base = search(core, satellite, args.step)
    stress = search(core, satellite_2x, args.step) if satellite_2x is not None else None
    base["cost_scenario"] = "1x_satellite"
    if stress is not None:
        stress["cost_scenario"] = "2x_satellite"
        combined = pd.concat([base, stress], ignore_index=True)
    else:
        combined = base.copy()

    base_best = base.loc[base["sharpe_ratio"].idxmax()]
    best_2x = stress.loc[stress["sharpe_ratio"].idxmax()] if stress is not None else None
    recommended = base.loc[(base["satellite_weight"] - args.recommended_weight).abs().idxmin()]
    stress_recommended = (
        stress.loc[(stress["satellite_weight"] - args.recommended_weight).abs().idxmin()]
        if stress is not None
        else None
    )

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(prefix.with_name(prefix.name + "_search.csv"), index=False)

    blended = blend_returns(core, satellite, args.recommended_weight)
    equity = (1.0 + blended).cumprod() * args.capital
    drawdown = equity / equity.cummax() - 1.0
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=False)
    axes[0].plot(equity.index, equity.values, color="#1f77b4")
    axes[0].set_title(
        f"Core + satellite blend: {1 - args.recommended_weight:.0%} core / "
        f"{args.recommended_weight:.0%} satellite"
    )
    axes[0].set_ylabel("Equity (USDT)")
    axes[0].grid(alpha=0.2)
    axes[1].fill_between(drawdown.index, drawdown.values * 100, 0, color="#d62728", alpha=0.4)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.2)
    axes[2].plot(base["satellite_weight"], base["sharpe_ratio"], marker="o", label="1x satellite")
    if stress is not None:
        axes[2].plot(
            stress["satellite_weight"],
            stress["sharpe_ratio"],
            marker="o",
            label="2x satellite costs",
        )
    axes[2].set_xlabel("Satellite weight")
    axes[2].set_ylabel("Sharpe")
    axes[2].grid(alpha=0.2)
    axes[2].legend()
    fig.tight_layout()
    chart = prefix.with_name(prefix.name + ".png")
    fig.savefig(chart, dpi=150)
    plt.close(fig)

    summary = {
        "window": [str(index.min()), str(index.max())],
        "correlation": float(core.corr(satellite)),
        "base_best_sharpe": base_best.to_dict(),
        "stress_best_sharpe": best_2x.to_dict() if best_2x is not None else None,
        "recommended": {
            "satellite_weight": args.recommended_weight,
            "core_weight": 1.0 - args.recommended_weight,
            "base": recommended.to_dict(),
            "stress": stress_recommended.to_dict() if stress_recommended is not None else None,
        },
        "profiles": {
            f"sat_{w:.2f}": base.loc[(base["satellite_weight"] - w).abs().idxmin()].to_dict()
            for w in (0.2, 0.3, 0.5, 0.6, 0.8, 0.85)
        },
    }
    summary_path = prefix.with_name(prefix.name + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        base[
            [
                "satellite_weight",
                "core_weight",
                "annual_return_pct",
                "annual_vol_pct",
                "sharpe_ratio",
                "max_drawdown_pct",
            ]
        ].to_string(index=False)
    )
    print("\nBase best Sharpe:", base_best.to_dict())
    if best_2x is not None:
        print("2x-cost best Sharpe:", best_2x.to_dict())
    print("Recommended:", json.dumps(summary["recommended"], indent=2))
    print(f"Search:  {prefix.with_name(prefix.name + '_search.csv')}")
    print(f"Chart:   {chart}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
