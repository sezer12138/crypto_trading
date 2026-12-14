#!/usr/bin/env python3
"""Run the carry-anchored medium/high-frequency event strategy.

Default configuration:
  * 70% BTC+ETH delta-neutral funding carry (fully collateralised, 20% perp margin)
  * 30% walk-forward top-8 ensemble of VWAP-dip event sleeves
  * BTC 100-day EMA regime filter on entries
  * 1h bars, taker costs 0.05% + 0.02% slippage per side, historical funding
  * 12-month train / 6-month validation / 6-month test rolling walk-forward
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.event_carry import (  # noqa: E402
    EventEnsembleConfig,
    run_combined_strategy,
)
from hf.portfolio import series_metrics  # noqa: E402

RESULTS = PROJECT_ROOT / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--carry-weight", type=float, default=0.70)
    parser.add_argument("--event-weight", type=float, default=0.30)
    parser.add_argument(
        "--carry-gross",
        type=float,
        default=1.6667,
        help="Carry gross exposure; 1.0 = no margin deployment, 1.6667 = 20%% perp margin",
    )
    parser.add_argument(
        "--trend-filter",
        default="ema2400",
        choices=["none", "sma1680", "sma2400", "ema1680", "ema2400"],
    )
    parser.add_argument("--entry-delay", type=int, default=0, choices=[0, 1])
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--train-months", type=int, default=12)
    parser.add_argument("--val-months", type=int, default=6)
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--step-months", type=int, default=6)
    parser.add_argument("--cost-multiplier", type=float, default=1.0)
    parser.add_argument("--core-weight", type=float, default=0.0)
    parser.add_argument(
        "--core-equity",
        default=str(RESULTS / "portfolio_dynamic_equity.csv"),
        help="Daily equity CSV used when --core-weight > 0",
    )
    parser.add_argument("--prefix", default="hf_event_carry")
    return parser.parse_args()


def _last_two_years(daily: pd.DataFrame) -> pd.DataFrame:
    end = daily.index.max()
    start = end - pd.DateOffset(years=2)
    return daily.loc[start:end]


def main() -> int:
    args = parse_args()
    core_returns = None
    if args.core_weight > 0:
        core_eq = pd.read_csv(args.core_equity, index_col=0, parse_dates=True)["equity"]
        core_eq.index = pd.to_datetime(core_eq.index, utc=True)
        core_returns = core_eq.pct_change().dropna()
    carr_w = args.carry_weight
    ev_w = args.event_weight
    if abs(carr_w + ev_w + args.core_weight - 1.0) > 1e-6:
        raise SystemExit("carry-weight + event-weight + core-weight must equal 1.0")
    event_config = EventEnsembleConfig(
        trend_filter=args.trend_filter,
        entry_delay=args.entry_delay,
        top_k=args.top_k,
        train_months=args.train_months,
        val_months=args.val_months,
        test_months=args.test_months,
        step_months=args.step_months,
        cost_multiplier=args.cost_multiplier,
    )
    result = run_combined_strategy(
        carry_weight=carr_w,
        event_weight=ev_w,
        carry_gross=args.carry_gross,
        event_config=event_config,
        core_returns=core_returns,
        core_weight=args.core_weight,
    )
    daily = result.daily

    # Metrics for full OOS and last two years.
    full_oos = daily
    last2y = _last_two_years(daily)

    def _period_block(frame: pd.DataFrame) -> dict:
        block = {
            "combined": series_metrics(frame["combined"]),
            "carry": series_metrics(frame["carry"]),
            "event": series_metrics(frame["event"]),
        }
        if "core" in frame:
            block["core"] = series_metrics(frame["core"])
        return block

    carry_full_metrics = {
        k: float(v) for k, v in result.carry.metrics.items() if isinstance(v, (int, float))
    }
    event_returns = result.event.returns.resample("1D").sum()
    event_metrics = series_metrics(event_returns)

    # Conservative 1h-marked metrics (intraday mark-to-market instead of daily).
    aligned_1h = pd.DataFrame(
        {"carry": result.carry.returns, "event": result.event.returns}
    ).dropna(how="any")
    aligned_1h["combined"] = (
        result.config["carry_weight"] * aligned_1h["carry"]
        + result.config["event_weight"] * aligned_1h["event"]
    )
    start_1h = aligned_1h.index.max() - pd.DateOffset(years=2)
    oos_1h = {
        col: series_metrics(aligned_1h[col], periods_per_year=365 * 24)
        for col in aligned_1h.columns
    }
    last2y_1h = {
        col: series_metrics(aligned_1h.loc[start_1h:, col], periods_per_year=365 * 24)
        for col in aligned_1h.columns
    }

    payload = {
        "config": result.config,
        "oos": _period_block(full_oos),
        "last2y": _period_block(last2y),
        "cost_2x_oos": result.metrics_2x,
        "carry_full_1h_metrics": carry_full_metrics,
        "event_oos_metrics": event_metrics,
        "oos_1h_marked": oos_1h,
        "last2y_1h_marked": last2y_1h,
        "event_activity": result.event.activity,
        "yearly": {str(k.year): float(v) for k, v in result.yearly["combined"].items()},
    }
    (RESULTS / f"{args.prefix}_config.json").write_text(json.dumps(payload, indent=2, default=str))
    daily.to_csv(RESULTS / f"{args.prefix}_daily.csv")
    result.yearly.to_csv(RESULTS / f"{args.prefix}_yearly.csv")
    result.monthly.to_frame("return").to_csv(RESULTS / f"{args.prefix}_monthly.csv")
    if len(result.event.trades):
        result.event.trades.to_csv(RESULTS / f"{args.prefix}_trades.csv", index=False)
    fold_rows = []
    for fold in result.event.folds:
        fold_rows.append(
            {
                "fold": fold["fold"],
                "val_start": fold["val_start"],
                "test_start": fold["test_start"],
                "test_end": fold["test_end"],
                "val_sharpe_best": fold["val_sharpe_best"],
                "test_sharpe": fold["test_sharpe"],
                "selected": ";".join(
                    f"w{c[0]}_th{c[1]}_h{c[2]}_cap{c[3]}" for c in fold["selected"]
                ),
            }
        )
    pd.DataFrame(fold_rows).to_csv(RESULTS / f"{args.prefix}_folds.csv", index=False)

    # Simple equity chart.
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily.index, daily["equity"] * 10_000.0, label="Combined", linewidth=2)
    for col in ("carry", "event"):
        ax.plot(
            daily.index,
            (1.0 + daily[col]).cumprod() * 10_000.0,
            label=col.capitalize(),
            alpha=0.7,
        )
    ax.set_title("Carry-anchored event strategy — OOS equity")
    ax.set_ylabel("Equity (USDT)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / f"{args.prefix}_equity.png", dpi=140)
    plt.close(fig)

    print("=== Combined OOS ===")
    for key, value in result.metrics.items():
        print(f"  {key}: {value:.4f}")
    print("=== Combined last 2y ===")
    for key, value in series_metrics(last2y["combined"]).items():
        print(f"  {key}: {value:.4f}")
    print("=== Combined OOS 2x cost ===")
    for key, value in result.metrics_2x.items():
        print(f"  {key}: {value:.4f}")
    print("Event activity:", result.event.activity)
    print("Files written with prefix", args.prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
