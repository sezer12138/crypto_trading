#!/usr/bin/env python3
"""Fit and backtest the linear-regression portfolio of the ten factors.

The ten sleeves are Turtle (default two-system ensemble) plus the nine
factor-zoo strategies.  We fit weights on 2020-01-01 -> 2023-12-31 only:

* OLS through-origin regression of a constant target on daily factor returns
  gives the unconstrained maximum-Sharpe linear blend;
* the recommended portfolio applies the same Sharpe objective with
  long-only box constraints (1% minimum, 50% maximum per factor) so all ten
  factors are represented and no single sleeve dominates.

The holdout 2024-01-01 -> 2026-11-30 is evaluated once with frozen weights.
Factor returns are already net of each factor's own fees, slippage and funding.
A 5 bps cost is charged on factor-allocation turnover from daily rebalancing.
"""

from __future__ import annotations

import argparse
import json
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
    LEGACY_PORTFOLIO_METHOD,
    fit_bounded_sharpe_weights,
    fit_ols_weights,
    load_legacy_portfolio_weights,
    load_factor_returns,
    simulate_daily_rebalanced_portfolio,
)

DEV_START = pd.Timestamp("2020-01-01", tz="UTC")
DEV_END = pd.Timestamp("2023-12-31", tz="UTC")
OOS_START = pd.Timestamp("2024-01-01", tz="UTC")
OOS_END = pd.Timestamp("2026-11-30", tz="UTC")


def _slice_metrics(returns: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    return series_metrics(returns.loc[start:end])


def _method_record(
    returns: pd.DataFrame,
    weights: pd.Series,
    *,
    cost_bps: float,
) -> dict:
    net, turnover = simulate_daily_rebalanced_portfolio(returns, weights, cost_bps=cost_bps)
    gross = returns @ weights
    return {
        "weights": {name: float(weight) for name, weight in weights.items()},
        "full": _slice_metrics(net, returns.index.min(), returns.index.max()),
        "dev": _slice_metrics(net, DEV_START, DEV_END),
        "oos": _slice_metrics(net, OOS_START, OOS_END),
        "gross_full_sharpe": float(gross.mean() / gross.std() * np.sqrt(365.0)),
        "avg_weight_turnover_annual": float(turnover.mean() * 365.0),
        "max_weight_turnover": float(turnover.max()),
        "final_equity": float((1.0 + net).prod() * 10_000.0),
        "net_returns": net,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--min-weight", type=float, default=0.01)
    parser.add_argument("--max-weight", type=float, default=0.50)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    returns = load_factor_returns(results_dir)
    missing = set(FACTOR_PORTFOLIO_NAMES) - set(returns.columns)
    if missing:
        raise SystemExit(f"Missing factors: {sorted(missing)}")
    returns = returns[list(FACTOR_PORTFOLIO_NAMES)]
    dev = returns.loc[DEV_START:DEV_END]

    ols = fit_ols_weights(dev)
    bounded = fit_bounded_sharpe_weights(dev, lower=args.min_weight, upper=args.max_weight)
    equal = pd.Series(1.0 / len(returns.columns), index=returns.columns)
    if args.min_weight == 0.01 and args.max_weight == 0.50:
        committed = load_legacy_portfolio_weights()
        if not np.allclose(bounded.to_numpy(), committed.to_numpy(), atol=1e-8):
            raise RuntimeError(
                "fitted bounded weights differ from config/factor_portfolio_legacy_10.yaml; "
                "rerun with the default bounds or update the committed config"
            )

    methods = {
        "ols_unconstrained": _method_record(returns, ols, cost_bps=args.cost_bps),
        "bounded_recommended": _method_record(returns, bounded, cost_bps=args.cost_bps),
        "equal_weight": _method_record(returns, equal, cost_bps=args.cost_bps),
    }

    print("\nWeights fitted on 2020-01-01 -> 2023-12-31")
    print("factor                       OLS_unconstrained   bounded(1%-50%)   equal")
    for name in returns.columns:
        print(f"{name:28s} {ols[name]:>14.4f} {bounded[name]:>17.4f} {equal[name]:>9.4f}")
    print("\nDaily-rebalanced portfolio after 5 bps allocation-turnover cost")
    for method, rec in methods.items():
        f, d, o = rec["full"], rec["dev"], rec["oos"]
        print(
            f"{method:20s} full Sharpe {f['sharpe']:5.2f} dev {d['sharpe']:5.2f} "
            f"OOS {o['sharpe']:5.2f} | CAGR {f['cagr_pct']:6.2f}% "
            f"vol {f['annual_vol_pct']:5.1f}% maxDD {f['max_drawdown_pct']:6.2f}% "
            f"| turnover {rec['avg_weight_turnover_annual']:.1f}x/yr"
        )

    summary = {
        "current_default_method": DEFAULT_PORTFOLIO_METHOD,
        "legacy_method": LEGACY_PORTFOLIO_METHOD,
        "legacy_config": "config/factor_portfolio_legacy_10.yaml",
        "fit_period": [str(DEV_START.date()), str(DEV_END.date())],
        "oos_period": [str(OOS_START.date()), str(OOS_END.date())],
        "factor_definition": (
            "turtle = 0.5 * System1 daily return + 0.5 * System2 daily return; "
            "the other nine are the factor-zoo builders"
        ),
        "method": {
            "ols": (
                "no-intercept OLS of a constant target on daily factor returns; "
                "normal-equation direction is proportional to covariance^-1 mean "
                "(max-Sharpe linear blend)"
            ),
            "recommended": (
                "same Sharpe objective with long-only box constraints: "
                f"min {args.min_weight:.2f}, max {args.max_weight:.2f}, sum 1"
            ),
            "rebalance": "daily to fixed target weights",
            "allocation_cost_bps": args.cost_bps,
        },
        "methods": {},
    }
    equity = {}
    for method, rec in methods.items():
        net = rec.pop("net_returns")
        summary["methods"][method] = rec
        equity[method] = (1.0 + net).cumprod() * 10_000.0
    pd.DataFrame(equity).to_csv(results_dir / "factor_portfolio_equity.csv")
    weights_frame = pd.DataFrame(
        {
            "factor": returns.columns,
            "ols_unconstrained": ols.to_numpy(),
            "bounded_recommended": bounded.to_numpy(),
            "equal_weight": equal.to_numpy(),
        }
    )
    weights_frame.to_csv(results_dir / "factor_portfolio_weights.csv", index=False)
    (results_dir / "factor_portfolio_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved portfolio summary to {results_dir / 'factor_portfolio_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
