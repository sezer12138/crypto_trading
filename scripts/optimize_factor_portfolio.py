#!/usr/bin/env python3
"""Walk-forward optimization of the eleven-factor portfolio.

Implements the robustness programme:

1. cluster risk budgets (carry, trend incl. Momentum, reversal/flow, low-beta);
2. Ledoit-Wolf shrinkage + within-cluster ERC + capped cluster max Sharpe
   with a 45% trend-cluster risk-contribution cap (default; --no-risk-cap opts out);
3. circular block-bootstrap averaging of weights;
4. causal 10% volatility target and walk-forward evaluation.

The walk-forward is expanding, first test 2022-01-01, six-month steps.  Weights
are fitted only on data ending the day before each test period.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest.factor_optimizer import (  # noqa: E402
    CLUSTER_CAPS,
    CLUSTER_RISK_CAPS,
    FACTOR_CLUSTERS,
    apply_causal_volatility_target,
    build_walk_forward_weights,
    cpcv_cluster_validation,
    deflated_sharpe_ratio,
    simulate_dynamic_weights,
    walk_forward_folds,
)
from perp_backtest.factor_portfolio import (  # noqa: E402
    EXTENDED_FACTOR_PORTFOLIO_NAMES,
    load_factor_returns,
)


def _metric(returns: pd.Series, start: str | None = None, end: str | None = None) -> dict:
    series = returns if start is None else returns.loc[start:end]
    return series_metrics(series)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--first-test", default="2022-01-01")
    parser.add_argument("--step-months", type=int, default=6)
    parser.add_argument("--window-years", type=float, default=None)
    parser.add_argument("--n-boot", type=int, default=100)
    parser.add_argument("--block-length", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-vol", type=float, default=0.10)
    parser.add_argument("--vol-lookback", type=int, default=60)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument(
        "--trend-risk-cap",
        type=float,
        default=CLUSTER_RISK_CAPS["trend"],
        help="Maximum trend-cluster share of portfolio variance (default: 0.45).",
    )
    parser.add_argument(
        "--no-risk-cap",
        action="store_true",
        help="Disable the risk-contribution caps (pre-2026-12-20 optimizer).",
    )
    parser.add_argument("--no-bootstrap", action="store_true")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    returns = load_factor_returns(results_dir, include_momentum=True)
    if list(returns.columns) != list(EXTENDED_FACTOR_PORTFOLIO_NAMES):
        returns = returns[list(EXTENDED_FACTOR_PORTFOLIO_NAMES)]
    folds = walk_forward_folds(
        returns.index,
        first_test=args.first_test,
        step_months=args.step_months,
        window_years=args.window_years,
    )
    risk_caps = {} if args.no_risk_cap else {"trend": args.trend_risk_cap}
    print(
        f"Walk-forward folds: {len(folds)}; bootstrap={not args.no_bootstrap}; "
        f"cluster_risk_caps={risk_caps}"
    )

    wf = build_walk_forward_weights(
        returns,
        folds,
        bootstrap=not args.no_bootstrap,
        n_boot=args.n_boot,
        block_length=args.block_length,
        seed=args.seed,
        risk_caps=risk_caps,
    )
    # The target weights exist only on test dates; trim the leading NaN rows.
    active = wf.dropna(how="all")
    start = active.index.min()
    end = active.index.max()
    base_net, base_turnover = simulate_dynamic_weights(returns, wf, cost_bps=args.cost_bps)
    vt_net, vt_turnover, scale, _ = apply_causal_volatility_target(
        returns,
        wf,
        target_vol=args.target_vol,
        lookback=args.vol_lookback,
        cost_bps=args.cost_bps,
    )
    cpcv = cpcv_cluster_validation(
        returns,
        n_blocks=6,
        n_test_blocks=2,
        purged_days=5,
        cost_bps=args.cost_bps,
        risk_caps=risk_caps,
    )
    dsr = deflated_sharpe_ratio(vt_net, n_trials=args.n_trials)

    summary = {
        "method": {
            "name": (
                "walk_forward_cluster_vol_target"
                if not risk_caps
                else "walk_forward_cluster_risk_cap_vol_target"
            ),
            "clusters": {name: list(names) for name, names in FACTOR_CLUSTERS.items()},
            "cluster_caps": CLUSTER_CAPS,
            "cluster_risk_caps": risk_caps,
            "covariance": "Ledoit-Wolf linear shrinkage toward scaled identity",
            "within_cluster": "ERC on shrunk covariance",
            "between_cluster": "max Sharpe with cluster weight and risk-contribution caps",
            "bootstrap": (
                None
                if args.no_bootstrap
                else {
                    "type": "circular block bootstrap",
                    "n_boot": args.n_boot,
                    "block_length": args.block_length,
                    "seed": args.seed,
                }
            ),
            "walk_forward": {
                "first_test": str(start.date()),
                "last_test": str(end.date()),
                "step_months": args.step_months,
                "window_years": args.window_years,
                "n_folds": len(folds),
                "expanding": args.window_years is None,
            },
            "volatility_target": {
                "target_vol": args.target_vol,
                "lookback": args.vol_lookback,
                "scale_bounds": [0.5, 1.5],
            },
            "allocation_cost_bps": args.cost_bps,
        },
        "folds": [
            {
                "train": [str(f.train_start.date()), str(f.train_end.date())],
                "test": [str(f.test_start.date()), str(f.test_end.date())],
            }
            for f in folds
        ],
        "base": _metric(base_net),
        "vol_targeted": _metric(vt_net),
        "base_yearly": {
            str(year): _metric(group) for year, group in base_net.groupby(base_net.index.year)
        },
        "vol_targeted_yearly": {
            str(year): _metric(group) for year, group in vt_net.groupby(vt_net.index.year)
        },
        "base_avg_turnover_annual": float(base_turnover.mean() * 365.0),
        "vol_targeted_avg_turnover_annual": float(vt_turnover.mean() * 365.0),
        "avg_scale": float(scale.mean()),
        "final_fold_weights": {
            name: float(value) for name, value in wf.loc[active.index[-1]].items()
        },
        "average_walk_forward_weights": {
            name: float(value) for name, value in wf.mean(axis=0).items()
        },
        "cpcv": cpcv,
        "deflated_sharpe": dsr,
    }
    (results_dir / "factor_portfolio_optimized_11_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    out = pd.DataFrame(
        {
            "base_net_return": base_net,
            "vol_targeted_net_return": vt_net,
            "vol_scale": scale,
        }
    )
    out.to_csv(results_dir / "factor_portfolio_optimized_11_returns.csv")
    (1.0 + out[["base_net_return", "vol_targeted_net_return"]]).cumprod().mul(10_000).to_csv(
        results_dir / "factor_portfolio_optimized_11_equity.csv"
    )
    wf.to_csv(results_dir / "factor_portfolio_optimized_11_weights.csv")

    print("\nWalk-forward results (after allocation cost):")
    for label, series in (("base", base_net), ("vol-targeted", vt_net)):
        m = _metric(series)
        print(
            f"{label:14s} Sharpe {m['sharpe']:.3f} | CAGR {m['cagr_pct']:.2f}% | "
            f"vol {m['annual_vol_pct']:.2f}% | maxDD {m['max_drawdown_pct']:.2f}% | "
            f"total {m['total_return_pct']:.1f}%"
        )
    print("Saved", results_dir / "factor_portfolio_optimized_11_summary.json")
    print(
        "CPCV: median Sharpe "
        f"{cpcv['median_sharpe']:.2f}, min {cpcv['min_sharpe']:.2f}, "
        f"max {cpcv['max_sharpe']:.2f}, positive {cpcv['fraction_positive']:.0%}"
    )
    print(
        f"DSR (N={args.n_trials}): z={dsr['z_stat']:.2f}, p={dsr['p_value']:.3f}, "
        f"PSR(vs0)={dsr['psr_vs_zero']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
