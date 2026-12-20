#!/usr/bin/env python3
"""Evaluate adding P top-30 and the VWAP-dip event sleeve to the 11-factor portfolio.

This is a research candidate, not the current default.  It:
1. loads the current default 11-factor daily returns and two candidate sleeve series;
2. adds the candidates as two separate capped clusters (P top-30, VWAP event);
3. runs the canonical walk-forward optimiser, bootstrap and causal vol target;
4. writes comparison metrics, daily returns and weights.

The evaluation window ends 2026-09-30 because the 138-symbol daily funding series
ends there.  The initial training slice starts 2022-04-16 (the event sleeve's start).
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
    simulate_dynamic_weights,
    walk_forward_folds,
)
from perp_backtest.factor_portfolio import load_factor_returns  # noqa: E402


def _metrics(returns: pd.Series) -> dict:
    return {k: float(v) for k, v in series_metrics(returns).items()}


def _load_inputs(
    data_dir: Path, first_date: str, end_date: str, p_returns: str, event_returns: str
) -> pd.DataFrame:
    returns = load_factor_returns(data_dir, include_momentum=True)
    p_path = Path(p_returns)
    event_path = Path(event_returns)
    p = pd.read_csv(p_path, index_col=0, parse_dates=True)["net"]
    event = pd.read_csv(event_path, index_col=0, parse_dates=True)["event"]
    p.index = pd.to_datetime(p.index, utc=True)
    event.index = pd.to_datetime(event.index, utc=True)
    returns = returns.loc[first_date:end_date].copy()
    returns["p_top30"] = p.reindex(returns.index)
    returns["vwap_event"] = event.reindex(returns.index)
    if returns.isna().any().any():
        missing = returns.isna().sum()
        raise ValueError(f"candidate returns have missing values: {missing[missing > 0].to_dict()}")
    return returns


def _run(
    returns: pd.DataFrame,
    folds,
    clusters,
    caps,
    risk_caps,
    *,
    n_boot: int,
    label: str,
) -> dict:
    weights = build_walk_forward_weights(
        returns,
        folds,
        bootstrap=True,
        n_boot=n_boot,
        block_length=20,
        seed=42,
        clusters=clusters,
        caps=caps,
        risk_caps=risk_caps,
    )
    base, base_turnover = simulate_dynamic_weights(returns, weights, cost_bps=5.0)
    vt, vt_turnover, scale, _ = apply_causal_volatility_target(
        returns, weights, target_vol=0.10, lookback=60, cost_bps=5.0
    )
    active = weights.notna().any(axis=1)
    cluster_weights = {}
    for cluster, names in clusters.items():
        cluster_weights[cluster] = float(weights.loc[active, list(names)].sum(axis=1).mean())
    return {
        "label": label,
        "weights": weights,
        "base": base,
        "base_turnover": base_turnover,
        "vt": vt,
        "vt_turnover": vt_turnover,
        "scale": scale,
        "cluster_weights": cluster_weights,
        "metrics": _metrics(vt),
        "yearly": {
            str(year): float(series_metrics(vt.loc[str(year)]).get("sharpe", float("nan")))
            for year in sorted(set(vt.index.year))
            if len(vt.loc[str(year)]) > 20
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", default=str(PROJECT_ROOT / "results" / "factor11_binance_to_now_20261220")
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "binance_refresh_20261220" / "integrated"),
    )
    parser.add_argument(
        "--p-returns",
        default=str(
            PROJECT_ROOT / "results" / "binance_refresh_20261220" / "p_top30_hold3_daily.csv"
        ),
    )
    parser.add_argument(
        "--event-returns",
        default=str(PROJECT_ROOT / "results" / "hf_event_binance_to_now_20261220_daily.csv"),
    )
    parser.add_argument("--first-test", default="2023-01-01")
    parser.add_argument("--end-date", default="2026-12-19")
    parser.add_argument("--p-cap", type=float, default=0.20)
    parser.add_argument("--event-cap", type=float, default=0.20)
    parser.add_argument("--n-boot", type=int, default=100)
    args = parser.parse_args()

    returns = _load_inputs(
        Path(args.data_dir), "2022-04-16", args.end_date, args.p_returns, args.event_returns
    )
    folds = walk_forward_folds(returns.index, first_test=args.first_test, step_months=6)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_clusters = {name: tuple(names) for name, names in FACTOR_CLUSTERS.items()}
    baseline = _run(
        returns,
        folds,
        base_clusters,
        CLUSTER_CAPS,
        CLUSTER_RISK_CAPS,
        n_boot=args.n_boot,
        label="baseline_11_refit_same_window",
    )
    clusters = {
        **base_clusters,
        "p_top30": ("p_top30",),
        "vwap_event": ("vwap_event",),
    }
    caps = {**CLUSTER_CAPS, "p_top30": args.p_cap, "vwap_event": args.event_cap}
    risk_caps = {
        **CLUSTER_RISK_CAPS,
        "p_top30": args.p_cap,
        "vwap_event": args.event_cap,
    }
    candidate = _run(
        returns, folds, clusters, caps, risk_caps, n_boot=args.n_boot, label="candidate_alt_alpha"
    )

    for item, prefix in [(baseline, "baseline"), (candidate, "candidate")]:
        pd.DataFrame(
            {
                "base_net_return": item["base"],
                "vol_targeted_net_return": item["vt"],
                "vol_scale": item["scale"],
                "base_turnover": item["base_turnover"],
                "vol_targeted_turnover": item["vt_turnover"],
            }
        ).to_csv(out / f"{prefix}_daily_returns.csv")
        item["weights"].to_csv(out / f"{prefix}_weights.csv")

    common = baseline["vt"].index.intersection(candidate["vt"].index)
    summary = {
        "as_of": args.end_date,
        "first_test": args.first_test,
        "n_folds": len(folds),
        "n_boot": args.n_boot,
        "cluster_caps": caps,
        "cluster_risk_caps": risk_caps,
        "p_returns": "top-30 P, hold 3 days, net 7 bps/side + funding",
        "candidate": {
            "metrics": candidate["metrics"],
            "annualised_turnover": float(candidate["vt_turnover"].mean() * 365),
            "average_scale": float(candidate["scale"].mean()),
            "average_cluster_weight": candidate["cluster_weights"],
            "yearly_sharpe": candidate["yearly"],
        },
        "baseline_11_refit_same_window": {
            "metrics": baseline["metrics"],
            "annualised_turnover": float(baseline["vt_turnover"].mean() * 365),
            "average_cluster_weight": baseline["cluster_weights"],
            "yearly_sharpe": baseline["yearly"],
        },
        "correlation": float(baseline["vt"].reindex(common).corr(candidate["vt"].reindex(common))),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
