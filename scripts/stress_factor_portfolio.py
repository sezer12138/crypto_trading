#!/usr/bin/env python3
"""Run deterministic stress scenarios and alternative risk budgets for factor 13."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp_backtest.factor_portfolio import load_factor_returns  # noqa: E402
from perp_backtest.factor_stress import stress_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        default=str(PROJECT_ROOT / "results" / "factor13_default_20261220"),
    )
    parser.add_argument(
        "--config", default=str(PROJECT_ROOT / "config" / "factor_portfolio_default.yaml")
    )
    parser.add_argument("--quantile", type=float, default=0.10)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    config = yaml.safe_load(Path(args.config).read_text())
    weights = pd.Series(config["weights"], dtype=float)
    returns_file = results_dir / "factor_portfolio_optimized_13_returns.csv"
    scale = float(config.get("last_volatility_scale", 1.0))
    if returns_file.exists():
        frame = pd.read_csv(returns_file, index_col=0, parse_dates=True)
        if "vol_scale" in frame:
            scale = float(frame["vol_scale"].dropna().iloc[-1])
    sleeve_returns = load_factor_returns(
        results_dir, include_momentum=True, include_alt_alpha=True
    )
    effective = weights * scale
    report = stress_report(sleeve_returns, effective, quantile=args.quantile)
    report["as_of"] = str(sleeve_returns.index.max().date())
    report["volatility_scale"] = scale
    report["effective_weight_sum"] = float(effective.sum())

    output = Path(args.output) if args.output else results_dir / "factor13_stress_report.json"
    output.write_text(json.dumps(report, indent=2))
    pd.DataFrame(report["scenario_results"]).to_csv(
        output.with_name(output.stem + "_scenarios.csv"), index=False
    )
    print("Wrote", output)
    print(pd.DataFrame(report["scenario_results"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
