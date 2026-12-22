#!/usr/bin/env python3
"""Compare two 13-factor walk-forward runs on an identical window."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import perp_backtest.factor_optimizer as optimizer  # noqa: E402
from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest.factor_portfolio import load_factor_returns  # noqa: E402


METRICS = (
    "sharpe",
    "cagr_pct",
    "annual_vol_pct",
    "max_drawdown_pct",
    "total_return_pct",
    "avg_daily_bps",
)


def _metrics_table(v1: pd.Series, v2: pd.Series) -> pd.DataFrame:
    a = series_metrics(v1)
    b = series_metrics(v2)
    rows = []
    for metric in METRICS:
        rows.append(
            {
                "metric": metric,
                "v1": float(a[metric]),
                "v2": float(b[metric]),
                "delta_v2_minus_v1": float(b[metric] - a[metric]),
            }
        )
    return pd.DataFrame(rows)


def _risk_shares(
    returns: pd.DataFrame,
    weights: pd.DataFrame,
    folds: list[dict],
    *,
    clusters: dict[str, tuple[str, ...]],
) -> pd.Series:
    values = []
    for fold in folds:
        train = returns.loc[fold["train"][0] : fold["train"][1]]
        test_start = pd.Timestamp(fold["test"][0])
        if test_start.tzinfo is None:
            test_start = test_start.tz_localize("UTC")
        row = weights.loc[test_start]
        cluster_weights = pd.Series(
            {cluster: row[list(names)].sum() for cluster, names in clusters.items()}
        )
        cluster_returns = []
        for names in clusters.values():
            sub = train[list(names)]
            if len(names) == 1:
                inner = np.ones(1)
            else:
                covariance, _ = optimizer.ledoit_wolf_covariance(sub)
                inner = optimizer.erc_weights(covariance)
            cluster_returns.append(sub.to_numpy() @ inner)
        panel = pd.DataFrame(np.column_stack(cluster_returns), columns=list(clusters))
        covariance, _ = optimizer.ledoit_wolf_covariance(panel)
        shares = optimizer.risk_contribution_shares(
            cluster_weights.to_numpy(), covariance
        )
        values.append(pd.Series(shares, index=list(clusters)))
    return pd.concat(values, axis=1).mean(axis=1)


def _load_run(directory: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    summary = json.loads(
        (directory / "factor_portfolio_optimized_13_summary.json").read_text()
    )
    returns = pd.read_csv(
        directory / "factor_portfolio_optimized_13_returns.csv",
        index_col=0,
        parse_dates=True,
    )
    weights = pd.read_csv(
        directory / "factor_portfolio_optimized_13_weights.csv",
        index_col=0,
        parse_dates=True,
    )
    weights.index = pd.to_datetime(weights.index, utc=True)
    return summary, returns, weights


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v1-dir", default=str(PROJECT_ROOT / "results" / "factor13_compare_20261220_v1")
    )
    parser.add_argument(
        "--v2-dir", default=str(PROJECT_ROOT / "results" / "factor13_compare_20261220_v2")
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "artifacts" / "factor13_compare_20261220"),
    )
    args = parser.parse_args()

    v1_dir, v2_dir, output_dir = Path(args.v1_dir), Path(args.v2_dir), Path(args.output_dir)
    s1, r1, w1 = _load_run(v1_dir)
    s2, r2, w2 = _load_run(v2_dir)
    if not r1.index.equals(r2.index):
        raise ValueError("runs do not cover the same return index")

    table = _metrics_table(r1["vol_targeted_net_return"], r2["vol_targeted_net_return"])
    yearly_rows = []
    for year in sorted(set(r1.index.year)):
        a = series_metrics(r1.loc[str(year), "vol_targeted_net_return"])
        b = series_metrics(r2.loc[str(year), "vol_targeted_net_return"])
        yearly_rows.append(
            {
                "year": year,
                "v1_sharpe": a["sharpe"],
                "v2_sharpe": b["sharpe"],
                "v1_return_pct": a["total_return_pct"],
                "v2_return_pct": b["total_return_pct"],
                "v1_max_dd_pct": a["max_drawdown_pct"],
                "v2_max_dd_pct": b["max_drawdown_pct"],
            }
        )
    yearly = pd.DataFrame(yearly_rows)

    final_weights = pd.DataFrame(
        {
            "v1": pd.Series(s1["final_fold_weights"]),
            "v2": pd.Series(s2["final_fold_weights"]),
        }
    )
    final_weights["delta_v2_minus_v1"] = final_weights["v2"] - final_weights["v1"]
    final_weights = final_weights.sort_values("delta_v2_minus_v1")

    sleeve_returns = load_factor_returns(
        v1_dir, include_momentum=True, include_alt_alpha=True
    )
    clusters = optimizer.DEFAULT_FACTOR_CLUSTERS
    risk = pd.DataFrame(
        {
            "v1_risk_share": _risk_shares(sleeve_returns, w1, s1["folds"], clusters=clusters),
            "v2_risk_share": _risk_shares(sleeve_returns, w2, s2["folds"], clusters=clusters),
        }
    )
    risk["delta"] = risk["v2_risk_share"] - risk["v1_risk_share"]

    stress1 = json.loads((v1_dir / "factor13_stress_report.json").read_text())
    stress2 = json.loads((v2_dir / "factor13_stress_report.json").read_text())
    stress1_by = {row["scenario"]: row for row in stress1["scenario_results"]}
    stress_rows = []
    for row in stress2["scenario_results"]:
        before = stress1_by[row["scenario"]]
        stress_rows.append(
            {
                "scenario": row["scenario"],
                "v1_cumulative_pct": before["cumulative_return_pct"],
                "v2_cumulative_pct": row["cumulative_return_pct"],
                "v1_max_dd_pct": before["max_drawdown_pct"],
                "v2_max_dd_pct": row["max_drawdown_pct"],
            }
        )
    stress_table = pd.DataFrame(stress_rows)

    replay1 = json.loads((v1_dir / "factor13_contract_replay.json").read_text())
    replay2 = json.loads((v2_dir / "factor13_contract_replay.json").read_text())
    replay_rows = []
    for label, replay in (("v1", replay1), ("v2", replay2)):
        same = replay["same_account_cross"]
        split = replay["spot_cash_plus_perp_wallet"]
        replay_rows.append(
            {
                "run": label,
                "same_sharpe": same["sharpe"],
                "same_cagr_pct": same["cagr_pct"],
                "same_vol_pct": same["annual_vol_pct"],
                "same_max_dd_pct": same["max_drawdown_pct"],
                "avg_gross": same["avg_gross_leverage"],
                "max_gross": same["max_gross_leverage"],
                "max_margin_utilization": same["max_margin_utilization"],
                "split_status": split.get("status", "ok"),
                "split_reason": split.get("reason"),
                "split_target_scale": split.get("target_scale"),
            }
        )
    replay_table = pd.DataFrame(replay_rows)

    comparison = {
        "window": [str(r1.index.min().date()), str(r1.index.max().date())],
        "v1_dir": str(v1_dir),
        "v2_dir": str(v2_dir),
        "metrics": table.to_dict(orient="records"),
        "v1_cpcv": s1["cpcv"]["median_sharpe"],
        "v2_cpcv": s2["cpcv"]["median_sharpe"],
        "v1_dsr_z": s1["deflated_sharpe"]["z_stat"],
        "v2_dsr_z": s2["deflated_sharpe"]["z_stat"],
        "return_correlation": float(
            r1["vol_targeted_net_return"].corr(r2["vol_targeted_net_return"])
        ),
        "risk_shares": risk.reset_index(names="cluster").to_dict(orient="records"),
        "stress": stress_table.to_dict(orient="records"),
        "contract_replay": replay_table.to_dict(orient="records"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "comparison_metrics.csv", index=False)
    yearly.to_csv(output_dir / "comparison_yearly.csv", index=False)
    final_weights.to_csv(output_dir / "comparison_weights.csv")
    risk.to_csv(output_dir / "comparison_risk_shares.csv")
    stress_table.to_csv(output_dir / "comparison_stress.csv", index=False)
    replay_table.to_csv(output_dir / "comparison_contract_replay.csv", index=False)
    (output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))

    lines = [
        "# 13-Factor v1 vs v2 — Same-Window Comparison",
        "",
        f"Window: **{comparison['window'][0]} -> {comparison['window'][1]}**",
        "",
        "| Metric | v1 (no reversal cap) | v2 (25% cap) | Delta |",
        "|---|---:|---:|---:|",
    ]
    for row in comparison["metrics"]:
        lines.append(
            f"| {row['metric']} | {row['v1']:.4f} | {row['v2']:.4f} | "
            f"{row['delta_v2_minus_v1']:+.4f} |"
        )
    lines += [
        "",
        f"CPCV median Sharpe: v1 {comparison['v1_cpcv']:.3f}, v2 {comparison['v2_cpcv']:.3f}",
        "",
        f"DSR z: v1 {comparison['v1_dsr_z']:.2f}, v2 {comparison['v2_dsr_z']:.2f}",
        "",
        f"Daily vol-targeted return correlation: {comparison['return_correlation']:.4f}",
        "",
        "## Average risk shares",
        "",
        "| Cluster | v1 | v2 | Delta |",
        "|---|---:|---:|---:|",
    ]
    for row in comparison["risk_shares"]:
        lines.append(
            f"| {row['cluster']} | {row['v1_risk_share']:.2%} | "
            f"{row['v2_risk_share']:.2%} | {row['delta']:+.2%} |"
        )
    lines += [
        "",
        "## Stress scenarios",
        "",
        "| Scenario | v1 cumulative | v2 cumulative | v1 max DD | v2 max DD |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in stress_table.to_dict(orient="records"):
        lines.append(
            f"| {row['scenario']} | {row['v1_cumulative_pct']:.2f}% | "
            f"{row['v2_cumulative_pct']:.2f}% | {row['v1_max_dd_pct']:.2f}% | "
            f"{row['v2_max_dd_pct']:.2f}% |"
        )
    lines += [
        "",
        "## Contract-engine replay",
        "",
        "| Run | Same-account Sharpe | CAGR | Vol | Max DD | Avg gross | Max gross | Split-wallet status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in replay_table.to_dict(orient="records"):
        lines.append(
            f"| {row['run']} | {row['same_sharpe']:.3f} | {row['same_cagr_pct']:.2f}% | "
            f"{row['same_vol_pct']:.2f}% | {row['same_max_dd_pct']:.2f}% | "
            f"{row['avg_gross']:.3f}x | {row['max_gross']:.3f}x | "
            f"{row['split_status']} |"
        )
    lines += [
        "",
        "## Final weights",
        "",
        "| Sleeve | v1 | v2 | Delta |",
        "|---|---:|---:|---:|",
    ]
    for sleeve, row in final_weights.iterrows():
        lines.append(
            f"| {sleeve} | {row['v1']:.2%} | {row['v2']:.2%} | {row['delta_v2_minus_v1']:+.2%} |"
        )
    (output_dir / "COMPARISON.md").write_text("\n".join(lines) + "\n")
    print("Wrote", output_dir)
    print(table.to_string(index=False))
    print(yearly.to_string(index=False))
    print(risk.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
