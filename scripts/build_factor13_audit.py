#!/usr/bin/env python3
"""Build a compact, verifiable audit bundle for the 13-factor candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest.factor_portfolio import load_factor_returns  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_manifest(project_root: Path) -> tuple[pd.DataFrame, str]:
    patterns = (
        "data/historical/perp_full_*_1h_3650d.csv",
        "data/historical/spot_full_*_1h_3650d.csv",
        "data/historical/funding_*_3650d.csv",
        "data/quandora/klines_1h/*.csv",
    )
    paths = sorted({path for pattern in patterns for path in project_root.glob(pattern)})
    if not paths:
        raise FileNotFoundError("no factor data files found for the audit manifest")
    rows = []
    lines = []
    for path in paths:
        relative = path.relative_to(project_root).as_posix()
        size = path.stat().st_size
        digest = sha256_file(path)
        rows.append({"path": relative, "bytes": size, "sha256": digest})
        lines.append(f"{relative}\t{size}\t{digest}")
    combined = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return pd.DataFrame(rows), combined


def _git_state(project_root: Path) -> dict[str, object]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=project_root, text=True).strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain")),
        }
    except Exception:
        return {"commit": None, "dirty": None}


def _event_top8(event_config_path: Path) -> pd.DataFrame:
    payload = json.loads(event_config_path.read_text())
    folds = payload["config"]["folds"]
    rows = []
    for fold in folds:
        selected = fold["selected"]
        for rank, config in enumerate(selected, start=1):
            window, threshold, hold, cap = config
            rows.append(
                {
                    "fold": int(fold["fold"]),
                    "val_start": fold["val_start"],
                    "test_start": fold["test_start"],
                    "test_end": fold["test_end"],
                    "rank": rank,
                    "vwap_window": int(window),
                    "threshold": float(threshold),
                    "hold_hours": int(hold),
                    "cap": float(cap),
                    "val_sharpe_best": float(fold["val_sharpe_best"]),
                    "test_sharpe": float(fold["test_sharpe"]),
                }
            )
    if not rows:
        raise ValueError("event config contains no selected fold parameters")
    return pd.DataFrame(rows)


def _contribution(
    returns: pd.DataFrame,
    weights: pd.DataFrame,
    sleeve_returns: pd.DataFrame,
) -> pd.DataFrame:
    names = list(weights.columns)
    aligned = sleeve_returns.reindex(index=returns.index, columns=names).fillna(0.0)
    base = weights.reindex(index=returns.index).ffill().fillna(0.0)
    scale = returns["vol_scale"].reindex(returns.index).fillna(1.0)
    effective = base.mul(scale, axis=0)
    contribution = (effective * aligned).mean() * 10_000.0
    total = float(contribution.sum())
    return pd.DataFrame(
        {
            "sleeve": names,
            "average_base_weight": base.mean().reindex(names).to_numpy(),
            "average_effective_weight": effective.mean().reindex(names).to_numpy(),
            "contribution_bp_per_day": contribution.reindex(names).to_numpy(),
            "annualized_arithmetic_contribution_pct": (
                contribution.reindex(names).to_numpy() * 365.0 / 100.0
            ),
            "contribution_share_pct": (
                contribution.reindex(names).to_numpy() / total * 100.0 if total else 0.0
            ),
        }
    )


def _validate(
    summary: dict,
    returns: pd.DataFrame,
    weights: pd.DataFrame,
    config: dict,
    sleeve_returns: pd.DataFrame,
) -> dict[str, object]:
    names = list(config["weights"])
    if list(weights.columns) != names:
        raise ValueError("weight columns do not match the default config sleeve order")
    if len(returns) < 100:
        raise ValueError("too few return observations in the audit bundle")
    if returns.index.has_duplicates:
        raise ValueError("returns index contains duplicate timestamps")
    if returns[["vol_targeted_net_return", "vol_scale"]].isna().any().any():
        raise ValueError("returns contain missing vol-targeted return or scale values")
    if set(names) != set(sleeve_returns.columns):
        raise ValueError("sleeve return columns do not match the default config")

    final_row = weights.dropna(how="all").iloc[-1]
    config_weights = pd.Series(config["weights"], dtype=float).reindex(names)
    summary_weights = pd.Series(summary["final_fold_weights"], dtype=float).reindex(names)
    if float((final_row.reindex(names) - config_weights).abs().max()) > 1e-10:
        raise ValueError("last saved weights do not match config weights")
    if float((summary_weights - config_weights).abs().max()) > 1e-10:
        raise ValueError("summary final_fold_weights do not match config weights")
    if abs(float(returns["vol_scale"].iloc[-1]) - float(config["last_volatility_scale"])) > 1e-10:
        raise ValueError("last volatility scale does not match config")

    recomputed = series_metrics(returns["vol_targeted_net_return"])
    reported = summary["vol_targeted"]
    checks = {
        "sharpe_abs_diff": abs(float(recomputed["sharpe"]) - float(reported["sharpe"])),
        "cagr_pct_abs_diff": abs(float(recomputed["cagr_pct"]) - float(reported["cagr_pct"])),
        "max_drawdown_pct_abs_diff": abs(
            float(recomputed["max_drawdown_pct"]) - float(reported["max_drawdown_pct"])
        ),
        "final_weights_max_abs_diff": float(
            (final_row.reindex(names) - config_weights).abs().max()
        ),
    }
    if max(checks["sharpe_abs_diff"], checks["cagr_pct_abs_diff"]) > 1e-8:
        raise ValueError("recomputed metrics do not match the summary")
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        default=str(PROJECT_ROOT / "results" / "factor13_default_20261220"),
    )
    parser.add_argument(
        "--config", default=str(PROJECT_ROOT / "config" / "factor_portfolio_default.yaml")
    )
    parser.add_argument(
        "--event-config",
        default=str(PROJECT_ROOT / "results" / "hf_event_binance_to_now_20261220_config.json"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "artifacts" / "factor13_audit_20261221"),
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    config_path = Path(args.config)
    output_dir = Path(args.output_dir)
    required = {
        "summary": results_dir / "factor_portfolio_optimized_13_summary.json",
        "returns": results_dir / "factor_portfolio_optimized_13_returns.csv",
        "weights": results_dir / "factor_portfolio_optimized_13_weights.csv",
        "equity": results_dir / "factor_portfolio_optimized_13_equity.csv",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("missing audit inputs: " + ", ".join(missing))

    summary = json.loads(required["summary"].read_text())
    returns = pd.read_csv(required["returns"], index_col=0, parse_dates=True)
    weights = pd.read_csv(required["weights"], index_col=0, parse_dates=True)
    config = yaml.safe_load(config_path.read_text())
    sleeve_returns = load_factor_returns(
        results_dir, include_momentum=True, include_alt_alpha=True
    )
    checks = _validate(summary, returns, weights, config, sleeve_returns)
    top8 = _event_top8(Path(args.event_config))
    contribution = _contribution(returns, weights, sleeve_returns)
    correlation = sleeve_returns.corr()
    folds = pd.DataFrame(
        [
            {
                "fold": i,
                "train_start": fold["train"][0],
                "train_end": fold["train"][1],
                "test_start": fold["test"][0],
                "test_end": fold["test"][1],
            }
            for i, fold in enumerate(summary["folds"])
        ]
    )
    manifest, data_hash = data_manifest(PROJECT_ROOT)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, source in required.items():
        shutil.copy2(source, output_dir / source.name)
    shutil.copy2(config_path, output_dir / config_path.name)
    shutil.copy2(Path(args.event_config), output_dir / Path(args.event_config).name)
    optional_artifacts = []
    for optional_name in (
        "factor13_stress_report.json",
        "factor13_stress_report_scenarios.csv",
        "factor13_contract_replay.json",
    ):
        optional = results_dir / optional_name
        if optional.exists():
            shutil.copy2(optional, output_dir / optional.name)
            optional_artifacts.append(optional.name)
    top8.to_csv(output_dir / "factor13_event_top8.csv", index=False)
    contribution.to_csv(output_dir / "factor13_contribution.csv", index=False)
    correlation.to_csv(output_dir / "factor13_correlation.csv")
    folds.to_csv(output_dir / "factor13_folds.csv", index=False)
    manifest.to_csv(output_dir / "data_manifest.csv", index=False)

    audit = {
        "audit_version": 1,
        "candidate": config.get("candidate_version", config.get("name")),
        "status": config.get("status"),
        "prospective_start": str(config.get("prospective_start")),
        "as_of": str(returns.index.max().date()),
        "config_sha256": sha256_file(config_path),
        "data_sha256": data_hash,
        "data_file_count": int(len(manifest)),
        "git": _git_state(PROJECT_ROOT),
        "checks": checks,
        "required_inputs": {key: path.name for key, path in required.items()},
        "folds": int(len(folds)),
        "event_top8_rows": int(len(top8)),
        "reported_metrics": summary["vol_targeted"],
        "risk_caps": summary["method"].get("cluster_risk_caps"),
        "optional_artifacts": optional_artifacts,
    }
    (output_dir / "audit_manifest.json").write_text(json.dumps(audit, indent=2))
    files = sorted(path for path in output_dir.iterdir() if path.name != "SHA256SUMS")
    (output_dir / "SHA256SUMS").write_text(
        "\n".join(f"{sha256_file(path)}  {path.name}" for path in files) + "\n"
    )
    archive = output_dir.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(output_dir.iterdir()):
            zf.write(path, path.name)
    print("Wrote", output_dir)
    print("Wrote", archive)
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
