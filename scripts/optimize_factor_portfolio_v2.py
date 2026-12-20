#!/usr/bin/env python3
"""Compare risk-budget and alternative-allocation variants of the 11-factor portfolio.

The script uses the refetched 2026-12-19 factor return panel and the same
expanding walk-forward folds, bootstrap settings, volatility target and costs
as ``scripts/optimize_factor_portfolio.py``.  It writes a comparison table and
the per-variant weights/return artifacts.  ``baseline`` here is the
pre-promotion (2026-12-18) weight-only default; ``risk_cap_45`` was promoted
to the default on 2026-12-20.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest.factor_optimizer import (  # noqa: E402
    apply_causal_volatility_target,
    simulate_dynamic_weights,
    walk_forward_folds,
)
from perp_backtest.factor_optimizer_v2 import (  # noqa: E402
    TREND_MECHANISM_GROUPS,
    apply_causal_volatility_target_with_band,
    build_walk_forward_weights_v2,
)
from perp_backtest.factor_portfolio import load_factor_returns  # noqa: E402

VARIANTS: dict[str, dict] = {
    "baseline": {},
    "risk_cap_50": {"risk_caps": {"trend": 0.50}},
    "risk_cap_45": {"risk_caps": {"trend": 0.45}},
    "risk_cap_40": {"risk_caps": {"trend": 0.40}},
    "trend_grouped": {"trend_groups": TREND_MECHANISM_GROUPS},
    "capped_risk_parity": {"method": "risk_parity"},
    "inverse_vol": {"method": "inverse_vol"},
    "method_average": {"method": "method_average"},
    "risk45_method_average": {
        "method": "method_average",
        "risk_caps": {"trend": 0.45},
    },
    "se_shrink_0_5": {"mean_shrink_se": 0.5},
    "se_shrink_1_0": {"mean_shrink_se": 1.0},
}


def _metrics(returns: pd.Series) -> dict:
    out = dict(series_metrics(returns))
    dd = float(out.get("max_drawdown_pct", 0.0))
    out["calmar"] = float(out["cagr_pct"] / abs(dd)) if dd else float("nan")
    return out


def _block_bootstrap_sharpe_difference(
    base: pd.Series,
    candidate: pd.Series,
    *,
    n_boot: int = 2000,
    block_length: int = 20,
    seed: int = 42,
) -> dict:
    """Circular block-bootstrap of the paired Sharpe-ratio difference."""
    rng = np.random.default_rng(seed)
    difference = (candidate - base).dropna()
    length = len(difference)
    n_blocks = int(np.ceil(length / block_length))

    def sharpe(series: pd.Series) -> float:
        return float(series.mean() / series.std() * np.sqrt(365.0))

    observed = sharpe(candidate) - sharpe(base)
    samples = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        starts = rng.integers(0, length, size=n_blocks)
        indices = np.concatenate([(start + np.arange(block_length)) % length for start in starts])[
            :length
        ]
        samples[i] = sharpe(candidate.iloc[indices]) - sharpe(base.iloc[indices])
    return {
        "sharpe_difference": float(observed),
        "ci5": float(np.quantile(samples, 0.05)),
        "ci95": float(np.quantile(samples, 0.95)),
        "probability_positive": float((samples > 0).mean()),
        "n_boot": n_boot,
        "block_length": block_length,
        "seed": seed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-results-dir",
        default=str(PROJECT_ROOT / "results" / "factor11_refetch_20261219"),
    )
    parser.add_argument(
        "--results-dir",
        default=str(PROJECT_ROOT / "results" / "factor11_optimization_v2_20261220"),
    )
    parser.add_argument("--n-boot", type=int, default=100)
    parser.add_argument("--target-vol", type=float, default=0.10)
    parser.add_argument("--variants", default="")
    args = parser.parse_args()

    input_dir = Path(args.input_results_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    returns = load_factor_returns(input_dir, include_momentum=True)
    folds = walk_forward_folds(returns.index, first_test="2022-01-01", step_months=6)
    names = [name.strip() for name in args.variants.split(",") if name.strip()]
    selected = names or list(VARIANTS)
    unknown = [name for name in selected if name not in VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variants: {unknown}")

    rows = []
    for variant in selected:
        started = time.time()
        weights = build_walk_forward_weights_v2(
            returns,
            folds,
            bootstrap=True,
            n_boot=args.n_boot,
            block_length=20,
            seed=42,
            **VARIANTS[variant],
        )
        net, turnover, scale, _ = apply_causal_volatility_target(
            returns,
            weights,
            target_vol=args.target_vol,
            lookback=60,
            lower_scale=0.5,
            upper_scale=1.5,
            cost_bps=5.0,
        )
        base_net, _ = simulate_dynamic_weights(returns, weights, cost_bps=5.0)
        metrics = _metrics(net)
        base_metrics = _metrics(base_net)
        year_metrics = {str(year): _metrics(group) for year, group in net.groupby(net.index.year)}
        row = {
            "variant": variant,
            "description": dumps(VARIANTS[variant]),
            "sharpe": float(metrics["sharpe"]),
            "cagr_pct": float(metrics["cagr_pct"]),
            "annual_vol_pct": float(metrics["annual_vol_pct"]),
            "max_drawdown_pct": float(metrics["max_drawdown_pct"]),
            "total_return_pct": float(metrics["total_return_pct"]),
            "avg_turnover_annual": float(turnover.mean() * 365.0),
            "avg_scale": float(scale.mean()),
            "base_sharpe": float(base_metrics["sharpe"]),
            "base_cagr_pct": float(base_metrics["cagr_pct"]),
            "base_max_drawdown_pct": float(base_metrics["max_drawdown_pct"]),
            "year_2022_sharpe": year_metrics.get("2022", {}).get("sharpe"),
            "year_2023_sharpe": year_metrics.get("2023", {}).get("sharpe"),
            "year_2024_sharpe": year_metrics.get("2024", {}).get("sharpe"),
            "year_2025_sharpe": year_metrics.get("2025", {}).get("sharpe"),
            "year_2026_sharpe": year_metrics.get("2026", {}).get("sharpe"),
        }
        rows.append(row)
        weights.to_csv(results_dir / f"weights_{variant}.csv")
        pd.DataFrame(
            {
                "base_net_return": base_net,
                "vol_targeted_net_return": net,
                "vol_scale": scale,
            }
        ).to_csv(results_dir / f"returns_{variant}.csv")
        print(
            f"{variant:22s} sharpe {metrics['sharpe']:.4f} "
            f"cagr {metrics['cagr_pct']:.2f}% vol {metrics['annual_vol_pct']:.2f}% "
            f"dd {metrics['max_drawdown_pct']:.2f}% turn {turnover.mean() * 365:.2f} "
            f"({time.time() - started:.1f}s)",
            flush=True,
        )

    comparison = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    comparison.to_csv(results_dir / "comparison.csv", index=False)
    (results_dir / "comparison.json").write_text(json.dumps(rows, indent=2, default=str))

    # Turnover-style checks on the two natural candidates: baseline and risk45.
    # These reuse the per-variant weights produced above, so no refitting is needed.
    band_rows = []
    for variant in [name for name in ("baseline", "risk_cap_45") if name in selected]:
        weights = pd.read_csv(results_dir / f"weights_{variant}.csv", index_col=0, parse_dates=True)
        weights.index = pd.to_datetime(weights.index, utc=True)
        for band, every in [(0.1, 1), (0.2, 1), (0.3, 1), (0.0, 7)]:
            net, turnover, scale = apply_causal_volatility_target_with_band(
                returns,
                weights,
                target_vol=args.target_vol,
                lookback=60,
                lower_scale=0.5,
                upper_scale=1.5,
                scale_update_band=band,
                scale_update_every=every,
                cost_bps=5.0,
            )
            m = _metrics(net)
            band_rows.append(
                {
                    "variant": variant,
                    "scale_update_band": band,
                    "scale_update_every": every,
                    "sharpe": float(m["sharpe"]),
                    "cagr_pct": float(m["cagr_pct"]),
                    "annual_vol_pct": float(m["annual_vol_pct"]),
                    "max_drawdown_pct": float(m["max_drawdown_pct"]),
                    "avg_turnover_annual": float(turnover.mean() * 365.0),
                }
            )
    pd.DataFrame(band_rows).to_csv(results_dir / "turnover_band_tests.csv", index=False)

    baseline = pd.read_csv(results_dir / "returns_baseline.csv", index_col=0, parse_dates=True)[
        "vol_targeted_net_return"
    ]
    bootstrap_diffs = {}
    for variant in selected:
        if variant == "baseline":
            continue
        candidate = pd.read_csv(
            results_dir / f"returns_{variant}.csv", index_col=0, parse_dates=True
        )["vol_targeted_net_return"]
        bootstrap_diffs[variant] = _block_bootstrap_sharpe_difference(baseline, candidate)
    (results_dir / "sharpe_difference_bootstrap.json").write_text(
        json.dumps(bootstrap_diffs, indent=2)
    )

    print("\nTop variants by Sharpe:")
    print(
        comparison[
            ["variant", "sharpe", "cagr_pct", "annual_vol_pct", "max_drawdown_pct"]
        ].to_string(index=False)
    )
    print(f"\nWrote {results_dir}")
    return 0


def dumps(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True)


if __name__ == "__main__":
    raise SystemExit(main())
