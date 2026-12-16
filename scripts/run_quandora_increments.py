#!/usr/bin/env python3
"""Walk-forward P baseline plus funding/OI crowding increments.

The P signal is the participation component from the Quandora reconstruction.
Each increment is a signed crowding rank subtracted from P with a weight
lambda chosen on a 12-month training window. Every 6-month test window is
evaluated out of sample; trading costs and funding costs are both charged.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quandora.aux_data import load_funding_panel, load_oi_panel  # noqa: E402
from quandora.aux_factors import (  # noqa: E402
    CrowdingConfig,
    funding_crowding,
    interaction_crowding,
    oi_crowding,
)
from quandora.backtest import (  # noqa: E402
    asset_returns,
    cross_sectional_rank_correlation,
    forward_returns,
    ic_summary,
    performance_summary,
    portfolio_returns,
    rank_ic,
    residualize_cross_section,
    rolling_adv,
    select_universe,
    target_weights,
)
from quandora.data import CANDIDATE_SYMBOLS, load_hourly_panel  # noqa: E402
from quandora.factor import compute_factor_panels  # noqa: E402
from quandora.walkforward import (  # noqa: E402
    WalkForwardConfig,
    build_walk_forward_signal,
    cross_sectional_rank_pct,
    make_walk_forward_folds,
)

LOGGER = logging.getLogger("quandora.increments")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", default="2022-07-01")
    parser.add_argument("--end-date", default="2026-09-30")
    parser.add_argument("--first-test-start", default="2022-07-01")
    parser.add_argument("--train-months", type=int, default=12)
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--step-months", type=int, default=6)
    parser.add_argument("--universe-size", type=int, default=30)
    parser.add_argument("--universe-refresh-days", type=int, default=30)
    parser.add_argument("--quantile", type=float, default=0.20)
    parser.add_argument("--gross-exposure", type=float, default=1.0)
    parser.add_argument("--cost-bps", type=float, default=7.0)
    parser.add_argument("--min-names", type=int, default=10)
    parser.add_argument("--crowding-window", type=int, default=30)
    parser.add_argument(
        "--lambda-mode",
        choices=["crowding", "symmetric"],
        default="crowding",
        help="crowding: lambda>=0 (penalize crowding); symmetric: allow either sign",
    )
    parser.add_argument("--symbols", default="", help="Comma-separated override")
    parser.add_argument("--data-dir", default="data/quandora")
    parser.add_argument("--output-prefix", default="results/quandora_increments")
    parser.add_argument("--save-plots", action="store_true")
    return parser.parse_args()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    return value


def _performance(
    results: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    net_column: str = "net",
) -> dict:
    return performance_summary(
        results[net_column].loc[start:end],
        results["turnover"].loc[start:end],
    )


def _ic_for_period(ic: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    return ic_summary(ic.loc[start:end], 7)


def _plot_equity(frames: Dict[str, pd.Series], output_prefix: Path, title: str) -> Optional[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Matplotlib unavailable; skipping plots: %s", exc)
        return None
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, series in frames.items():
        ax.plot(series.index, series.values, label=name, linewidth=1.2)
    ax.set_title(title)
    ax.set_ylabel("Equity (start = 1)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_prefix.with_name(output_prefix.name + "_equity.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    if args.save_plots:
        os.environ.setdefault("MPLCONFIGDIR", str(output_prefix.parent / ".mplconfig"))

    symbols = (
        [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
        if args.symbols
        else list(CANDIDATE_SYMBOLS)
    )
    frames = load_hourly_panel(symbols, args.data_dir)
    if not frames:
        raise SystemExit("No kline data found; run scripts/fetch_quandora_data.py first")
    LOGGER.info("Loaded %d symbols", len(frames))
    panels = compute_factor_panels(frames)
    del frames
    close = panels.close
    quote_volume = panels.quote_volume
    participation = panels.participation

    start = pd.Timestamp(args.start_date, tz="UTC")
    end = pd.Timestamp(args.end_date, tz="UTC")
    study_end = end
    close = close.loc[:study_end]
    quote_volume = quote_volume.loc[:study_end]
    participation = participation.loc[:study_end]

    available = sorted(close.columns)
    funding = load_funding_panel(available, args.data_dir)
    oi = load_oi_panel(available, args.data_dir)
    if funding.empty or oi.empty:
        raise SystemExit("Funding/OI caches are missing; run scripts/fetch_quandora_aux.py")
    funding = funding.reindex(index=close.index, columns=close.columns)
    oi = oi.reindex(index=close.index, columns=close.columns)
    LOGGER.info(
        "Funding/OI coverage: funding symbols=%d, OI symbols=%d",
        int(funding.notna().any().sum()),
        int(oi.notna().any().sum()),
    )
    crowding_config = CrowdingConfig(window=args.crowding_window, min_periods=args.crowding_window)
    funding_crowd = funding_crowding(funding, crowding_config)
    oi_crowd = oi_crowding(oi, crowding_config)
    interaction = interaction_crowding(funding_crowd, oi_crowd)

    adv = rolling_adv(quote_volume, window=30, min_periods=20)
    membership = select_universe(
        adv,
        close,
        size=args.universe_size,
        refresh_days=args.universe_refresh_days,
        min_names=args.min_names,
    )
    common_eligible = (
        membership
        & participation.notna()
        & funding_crowd.notna()
        & oi_crowd.notna()
        & close.notna()
    )

    rank_p = cross_sectional_rank_pct(participation, common_eligible)
    crowding_factors = {
        "P + Funding": funding_crowd,
        "P + OI": oi_crowd,
        "P + Funding x OI": interaction,
    }
    ranks_c = {
        name: cross_sectional_rank_pct(signal, common_eligible)
        for name, signal in crowding_factors.items()
    }
    forward_7 = forward_returns(close, 7)

    lambdas = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
    if args.lambda_mode == "symmetric":
        lambdas = (
            -2.0,
            -1.5,
            -1.0,
            -0.75,
            -0.5,
            -0.25,
            0.0,
            0.25,
            0.5,
            0.75,
            1.0,
            1.5,
            2.0,
        )
    wf_config = WalkForwardConfig(
        train_months=args.train_months,
        test_months=args.test_months,
        step_months=args.step_months,
        first_test_start=args.first_test_start,
        min_names=args.min_names,
        lambdas=lambdas,
    )
    folds = make_walk_forward_folds(close.index, wf_config)
    LOGGER.info("Walk-forward folds: %d", len(folds))

    eval_start = start
    eval_end = end
    returns_panel = asset_returns(close).loc[eval_start:eval_end]
    funding_for_cost = funding.reindex(
        index=returns_panel.index, columns=returns_panel.columns
    ).fillna(0.0)
    common_membership = common_eligible.loc[eval_start:eval_end]
    p_signal = rank_p.loc[eval_start:eval_end]
    momentum = (close / close.shift(30) - 1.0).loc[:study_end]
    rank_momentum = cross_sectional_rank_pct(momentum, common_eligible)

    signals: Dict[str, pd.DataFrame] = {"P": p_signal}
    selection_logs: Dict[str, list[dict]] = {}
    for name, rank_c in ranks_c.items():
        signal, selection_log = build_walk_forward_signal(
            rank_p,
            rank_c,
            forward_7,
            common_eligible,
            folds,
            wf_config,
        )
        signals[name] = signal.loc[eval_start:eval_end]
        selection_logs[name] = selection_log
        LOGGER.info(
            "%s selected lambdas: %s",
            name,
            [item["selected_lambda"] for item in selection_log],
        )

    periods = {
        "2022H2-2023": (
            pd.Timestamp("2022-07-01", tz="UTC"),
            pd.Timestamp("2023-12-31", tz="UTC"),
        ),
        "2024": (pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-12-31", tz="UTC")),
        "2025-2026_holdout": (
            pd.Timestamp("2025-01-01", tz="UTC"),
            eval_end,
        ),
        "2022H2-2024": (
            pd.Timestamp("2022-07-01", tz="UTC"),
            pd.Timestamp("2024-12-31", tz="UTC"),
        ),
        "full": (eval_start, eval_end),
    }

    variant_results: Dict[str, dict] = {}
    equity_curves: Dict[str, pd.Series] = {}
    result_frames: Dict[str, Dict[str, pd.DataFrame]] = {}
    ic_series: Dict[str, pd.Series] = {}
    for name, signal in signals.items():
        weights = target_weights(
            signal,
            common_membership,
            close.loc[eval_start:eval_end],
            quantile=args.quantile,
            gross_exposure=args.gross_exposure,
            min_names=args.min_names,
        )
        gross = portfolio_returns(weights, returns_panel, cost_per_side=0.0)
        trading = portfolio_returns(weights, returns_panel, cost_per_side=args.cost_bps / 10_000.0)
        net = portfolio_returns(
            weights,
            returns_panel,
            cost_per_side=args.cost_bps / 10_000.0,
            funding=funding_for_cost,
        )
        ic = rank_ic(signal, forward_7, common_eligible, min_names=args.min_names).loc[
            eval_start:eval_end
        ]
        result_frames[name] = {"gross": gross, "trading_cost_only": trading, "net": net}
        ic_series[name] = ic
        variant_results[name] = {
            "gross": {period: _performance(gross, *range_) for period, range_ in periods.items()},
            "trading_cost_only": {
                period: _performance(trading, *range_) for period, range_ in periods.items()
            },
            "net": {period: _performance(net, *range_) for period, range_ in periods.items()},
            "ic": {period: _ic_for_period(ic, *range_) for period, range_ in periods.items()},
            "annual_turnover": float(
                performance_summary(net["net"], net["turnover"]).get("annual_turnover", 0.0)
            ),
            "funding_pnl_annual_pct": {
                period: float(net["funding_pnl"].loc[range_[0] : range_[1]].mean() * 365.0 * 100.0)
                for period, range_ in periods.items()
            },
            "trading_cost_annual_pct": {
                period: float(net["cost"].loc[range_[0] : range_[1]].mean() * 365.0 * 100.0)
                for period, range_ in periods.items()
            },
        }
        equity_curves[name] = net["equity"]
        if name != "P":
            variant_results[name]["selection_log"] = selection_logs[name]

    # Residual IC of each crowding factor after controlling for P.
    residual_ic: Dict[str, dict] = {}
    factor_correlations: Dict[str, dict] = {}
    for name, rank_c in ranks_c.items():
        residual = residualize_cross_section(
            rank_c, rank_p, common_eligible, min_names=args.min_names
        )
        residual_series = rank_ic(
            residual, forward_7, common_eligible, min_names=args.min_names
        ).loc[eval_start:eval_end]
        residual_ic[name] = {
            period: _ic_for_period(residual_series, *range_) for period, range_ in periods.items()
        }
        factor_correlations[name] = {
            "rank_corr_with_P": float(
                cross_sectional_rank_correlation(
                    rank_c, rank_p, common_eligible, min_names=args.min_names
                )
                .loc[eval_start:eval_end]
                .mean()
            ),
            "rank_corr_with_momentum": float(
                cross_sectional_rank_correlation(
                    rank_c, rank_momentum, common_eligible, min_names=args.min_names
                )
                .loc[eval_start:eval_end]
                .mean()
            ),
        }

    # Funding drag on the P baseline.
    funding_drag = {
        period: {
            "trading_cost_only": variant_results["P"]["trading_cost_only"][period],
            "with_funding": variant_results["P"]["net"][period],
        }
        for period in periods
    }

    eligible_count = common_eligible.loc[eval_start:eval_end].sum(axis=1)
    summary = {
        "config": {
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "first_test_start": args.first_test_start,
            "train_months": args.train_months,
            "test_months": args.test_months,
            "step_months": args.step_months,
            "universe_size": args.universe_size,
            "universe_refresh_days": args.universe_refresh_days,
            "quantile": args.quantile,
            "gross_exposure": args.gross_exposure,
            "cost_bps_per_side": args.cost_bps,
            "crowding_window": args.crowding_window,
            "lambda_mode": args.lambda_mode,
            "symbols_loaded": int(close.shape[1]),
            "symbols_with_funding": int(funding.notna().any().sum()),
            "symbols_with_oi": int(oi.notna().any().sum()),
            "common_eligible_avg": float(eligible_count.mean()),
            "common_eligible_min": int(eligible_count.min()),
            "common_eligible_max": int(eligible_count.max()),
            "funding_is_included_in_net": True,
        },
        "folds": [fold.to_dict() for fold in folds],
        "variants": variant_results,
        "residual_ic_after_P": residual_ic,
        "factor_correlations": factor_correlations,
        "funding_drag_p_baseline": funding_drag,
        "notes": [
            "P is the participation rank from the Quandora reconstruction.",
            "Crowding signals are cross-sectional rank percentiles; composite = P rank - lambda * crowding rank.",
            "Lambda is chosen on the trailing 12 months by mean 7-day rank IC and frozen for the next 6-month test block.",
            "Net returns charge 7 bps per side plus daily funding: -sum(weight_lag * daily_funding_rate).",
            "Funding/OI data come from the ismatsamadov/binance-usdt-archive Hugging Face dataset (Binance Vision derived, CC BY-NC-SA 4.0) through 2026-09-30.",
        ],
    }

    output_prefix.with_suffix(".json").write_text(
        json.dumps(_json_safe(summary), indent=2), encoding="utf-8"
    )
    # Daily net equity and IC for each variant for downstream analysis.
    for name in signals:
        net = result_frames[name]["net"]
        frame = pd.DataFrame(
            {
                "gross": net["gross"],
                "net": net["net"],
                "cost": net["cost"],
                "funding_pnl": net["funding_pnl"],
                "turnover": net["turnover"],
                "equity": net["equity"],
                "ic_7d": ic_series[name],
            }
        )
        frame.index.name = "date"
        safe_name = name.lower().replace(" ", "_").replace("+", "plus")
        frame.to_csv(output_prefix.with_name(output_prefix.name + f"_{safe_name}_daily.csv"))
    selected_rows = []
    for name, log in selection_logs.items():
        for item in log:
            selected_rows.append({"variant": name, **item})
    pd.DataFrame(selected_rows).to_csv(
        output_prefix.with_name(output_prefix.name + "_lambda_selection.csv"), index=False
    )

    if args.save_plots:
        _plot_equity(
            equity_curves,
            output_prefix,
            "Quandora P baseline vs funding/OI increments (walk-forward OOS, net)",
        )

    print("\n=== Quandora P baseline plus funding/OI increments ===")
    print(
        f"Data: {close.index.min().date()} -> {close.index.max().date()}; "
        f"loaded={close.shape[1]}, common eligible avg={eligible_count.mean():.1f}, "
        f"fold count={len(folds)}"
    )
    for period in ["2022H2-2023", "2024", "2025-2026_holdout", "full"]:
        print(f"\nPeriod {period}")
        for name in signals:
            net = variant_results[name]["net"][period]
            ic = variant_results[name]["ic"][period]
            print(
                f"  {name:18s} net Sharpe={net.get('sharpe', float('nan')):.3f} "
                f"CAGR={net.get('cagr_pct', float('nan')):.2f}% "
                f"MDD={net.get('max_drawdown_pct', float('nan')):.2f}% "
                f"IC7={ic.get('mean', float('nan')):.4f} "
                f"ICIR={ic.get('icir', float('nan')):.3f} "
                f"ICwin={ic.get('win_rate', float('nan')):.3f}"
            )
    print("\nResidual IC after P:")
    for name, periods_dict in residual_ic.items():
        for period in ["2022H2-2023", "2025-2026_holdout", "full"]:
            print(f"  {name:18s} {period:20s} {periods_dict[period]['mean']:.4f}")
    print("\nFunding drag on P baseline:")
    for period in ["2022H2-2023", "2025-2026_holdout", "full"]:
        trading = funding_drag[period]["trading_cost_only"]
        net = funding_drag[period]["with_funding"]
        print(
            f"  {period:20s} trading Sharpe={trading.get('sharpe', float('nan')):.3f} "
            f"with funding={net.get('sharpe', float('nan')):.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
