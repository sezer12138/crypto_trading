#!/usr/bin/env python3
"""Run a cross-sectional backtest of the reconstructed Quandora factor."""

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

from quandora.backtest import (  # noqa: E402
    BacktestConfig,
    apply_holding_period,
    asset_returns,
    cross_sectional_rank_correlation,
    forward_returns,
    ic_summary,
    overlapping_horizon_sharpe,
    performance_summary,
    portfolio_returns,
    rank_ic,
    residualize_cross_section,
    rolling_adv,
    select_universe,
    target_weights,
    yearly_summary,
)
from quandora.data import INITIAL_CANDIDATE_SYMBOLS, load_hourly_panel  # noqa: E402
from quandora.factor import FactorConfig, compute_factor_panels  # noqa: E402

LOGGER = logging.getLogger("quandora.run")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", default="2022-01-01")
    parser.add_argument("--end-date", default="2026-11-30")
    parser.add_argument("--universe-size", type=int, default=30)
    parser.add_argument("--universe-refresh-days", type=int, default=30)
    parser.add_argument("--quantile", type=float, default=0.20)
    parser.add_argument("--gross-exposure", type=float, default=1.0)
    parser.add_argument("--cost-bps", type=float, default=7.0, help="Per-side cost in bps")
    parser.add_argument("--holding-days", type=int, default=1)
    parser.add_argument("--dist-window", type=int, default=28)
    parser.add_argument("--large-quantile", type=float, default=0.90)
    parser.add_argument("--kurtosis-mode", choices=["excess", "raw"], default="excess")
    parser.add_argument("--min-names", type=int, default=10)
    parser.add_argument("--symbols", default="", help="Comma-separated override")
    parser.add_argument("--data-dir", default="data/quandora")
    parser.add_argument("--output-prefix", default="results/quandora_factor")
    parser.add_argument("--save-plots", action="store_true")
    return parser.parse_args()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    return value


def _period_summary(
    returns: pd.Series,
    turnover: pd.Series,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> Dict[str, float]:
    r = returns if start is None else returns.loc[start:]
    if end is not None:
        r = r.loc[:end]
    t = turnover.reindex(r.index)
    return performance_summary(r, t)


def _variant_table(
    panels,
    membership: pd.DataFrame,
    close: pd.DataFrame,
    returns_panel: pd.DataFrame,
    config: BacktestConfig,
    periods: Dict[str, tuple[pd.Timestamp, pd.Timestamp]],
) -> tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    variants = {
        "P": panels.participation,
        "T": panels.tail_stability,
        "L (inverted)": -panels.crowding,
        "P+T": np.tanh(10.0 * panels.participation) + panels.tail_stability,
        "P+L": np.tanh(10.0 * panels.participation) - np.tanh(10.0 * panels.crowding),
        "T+L": panels.tail_stability - np.tanh(10.0 * panels.crowding),
        "Full Alpha": panels.alpha,
    }
    rows = []
    forward_7 = forward_returns(close, 7)
    for name, signal in variants.items():
        weights = target_weights(
            signal,
            membership,
            close,
            quantile=config.quantile,
            gross_exposure=config.gross_exposure,
            min_names=config.min_names,
        )
        weights = apply_holding_period(weights, config.holding_days)
        results = portfolio_returns(weights, returns_panel, cost_per_side=config.cost_per_side)
        ic = rank_ic(signal, forward_7, membership)
        for period_name, (period_start, period_end) in periods.items():
            summary = performance_summary(
                results["net"].loc[period_start:period_end],
                results["turnover"].loc[period_start:period_end],
            )
            ic_stats = ic_summary(ic.loc[period_start:period_end], 7)
            rows.append(
                {
                    "variant": name,
                    "period": period_name,
                    "ic_7d": ic_stats["mean"],
                    "icir_7d": ic_stats["icir"],
                    "ic_win_rate_7d": ic_stats["win_rate"],
                    "sharpe": summary.get("sharpe", float("nan")),
                    "cagr_pct": summary.get("cagr_pct", float("nan")),
                    "max_drawdown_pct": summary.get("max_drawdown_pct", float("nan")),
                    "annual_turnover": summary.get("annual_turnover", float("nan")),
                }
            )
    return pd.DataFrame(rows), variants


def _plot_equity(results: pd.DataFrame, output_prefix: Path, title: str) -> Optional[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Matplotlib unavailable; skipping plots: %s", exc)
        return None
    fig, axes = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    axes[0].plot(results.index, results["gross_equity"], label="Gross", linewidth=1.2)
    axes[0].plot(results.index, results["net_equity"], label="Net (cost)", linewidth=1.2)
    axes[0].set_title(title)
    axes[0].set_ylabel("Equity (start = 1)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    drawdown = results["net_equity"] / results["net_equity"].cummax() - 1.0
    axes[1].fill_between(results.index, drawdown * 100.0, 0.0, color="tab:red", alpha=0.35)
    axes[1].set_ylabel("Net drawdown (%)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path = output_prefix.with_name(output_prefix.name + "_equity.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _plot_ic(ic: pd.Series, output_prefix: Path) -> Optional[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Matplotlib unavailable; skipping IC plot: %s", exc)
        return None
    rolling = ic.rolling(60, min_periods=20).mean()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(ic.index, ic, color="tab:gray", alpha=0.3, linewidth=0.6, label="Daily Rank IC (7D)")
    ax.plot(rolling.index, rolling, color="tab:blue", linewidth=1.5, label="60D rolling mean")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("Quandora factor Rank IC (7-day forward)")
    ax.set_ylabel("Rank IC")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_prefix.with_name(output_prefix.name + "_ic.png")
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
        else list(INITIAL_CANDIDATE_SYMBOLS)
    )
    frames = load_hourly_panel(symbols, args.data_dir)
    if not frames:
        raise SystemExit("No kline data found; run scripts/fetch_quandora_data.py first")
    LOGGER.info("Loaded %d symbols with hourly data", len(frames))
    panel_config = FactorConfig(
        dist_window=args.dist_window,
        large_order_quantile=args.large_quantile,
        kurtosis_mode=args.kurtosis_mode,
    )
    panels = compute_factor_panels(frames, panel_config)
    del frames
    LOGGER.info(
        "Computed factor panels: %s -> %s", panels.close.index.min(), panels.close.index.max()
    )

    start = pd.Timestamp(args.start_date, tz="UTC")
    end = pd.Timestamp(args.end_date, tz="UTC")
    adv = rolling_adv(panels.quote_volume, window=30, min_periods=20)
    membership = select_universe(
        adv,
        panels.close,
        size=args.universe_size,
        refresh_days=args.universe_refresh_days,
        min_names=args.min_names,
    )

    close = panels.close.loc[start:end]
    membership = membership.loc[start:end]
    signal = panels.alpha.loc[start:end]
    returns_panel = asset_returns(panels.close).loc[start:end]

    backtest_config = BacktestConfig(
        universe_size=args.universe_size,
        universe_refresh_days=args.universe_refresh_days,
        quantile=args.quantile,
        gross_exposure=args.gross_exposure,
        cost_per_side=args.cost_bps / 10_000.0,
        holding_days=args.holding_days,
        min_names=args.min_names,
    )
    weights = target_weights(
        signal,
        membership,
        close,
        quantile=args.quantile,
        gross_exposure=args.gross_exposure,
        min_names=args.min_names,
    )
    weights = apply_holding_period(weights, args.holding_days)
    results = portfolio_returns(weights, returns_panel, cost_per_side=backtest_config.cost_per_side)
    results_zero_cost = portfolio_returns(weights, returns_panel, cost_per_side=0.0)
    results_2x_cost = portfolio_returns(
        weights, returns_panel, cost_per_side=backtest_config.cost_per_side * 2.0
    )

    eligible = membership & signal.notna() & close.notna()
    eligible_count = eligible.sum(axis=1)
    eval_periods = {
        "2022-2023": (pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2023-12-31", tz="UTC")),
        "2022-2024": (pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2024-12-31", tz="UTC")),
        "2022-2026_nov": (
            pd.Timestamp("2022-01-01", tz="UTC"),
            pd.Timestamp("2026-11-30", tz="UTC"),
        ),
        "2024-2026_nov": (
            pd.Timestamp("2024-01-01", tz="UTC"),
            pd.Timestamp("2026-11-30", tz="UTC"),
        ),
        "2025-2026_nov": (
            pd.Timestamp("2025-01-01", tz="UTC"),
            pd.Timestamp("2026-11-30", tz="UTC"),
        ),
    }
    costs = {
        "gross_0bps": results_zero_cost,
        "net_7bps": results,
        "net_14bps": results_2x_cost,
    }
    performance: Dict[str, Dict[str, Any]] = {}
    for period_name, (period_start, period_end) in eval_periods.items():
        performance[period_name] = {}
        for cost_name, frame in costs.items():
            performance[period_name][cost_name] = _period_summary(
                frame["net"], frame["turnover"], period_start, period_end
            )

    ic_7 = rank_ic(signal, forward_returns(close, 7), membership, min_names=args.min_names)
    ic_decay = pd.DataFrame(
        [
            {"horizon_days": horizon, **ic_summary(ic, horizon)}
            for horizon in (1, 3, 7, 14, 30)
            for ic in [
                rank_ic(
                    signal, forward_returns(close, horizon), membership, min_names=args.min_names
                )
            ]
        ]
    )

    for period_name, (period_start, period_end) in eval_periods.items():
        performance[period_name]["ic_7d"] = ic_summary(ic_7.loc[period_start:period_end], 7)

    yearly = yearly_summary(results["net"].loc["2022-01-01":"2026-11-30"])
    # Add IC by calendar year.
    ic_by_year = ic_7.groupby(ic_7.index.year).mean().rename("ic_mean")
    if not yearly.empty:
        yearly["ic_mean_7d"] = yearly["year"].map(ic_by_year).astype(float)

    variant_table, _ = _variant_table(
        _SlicePanels(panels, start, end),
        membership,
        close,
        returns_panel,
        backtest_config,
        eval_periods,
    )

    momentum_window = 30
    momentum = close / close.shift(momentum_window) - 1.0
    momentum_ic = rank_ic(momentum, forward_returns(close, 7), membership, min_names=args.min_names)
    momentum_corr = cross_sectional_rank_correlation(
        signal, momentum, membership, min_names=args.min_names
    )
    residual = residualize_cross_section(signal, momentum, membership, min_names=args.min_names)
    residual_ic = rank_ic(residual, forward_returns(close, 7), membership, min_names=args.min_names)

    rank_autocorr = cross_sectional_rank_correlation(
        signal, signal.shift(1), membership, min_names=args.min_names
    )
    time_series_autocorr = signal.apply(lambda series: series.dropna().autocorr(1)).mean()

    holding_sensitivity = []
    base_weights = target_weights(
        signal,
        membership,
        close,
        quantile=args.quantile,
        gross_exposure=args.gross_exposure,
        min_names=args.min_names,
    )
    for hold in (1, 3, 7):
        held = apply_holding_period(base_weights, hold)
        frame = portfolio_returns(held, returns_panel, cost_per_side=backtest_config.cost_per_side)
        for period_name, (period_start, period_end) in eval_periods.items():
            summary = performance_summary(
                frame["net"].loc[period_start:period_end],
                frame["turnover"].loc[period_start:period_end],
            )
            holding_sensitivity.append({"holding_days": hold, "period": period_name, **summary})

    summary = {
        "config": {
            **backtest_config.__dict__,
            "factor": panel_config.__dict__,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "symbols_requested": len(symbols),
            "symbols_loaded": int(panels.close.shape[1]),
            "data_start": panels.close.index.min().isoformat(),
            "data_end": panels.close.index.max().isoformat(),
            "universe_daily_avg": float(eligible_count.loc[start:end].mean()),
            "universe_daily_min": int(eligible_count.loc[start:end].min()),
            "universe_daily_max": int(eligible_count.loc[start:end].max()),
        },
        "performance": performance,
        "ic_7d": ic_summary(ic_7, 7),
        "ic_decay": ic_decay.to_dict(orient="records"),
        "overlapping_horizon_7d": {
            "2022-2023": overlapping_horizon_sharpe(
                results["net"].loc["2022-01-01":"2023-12-31"], horizon=7
            ),
            "2022-2026_nov": overlapping_horizon_sharpe(
                results["net"].loc["2022-01-01":"2026-11-30"], horizon=7
            ),
        },
        "yearly": yearly.to_dict(orient="records"),
        "ablations": variant_table.to_dict(orient="records"),
        "holding_sensitivity": holding_sensitivity,
        "momentum_diagnostics": {
            "momentum_window": momentum_window,
            "momentum_ic_7d": ic_summary(momentum_ic, 7),
            "alpha_momentum_rank_corr": float(momentum_corr.mean()),
            "alpha_residual_ic_7d": ic_summary(residual_ic, 7),
        },
        "autocorrelation": {
            "cross_sectional_rank_autocorr_1d": float(rank_autocorr.mean()),
            "mean_symbol_time_series_autocorr_1d": float(time_series_autocorr),
        },
        "notes": [
            "Large-order crowding is proxied from hourly bars above the same-day 90th percentile quote volume.",
            "Returns are close-to-close with one-day signal lag; funding is not included.",
            "IC uses overlapping forward returns; t_stat_nw applies a Newey-West lag of horizon-1.",
        ],
    }

    output_prefix.with_suffix(".json").write_text(
        json.dumps(_json_safe(summary), indent=2), encoding="utf-8"
    )
    daily = results.copy()
    daily["ic_7d"] = ic_7.reindex(daily.index)
    daily.index.name = "date"
    daily.to_csv(output_prefix.with_name(output_prefix.name + "_daily.csv"))
    ic_decay.to_csv(output_prefix.with_name(output_prefix.name + "_ic_decay.csv"), index=False)
    variant_table.to_csv(
        output_prefix.with_name(output_prefix.name + "_ablations.csv"), index=False
    )
    yearly.to_csv(output_prefix.with_name(output_prefix.name + "_yearly.csv"), index=False)
    pd.DataFrame(holding_sensitivity).to_csv(
        output_prefix.with_name(output_prefix.name + "_holding.csv"), index=False
    )

    if args.save_plots:
        _plot_equity(
            pd.DataFrame(
                {
                    "gross_equity": results_zero_cost["equity"],
                    "net_equity": results["equity"],
                }
            ),
            output_prefix,
            "Quandora factor long-short equity (universe %, costs 7 bps/side)",
        )
        _plot_ic(ic_7, output_prefix)

    # Console summary.
    print("\n=== Quandora factor backtest ===")
    print(
        f"Data: {panels.close.index.min().date()} -> {panels.close.index.max().date()}, "
        f"loaded symbols={panels.close.shape[1]}"
    )
    print(
        f"Daily universe eligible names: avg={eligible_count.loc[start:end].mean():.1f}, "
        f"min={int(eligible_count.loc[start:end].min())}, max={int(eligible_count.loc[start:end].max())}"
    )
    print("\nIC (7-day forward):")
    print(json.dumps(_json_safe(summary["ic_7d"]), indent=2))
    print("\nIC decay:")
    print(ic_decay.round(4).to_string(index=False))
    print("\nPerformance:")
    print(json.dumps(_json_safe(performance), indent=2))
    print("\nAblations:")
    print(variant_table.round(4).to_string(index=False))
    print("\nYearly (net 7 bps):")
    print(yearly.round(4).to_string(index=False))
    print("\nMomentum diagnostics:")
    print(json.dumps(_json_safe(summary["momentum_diagnostics"]), indent=2))
    print("\nAutocorrelation:")
    print(json.dumps(_json_safe(summary["autocorrelation"]), indent=2))
    return 0


class _SlicePanels:
    """View of FactorPanels restricted to an evaluation date range."""

    def __init__(self, panels, start, end):
        self._panels = panels
        self._start = start
        self._end = end

    def _get(self, name):
        return getattr(self._panels, name).loc[self._start : self._end]

    @property
    def alpha(self):
        return self._get("alpha")

    @property
    def participation(self):
        return self._get("participation")

    @property
    def tail_stability(self):
        return self._get("tail_stability")

    @property
    def crowding(self):
        return self._get("crowding")


if __name__ == "__main__":
    raise SystemExit(main())
