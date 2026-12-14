#!/usr/bin/env python3
"""Order-flow / microstructure HF strategy research CLI.

Runs honest train/validation/test evaluation of bar-level order-flow signals
(taker-buy imbalance, volume/trade shocks, absorption/exhaustion) and the
VWAP-deviation oversold event sleeve on enriched Binance perpetual klines.

Protocol
--------
* Features and candidate grids are fixed in ``src/hf/orderflow.py``.
* Rolling walk-forward: expanding train, 6-month validation, 4-month test
  (1h/4h) or 6-month validation, 3-month test (15m/5m); candidates are selected
  on validation only and stitched into an out-of-sample series.
* Frozen selection: a single candidate is selected on a train window that ends
  before the out-of-sample test start, then held fixed for the whole test
  period (the deployable "sleeve" configuration).
* Cost base case: taker fee 0.05% + slippage 0.02% per side, historical funding
  from ``funding_<SYM>_3650d.csv``. A 2x cost stress is applied to every
  candidate. Cost stress multiples 0x-3x are reported for the selected sleeve.
* All final metrics come from the shared ``hf.backtest.run_portfolio`` and
  ``period_metrics``; no test-window metric is used for selection.

Artifacts
---------
``results/hf_orderflow_<interval>_*`` (CSV/JSON/PNG) and, for the chosen best
sleeve, ``results/hf_orderflow_best_oos_returns.csv``,
``results/hf_orderflow_best_oos_equity.csv`` and
``results/hf_orderflow_best_config.json`` for downstream portfolio blending.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.backtest import CostConfig, period_metrics, run_portfolio  # noqa: E402
from hf.orderflow import (  # noqa: E402
    INTERVAL_MINUTES,
    OrderflowFeatures,
    _gross_sharpe,
    candidate_signal,
    cost_breakeven,
    cost_stress_table,
    default_candidates,
    edge_stats,
    event_concentration,
    load_funding_for_features,
    load_orderflow_features,
    long_short_attribution,
    make_walk_forward_folds,
    period_table,
    run_walk_forward,
    spell_table,
    symbol_attribution,
    trade_activity,
    weights_from_signal,
)

LOGGER = logging.getLogger("hf.orderflow.cli")

BASE_COST = CostConfig(fee_rate=0.0005, slippage=0.0002)
STRESS_COST = CostConfig(fee_rate=0.0010, slippage=0.0004)
COST_MULTIPLES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)

INTERVAL_SETTINGS: dict[str, dict] = {
    "1h": {
        "initial_train_months": 18,
        "val_months": 6,
        "test_months": 4,
        "step_months": 4,
        "min_test_fraction": 0.5,
        "selection": {
            "min_entries": 10,
            "min_trades_per_day": 0.5,
            "min_avg_gross": 0.0,
            "max_median_hold_hours": 12.0,
        },
        "frozen_min_entries": 30,
        "recent_train_end": "2024-12-14",
    },
    "4h": {
        "initial_train_months": 18,
        "val_months": 6,
        "test_months": 4,
        "step_months": 4,
        "min_test_fraction": 0.5,
        "selection": {
            "min_entries": 8,
            "min_trades_per_day": 0.25,
            "min_avg_gross": 0.0,
            "max_median_hold_hours": 12.0,
        },
        "frozen_min_entries": 12,
    },
    "15m": {
        "initial_train_months": 3,
        "val_months": 6,
        "test_months": 3,
        "step_months": 3,
        "min_test_fraction": 0.5,
        "selection": {
            "min_entries": 12,
            "min_trades_per_day": 0.5,
            "min_avg_gross": 0.0,
            "max_median_hold_hours": 12.0,
        },
        "frozen_min_entries": 30,
    },
    "5m": {
        "initial_train_months": 3,
        "val_months": 6,
        "test_months": 3,
        "step_months": 3,
        "min_test_fraction": 0.5,
        "selection": {
            "min_entries": 12,
            "min_trades_per_day": 0.5,
            "min_avg_gross": 0.0,
            "max_median_hold_hours": 12.0,
        },
        "frozen_min_entries": 30,
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--intervals",
        default="1h,15m,5m,4h",
        help="Comma-separated intervals to evaluate (default: 1h,15m,5m,4h)",
    )
    parser.add_argument("--output-prefix", default="hf_orderflow", help="Artifact filename prefix")
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument(
        "--skip-wide", action="store_true", help="Skip the unrestricted wide-pool walk-forward"
    )
    parser.add_argument(
        "--skip-sensitivity", action="store_true", help="Skip in-sample sensitivity tables"
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG plots")
    return parser.parse_args()


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_default(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_default(v) for v in value]
    return value


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(_json_default(payload), indent=2, sort_keys=False))


def first_index_with_symbols(features: OrderflowFeatures, min_symbols: int) -> pd.Timestamp:
    nvalid = features.close.notna().sum(axis=1)
    eligible = nvalid[nvalid >= min_symbols]
    if eligible.empty:
        return features.index.min()
    return eligible.index.min()


def primary_pool(candidates: list) -> list:
    """Pre-registered long-only VWAP dip pool used for the primary sleeve."""
    dip = [c for c in candidates if c.family == "vwap_dip"]
    return dip if dip else candidates


def window_index(
    index: pd.DatetimeIndex, start: str | pd.Timestamp, end: str | pd.Timestamp
) -> pd.DatetimeIndex:
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    s = s.tz_localize("UTC") if s.tzinfo is None else s
    e = e.tz_localize("UTC") if e.tzinfo is None else e
    return index[(index >= s) & (index <= e)]


def evaluate_candidates_window(
    features: OrderflowFeatures,
    candidates: list,
    closes: pd.DataFrame,
    funding: pd.DataFrame,
    cost: CostConfig,
    index: pd.DatetimeIndex,
    signals: dict | None = None,
    cost_2x: CostConfig | None = None,
) -> pd.DataFrame:
    """Evaluate every candidate on one window using the shared backtester."""
    bar_minutes = float(INTERVAL_MINUTES[features.interval])
    rows: list[dict] = []
    for cand in candidates:
        sig = signals.get(cand.name) if signals is not None else candidate_signal(features, cand)
        w = weights_from_signal(features, cand, sig, index)
        res = run_portfolio(
            closes.loc[index], w, funding=funding.loc[index], cost=cost, name=f"{cand.name}-train"
        )
        act = trade_activity(w, bar_minutes)
        e = edge_stats(res)
        row = {
            "candidate": cand.name,
            "kind": cand.kind,
            "family": cand.family,
            "sharpe": res.metrics.get("sharpe", np.nan),
            "gross_sharpe": _gross_sharpe(res),
            "cagr_pct": res.metrics.get("cagr_pct", np.nan),
            "annual_vol_pct": res.metrics.get("annual_vol_pct", np.nan),
            "max_drawdown_pct": res.metrics.get("max_drawdown_pct", np.nan),
            "avg_gross": res.metrics.get("avg_gross", np.nan),
            "turnover_annual": res.metrics.get("turnover_annual", np.nan),
            "cost_drag_pct_annual": res.metrics.get("cost_drag_pct_annual", np.nan),
            "funding_drag_pct_annual": res.metrics.get("funding_drag_pct_annual", np.nan),
            "entries": act["entries"],
            "trades_per_day": act["entries_per_day"],
            "median_hold_hours": act["median_hold_hours"],
            "avg_hold_hours": act["avg_hold_hours"],
            "pct_bars_in_market": act["pct_bars_in_market"],
            "breakeven_per_side_bps": e["breakeven_per_side_bps"],
            "breakeven_fee_bps": e["breakeven_fee_bps"],
            "gross_edge_bps_per_rt": e["gross_edge_bps_per_rt"],
        }
        if cost_2x is not None:
            res2 = run_portfolio(
                closes.loc[index],
                w,
                funding=funding.loc[index],
                cost=cost_2x,
                name=f"{cand.name}-train-2x",
            )
            row["sharpe_2x"] = res2.metrics.get("sharpe", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def select_candidate(
    table: pd.DataFrame,
    min_entries: int,
    min_trades_per_day: float,
    max_median_hold_hours: float = 12.0,
) -> pd.Series:
    """Select the highest train/validation net Sharpe candidate passing gates."""
    finite = table[np.isfinite(table["sharpe"])]
    eligible = finite[
        (finite["entries"] >= min_entries)
        & (finite["trades_per_day"] >= min_trades_per_day)
        & (finite["median_hold_hours"] <= max_median_hold_hours)
        & (finite["avg_gross"] > 0.0)
    ]
    pool = eligible if len(eligible) else finite
    if pool.empty:
        return table.iloc[0]
    return pool.sort_values("sharpe", ascending=False).iloc[0]


def artifact_paths(results_dir: Path, prefix: str, interval: str) -> dict:
    base = results_dir / f"{prefix}_{interval}"
    return {
        "base": base,
        "selection": Path(f"{base}_selection.csv"),
        "folds": Path(f"{base}_folds.csv"),
        "fixed_oos": Path(f"{base}_fixed_oos.csv"),
        "frozen_selection": Path(f"{base}_frozen_selection.csv"),
        "frozen_trades": Path(f"{base}_frozen_trades.csv"),
        "frozen_symbols": Path(f"{base}_frozen_symbols.csv"),
        "frozen_yearly": Path(f"{base}_frozen_yearly.csv"),
        "cost_stress": Path(f"{base}_cost_stress.csv"),
        "returns": Path(f"{base}_frozen_returns.csv"),
        "equity": Path(f"{base}_frozen_equity.csv"),
        "rolling_returns": Path(f"{base}_walkforward_returns.csv"),
        "rolling_equity": Path(f"{base}_walkforward_equity.csv"),
        "wide_folds": Path(f"{base}_wide_folds.csv"),
        "sensitivity": Path(f"{base}_sensitivity_insample.csv"),
        "risk_controls": Path(f"{base}_risk_controls_insample.csv"),
        "config": Path(f"{base}_config.json"),
        "plot": Path(f"{base}_equity.png"),
    }


def run_interval(
    interval: str,
    args: argparse.Namespace,
    results_dir: Path,
    prefix: str,
) -> dict:
    settings = INTERVAL_SETTINGS[interval]
    paths = artifact_paths(results_dir, prefix, interval)
    t0 = time.time()
    LOGGER.info("=== %s: loading features ===", interval)
    features, _ = load_orderflow_features(interval)
    funding = load_funding_for_features(features)
    bar_minutes = float(INTERVAL_MINUTES[interval])
    candidates = default_candidates(interval)
    dip_pool = primary_pool(candidates)
    LOGGER.info(
        "%s: %d symbols, %d bars, %d candidates (%d in dip pool), loaded in %.1fs",
        interval,
        len(features.symbols),
        len(features.index),
        len(candidates),
        len(dip_pool),
        time.time() - t0,
    )

    min_symbols = 12 if interval in ("1h", "4h") else 10
    anchor = first_index_with_symbols(features, min_symbols)
    folds = make_walk_forward_folds(
        features.index,
        initial_train_months=settings["initial_train_months"],
        val_months=settings["val_months"],
        test_months=settings["test_months"],
        step_months=settings["step_months"],
        start=anchor,
        min_test_fraction=settings["min_test_fraction"],
    )
    LOGGER.info("%s: anchor %s, %d walk-forward folds", interval, anchor, len(folds))
    fold_ranges = [
        {
            "fold": f.fold,
            "train_start": f.train_start,
            "train_end": f.train_end,
            "val_start": f.val_start,
            "val_end": f.val_end,
            "test_start": f.test_start,
            "test_end": f.test_end,
        }
        for f in folds
    ]

    # --- 1. Rolling walk-forward, pre-registered long-only dip pool --------
    LOGGER.info("%s: rolling walk-forward (dip pool) ...", interval)
    dip_out = run_walk_forward(
        features,
        dip_pool,
        features.close,
        funding,
        folds,
        BASE_COST,
        selection=settings["selection"],
        stress_cost=STRESS_COST,
        verbose=False,
    )
    dip_out["selection"].to_csv(paths["selection"], index=False)
    dip_out["chosen"].to_csv(paths["folds"], index=False)

    # --- 2. Unrestricted wide-pool walk-forward (family robustness) --------
    wide_out = None
    if not args.skip_wide:
        LOGGER.info("%s: rolling walk-forward (wide pool) ...", interval)
        wide_out = run_walk_forward(
            features,
            candidates,
            features.close,
            funding,
            folds,
            BASE_COST,
            selection=settings["selection"],
            stress_cost=STRESS_COST,
            verbose=False,
        )
        wide_out["chosen"].to_csv(paths["wide_folds"], index=False)
        wide_out["selection"].to_csv(
            results_dir / f"{prefix}_{interval}_wide_selection.csv", index=False
        )
    fixed_source = wide_out if wide_out is not None else dip_out
    fixed_source["fixed_oos"].to_csv(paths["fixed_oos"], index=False)

    # --- 3. Frozen selection: select on train only, freeze for OOS ----------
    first_test_start = folds[0].test_start if folds else anchor
    train_idx = window_index(features.index, anchor, first_test_start - pd.Timedelta(minutes=1))
    # Use the whole pre-test period (train+validation history) for the frozen
    # selection. Signals are precomputed on full history (causal).
    LOGGER.info("%s: frozen selection on train %s..%s", interval, train_idx.min(), train_idx.max())
    signals = {c.name: candidate_signal(features, c) for c in dip_pool}
    frozen_table = evaluate_candidates_window(
        features,
        dip_pool,
        features.close,
        funding,
        BASE_COST,
        train_idx,
        signals=signals,
        cost_2x=STRESS_COST,
    )
    frozen_table["train_start"] = train_idx.min()
    frozen_table["train_end"] = train_idx.max()
    frozen_table["selected"] = False
    chosen_row = select_candidate(
        frozen_table,
        min_entries=int(settings["frozen_min_entries"]),
        min_trades_per_day=float(settings["selection"]["min_trades_per_day"]),
        max_median_hold_hours=float(settings["selection"]["max_median_hold_hours"]),
    )
    frozen_table.loc[frozen_table["candidate"] == chosen_row["candidate"], "selected"] = True
    frozen_table.to_csv(paths["frozen_selection"], index=False)
    frozen_cand = next(c for c in dip_pool if c.name == chosen_row["candidate"])
    LOGGER.info(
        "%s: frozen candidate %s (train sharpe %.2f, entries/day %.2f)",
        interval,
        frozen_cand.name,
        chosen_row["sharpe"],
        chosen_row["trades_per_day"],
    )

    # Evaluate the frozen candidate on the post-train OOS period.
    oos_idx = window_index(features.index, first_test_start, features.index.max())
    frozen_w = weights_from_signal(features, frozen_cand, signals[frozen_cand.name], oos_idx)
    frozen_res = run_portfolio(
        features.close.loc[oos_idx],
        frozen_w,
        funding=funding.loc[oos_idx],
        cost=BASE_COST,
        name=f"{prefix}-{interval}-frozen-oos",
    )
    frozen_res_2x = run_portfolio(
        features.close.loc[oos_idx],
        frozen_w,
        funding=funding.loc[oos_idx],
        cost=STRESS_COST,
        name=f"{prefix}-{interval}-frozen-oos-2x",
    )
    frozen_act = trade_activity(frozen_w, bar_minutes)
    frozen_edge = edge_stats(frozen_res)
    frozen_trades = spell_table(frozen_w, features.close.loc[oos_idx], bar_minutes)
    if not frozen_trades.empty:
        crash_series = (
            features["mkt_ret_crash"].iloc[:, 0].reindex(frozen_trades["entry_time"]).to_numpy()
        )
        frozen_trades.insert(1, "mkt_ret_crash_pct", crash_series * 100.0)
    frozen_symbols = symbol_attribution(frozen_res)
    frozen_yearly = period_table(frozen_res, oos_idx, "year")
    stress = cost_stress_table(
        features.close,
        frozen_w,
        funding,
        BASE_COST,
        multiples=COST_MULTIPLES,
        index=oos_idx,
    )
    concentration = event_concentration(frozen_trades)
    attribution = long_short_attribution(frozen_res)
    last2y_start = features.index.max() - pd.Timedelta(days=730)
    last2y = period_metrics(frozen_res, last2y_start, features.index.max())
    last2y_2x = period_metrics(frozen_res_2x, last2y_start, features.index.max())
    last1y = period_metrics(
        frozen_res, features.index.max() - pd.Timedelta(days=365), features.index.max()
    )
    frozen_trades.to_csv(paths["frozen_trades"], index=False)
    frozen_symbols.to_csv(paths["frozen_symbols"], index=False)
    frozen_yearly.to_csv(paths["frozen_yearly"], index=False)
    stress.to_csv(paths["cost_stress"], index=False)

    # Return and equity series for downstream blending.
    oos_returns = pd.DataFrame(
        {
            "timestamp": oos_idx,
            "return": frozen_res.returns.loc[oos_idx].to_numpy(),
            "gross_return": frozen_res.gross_returns.loc[oos_idx].to_numpy(),
            "cost": frozen_res.costs.loc[oos_idx].to_numpy(),
            "funding_cost": frozen_res.funding_cost.loc[oos_idx].to_numpy(),
            "equity": frozen_res.equity.loc[oos_idx].to_numpy(),
            "return_2x": frozen_res_2x.returns.loc[oos_idx].to_numpy(),
            "equity_2x": frozen_res_2x.equity.loc[oos_idx].to_numpy(),
        }
    )
    oos_returns.to_csv(paths["returns"], index=False)
    oos_returns[["timestamp", "equity"]].to_csv(paths["equity"], index=False)

    # Rolling stitched OOS series.
    rolling_weights = dip_out["stitched_weights"]
    roll_oos = dip_out["oos"]
    roll_stress = dip_out["oos_stress"]
    roll_ret = pd.DataFrame(
        {
            "timestamp": features.index,
            "weight_equity": roll_oos.equity.to_numpy(),
            "weight_return": roll_oos.returns.to_numpy(),
            "weight_source": dip_out["stitched_source"].astype(str).to_numpy(),
        }
    )
    roll_ret.to_csv(paths["rolling_returns"], index=False)
    roll_ret[["timestamp", "weight_equity"]].rename(columns={"weight_equity": "equity"}).to_csv(
        paths["rolling_equity"], index=False
    )

    # --- 4. Recent-train frozen selection (last 2y OOS) where possible -------
    recent_result = None
    recent_train_end = settings.get("recent_train_end")
    if recent_train_end is not None:
        recent_end_ts = pd.Timestamp(recent_train_end, tz="UTC")
        if anchor < recent_end_ts - pd.Timedelta(days=180):
            LOGGER.info(
                "%s: recent frozen selection (train ends %s) ...", interval, recent_train_end
            )
            r_train_idx = window_index(
                features.index, anchor, recent_end_ts - pd.Timedelta(minutes=1)
            )
            r_test_idx = window_index(features.index, recent_end_ts, features.index.max())
            r_table = evaluate_candidates_window(
                features, dip_pool, features.close, funding, BASE_COST, r_train_idx, signals=signals
            )
            r_chosen = select_candidate(
                r_table,
                min_entries=int(settings["frozen_min_entries"]),
                min_trades_per_day=float(settings["selection"]["min_trades_per_day"]),
                max_median_hold_hours=float(settings["selection"]["max_median_hold_hours"]),
            )
            r_cand = next(c for c in dip_pool if c.name == r_chosen["candidate"])
            r_w = weights_from_signal(features, r_cand, signals[r_cand.name], r_test_idx)
            r_res = run_portfolio(
                features.close.loc[r_test_idx],
                r_w,
                funding=funding.loc[r_test_idx],
                cost=BASE_COST,
                name=f"{prefix}-{interval}-recent-oos",
            )
            r_res_2x = run_portfolio(
                features.close.loc[r_test_idx],
                r_w,
                funding=funding.loc[r_test_idx],
                cost=STRESS_COST,
                name=f"{prefix}-{interval}-recent-oos-2x",
            )
            r_act = trade_activity(r_w, bar_minutes)
            r_yearly = period_table(r_res, r_test_idx, "year")
            r_table["selected"] = r_table["candidate"] == r_chosen["candidate"]
            r_table.to_csv(
                results_dir / f"{prefix}_{interval}_recent_frozen_selection.csv", index=False
            )
            r_yearly.to_csv(
                results_dir / f"{prefix}_{interval}_recent_frozen_yearly.csv", index=False
            )
            recent_result = {
                "train_start": anchor,
                "train_end": recent_end_ts,
                "test_start": r_test_idx.min(),
                "test_end": r_test_idx.max(),
                "selected": r_cand.name,
                "selected_params": r_cand.params,
                "train_sharpe": float(r_chosen["sharpe"]),
                "test_metrics_1x": r_res.metrics,
                "test_metrics_2x": r_res_2x.metrics,
                "activity": r_act,
                "edge": edge_stats(r_res),
                "long_short_attribution": long_short_attribution(r_res),
                "yearly": r_yearly.to_dict(orient="records"),
            }

    # --- 5. In-sample sensitivity / risk-control tables for 1h --------------
    sensitivity_path = None
    risk_path = None
    if interval == "1h" and not args.skip_sensitivity:
        LOGGER.info("1h: in-sample sensitivity grid ...")
        sens_rows = []
        sens_hours = (2, 4, 8)
        sens_thr = (0.03, 0.04, 0.05)
        sens_hold = (2, 4, 8)
        sens_mkt = (None, 0.03, 0.035)
        for hours in sens_hours:
            for thr in sens_thr:
                for hold in sens_hold:
                    for mkt in sens_mkt:
                        params = {
                            "vwap_hours": hours,
                            "vwap_thr": thr,
                            "hold_bars": hold,
                            "side": "dip",
                            "max_weight": 0.2,
                            "gross_cap": 1.0,
                        }
                        if mkt is not None:
                            params["mkt_skip"] = mkt
                        cand = type(frozen_cand)(
                            name=f"sens_h{hours}_{thr:.2f}_{hold}_{mkt}",
                            kind="vwap",
                            family="vwap_dip",
                            params=params,
                        )
                        sig = None
                        w = weights_from_signal(features, cand, sig, features.index)
                        res = run_portfolio(features.close, w, funding=funding, cost=BASE_COST)
                        act = trade_activity(w, bar_minutes)
                        e = edge_stats(res)
                        sens_rows.append(
                            {
                                "vwap_hours": hours,
                                "vwap_thr": thr,
                                "hold_bars": hold,
                                "mkt_skip": mkt,
                                "sharpe": res.metrics.get("sharpe", np.nan),
                                "gross_sharpe": _gross_sharpe(res),
                                "cagr_pct": res.metrics.get("cagr_pct", np.nan),
                                "max_drawdown_pct": res.metrics.get("max_drawdown_pct", np.nan),
                                "avg_gross": res.metrics.get("avg_gross", np.nan),
                                "turnover_annual": res.metrics.get("turnover_annual", np.nan),
                                "entries_per_day": act["entries_per_day"],
                                "median_hold_hours": act["median_hold_hours"],
                                "breakeven_per_side_bps": e["breakeven_per_side_bps"],
                            }
                        )
        sens_df = pd.DataFrame(sens_rows)
        sens_df.to_csv(paths["sensitivity"], index=False)
        sensitivity_path = str(paths["sensitivity"])

        LOGGER.info("1h: in-sample risk-control comparison ...")
        risk_specs = [
            (
                "base_no_crash_filter",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.2,
                },
            ),
            (
                "base_mkt_skip3.5",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.2,
                    "mkt_skip": 0.035,
                },
            ),
            (
                "mkt_skip3.0",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.2,
                    "mkt_skip": 0.03,
                },
            ),
            (
                "btc_skip1pct",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.2,
                    "btc_skip": 0.01,
                },
            ),
            (
                "halve_btc2pct",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.2,
                    "halve_btc": 0.02,
                },
            ),
            (
                "breadth_skip0.8",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.2,
                    "breadth_skip": 0.8,
                },
            ),
            (
                "broad_scale_5_0.5",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.2,
                    "mkt_skip": 0.03,
                    "broad_scale": (5, 0.5),
                },
            ),
            (
                "max_weight_0.1",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.1,
                    "mkt_skip": 0.03,
                },
            ),
            (
                "max_weight_0.3",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.3,
                    "mkt_skip": 0.03,
                },
            ),
            (
                "vol_inv_rv",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.2,
                    "mkt_skip": 0.03,
                    "vol_scale": "inv_rv",
                },
            ),
            (
                "stop_loss_10pct",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.2,
                    "mkt_skip": 0.03,
                    "stop_loss": 0.10,
                },
            ),
            (
                "hedge_btc",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.2,
                    "mkt_skip": 0.03,
                    "hedge": "btc",
                },
            ),
            (
                "trend_btc_sma720",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.03,
                    "hold_bars": 2,
                    "side": "dip",
                    "max_weight": 0.2,
                    "mkt_skip": 0.03,
                    "trend_filter": "btc_slow_pos",
                },
            ),
            (
                "both_tails_long",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.04,
                    "hold_bars": 8,
                    "side": "both",
                    "max_weight": 0.2,
                    "mkt_skip": 0.03,
                },
            ),
            (
                "long_short_tails",
                {
                    "vwap_hours": 4,
                    "vwap_thr": 0.04,
                    "hold_bars": 2,
                    "side": "ls",
                    "max_weight": 0.2,
                },
            ),
        ]
        risk_rows = []
        for name, params in risk_specs:
            cand = type(frozen_cand)(name=name, kind="vwap", family="vwap_dip", params=params)
            w = weights_from_signal(features, cand, None, features.index)
            res = run_portfolio(features.close, w, funding=funding, cost=BASE_COST)
            act = trade_activity(w, bar_minutes)
            e = edge_stats(res)
            risk_rows.append(
                {
                    "variant": name,
                    "sharpe": res.metrics.get("sharpe", np.nan),
                    "gross_sharpe": _gross_sharpe(res),
                    "cagr_pct": res.metrics.get("cagr_pct", np.nan),
                    "max_drawdown_pct": res.metrics.get("max_drawdown_pct", np.nan),
                    "avg_gross": res.metrics.get("avg_gross", np.nan),
                    "turnover_annual": res.metrics.get("turnover_annual", np.nan),
                    "entries_per_day": act["entries_per_day"],
                    "median_hold_hours": act["median_hold_hours"],
                    "breakeven_per_side_bps": e["breakeven_per_side_bps"],
                }
            )
        pd.DataFrame(risk_rows).to_csv(paths["risk_controls"], index=False)
        risk_path = str(paths["risk_controls"])

    # --- 6. Assemble summary -------------------------------------------------
    dip_oos = dip_out["oos"]
    dip_oos_2x = dip_out["oos_stress"]
    dip_act = trade_activity(dip_out["stitched_weights"], bar_minutes)
    dip_last2y = period_metrics(dip_oos, last2y_start, features.index.max())
    dip_last2y_2x = period_metrics(dip_oos_2x, last2y_start, features.index.max())
    dip_yearly = period_table(dip_oos, features.index, "year")
    dip_yearly.to_csv(results_dir / f"{prefix}_{interval}_walkforward_yearly.csv", index=False)

    frozen_summary = {
        "selected": frozen_cand.name,
        "selected_params": frozen_cand.params,
        "train_start": train_idx.min(),
        "train_end": train_idx.max(),
        "train_sharpe": float(chosen_row["sharpe"]),
        "train_entries_per_day": float(chosen_row["trades_per_day"]),
        "oos_start": oos_idx.min(),
        "oos_end": oos_idx.max(),
        "metrics_1x": frozen_res.metrics,
        "gross_sharpe_1x": _gross_sharpe(frozen_res),
        "metrics_2x": frozen_res_2x.metrics,
        "gross_sharpe_2x": _gross_sharpe(frozen_res_2x),
        "activity": frozen_act,
        "edge": frozen_edge,
        "long_short_attribution": attribution,
        "concentration": concentration,
        "last_2y_metrics_1x": last2y,
        "last_2y_metrics_2x": last2y_2x,
        "last_1y_metrics_1x": last1y,
        "worst_days": _worst_days(frozen_res.returns),
    }
    dip_summary = {
        "pool_size": len(dip_pool),
        "n_folds": len(folds),
        "oos_start": dip_oos.equity.index.min(),
        "oos_end": dip_oos.equity.index.max(),
        "metrics_1x": dip_oos.metrics,
        "gross_sharpe_1x": _gross_sharpe(dip_oos),
        "metrics_2x": dip_oos_2x.metrics if dip_oos_2x is not None else None,
        "gross_sharpe_2x": _gross_sharpe(dip_oos_2x) if dip_oos_2x is not None else None,
        "activity": dip_act,
        "edge": edge_stats(dip_oos),
        "long_short_attribution": long_short_attribution(dip_oos),
        "last_2y_metrics_1x": dip_last2y,
        "last_2y_metrics_2x": dip_last2y_2x,
        "yearly": dip_yearly.to_dict(orient="records"),
        "chosen": dip_out["chosen"].to_dict(orient="records"),
    }
    wide_summary = None
    if wide_out is not None:
        wide_oos = wide_out["oos"]
        wide_oos_2x = wide_out["oos_stress"]
        wide_summary = {
            "pool_size": len(candidates),
            "metrics_1x": wide_oos.metrics,
            "gross_sharpe_1x": _gross_sharpe(wide_oos),
            "metrics_2x": wide_oos_2x.metrics if wide_oos_2x is not None else None,
            "activity": trade_activity(wide_out["stitched_weights"], bar_minutes),
            "last_2y_metrics_1x": period_metrics(wide_oos, last2y_start, features.index.max()),
            "chosen": wide_out["chosen"].to_dict(orient="records"),
        }

    config = {
        "name": f"orderflow_{interval}",
        "interval": interval,
        "symbols": features.symbols,
        "bar_minutes": bar_minutes,
        "cost_base": {
            "fee_rate": BASE_COST.fee_rate,
            "slippage": BASE_COST.slippage,
            "per_side_bps": BASE_COST.per_side * 1e4,
        },
        "cost_stress_2x": {
            "fee_rate": STRESS_COST.fee_rate,
            "slippage": STRESS_COST.slippage,
            "per_side_bps": STRESS_COST.per_side * 1e4,
        },
        "selection_protocol": {
            "rolling": "expanding train, validation-only selection, contiguous test windows",
            "frozen": "single candidate selected on pre-test train+validation history, frozen for OOS test",
            "selection_metric": "net Sharpe (base cost + funding) subject to activity gates",
            "selection_gates": settings["selection"],
        },
        "anchor": anchor,
        "walk_forward_folds": fold_ranges,
        "primary_pool": "long-only VWAP dip events (pre-registered)",
        "frozen": frozen_summary,
        "rolling_dip": dip_summary,
        "rolling_wide": wide_summary,
        "recent_train_frozen": recent_result,
        "sensitivity_insample_path": sensitivity_path,
        "risk_controls_insample_path": risk_path,
        "generated_at": pd.Timestamp.utcnow().isoformat(),
    }
    write_json(paths["config"], config)

    if not args.no_plots:
        try:
            _plot_interval(
                paths["plot"],
                interval,
                frozen_res,
                frozen_res_2x,
                rolling_weights,
                features,
                dip_out,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("%s: plot failed: %s", interval, exc)

    LOGGER.info(
        "%s done in %.1fs: frozen OOS Sharpe %.2f (2x %.2f), rolling dip OOS Sharpe %.2f (2x %.2f), wide OOS Sharpe %.2f",
        interval,
        time.time() - t0,
        frozen_res.metrics.get("sharpe", np.nan),
        frozen_res_2x.metrics.get("sharpe", np.nan),
        dip_oos.metrics.get("sharpe", np.nan),
        dip_oos_2x.metrics.get("sharpe", np.nan) if dip_oos_2x is not None else np.nan,
        wide_summary["metrics_1x"].get("sharpe", np.nan) if wide_summary else np.nan,
    )

    return {
        "interval": interval,
        "paths": {k: str(v) for k, v in paths.items()},
        "config": config,
        "frozen_oos_returns": oos_returns,
        "frozen_weights": frozen_w,
        "frozen_res": frozen_res,
        "frozen_res_2x": frozen_res_2x,
        "rolling_returns": roll_ret,
        "frozen_selected_params": frozen_cand.params,
        "frozen_candidate_name": frozen_cand.name,
    }


def _worst_days(returns: pd.Series) -> list[dict]:
    daily = returns.resample("1D").sum().sort_values()
    return [
        {"date": ts.isoformat(), "return_pct": float(v * 100.0)} for ts, v in daily.head(5).items()
    ]


def _plot_interval(
    path, interval, frozen_res, frozen_res_2x, rolling_weights, features, dip_out
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    eq1 = frozen_res.equity / frozen_res.equity.iloc[0]
    eq2 = frozen_res_2x.equity / frozen_res_2x.equity.iloc[0]
    roll_eq = dip_out["oos"].equity
    roll_eq = roll_eq / roll_eq.iloc[0]
    axes[0].plot(eq1.index, eq1.values, label="frozen OOS (1x cost)", lw=1.4, color="#1f77b4")
    axes[0].plot(
        eq2.index, eq2.values, label="frozen OOS (2x cost)", lw=1.2, color="#d62728", ls="--"
    )
    axes[0].plot(
        roll_eq.index,
        roll_eq.values,
        label="rolling WF stitched (1x)",
        lw=1.2,
        color="#2ca02c",
        alpha=0.8,
    )
    axes[0].set_title(f"{interval} order-flow sleeve: OOS equity")
    axes[0].set_ylabel("equity multiple")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    yearly = period_table(frozen_res, frozen_res.equity.index, "year")
    if not yearly.empty:
        axes[1].bar(
            [str(int(y)) for y in yearly["year"]], yearly["sharpe"].fillna(0.0), color="#4c72b0"
        )
        axes[1].axhline(0.0, color="black", lw=0.8)
        axes[1].set_title(f"{interval} frozen OOS: Sharpe by calendar year")
        axes[1].set_ylabel("net Sharpe")
        axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def finalize_best(results: list[dict], results_dir: Path, prefix: str) -> dict:
    """Copy the best frozen-OOS sleeve series/config to the ``_best_*`` names."""
    candidates = [r for r in results if r["interval"] in ("1h", "4h", "15m", "5m")]
    # Prefer 1h among comparable sleeves: the 1h sleeve is the pre-registered
    # primary research horizon and has the longest OOS history.
    primary = next((r for r in candidates if r["interval"] == "1h"), None)
    if primary is None:
        primary = max(
            candidates, key=lambda r: r["config"]["frozen"]["metrics_1x"].get("sharpe", -1e9)
        )
    best = primary
    returns = best["frozen_oos_returns"]
    returns.to_csv(results_dir / f"{prefix}_best_oos_returns.csv", index=False)
    returns[["timestamp", "equity"]].to_csv(
        results_dir / f"{prefix}_best_oos_equity.csv", index=False
    )
    cfg = best["config"]
    best_cfg = {
        "name": f"{prefix}_best",
        "description": "Order-flow VWAP-deviation oversold event sleeve, long-only, with market-crash entry filter.",
        "interval": best["interval"],
        "symbols": cfg["symbols"],
        "bar_minutes": cfg["bar_minutes"],
        "cost_base": cfg["cost_base"],
        "cost_stress_2x": cfg["cost_stress_2x"],
        "selected_params": best["frozen_selected_params"],
        "candidate_name": best["frozen_candidate_name"],
        "selection_train_start": cfg["frozen"]["train_start"],
        "selection_train_end": cfg["frozen"]["train_end"],
        "oos_start": cfg["frozen"]["oos_start"],
        "oos_end": cfg["frozen"]["oos_end"],
        "frozen_oos_1x": {
            "sharpe": cfg["frozen"]["metrics_1x"].get("sharpe"),
            "gross_sharpe": cfg["frozen"]["gross_sharpe_1x"],
            "cagr_pct": cfg["frozen"]["metrics_1x"].get("cagr_pct"),
            "annual_vol_pct": cfg["frozen"]["metrics_1x"].get("annual_vol_pct"),
            "max_drawdown_pct": cfg["frozen"]["metrics_1x"].get("max_drawdown_pct"),
            "turnover_annual": cfg["frozen"]["metrics_1x"].get("turnover_annual"),
            "cost_drag_pct_annual": cfg["frozen"]["metrics_1x"].get("cost_drag_pct_annual"),
            "funding_drag_pct_annual": cfg["frozen"]["metrics_1x"].get("funding_drag_pct_annual"),
        },
        "frozen_oos_2x": {
            "sharpe": cfg["frozen"]["metrics_2x"].get("sharpe"),
            "cagr_pct": cfg["frozen"]["metrics_2x"].get("cagr_pct"),
            "max_drawdown_pct": cfg["frozen"]["metrics_2x"].get("max_drawdown_pct"),
        },
        "activity": cfg["frozen"]["activity"],
        "edge": cfg["frozen"]["edge"],
        "last_2y_1x": cfg["frozen"]["last_2y_metrics_1x"],
        "last_2y_2x": cfg["frozen"]["last_2y_metrics_2x"],
        "rolling_walk_forward": cfg["rolling_dip"],
        "walk_forward_fold_ranges": cfg["walk_forward_folds"],
        "files": {
            "returns": str(results_dir / f"{prefix}_best_oos_returns.csv"),
            "equity": str(results_dir / f"{prefix}_best_oos_equity.csv"),
            "frozen_returns_interval": best["paths"]["returns"],
            "frozen_equity_interval": best["paths"]["equity"],
            "rolling_returns": best["paths"]["rolling_returns"],
            "rolling_equity": best["paths"]["rolling_equity"],
            "config_interval": best["paths"]["config"],
            "summary": str(results_dir / f"{prefix}_summary.md"),
        },
        "notes": [
            "Ensemble/portfolio blending: use hf_orderflow_best_oos_returns.csv with column 'return' (net of taker costs and funding) aligned to UTC timestamps.",
            "The frozen sleeve was selected using only pre-test train+validation data; OOS starts after selection train_end.",
            "Historical funding is included; base cost is taker 0.05% + slippage 0.02% per side.",
        ],
        "generated_at": pd.Timestamp.utcnow().isoformat(),
    }
    write_json(results_dir / f"{prefix}_best_config.json", best_cfg)
    return best_cfg


def write_summary_json(results: list[dict], results_dir: Path, prefix: str, best_cfg: dict) -> None:
    payload = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "best": best_cfg,
        "intervals": [
            {
                "interval": r["interval"],
                "frozen_selected": r["config"]["frozen"]["selected"],
                "frozen_oos_1x": r["config"]["frozen"]["metrics_1x"],
                "frozen_oos_2x": r["config"]["frozen"]["metrics_2x"],
                "rolling_dip_oos_1x": r["config"]["rolling_dip"]["metrics_1x"],
                "rolling_dip_oos_2x": r["config"]["rolling_dip"]["metrics_2x"],
                "rolling_wide_oos_1x": (
                    r["config"]["rolling_wide"]["metrics_1x"]
                    if r["config"]["rolling_wide"]
                    else None
                ),
                "last_2y_frozen_1x": r["config"]["frozen"]["last_2y_metrics_1x"],
                "last_2y_frozen_2x": r["config"]["frozen"]["last_2y_metrics_2x"],
                "activity": r["config"]["frozen"]["activity"],
                "concentration": r["config"]["frozen"]["concentration"],
            }
            for r in results
        ],
    }
    write_json(results_dir / f"{prefix}_summary.json", payload)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    args = parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    intervals = [i.strip() for i in args.intervals.split(",") if i.strip()]
    results: list[dict] = []
    for interval in intervals:
        if interval not in INTERVAL_SETTINGS:
            raise SystemExit(f"Unsupported interval: {interval}")
        results.append(run_interval(interval, args, results_dir, args.output_prefix))
    best_cfg = finalize_best(results, results_dir, args.output_prefix)
    write_summary_json(results, results_dir, args.output_prefix, best_cfg)
    LOGGER.info(
        "All done. Best sleeve: %s (%s), OOS Sharpe %.2f",
        best_cfg["candidate_name"],
        best_cfg["interval"],
        best_cfg["frozen_oos_1x"]["sharpe"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
