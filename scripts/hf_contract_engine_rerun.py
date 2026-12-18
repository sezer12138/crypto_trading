#!/usr/bin/env python3
"""Rerun the default combined HF strategy with the margin-aware contract engine.

The legacy ``run_combined_strategy`` result is computed unchanged and acts as
the baseline.  Its causal walk-forward selections are reused: the contract
rerun does not re-optimize parameters on OOS data.  The same 70/30 sleeve
weights, 1.6667 carry gross, target weights, and funding rates are mapped into
one contract-engine account.

The spot leg of the carry sleeve is represented as a fully collateralised 1x
long with spot fees/slippage and zero funding.  By default it shares the cross
wallet with 5x-levered perps; this treats the fully funded spot hedge as
portfolio collateral (the legacy "fully collateralised" convention).  Perps
use cross margin.  The output also records the margin setup so the
delta-neutral carry and long-only event basket can be compared without hiding
the collateral assumption.

With ``--spot-margin-mode isolated`` the spot proxy is placed in an isolated
bucket instead.  The engine does not automatically withdraw excess margin or
realized isolated PnL, so that run is a sensitivity case, not the default
interpretation of the legacy weight engine.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.carry import load_pair_panel, static_basket_weights  # noqa: E402
from hf.backtest import CostConfig, run_portfolio  # noqa: E402
from hf.data import CANDIDATES, funding_matrix, load_full  # noqa: E402
from hf.event_carry import (  # noqa: E402
    EventEnsembleConfig,
    build_event_weights,
    run_combined_strategy,
    trend_mask,
    vwap_deviation,
)
from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest import (  # noqa: E402
    ContractBacktestConfig,
    ContractBacktestEngine,
    ContractSpec,
    MarginMode,
)


def build_oos_event_weights(
    legacy_result,
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    config: EventEnsembleConfig,
) -> tuple[pd.DataFrame, int]:
    """Reconstruct the walk-forward event target weights for the test windows.

    ``run_event_ensemble`` returns averaged *returns* for the selected configs.
    For the contract engine we need the equivalent target-weight schedule:
    average each selected config's causal weight matrix over its test window,
    using only fold selections already chosen on validation data.
    """
    mask = trend_mask(closes["BTCUSDT"], config.trend_filter)
    deviations = {window: vwap_deviation(closes, volumes, window) for window in (2, 4)}
    result = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    assigned = pd.Series(False, index=closes.index)
    for fold in legacy_result.event.folds:
        selected = [tuple(item) for item in fold["selected"]]
        if not selected:
            continue
        start = pd.Timestamp(fold["test_start"])
        end = pd.Timestamp(fold["test_end"])
        accumulated: Optional[pd.DataFrame] = None
        for window, threshold, hold, cap in selected:
            weights, _ = build_event_weights(
                deviations[window],
                threshold,
                hold,
                cap,
                mask,
                config.entry_delay,
            )
            part = weights.loc[start:end]
            accumulated = part if accumulated is None else accumulated.add(part, fill_value=0.0)
        assert accumulated is not None
        mean_weights = accumulated / len(selected)
        fresh = ~assigned.loc[mean_weights.index].to_numpy()
        fresh_index = mean_weights.index[fresh]
        result.loc[fresh_index] = mean_weights.loc[fresh_index]
        assigned.loc[fresh_index] = True
    return result, int(assigned.sum())


def _align_weights(weights: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    result = weights.reindex(index=index).ffill().fillna(0.0)
    result.index = index
    return result


def _last_two_years(frame, end=None):
    end = frame.index.max() if end is None else end
    start = end - pd.DateOffset(years=2)
    return frame.loc[start:end]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "historical"))
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--prefix", default="hf_contract_engine_rerun")
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--leverage", type=float, default=5.0)
    parser.add_argument("--maintenance-margin-rate", type=float, default=0.005)
    parser.add_argument("--liquidation-fee-rate", type=float, default=0.0005)
    parser.add_argument("--carry-weight", type=float, default=0.70)
    parser.add_argument("--event-weight", type=float, default=0.30)
    parser.add_argument("--carry-gross", type=float, default=1.6667)
    parser.add_argument("--spot-margin-mode", choices=["cross", "isolated"], default="cross")
    parser.add_argument(
        "--funding-multiplier",
        type=float,
        default=1.0,
        help="Multiply the historical funding rates (0 disables funding for attribution).",
    )
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    start_clock = time.time()

    print("Loading perp data and funding...", flush=True)
    frames = {symbol: load_full(symbol, "1h", 3650, "perp", cache_dir) for symbol in CANDIDATES}
    closes = pd.concat({symbol: frame["close"] for symbol, frame in frames.items()}, axis=1)
    closes = closes.sort_index()
    volumes = pd.concat({symbol: frame["volume"] for symbol, frame in frames.items()}, axis=1)
    volumes = volumes.sort_index()
    funding = funding_matrix(CANDIDATES, closes.index, 3650, cache_dir)

    print("Running legacy combined baseline...", flush=True)
    event_config = EventEnsembleConfig()
    legacy = run_combined_strategy(
        carry_weight=args.carry_weight,
        event_weight=args.event_weight,
        carry_gross=args.carry_gross,
        event_config=event_config,
        cost_multiplier=1.0,
        cache_dir=cache_dir,
    )
    legacy_metrics = series_metrics(legacy.daily["combined"])
    legacy_last2y = series_metrics(_last_two_years(legacy.daily["combined"]))
    legacy_hourly_parts = pd.DataFrame(
        {"carry": legacy.carry.returns, "event": legacy.event.returns}
    ).dropna(how="any")
    legacy_hourly = (
        args.carry_weight * legacy_hourly_parts["carry"]
        + args.event_weight * legacy_hourly_parts["event"]
    )
    legacy_hourly_metrics = series_metrics(legacy_hourly, periods_per_year=365 * 24)
    legacy_hourly_last2y = series_metrics(_last_two_years(legacy_hourly), periods_per_year=365 * 24)

    print("Reconstructing the event ensemble target weights...", flush=True)
    event_weights, assigned_rows = build_oos_event_weights(legacy, closes, volumes, event_config)
    oos_hourly_index = legacy_hourly.index
    event_weights = event_weights.reindex(oos_hourly_index).fillna(0.0)

    print("Building combined contract-engine weights...", flush=True)
    panel = load_pair_panel(("BTCUSDT", "ETHUSDT"), "1h", 3650, cache_dir)
    carry_spot_w, carry_perp_w = static_basket_weights(
        panel,
        ("BTCUSDT", "ETHUSDT"),
        margin_fraction=0.20,
        gross=args.carry_gross,
    )
    index = closes.index.union(panel.index).sort_values()
    carry_spot_w = _align_weights(carry_spot_w, index)
    carry_perp_w = _align_weights(carry_perp_w.reindex(columns=CANDIDATES), index).fillna(0.0)
    event_weights_full = event_weights.reindex(index).fillna(0.0)

    target_weights = pd.DataFrame(0.0, index=index, columns=CANDIDATES)
    for symbol in CANDIDATES:
        target_weights[symbol] = (
            args.carry_weight * carry_perp_w[symbol]
            + args.event_weight * event_weights_full[symbol]
        )
    spot_symbols = [f"{symbol}@spot" for symbol in ("BTCUSDT", "ETHUSDT")]
    for symbol, name in zip(("BTCUSDT", "ETHUSDT"), spot_symbols):
        target_weights[name] = args.carry_weight * carry_spot_w[symbol]

    ohlcv = {}
    for symbol in CANDIDATES:
        ohlcv[symbol] = (
            frames[symbol].reindex(index)[["open", "high", "low", "close"]].ffill(limit=24)
        )
    for symbol, name in zip(("BTCUSDT", "ETHUSDT"), spot_symbols):
        spot = load_full(symbol, "1h", 3650, "spot", cache_dir)
        ohlcv[name] = spot.reindex(index)[["open", "high", "low", "close"]].ffill(limit=24)

    funding_all = funding.reindex(index).fillna(0.0)
    for name in spot_symbols:
        funding_all[name] = 0.0
    funding_all = funding_all * args.funding_multiplier

    perp_spec = ContractSpec(
        leverage=args.leverage,
        maintenance_margin_rate=args.maintenance_margin_rate,
        margin_mode=MarginMode.CROSS,
    )
    spot_spec = ContractSpec(
        leverage=1.0,
        maintenance_margin_rate=args.maintenance_margin_rate,
        margin_mode=MarginMode(args.spot_margin_mode),
        fee_rate=0.0010,
        slippage_rate=0.0002,
    )
    config = ContractBacktestConfig(
        initial_capital=args.initial_capital,
        fee_rate=0.0005,
        slippage_rate=0.0002,
        liquidation_fee_rate=args.liquidation_fee_rate,
    )
    print("Running contract engine...", flush=True)
    engine = ContractBacktestEngine(
        config=config,
        default_spec=perp_spec,
        specs={name: spot_spec for name in spot_symbols},
    )
    contract = engine.run(ohlcv=ohlcv, target_weights=target_weights, funding=funding_all)
    print(f"Contract run finished in {time.time() - start_clock:.1f}s", flush=True)

    # Sanity check: replay the reconstructed target weights through the old
    # weight engine.  It should closely reproduce the legacy combined result;
    # this verifies that the weight mapping is correct before attributing any
    # difference to the contract engine's quantity/margin accounting.
    replay_closes = pd.DataFrame(
        {name: values["close"] for name, values in ohlcv.items()}, index=index
    )
    spot_weights = target_weights[spot_symbols]
    spot_turnover = (spot_weights - spot_weights.shift(1).fillna(0.0)).abs().sum(axis=1)
    spot_cost_differential = spot_turnover.shift(1).fillna(0.0) * (
        (spot_spec.fee_rate + spot_spec.slippage_rate) - (config.fee_rate + config.slippage_rate)
    )
    replay = run_portfolio(
        replay_closes,
        target_weights,
        funding=funding_all,
        cost=CostConfig(fee_rate=config.fee_rate, slippage=config.slippage_rate),
        initial_capital=args.initial_capital,
        extra_cost_series=spot_cost_differential,
    )
    replay_hourly = replay.returns.reindex(legacy_hourly.index).fillna(0.0)
    replay_daily = replay_hourly.resample("1D").sum().reindex(legacy.daily.index).fillna(0.0)

    new_hourly = contract.returns.reindex(oos_hourly_index).fillna(0.0)
    new_daily = new_hourly.resample("1D").sum()
    # Use the exact legacy daily calendar so both daily series cover the same window.
    new_daily = new_daily.reindex(legacy.daily.index).fillna(0.0)
    contract_metrics = series_metrics(new_daily)
    contract_last2y = series_metrics(_last_two_years(new_daily))
    contract_hourly_metrics = series_metrics(new_hourly, periods_per_year=365 * 24)
    contract_hourly_last2y = series_metrics(_last_two_years(new_hourly), periods_per_year=365 * 24)

    oos_start = oos_hourly_index.min()
    oos_end = oos_hourly_index.max()
    oos_fills = contract.fills.loc[
        (contract.fills["timestamp"] >= oos_start) & (contract.fills["timestamp"] <= oos_end)
    ]
    oos_liquidations = contract.liquidations.loc[
        (contract.liquidations["timestamp"] >= oos_start)
        & (contract.liquidations["timestamp"] <= oos_end)
    ]
    oos_rejections = contract.rejections.loc[
        (contract.rejections["timestamp"] >= oos_start)
        & (contract.rejections["timestamp"] <= oos_end)
    ]
    effective_weights = contract.weights.loc[oos_start:oos_end]
    perp_columns = [column for column in effective_weights.columns if not column.endswith("@spot")]
    spot_columns = [column for column in effective_weights.columns if column.endswith("@spot")]
    perp_leverage = effective_weights[perp_columns].abs().sum(axis=1)
    spot_gross_share = effective_weights[spot_columns].abs().sum(axis=1)
    oos_equity = contract.equity.loc[oos_start:oos_end]
    gross_share = contract.gross_exposure.loc[oos_start:oos_end] / oos_equity.replace(
        0.0, float("nan")
    )
    margin_utilization_oos = contract.margin_used.loc[oos_start:oos_end] / oos_equity.replace(
        0.0, float("nan")
    )
    oos_trading_fees = float(oos_fills["trading_fee"].sum())
    oos_liquidation_fees = float(oos_fills["liquidation_fee"].sum())
    oos_funding_cost = float(contract.funding_cost.loc[oos_start:oos_end].sum())
    oos_slippage_cost = float(oos_fills["slippage_cost"].sum())
    oos_turnover = float(contract.turnover.loc[oos_start:oos_end].sum())

    summary = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "data": {
            "start": str(index.min()),
            "end": str(index.max()),
            "event_oos_start": str(oos_start),
            "event_oos_end": str(oos_end),
            "event_weight_rows": assigned_rows,
            "perp_symbols": len(CANDIDATES),
            "spot_symbols": spot_symbols,
        },
        "config": {
            "carry_weight": args.carry_weight,
            "event_weight": args.event_weight,
            "carry_gross": args.carry_gross,
            "initial_capital": args.initial_capital,
            "perp_leverage": args.leverage,
            "perp_margin_mode": "cross",
            "perp_maintenance_margin_rate": args.maintenance_margin_rate,
            "perp_taker_fee_rate": config.fee_rate,
            "perp_slippage_rate": config.slippage_rate,
            "liquidation_fee_rate": args.liquidation_fee_rate,
            "spot_leg": "1x fully-collateralised long, no funding",
            "spot_margin_mode": args.spot_margin_mode,
            "funding_multiplier": args.funding_multiplier,
            "spot_taker_fee_rate": spot_spec.fee_rate,
            "spot_slippage_rate": spot_spec.slippage_rate,
            "stops": "disabled (same strategy has hold exits, not price stops)",
            "event_config": {
                "trend_filter": event_config.trend_filter,
                "entry_delay": event_config.entry_delay,
                "top_k": event_config.top_k,
                "train_months": event_config.train_months,
                "val_months": event_config.val_months,
                "test_months": event_config.test_months,
                "step_months": event_config.step_months,
                "cost_multiplier": event_config.cost_multiplier,
            },
        },
        "legacy": {
            "daily_oos": legacy_metrics,
            "daily_last2y": legacy_last2y,
            "hourly_oos": legacy_hourly_metrics,
            "hourly_last2y": legacy_hourly_last2y,
        },
        "legacy_engine_replay_on_reconstructed_weights": {
            "daily_oos": series_metrics(replay_daily),
            "daily_last2y": series_metrics(_last_two_years(replay_daily)),
        },
        "contract_engine": {
            "daily_oos": contract_metrics,
            "daily_last2y": contract_last2y,
            "hourly_oos": contract_hourly_metrics,
            "hourly_last2y": contract_hourly_last2y,
            "full_run": contract.metrics,
            "oos_activity": {
                "fills": int(len(oos_fills)),
                "trading_fees": oos_trading_fees,
                "liquidation_fees": oos_liquidation_fees,
                "funding_cost": oos_funding_cost,
                "slippage_cost": oos_slippage_cost,
                "liquidations": int(len(oos_liquidations)),
                "rejected_orders": int(len(oos_rejections)),
                "insurance_shortfall": contract.insurance_shortfall,
                "avg_perp_gross_leverage": float(perp_leverage.mean()),
                "max_perp_gross_leverage": float(perp_leverage.max()),
                "avg_spot_gross_share": float(spot_gross_share.mean()),
                "avg_gross_exposure_share": float(gross_share.mean()),
                "max_gross_exposure_share": float(gross_share.max()),
                "avg_margin_utilization": float(margin_utilization_oos.mean()),
                "max_margin_utilization": float(margin_utilization_oos.max()),
                "turnover_notional": oos_turnover,
                "avg_equity": float(oos_equity.mean()),
                "avg_hourly_rebalance_turnover": float(
                    contract.turnover.loc[oos_start:oos_end].mean()
                ),
            },
        },
    }

    config_path = results_dir / f"{args.prefix}_metrics.json"
    config_path.write_text(json.dumps(summary, indent=2, default=str))
    daily = pd.DataFrame(
        {
            "legacy_combined": legacy.daily["combined"],
            "contract_combined": new_daily,
            "legacy_carry": legacy.daily["carry"],
            "legacy_event": legacy.daily["event"],
        }
    )
    daily.index.name = "date"
    daily.to_csv(results_dir / f"{args.prefix}_daily.csv")
    contract.equity.to_frame("equity").to_csv(results_dir / f"{args.prefix}_equity.csv")
    oos_fills.to_csv(results_dir / f"{args.prefix}_oos_fills.csv")
    oos_liquidations.to_csv(results_dir / f"{args.prefix}_oos_liquidations.csv")
    oos_rejections.to_csv(results_dir / f"{args.prefix}_oos_rejections.csv")
    event_weights.to_csv(results_dir / f"{args.prefix}_event_weights.csv")
    target_weights.to_csv(results_dir / f"{args.prefix}_target_weights.csv")

    print(json.dumps(summary["legacy"], indent=2, default=str))
    print(
        json.dumps(summary["legacy_engine_replay_on_reconstructed_weights"], indent=2, default=str)
    )
    print(json.dumps(summary["contract_engine"], indent=2, default=str))
    print(f"Saved outputs to {results_dir / args.prefix}_*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
