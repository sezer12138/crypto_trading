#!/usr/bin/env python3
"""Replay combined 13-sleeve symbol targets through the contract engine.

Two collateral models are reported:

* ``same_account_cross``: the existing research approximation, with synthetic
  spot legs and 5x cross margin in one wallet;
* ``spot_cash_plus_perp_wallet``: fully collateralised spot positions in one
  wallet and 5x cross-margined perps in a separate wallet.

The replay is daily-close for the event sleeve: the hourly event target is
sampled at 23:00 UTC.  It is a margin/exposure audit, not a replacement for the
hourly event return series.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from factor_live.targets import (  # noqa: E402
    combine_internal_targets,
    load_factor13_internal_targets,
)
from hf.data import load_full  # noqa: E402
from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest import (  # noqa: E402
    ContractBacktestConfig,
    ContractBacktestEngine,
    ContractSpec,
    MarginMode,
    RebalancePolicy,
)


def _daily_bars(frame: pd.DataFrame) -> pd.DataFrame:
    daily = frame.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return daily.dropna(subset=["open", "high", "low", "close"], how="all")


def _load_bars(symbol: str, cache_dir: Path, p_cache_dir: Path) -> pd.DataFrame:
    if symbol.startswith("SPOT"):
        base = symbol.replace("SPOT", "") + "USDT"
        frame = load_full(base, "1h", 3650, "spot", cache_dir)
        return _daily_bars(frame)
    historical = cache_dir / f"perp_full_{symbol}_1h_3650d.csv"
    if historical.exists():
        frame = pd.read_csv(historical, parse_dates=["timestamp"], index_col="timestamp")
        frame.index = pd.to_datetime(frame.index, utc=True)
        return _daily_bars(frame)
    p_path = p_cache_dir / "klines_1h" / f"{symbol}.csv"
    if not p_path.exists():
        raise FileNotFoundError(f"no bars for {symbol}: {historical} or {p_path}")
    frame = pd.read_csv(p_path, parse_dates=["timestamp"], index_col="timestamp")
    frame.index = pd.to_datetime(frame.index, utc=True)
    return _daily_bars(frame)


def _load_funding(symbols: list[str], index: pd.DatetimeIndex) -> pd.DataFrame:
    columns = {}
    for symbol in symbols:
        if symbol.startswith("SPOT"):
            columns[symbol] = pd.Series(0.0, index=index)
            continue
        path = PROJECT_ROOT / "data" / "historical" / f"funding_{symbol}_3650d.csv"
        p_path = PROJECT_ROOT / "data" / "quandora" / "funding_daily" / f"{symbol}.csv"
        if path.exists():
            frame = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
            frame.index = pd.to_datetime(frame.index, utc=True)
            daily = frame["funding_rate"].groupby(frame.index.floor("D")).sum()
            columns[symbol] = daily.reindex(index).fillna(0.0)
        elif p_path.exists():
            frame = pd.read_csv(p_path, index_col=0, parse_dates=True)
            frame.index = pd.to_datetime(frame.index, utc=True)
            series = frame.get("funding_rate_sum", pd.Series(0.0, index=frame.index))
            columns[symbol] = series.reindex(index).fillna(0.0)
        else:
            columns[symbol] = pd.Series(0.0, index=index)
    return pd.DataFrame(columns, index=index).reindex(columns=symbols).fillna(0.0)


def _engine(capital: float, leverage: float, *, spot: bool = False) -> ContractBacktestEngine:
    spec = ContractSpec(
        leverage=1.0 if spot else leverage,
        maintenance_margin_rate=0.005,
        margin_mode=MarginMode.CROSS,
    )
    return ContractBacktestEngine(
        config=ContractBacktestConfig(
            initial_capital=capital,
            fee_rate=0.0005,
            slippage_rate=0.0002,
            liquidation_fee_rate=0.0005,
            rebalance_policy=RebalancePolicy.ON_CHANGE,
        ),
        default_spec=spec,
    )


def _metrics(result, capital: float) -> dict[str, float | int]:
    metrics = series_metrics(result.returns)
    metrics.update(
        {
            "initial_capital": float(capital),
            "final_equity": float(result.equity.iloc[-1]),
            "avg_gross_leverage": float(result.metrics.get("avg_gross_leverage", 0.0)),
            "max_gross_leverage": float(result.metrics.get("max_gross_leverage", 0.0)),
            "avg_margin_utilization": float(result.metrics.get("avg_margin_utilization", 0.0)),
            "max_margin_utilization": float(result.metrics.get("max_margin_utilization", 0.0)),
            "liquidation_count": int(result.metrics.get("liquidation_count", 0)),
            "rejection_count": int(len(result.rejections)),
            "total_trading_fees": float(result.metrics.get("total_trading_fees", 0.0)),
            "total_funding_cost": float(result.metrics.get("total_funding_cost", 0.0)),
        }
    )
    return {key: float(value) for key, value in metrics.items()}


def _split_metrics(
    spot, perp, *, spot_capital: float, perp_capital: float
) -> dict[str, float | int]:
    index = spot.equity.index.union(perp.equity.index)
    spot_eq = spot.equity.reindex(index).ffill()
    perp_eq = perp.equity.reindex(index).ffill()
    total = spot_eq + perp_eq
    returns = total.pct_change().fillna(0.0)
    metrics = series_metrics(returns)
    gross = (
        spot.gross_exposure.reindex(index).ffill()
        + perp.gross_exposure.reindex(index).ffill()
    ) / total
    margin = (
        spot.margin_used.reindex(index).ffill()
        + perp.margin_used.reindex(index).ffill()
    ) / total
    metrics.update(
        {
            "initial_capital": float(spot_capital + perp_capital),
            "final_equity": float(total.iloc[-1]),
            "avg_gross_leverage": float(gross.mean()),
            "max_gross_leverage": float(gross.max()),
            "avg_margin_utilization": float(margin.mean()),
            "max_margin_utilization": float(margin.max()),
            "liquidation_count": int(
                spot.metrics.get("liquidation_count", 0)
                + perp.metrics.get("liquidation_count", 0)
            ),
            "rejection_count": int(len(spot.rejections) + len(perp.rejections)),
            "total_trading_fees": float(
                spot.metrics.get("total_trading_fees", 0.0)
                + perp.metrics.get("total_trading_fees", 0.0)
            ),
            "total_funding_cost": float(
                spot.metrics.get("total_funding_cost", 0.0)
                + perp.metrics.get("total_funding_cost", 0.0)
            ),
        }
    )
    return {key: float(value) for key, value in metrics.items()}


def _run_split_wallets(
    bars: dict[str, pd.DataFrame],
    spot_targets: pd.DataFrame,
    perp_targets: pd.DataFrame,
    funding: pd.DataFrame,
    *,
    spot_share: float,
    perp_share: float,
    initial_capital: float,
    spot_engine: ContractBacktestEngine,
    perp_engine: ContractBacktestEngine,
    max_iterations: int = 8,
) -> tuple[object, object, int, float]:
    """Iterate separate wallets so positions are sized from total account NAV.

    Each wallet can only use its own collateral for margin, but the strategy's
    target notional is still a fraction of total account equity.  The fixed
    target-weight conversion from the same-account replay is not correct after
    the two wallet equities drift apart; this iteration solves for that path.
    """

    index = spot_targets.index
    spot_equity = pd.Series(initial_capital * spot_share, index=index, dtype=float)
    perp_equity = pd.Series(initial_capital * perp_share, index=index, dtype=float)
    total_reference = pd.Series(initial_capital, index=index, dtype=float)
    spot = perp = None
    diff = float("inf")
    for iteration in range(1, max_iterations + 1):
        spot_weights = spot_targets.mul(total_reference, axis=0).div(spot_equity, axis=0)
        perp_weights = perp_targets.mul(total_reference, axis=0).div(perp_equity, axis=0)
        for label, weights in (("spot", spot_weights), ("perp", perp_weights)):
            if not np.isfinite(weights.to_numpy()).all():
                raise RuntimeError(
                    f"non-finite {label} target weights at collateral iteration {iteration}"
                )
        spot = spot_engine.run(
            {symbol: bars[symbol] for symbol in spot_targets.columns},
            spot_weights,
            funding=None,
        )
        perp = perp_engine.run(
            {symbol: bars[symbol] for symbol in perp_targets.columns},
            perp_weights,
            funding=funding[perp_targets.columns],
        )
        new_total = spot.equity.reindex(index).ffill() + perp.equity.reindex(index).ffill()
        if (
            not np.isfinite(spot.equity.to_numpy()).all()
            or not np.isfinite(perp.equity.to_numpy()).all()
            or float(spot.equity.min()) <= 0.0
            or float(perp.equity.min()) <= 0.0
        ):
            raise RuntimeError(
                f"separate wallet equity depleted at collateral iteration {iteration}; "
                f"min spot={float(spot.equity.min()):.2f}, min perp={float(perp.equity.min()):.2f}"
            )
        if not np.isfinite(new_total.to_numpy()).all() or float(new_total.min()) <= 0.0:
            raise RuntimeError(
                f"separate wallet equity depleted at collateral iteration {iteration}; "
                f"min spot={float(spot.equity.min()):.2f}, min perp={float(perp.equity.min()):.2f}"
            )
        diff = float((new_total - total_reference).abs().max() / initial_capital)
        spot_equity = spot.equity.reindex(index).ffill()
        perp_equity = perp.equity.reindex(index).ffill()
        total_reference = new_total
        if diff < 1e-8:
            break
    assert spot is not None and perp is not None
    return spot, perp, iteration, diff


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
        "--p-weights",
        default=str(PROJECT_ROOT / "results" / "binance_refresh_20261220" / "p_top30_weights.csv"),
    )
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument(
        "--split-spot-share",
        type=float,
        default=0.70,
        help="Capital share of the fully collateralised spot wallet in the split-wallet replay.",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    config = yaml.safe_load(Path(args.config).read_text())
    weights = pd.read_csv(
        results_dir / "factor_portfolio_optimized_13_weights.csv",
        index_col=0,
        parse_dates=True,
    )
    returns = pd.read_csv(
        results_dir / "factor_portfolio_optimized_13_returns.csv",
        index_col=0,
        parse_dates=True,
    )
    effective = weights.mul(returns["vol_scale"].reindex(weights.index).fillna(1.0), axis=0)
    internal = load_factor13_internal_targets(
        results_dir,
        event_config_path=args.event_config,
        p_weights_path=args.p_weights,
    )
    targets = combine_internal_targets(internal, effective)
    targets = targets.loc[args.start :].fillna(0.0)

    bars: dict[str, pd.DataFrame] = {}
    for symbol in targets.columns:
        bars[symbol] = _load_bars(symbol, PROJECT_ROOT / "data" / "historical", PROJECT_ROOT / "data" / "quandora")
    # A delisted symbol can end early; its later target is zero and the engine
    # accepts all-NaN rows.  Use the latest available date, not the earliest.
    data_end = max(frame.index.max() for frame in bars.values())
    targets = targets.loc[: data_end - pd.Timedelta(days=1)]
    targets = targets.loc[:, targets.abs().sum(axis=0) > 1e-12]
    for symbol in list(bars):
        if symbol not in targets.columns:
            bars.pop(symbol)
    bars = {symbol: frame.reindex(targets.index.union([targets.index.max() + pd.Timedelta(days=1)])) for symbol, frame in bars.items()}
    funding = _load_funding(list(bars), next(iter(bars.values())).index)

    same_engine = _engine(args.initial_capital, 5.0)
    same = same_engine.run(bars, targets, funding=funding)

    spot_cols = [symbol for symbol in targets.columns if symbol.startswith("SPOT")]
    perp_cols = [symbol for symbol in targets.columns if symbol not in spot_cols]
    spot_targets = targets[spot_cols]
    perp_targets = targets[perp_cols]
    max_spot_gross = float(spot_targets.abs().sum(axis=1).max())
    max_perp_gross = float(perp_targets.abs().sum(axis=1).max())
    if not (0.0 < args.split_spot_share < 1.0):
        raise ValueError("split spot share must be between zero and one")
    spot_share = float(args.split_spot_share) if spot_cols else 0.0
    perp_share = 1.0 - spot_share
    # A 70/30 capital split is a deliberate, conservative separate-wallet
    # assumption.  The full target is still scaled down to fit both wallets.
    target_scale = min(
        1.0,
        spot_share / max(max_spot_gross, 1e-12),
        perp_share * 5.0 / max(max_perp_gross, 1e-12),
    ) * 0.98
    if target_scale < 1.0:
        spot_targets = spot_targets * target_scale
        perp_targets = perp_targets * target_scale
        max_spot_gross = float(spot_targets.abs().sum(axis=1).max())
        max_perp_gross = float(perp_targets.abs().sum(axis=1).max())
    spot_capital = args.initial_capital * spot_share
    perp_capital = args.initial_capital * perp_share
    spot_engine = _engine(spot_capital, 5.0, spot=True)
    perp_engine = _engine(perp_capital, 5.0)
    split_error = None
    iterations = 0
    iteration_diff = float("nan")
    try:
        spot, perp, iterations, iteration_diff = _run_split_wallets(
            bars,
            spot_targets,
            perp_targets,
            funding,
            spot_share=spot_share,
            perp_share=perp_share,
            initial_capital=args.initial_capital,
            spot_engine=spot_engine,
            perp_engine=perp_engine,
        )
    except RuntimeError as exc:
        split_error = str(exc)
        spot = perp = None

    payload = {
        "as_of": str(targets.index.max().date()),
        "date_range": [str(targets.index.min().date()), str(targets.index.max().date())],
        "same_account_cross": _metrics(same, args.initial_capital),
        "spot_cash_plus_perp_wallet": {
            **(
                _split_metrics(
                    spot,
                    perp,
                    spot_capital=spot_capital,
                    perp_capital=perp_capital,
                )
                if spot is not None and perp is not None
                else {"status": "failed", "reason": split_error}
            ),
            "spot_capital_share": float(spot_share),
            "perp_capital_share": float(perp_share),
            "max_spot_target_gross": max_spot_gross,
            "max_perp_target_gross": max_perp_gross,
            "target_scale": float(target_scale),
            "full_target_feasible": bool(target_scale == 1.0),
            "collateral_iterations": int(iterations),
            "collateral_iteration_max_diff": (
                float(iteration_diff) if np.isfinite(iteration_diff) else None
            ),
        },
        "notes": [
            "same_account_cross is the existing synthetic-spot approximation.",
            "spot_cash_plus_perp_wallet uses 1x spot collateral and a separate 5x perp wallet.",
            "The event sleeve is sampled at 23:00 UTC on daily bars; intraday event margin is not modeled.",
        ],
    }
    output = Path(args.output) if args.output else results_dir / "factor13_contract_replay.json"
    output.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
