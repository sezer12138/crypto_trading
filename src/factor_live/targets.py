"""Expand 13 sleeve-level target weights into per-symbol targets.

The portfolio target at a daily close is

    effective sleeve weight = base weight * vol scale
    symbol weight = sum_sleeve effective_weight * sleeve_internal_weight

This module reads the exact daily weight artifacts saved by the sleeve backtests,
and reconstructs the two stateful sleeves needed for the next open:

* Momentum: run the same hourly BacktestEngine up to the decision close, append
  one flat synthetic bar so the pending next-open order fills, and read the
  post-fill long weights for BTC/ETH/SOL.  The factor is an equal-weight daily
  return blend, so each coin gets 1/N of the sleeve allocation.
* VWAP-dip event: rebuild the selected top-8 configs' hourly `build_event_weights`
  from the event config's walk-forward folds and average them.

It is deliberately separate from the order router: this module only produces
targets and diagnostics, never submits an order.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from factor_live.shadow import DEFAULT_RESULTS_DIR, ordered_base_weights
from hf.data import CANDIDATES, load_full
from hf.event_carry import build_event_weights, trend_mask, vwap_deviation
from perp_backtest.factor_portfolio import load_factor_returns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_P_WEIGHTS = PROJECT_ROOT / "results" / "binance_refresh_20261220" / "p_top30_weights.csv"
DEFAULT_EVENT_CONFIG = PROJECT_ROOT / "results" / "hf_event_binance_to_now_20261220_config.json"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "historical"
MOMENTUM_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
FACTOR_ZOO_NAMES = (
    "triple_reversion_flow",
    "quality_momentum_lowvol",
    "regime_trend_blend",
    "low_beta_trend",
    "multihorizon_trend",
    "keltner_breakout",
    "dual_momentum",
    "range_expansion",
)


def _read_weight_matrix(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame


def _row(frame: pd.DataFrame, date: Any, path: Path) -> pd.Series:
    stamp = pd.Timestamp(date)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    stamp = stamp.normalize()
    if stamp not in frame.index:
        raise KeyError(f"{path.name} has no weight row for {stamp.date()}")
    return frame.loc[stamp].dropna()


def factor_zoo_symbol_weights(
    results_dir: str | Path = DEFAULT_RESULTS_DIR, decision_date: Any = None
) -> dict[str, pd.Series]:
    """Return exact saved per-symbol weights for the eight non-carry zoo sleeves."""
    results_dir = Path(results_dir)
    out: dict[str, pd.Series] = {}
    for name in FACTOR_ZOO_NAMES:
        path = results_dir / f"factor_zoo_{name}_weights.csv"
        frame = _read_weight_matrix(path)
        out[name] = _row(frame, decision_date, path)
    return out


def turtle_symbol_weights(
    results_dir: str | Path = DEFAULT_RESULTS_DIR, decision_date: Any = None
) -> pd.Series:
    """Turtle sleeve = 50/50 return blend of S1/S2, so blend their targets too."""
    results_dir = Path(results_dir)
    s1 = _row(
        _read_weight_matrix(results_dir / "turtle_s1_weights.csv"),
        decision_date,
        results_dir / "turtle_s1_weights.csv",
    )
    s2 = _row(
        _read_weight_matrix(results_dir / "turtle_s2_weights.csv"),
        decision_date,
        results_dir / "turtle_s2_weights.csv",
    )
    return 0.5 * (s1 + s2)


def p_top30_symbol_weights(
    date: Any, p_weights_path: str | Path = DEFAULT_P_WEIGHTS, holding_days: int = 3
) -> pd.Series:
    """Point-in-time P top-30 weights with the default 3-day hold schedule."""
    from quandora.backtest import apply_holding_period

    frame = _read_weight_matrix(Path(p_weights_path))
    held = apply_holding_period(frame, holding_days)
    return _row(held, date, Path(p_weights_path))


def _slice_to_date(frame: pd.DataFrame, decision_date: Any) -> pd.DataFrame:
    end = pd.Timestamp(decision_date)
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    end = end.normalize() + pd.Timedelta(days=1)
    return frame[frame.index < end]


def momentum_symbol_weights(
    decision_date: Any,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    symbols: Sequence[str] = MOMENTUM_SYMBOLS,
) -> pd.Series:
    """Return next-open per-symbol momentum target weights (before sleeve allocation).

    This reruns the exact hourly BacktestEngine used to build the momentum sleeve
    and appends one flat bar so the pending next-open order is observable.  It is
    intentionally an on-demand reconstruction for the latest decision date; it is
    not a speed-optimised historical backfill.
    """
    from backtest import BacktestEngine
    from strategies.momentum_profiles import build_momentum_strategy

    logging.getLogger("backtest").setLevel(logging.WARNING)
    weights: dict[str, float] = {}
    for symbol in symbols:
        frame = load_full(symbol, "1h", 3650, "spot", Path(cache_dir))
        frame = _slice_to_date(frame[["open", "high", "low", "close", "volume"]], decision_date)
        if frame.empty:
            continue
        last = frame.iloc[-1]
        index = frame.index[-1] + pd.Timedelta(hours=1)
        synthetic = pd.DataFrame(
            [
                {
                    "open": last["close"],
                    "high": last["close"],
                    "low": last["close"],
                    "close": last["close"],
                    "volume": 0.0,
                }
            ],
            index=[index],
        )
        strategy = build_momentum_strategy(
            symbol.replace("USDT", "").lower(), "1h", use_overlays=True
        )
        engine = BacktestEngine(
            initial_capital=10_000.0,
            drawdown_breaker_enabled=False,
            loss_cooldown_enabled=False,
            log_decisions=True,
        )
        result = engine.run_backtest(pd.concat([frame, synthetic]), strategy, coin=symbol)
        last_log = result.decision_log[-1]
        weights[symbol] = float(
            last_log["position"] * last_log["price"] / last_log["total_value"]
            if last_log["total_value"]
            else 0.0
        )
    n = len(weights)
    return pd.Series(weights) / float(n) if n else pd.Series(dtype=float)


def _event_fold_config(config: Mapping[str, Any], timestamp: pd.Timestamp) -> dict[str, Any]:
    stamp = pd.Timestamp(timestamp)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    for fold in config["config"]["folds"]:
        start = pd.Timestamp(fold["test_start"])
        end = pd.Timestamp(fold["test_end"])
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
        if end.tzinfo is None:
            end = end.tz_localize("UTC")
        if start <= stamp <= end:
            return fold
    raise KeyError(f"no event fold covers {stamp}")


def event_symbol_weights(
    decision_timestamp: Any,
    config_path: str | Path = DEFAULT_EVENT_CONFIG,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    symbols: Sequence[str] = CANDIDATES,
) -> pd.Series:
    """Return the current top-8 event ensemble target weights by symbol.

    These are weights for the next hourly bar.  The hourly event runner must call
    this again after each closed hour; a daily weight snapshot is not adequate.
    """
    path = Path(config_path)
    config = json.loads(path.read_text())
    stamp = pd.Timestamp(decision_timestamp)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    frames = {symbol: load_full(symbol, "1h", 3650, "perp", Path(cache_dir)) for symbol in symbols}
    closes = pd.DataFrame({s: f["close"] for s, f in frames.items()})
    volumes = pd.DataFrame({s: f["volume"] for s, f in frames.items()})
    mask = trend_mask(closes["BTCUSDT"], config["config"]["trend_filter"])
    devs = {window: vwap_deviation(closes, volumes, window) for window in (2, 4)}
    fold = _event_fold_config(config, stamp)
    selected = fold["selected"]
    accum = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for window, threshold, hold, cap in selected:
        weights, _ = build_event_weights(
            devs[int(window)],
            float(threshold),
            int(hold),
            float(cap),
            mask,
            int(config["config"].get("entry_delay", 0)),
        )
        accum = accum.add(weights, fill_value=0.0)
    ensemble = accum / float(len(selected))
    return ensemble.loc[stamp]


def event_symbol_weights_panel(
    config_path: str | Path = DEFAULT_EVENT_CONFIG,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    symbols: Sequence[str] = CANDIDATES,
) -> pd.DataFrame:
    """Rebuild the stitched top-8 hourly event target panel from saved folds."""

    config = json.loads(Path(config_path).read_text())
    frames = {symbol: load_full(symbol, "1h", 3650, "perp", Path(cache_dir)) for symbol in symbols}
    closes = pd.DataFrame({s: f["close"] for s, f in frames.items()})
    volumes = pd.DataFrame({s: f["volume"] for s, f in frames.items()})
    mask = trend_mask(closes["BTCUSDT"], config["config"]["trend_filter"])
    devs = {window: vwap_deviation(closes, volumes, window) for window in (2, 4)}
    parts: list[pd.DataFrame] = []
    for fold in config["config"]["folds"]:
        selected = fold["selected"]
        accum = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
        for window, threshold, hold, cap in selected:
            weights, _ = build_event_weights(
                devs[int(window)],
                float(threshold),
                int(hold),
                float(cap),
                mask,
                int(config["config"].get("entry_delay", 0)),
            )
            accum = accum.add(weights, fill_value=0.0)
        ensemble = accum / float(len(selected))
        start = pd.Timestamp(fold["test_start"])
        end = pd.Timestamp(fold["test_end"])
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
        if end.tzinfo is None:
            end = end.tz_localize("UTC")
        parts.append(ensemble.loc[start:end])
    panel = pd.concat(parts).sort_index()
    return panel[~panel.index.duplicated(keep="first")]


def load_factor13_internal_targets(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    *,
    event_config_path: str | Path = DEFAULT_EVENT_CONFIG,
    p_weights_path: str | Path = DEFAULT_P_WEIGHTS,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> dict[str, pd.DataFrame]:
    """Load the exact internal target panel for every default sleeve."""

    results_dir = Path(results_dir)
    out: dict[str, pd.DataFrame] = {}
    for name in ("spot_perp_carry", *FACTOR_ZOO_NAMES):
        out[name] = _read_weight_matrix(results_dir / f"factor_zoo_{name}_weights.csv")
    out["turtle"] = 0.5 * (
        _read_weight_matrix(results_dir / "turtle_s1_weights.csv")
        + _read_weight_matrix(results_dir / "turtle_s2_weights.csv")
    )
    momentum_path = results_dir / "factor_momentum_weights.csv"
    if not momentum_path.exists():
        raise FileNotFoundError(
            f"{momentum_path} is required; rebuild it with scripts/build_momentum_factor.py"
        )
    out["momentum"] = _read_weight_matrix(momentum_path)
    p_weights = _read_weight_matrix(Path(p_weights_path))
    from quandora.backtest import apply_holding_period

    out["p_top30"] = apply_holding_period(p_weights, 3)
    hourly = event_symbol_weights_panel(event_config_path, cache_dir)
    out["vwap_event"] = hourly.groupby(hourly.index.floor("D")).last()
    return out


def combine_internal_targets(
    internal: Mapping[str, pd.DataFrame],
    effective_sleeve_weights: pd.DataFrame,
) -> pd.DataFrame:
    """Combine sleeve targets at decision close with the next day's allocation.

    ``effective_sleeve_weights.loc[D]`` is the allocation used for the return
    earned on day D.  A target observed at the close of D-1 therefore uses the
    D row.  Shifting the allocation back one row aligns the two conventions.
    """

    allocation = effective_sleeve_weights.sort_index().shift(-1).ffill()
    combined: pd.DataFrame | None = None
    for name, frame in internal.items():
        if name not in allocation.columns:
            raise ValueError(f"missing sleeve allocation for {name}")
        sleeve_weight = allocation[name].reindex(frame.index).fillna(0.0)
        contribution = frame.fillna(0.0).mul(sleeve_weight, axis=0)
        combined = contribution if combined is None else combined.add(contribution, fill_value=0.0)
    if combined is None:
        raise ValueError("no sleeve target panels supplied")
    combined = combined.sort_index()
    return combined[combined.abs().sum(axis=1) > 1e-12]


def expand_symbol_targets(
    sleeve_target_weights: Mapping[str, float],
    decision_date: Any,
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    p_weights_path: str | Path = DEFAULT_P_WEIGHTS,
    event_config_path: str | Path = DEFAULT_EVENT_CONFIG,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    include_spot_carry: bool = False,
    include_momentum: bool = True,
    include_event: bool = True,
    event_timestamp: Any = None,
    momentum_symbol_weights_override: Mapping[str, float] | None = None,
    event_symbol_weights_override: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build next-day per-symbol targets from sleeve effective weights.

    ``sleeve_target_weights`` are *effective* weights: base weight x vol scale
    from the shadow state.  Carry is optional (its spot leg requires Spot
    Testnet); when skipped, the remaining sleeves keep their absolute weights
    and the missing allocation stays in cash.  We never silently renormalise.
    """
    date = pd.Timestamp(decision_date)
    if date.tzinfo is None:
        date = date.tz_localize("UTC")
    date = date.normalize()
    sleeves = pd.Series(dict(sleeve_target_weights), dtype=float)
    weights_fut = pd.Series(dtype=float)
    weights_spot = pd.Series(dtype=float)
    by_sleeve: dict[str, dict[str, Any]] = {}
    skipped: dict[str, str] = {}

    def add_sleeve(name: str, internal: pd.Series, target_alloc: float) -> None:
        nonlocal weights_fut, weights_spot
        if name == "spot_perp_carry":
            for column, value in internal.items():
                if str(column).startswith("SPOT"):
                    base = str(column).replace("SPOT", "")
                    side = base + "USDT"
                    weights_spot[side] = weights_spot.get(side, 0.0) + target_alloc * float(value)
                else:
                    weights_fut[column] = weights_fut.get(column, 0.0) + target_alloc * float(value)
        else:
            for column, value in internal.items():
                weights_fut[column] = weights_fut.get(column, 0.0) + target_alloc * float(value)
        by_sleeve[name] = {
            "allocation": float(target_alloc),
            "gross": float(internal.abs().sum()),
            "symbols": internal.to_dict(),
        }

    # Eight factor-zoo sleeves (non-carry).
    zoo = factor_zoo_symbol_weights(results_dir, date)
    for name, internal in zoo.items():
        if name not in sleeves:
            continue
        add_sleeve(name, internal, float(sleeves[name]))
    if "turtle" in sleeves:
        add_sleeve("turtle", turtle_symbol_weights(results_dir, date), float(sleeves["turtle"]))
    if "p_top30" in sleeves:
        add_sleeve(
            "p_top30", p_top30_symbol_weights(date, p_weights_path), float(sleeves["p_top30"])
        )
    if "spot_perp_carry" in sleeves and include_spot_carry:
        carry = _row(
            _read_weight_matrix(Path(results_dir) / "factor_zoo_spot_perp_carry_weights.csv"),
            date,
            Path(results_dir) / "factor_zoo_spot_perp_carry_weights.csv",
        )
        add_sleeve("spot_perp_carry", carry, float(sleeves["spot_perp_carry"]))
    elif "spot_perp_carry" in sleeves:
        skipped["spot_perp_carry"] = "spot testnet leg intentionally not configured yet"
    if "momentum" in sleeves:
        if include_momentum:
            internal = (
                pd.Series(dict(momentum_symbol_weights_override), dtype=float)
                if momentum_symbol_weights_override is not None
                else momentum_symbol_weights(date, cache_dir)
            )
            add_sleeve("momentum", internal, float(sleeves["momentum"]))
        else:
            skipped["momentum"] = "disabled"
    if "vwap_event" in sleeves:
        if include_event:
            # The snapshot uses the decision close (23:00 UTC).  The testnet
            # hourly loop must refresh this part after each closed hour.
            stamp = pd.Timestamp(event_timestamp) if event_timestamp is not None else date + pd.Timedelta(hours=23)
            if stamp.tzinfo is None:
                stamp = stamp.tz_localize("UTC")
            internal = (
                pd.Series(dict(event_symbol_weights_override), dtype=float)
                if event_symbol_weights_override is not None
                else event_symbol_weights(stamp, event_config_path, cache_dir)
            )
            add_sleeve("vwap_event", internal, float(sleeves["vwap_event"]))
        else:
            skipped["vwap_event"] = "disabled"

    weights_fut = weights_fut[weights_fut.abs() > 1e-12].sort_values()
    weights_spot = weights_spot[weights_spot.abs() > 1e-12].sort_values()
    intended = sum(abs(float(v)) for k, v in sleeves.items() if k not in skipped)
    return {
        "decision_date": str(date.date()),
        "futures_weights": weights_fut,
        "spot_weights": weights_spot,
        "by_sleeve": by_sleeve,
        "skipped": skipped,
        "diagnostics": {
            "futures_gross": float(weights_fut.abs().sum()),
            "futures_net": float(weights_fut.sum()),
            "spot_gross": float(weights_spot.abs().sum()),
            "active_sleeve_allocation": float(intended),
            "n_futures_symbols": int(len(weights_fut)),
        },
    }
