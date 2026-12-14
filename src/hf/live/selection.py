"""Causal live selection and entry/weight updates for the VWAP-dip event sleeve.

This module reuses the research implementation in :mod:`hf.event_carry` and
:mod:`hf.backtest` so live testnet runs use exactly the same VWAP-deviation
signal, BTC trend filter, entry-crossing rule, holding window, and per-name cap
as the walk-forward research strategy.

Timestamp conventions
---------------------
* Inputs accept UTC-aware timestamps, ISO strings, or naive timestamps (treated
  as UTC).
* Returned timestamp fields (``val_start``, ``val_end``, ``as_of``,
  ``history_start``, ``history_end``, ``latest_ts``) and entry time lists are
  ISO-8601 UTC strings so the result can be persisted directly in JSON state.
* ``update_event_entries`` also accepts pandas ``Timestamp`` objects in
  ``entries``.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from hf.backtest import CostConfig, run_portfolio
from hf.event_carry import (
    EVENT_GRID,
    PERP_FEE,
    PERP_SLIPPAGE,
    _sharpe,
    build_event_weights,
    trend_mask,
    vwap_deviation,
)

BARS_PER_YEAR = 8760.0
"""Annualization factor for 1h bars (365 * 24)."""

_CONFIG_KEY_RE = re.compile(
    r"^vwap(?P<window>\d+)_th(?P<threshold>\d+(?:\.\d+)?)_h(?P<hold>\d+)_cap(?P<cap>\d+(?:\.\d+)?)$"
)

# Bars required before a trend filter emits a defined value (mirrors event_carry).
_TREND_WARMUP_BARS: dict[str, int] = {
    "none": 0,
    "sma1680": 400,
    "sma2400": 600,
    "ema1680": 840,
    "ema2400": 1200,
}

_MIN_VALIDATION_BARS = 24


# --------------------------------------------------------------------- config keys
def config_key(window: int, threshold: float, hold: int, cap: float) -> str:
    """Canonical key for one event config, e.g. ``vwap2_th0.020_h12_cap0.25``."""
    return f"vwap{int(window)}_th{float(threshold):.3f}_h{int(hold)}_cap{float(cap)}"


def parse_config_key(key: str) -> dict[str, Any]:
    """Parse a config key produced by :func:`config_key` into its fields."""
    match = _CONFIG_KEY_RE.match(str(key).strip())
    if not match:
        raise ValueError(
            f"Invalid event config key {key!r}; expected form 'vwap<W>_th<T>_h<H>_cap<C>'"
        )
    return {
        "key": str(key).strip(),
        "window": int(match.group("window")),
        "threshold": float(match.group("threshold")),
        "hold": int(match.group("hold")),
        "cap": float(match.group("cap")),
    }


# Backwards-friendly alias for callers that just want "a parsing helper".
parse_config = parse_config_key


def _coerce_config(item: Any) -> dict[str, Any]:
    """Normalize one config dict (or config key string) to the canonical shape."""
    if isinstance(item, str):
        return parse_config_key(item)
    if not isinstance(item, Mapping):
        raise TypeError(f"Unsupported event config entry: {item!r}")
    fields = ("window", "threshold", "hold", "cap")
    has_fields = all(field in item for field in fields)
    if has_fields:
        window = int(item["window"])
        threshold = float(item["threshold"])
        hold = int(item["hold"])
        cap = float(item["cap"])
        computed = config_key(window, threshold, hold, cap)
        key = str(item.get("key", computed))
        if key != computed:
            raise ValueError(
                f"Event config key {key!r} does not match its fields (expected {computed!r})"
            )
        config = {
            "key": key,
            "window": window,
            "threshold": threshold,
            "hold": hold,
            "cap": cap,
        }
    elif "key" in item:
        config = parse_config_key(str(item["key"]))
    else:
        raise ValueError(
            f"Event config must provide window/threshold/hold/cap or key; got {sorted(item)}"
        )
    if config["window"] < 1:
        raise ValueError(f"Config {config['key']}: window must be >= 1")
    if config["hold"] < 1:
        raise ValueError(f"Config {config['key']}: hold must be >= 1")
    if config["cap"] <= 0:
        raise ValueError(f"Config {config['key']}: cap must be positive")
    if not np.isfinite(config["threshold"]) or config["threshold"] < 0:
        raise ValueError(f"Config {config['key']}: threshold must be finite and >= 0")
    return config


def _normalize_configs(configs: Any) -> list[dict[str, Any]]:
    if configs is None:
        raise ValueError("configs must be a sequence of event configs (got None)")
    if isinstance(configs, Mapping):
        if "configs" not in configs:
            raise ValueError("configs mapping must contain a 'configs' list")
        configs = configs["configs"]
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in configs:
        config = _coerce_config(item)
        if config["key"] in seen:
            continue
        seen.add(config["key"])
        normalized.append(config)
    return normalized


# ----------------------------------------------------------------------- helpers
def _to_utc(value: Any, name: str = "timestamp") -> pd.Timestamp:
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:  # pragma: no cover - defensive
        raise ValueError(f"Cannot parse {name}={value!r} as a timestamp") from exc
    if ts is pd.NaT:
        raise ValueError(f"{name} must be a valid timestamp, got NaT")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _iso(value: Any) -> str:
    return _to_utc(value).isoformat()


def _normalize_panel(
    closes: pd.DataFrame, volumes: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(closes, pd.DataFrame) or not isinstance(volumes, pd.DataFrame):
        raise TypeError("closes and volumes must be pandas DataFrames")
    if closes.empty:
        raise ValueError("closes must not be empty")
    if volumes.empty:
        raise ValueError("volumes must not be empty")
    if list(volumes.columns) != list(closes.columns):
        volumes = volumes.reindex(columns=closes.columns)
    out_closes = closes.copy()
    out_volumes = volumes.copy()
    out_closes.index = pd.DatetimeIndex(
        pd.to_datetime(out_closes.index, utc=True), name="timestamp"
    )
    out_volumes.index = pd.DatetimeIndex(
        pd.to_datetime(out_volumes.index, utc=True), name="timestamp"
    )
    out_closes = out_closes[~out_closes.index.duplicated(keep="last")].sort_index()
    out_volumes = out_volumes[~out_volumes.index.duplicated(keep="last")].sort_index()
    out_closes = out_closes.astype(float)
    out_volumes = out_volumes.astype(float)
    out_volumes = out_volumes.reindex(index=out_closes.index, columns=out_closes.columns)
    return out_closes, out_volumes


def _bar_delta(index: pd.DatetimeIndex) -> pd.Timedelta:
    if len(index) < 2:
        return pd.Timedelta(hours=1)
    diffs = np.diff(index.asi8)
    return pd.Timedelta(int(np.median(diffs)), unit="ns")


def _check_trend_filter(trend_filter: Any) -> str:
    kind = "none" if trend_filter in (None, "") else str(trend_filter)
    if kind not in _TREND_WARMUP_BARS:
        raise ValueError(
            f"Unknown trend filter {trend_filter!r}; supported: {sorted(_TREND_WARMUP_BARS)}"
        )
    return kind


def _validate_grid(
    grid: Optional[Sequence[Sequence[Any]]],
) -> tuple[tuple[int, float, int, float], ...]:
    raw = EVENT_GRID if grid is None else grid
    parsed: list[tuple[int, float, int, float]] = []
    for entry in raw:
        if len(entry) != 4:
            raise ValueError(
                f"Each event grid row must be (window, threshold, hold, cap); got {entry!r}"
            )
        window, threshold, hold, cap = entry
        window_i, hold_i = int(window), int(hold)
        threshold_f, cap_f = float(threshold), float(cap)
        if window_i < 1 or hold_i < 1:
            raise ValueError(f"Grid window and hold must be >= 1; got {entry!r}")
        if not np.isfinite(threshold_f) or threshold_f < 0:
            raise ValueError(f"Grid threshold must be finite and >= 0; got {entry!r}")
        if not np.isfinite(cap_f) or cap_f <= 0:
            raise ValueError(f"Grid cap must be finite and positive; got {entry!r}")
        parsed.append((window_i, threshold_f, hold_i, cap_f))
    if not parsed:
        raise ValueError("Event grid must not be empty")
    return tuple(parsed)


# -------------------------------------------------------------------- selection
def select_event_configs(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    as_of: Any,
    top_k: int = 8,
    train_months: int = 12,
    val_months: int = 6,
    trend_filter: str = "ema2400",
    grid: Optional[Sequence[Sequence[Any]]] = None,
    cost_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Rank VWAP-dip event configs on a causal validation window ending at ``as_of``.

    Only bars with ``timestamp <= as_of`` are used. Every config in ``grid``
    (default :data:`hf.event_carry.EVENT_GRID`, 48 configs) is backtested over
    the available history with the shared causal portfolio backtester (perp
    fee 0.05% + slippage 0.02% per side, no funding), and ranked by the net
    Sharpe of its returns inside the validation window
    ``[as_of - val_months, as_of]`` (annualized with 8760 hourly bars). The
    top ``top_k`` configs are returned.

    ``train_months`` is accepted for parity with the research walk-forward
    config and echoed in the result; selection itself ranks on the validation
    window only and uses all available pre-``as_of`` bars for context/warmup.

    Returns
    -------
    dict
        ``configs`` (top-k list of ``{key, window, threshold, hold, cap, val_sharpe}``
        ordered by descending validation Sharpe), ``val_start``, ``val_end``,
        ``as_of``, ``top_k``, ``history_start``, ``history_end``, plus audit
        fields (``history_bars``, ``val_bars``, ``grid_size``, ``trend_filter``,
        ``cost_multiplier``, ``train_months``, ``val_months``).

    Raises
    ------
    ValueError
        If the data does not cover the validation window plus trend-filter
        warmup, or if inputs are invalid.
    """
    as_of_ts = _to_utc(as_of, "as_of")
    if int(top_k) < 1:
        raise ValueError("top_k must be >= 1")
    if int(val_months) < 1:
        raise ValueError("val_months must be >= 1")
    if int(train_months) < 0:
        raise ValueError("train_months must be >= 0")
    if not np.isfinite(cost_multiplier) or float(cost_multiplier) <= 0:
        raise ValueError("cost_multiplier must be finite and positive")
    trend_kind = _check_trend_filter(trend_filter)
    parsed_grid = _validate_grid(grid)

    closes_all, volumes_all = _normalize_panel(closes, volumes)
    closes_slice = closes_all.loc[closes_all.index <= as_of_ts]
    if closes_slice.empty:
        raise ValueError(
            f"Insufficient history: no kline bars at or before as_of={as_of_ts.isoformat()}"
        )
    volumes_slice = volumes_all.loc[closes_slice.index]

    history_start = pd.Timestamp(closes_slice.index.min())
    history_end = pd.Timestamp(closes_slice.index.max())
    val_end = as_of_ts
    val_start = val_end - pd.DateOffset(months=int(val_months))
    bar_delta = _bar_delta(closes_slice.index)
    warmup_bars = _TREND_WARMUP_BARS[trend_kind]
    warmup = bar_delta * warmup_bars

    if trend_kind != "none" and "BTCUSDT" not in closes_slice.columns:
        raise ValueError(f"closes must include BTCUSDT to evaluate trend_filter={trend_kind!r}")

    earliest_required = val_start - warmup
    if history_start > earliest_required:
        raise ValueError(
            "Insufficient history for event selection: need bars from at or before "
            f"{earliest_required.isoformat()} (val_start={val_start.isoformat()} minus "
            f"{warmup_bars}-bar warmup for trend_filter={trend_kind!r}), but earliest bar "
            f"is {history_start.isoformat()}; extend history or reduce val_months."
        )
    validation_index = closes_slice.index[closes_slice.index >= val_start]
    if len(validation_index) < _MIN_VALIDATION_BARS:
        raise ValueError(
            "Insufficient history for event selection: validation window "
            f"[{val_start.isoformat()}, {val_end.isoformat()}] contains only "
            f"{len(validation_index)} bars (need >= {_MIN_VALIDATION_BARS})."
        )

    windows = sorted({config[0] for config in parsed_grid})
    deviations = {window: vwap_deviation(closes_slice, volumes_slice, window) for window in windows}
    mask = None
    if trend_kind != "none":
        mask = trend_mask(closes_slice["BTCUSDT"], trend_kind)
    cost = CostConfig(
        fee_rate=PERP_FEE * float(cost_multiplier),
        slippage=PERP_SLIPPAGE * float(cost_multiplier),
    )

    ranked_rows: list[dict[str, Any]] = []
    for window, threshold, hold, cap in parsed_grid:
        key = config_key(window, threshold, hold, cap)
        weights, _ = build_event_weights(deviations[window], threshold, hold, cap, mask=mask)
        result = run_portfolio(
            closes_slice,
            weights,
            funding=None,
            cost=cost,
            name=key,
        )
        val_returns = result.returns.loc[val_start:as_of_ts]
        val_sharpe = float(_sharpe(val_returns, BARS_PER_YEAR))
        ranked_rows.append(
            {
                "key": key,
                "window": int(window),
                "threshold": float(threshold),
                "hold": int(hold),
                "cap": float(cap),
                "val_sharpe": val_sharpe,
            }
        )

    ranked = sorted(ranked_rows, key=lambda row: (-row["val_sharpe"], row["key"]))
    selected = [dict(row) for row in ranked[: int(top_k)]]

    return {
        "configs": selected,
        "val_start": val_start.isoformat(),
        "val_end": val_end.isoformat(),
        "as_of": as_of_ts.isoformat(),
        "top_k": int(top_k),
        "history_start": history_start.isoformat(),
        "history_end": history_end.isoformat(),
        "history_bars": int(len(closes_slice)),
        "val_bars": int(len(validation_index)),
        "grid_size": int(len(parsed_grid)),
        "trend_filter": trend_kind,
        "cost_multiplier": float(cost_multiplier),
        "train_months": int(train_months),
        "val_months": int(val_months),
    }


# ----------------------------------------------------------------- live entries
def _normalize_entries(
    entries: Optional[Mapping[str, Mapping[str, Sequence[Any]]]],
) -> dict[str, dict[str, list[pd.Timestamp]]]:
    if entries is None:
        return {}
    if not isinstance(entries, Mapping):
        raise TypeError("entries must be a mapping config_key -> symbol -> timestamps")
    normalized: dict[str, dict[str, list[pd.Timestamp]]] = {}
    for key, by_symbol in entries.items():
        if not isinstance(by_symbol, Mapping):
            raise TypeError(f"entries[{key!r}] must be a mapping symbol -> timestamps")
        symbol_map: dict[str, list[pd.Timestamp]] = {}
        for symbol, timestamps in by_symbol.items():
            if timestamps is None:
                continue
            if isinstance(timestamps, (str, pd.Timestamp)):
                timestamps = [timestamps]
            parsed = sorted({_to_utc(ts, f"entries[{key}][{symbol}]") for ts in timestamps})
            if parsed:
                symbol_map[str(symbol)] = parsed
        if symbol_map:
            normalized[str(key)] = symbol_map
    return normalized


def update_event_entries(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    entries: Optional[Mapping[str, Mapping[str, Sequence[Any]]]],
    configs: Any,
    latest_ts: Any,
    trend_filter: str = "ema2400",
    replay_start: Any = None,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, float], dict[str, Any]]:
    """Advance the VWAP-dip event state machine to the bar at ``latest_ts``.

    Trigger rule at ``latest_ts`` (identical to the research entry rule): for
    each config, a symbol fires when ``dev_t < -threshold`` and
    ``dev_{t-1} >= -threshold`` (a crossing below the threshold), and the BTC
    trend mask is true at ``latest_ts``. An entry is appended once per
    config/symbol/bar (repeated calls for the same bar are idempotent).

    Entries are then pruned so that only bars with
    ``0 <= latest_idx - entry_idx < hold`` remain active. For each config, the
    active symbols share weight ``1 / n_active`` each, capped at the config's
    ``cap``; weights are averaged across the supplied configs, i.e.
    ``weights[symbol] += per_config_weight / len(configs)``.

    Only bars with ``timestamp <= latest_ts`` influence the result (the inputs
    are sliced before any indicator is computed), so future data cannot leak.

    Parameters
    ----------
    closes, volumes:
        Aligned panels (columns = event universe symbols). ``BTCUSDT`` is
        required when ``trend_filter`` is not ``"none"``.
    entries:
        Prior state ``config_key -> symbol -> list of ISO timestamps`` (also
        accepts ``pd.Timestamp`` values). Not mutated.
    configs:
        Selected config list from :func:`select_event_configs`, the full
        selection dict, config-key strings, or config dicts.
    latest_ts:
        Open time of the bar being processed; must exist in ``closes.index``.
    trend_filter:
        BTC regime filter name (e.g. ``"ema2400"``) or ``"none"``.
    replay_start:
        Optional timestamp of the last bar already processed by the engine.
        When given, crossings are evaluated for every bar strictly after
        ``replay_start`` up to ``latest_ts`` (bounded by the hold windows at
        ``latest_ts``), so a short outage or restart does not lose event
        entries. ``None`` evaluates only ``latest_ts``.

    Returns
    -------
    entries:
        Pruned state for the *current* configs only (stale config keys are
        dropped). Empty configs/symbols are omitted.
    weights:
        Sparse target weights per symbol (positive entries only), summing to
        the event-sleeve gross target.
    diagnostics:
        ``new_entries`` (list of ``{config_key, symbol, ts}`` actually added on
        this bar), ``active_counts`` (config_key -> active symbol count),
        ``weights`` (copy of ``weights``), ``trend_ok`` (bool at ``latest_ts``),
        and ``latest_ts`` (ISO string).
    """
    latest = _to_utc(latest_ts, "latest_ts")
    config_list = _normalize_configs(configs)
    trend_kind = _check_trend_filter(trend_filter)
    closes_all, volumes_all = _normalize_panel(closes, volumes)

    closes_slice = closes_all.loc[closes_all.index <= latest]
    if closes_slice.empty or latest not in closes_slice.index:
        raise ValueError(
            f"latest_ts {latest.isoformat()} is not present in closes index; "
            f"bars at or before latest_ts: {len(closes_slice)}"
        )
    volumes_slice = volumes_all.loc[closes_slice.index]
    # ``latest`` is in the sorted slice, so it is its final bar.
    latest_idx = closes_slice.index.get_loc(latest)
    if isinstance(latest_idx, slice):  # pragma: no cover - duplicate index guard
        latest_idx = int(latest_idx.stop) - 1

    if trend_kind == "none":
        trend_ok = True
        mask_series = None
    else:
        if "BTCUSDT" not in closes_slice.columns:
            raise ValueError(f"closes must include BTCUSDT to evaluate trend_filter={trend_kind!r}")
        mask_series = trend_mask(closes_slice["BTCUSDT"], trend_kind)
        mask_value = mask_series.loc[latest] if latest in mask_series.index else False
        trend_ok = bool(mask_value) if pd.notna(mask_value) else False

    prior = _normalize_entries(entries)
    symbols = list(closes_slice.columns)
    windows = sorted({config["window"] for config in config_list})
    deviations = {window: vwap_deviation(closes_slice, volumes_slice, window) for window in windows}

    latest_iso = latest.isoformat()
    if replay_start is None:
        replay_indices = [int(latest_idx)]
    else:
        replay_from = _to_utc(replay_start, "replay_start")
        first = int(closes_slice.index.searchsorted(replay_from, side="right"))
        replay_indices = list(range(max(1, first), int(latest_idx) + 1))
    n_configs = len(config_list)
    entries_out: dict[str, dict[str, list[str]]] = {}
    weights: dict[str, float] = {}
    active_counts: dict[str, int] = {}
    new_entries: list[dict[str, str]] = []

    for config in config_list:
        key = config["key"]
        window = config["window"]
        threshold = config["threshold"]
        hold = config["hold"]
        cap = config["cap"]
        deviation = deviations[window]
        existing = prior.get(key, {})

        kept_symbols: dict[str, list[str]] = {}
        for symbol in symbols:
            timestamps = list(existing.get(symbol, []))
            for bar_index in replay_indices:
                if bar_index < 1 or bar_index >= len(deviation):
                    continue
                trend_at_bar = (
                    True
                    if mask_series is None
                    else (
                        bool(mask_series.iloc[bar_index])
                        if pd.notna(mask_series.iloc[bar_index])
                        else False
                    )
                )
                if not trend_at_bar:
                    continue
                current = (
                    float(deviation.iloc[bar_index][symbol])
                    if symbol in deviation.columns
                    else np.nan
                )
                previous = (
                    float(deviation.iloc[bar_index - 1][symbol])
                    if symbol in deviation.columns
                    else np.nan
                )
                triggered = bool(
                    np.isfinite(current)
                    and np.isfinite(previous)
                    and current < -threshold
                    and previous >= -threshold
                )
                bar_ts = closes_slice.index[bar_index]
                if triggered and bar_ts not in timestamps:
                    timestamps.append(bar_ts)
                    new_entries.append(
                        {"config_key": key, "symbol": symbol, "ts": bar_ts.isoformat()}
                    )
            # Prune: keep only entries whose bar is still inside the hold window.
            active: list[pd.Timestamp] = []
            for ts in sorted(set(timestamps)):
                if ts not in closes_slice.index:
                    continue
                position = closes_slice.index.get_loc(ts)
                if isinstance(position, slice):  # pragma: no cover - duplicate index guard
                    position = int(position.stop) - 1
                if 0 <= latest_idx - int(position) < hold:
                    active.append(ts)
            if active:
                kept_symbols[symbol] = [ts.isoformat() for ts in active]

        if kept_symbols:
            entries_out[key] = kept_symbols
        n_active = len(kept_symbols)
        active_counts[key] = n_active
        if n_active == 0 or n_configs == 0:
            continue
        per_symbol_weight = min(1.0 / n_active, cap)
        share = per_symbol_weight / n_configs
        for symbol in kept_symbols:
            weights[symbol] = weights.get(symbol, 0.0) + share

    weights_out = {
        symbol: float(weight) for symbol, weight in sorted(weights.items()) if weight > 0
    }
    diagnostics: dict[str, Any] = {
        "new_entries": new_entries,
        "active_counts": active_counts,
        "weights": dict(weights_out),
        "trend_ok": bool(trend_ok),
        "latest_ts": latest_iso,
    }
    return entries_out, weights_out, diagnostics


__all__ = [
    "BARS_PER_YEAR",
    "config_key",
    "parse_config",
    "parse_config_key",
    "select_event_configs",
    "update_event_entries",
]
