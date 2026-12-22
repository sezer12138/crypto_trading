"""Carry-anchored medium/high-frequency event strategy.

Two sleeves are combined:

1. **Delta-neutral funding carry** — static long spot / short perp basket on
   BTC and ETH, collecting funding while hedging price risk. Fully collateralised;
   ``carry_gross`` controls how much of the equity is deployed (1.0 = 0.5 spot +
   0.5 short perp; ~1.67 = 0.833 spot + 0.833 short perp with 20% perp margin).
2. **VWAP-dip event ensemble** — long-only mean-reversion events after sharp
   short-horizon drops (VWAP deviation < -threshold). A walk-forward top-K
   ensemble of event parameterisations, optionally filtered by a BTC trend
   regime, selected only on validation windows.

The combined strategy is evaluated on daily returns with realistic taker costs
and historical funding. All signals are causal: a weight decided at the close of
bar ``t`` earns the bar ``t + 1`` return.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from hf.backtest import CostConfig, PortfolioResult, run_portfolio
from hf.carry import (
    evaluate_pair,
    load_pair_panel,
    run_pair_portfolio,
    static_basket_weights,
)
from hf.data import CANDIDATES, funding_matrix, load_full
from hf.portfolio import series_metrics

PERP_FEE = 0.0005
PERP_SLIPPAGE = 0.0002
SPOT_FEE = 0.0010
SPOT_SLIPPAGE = 0.0002

EVENT_GRID: tuple[tuple[int, float, int, float], ...] = tuple(
    (window, threshold, hold, cap)
    for window in (2, 4)
    for threshold in (0.02, 0.025, 0.03, 0.04)
    for hold in (4, 12, 24)
    for cap in (0.25, 0.5)
)


def _sharpe(x: pd.Series, periods: float) -> float:
    x = x.dropna()
    if len(x) < 2 or x.std() == 0:
        return -9.0
    return float(x.mean() / x.std() * math.sqrt(periods))


def validation_window(
    returns: pd.Series, val_start: pd.Timestamp, test_start: pd.Timestamp
) -> pd.Series:
    """Return validation returns with the first test bar excluded.

    ``Series.loc[a:b]`` is inclusive on both ends.  The walk-forward test window
    starts at ``test_start``, so leaving that row in the validation score would
    leak one test observation into model selection.
    """
    window = returns.loc[val_start:test_start]
    return window.iloc[:-1] if len(window) else window


@dataclass(frozen=True)
class EventEnsembleConfig:
    """Walk-forward configuration for the VWAP-dip event ensemble."""

    trend_filter: str = "ema2400"  # none, sma1680, sma2400, ema2400
    entry_delay: int = 0
    top_k: int = 8
    train_months: int = 12
    val_months: int = 6
    test_months: int = 6
    step_months: int = 6
    cost_multiplier: float = 1.0
    start: str = "2020-10-16"
    grid: tuple[tuple[int, float, int, float], ...] = EVENT_GRID


@dataclass
class EventEnsembleResult:
    """Stitched OOS returns, fold selections, and event/trade diagnostics."""

    returns: pd.Series
    folds: list[dict] = field(default_factory=list)
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    activity: dict[str, float] = field(default_factory=dict)
    config: EventEnsembleConfig = field(default_factory=EventEnsembleConfig)


@dataclass
class CombinedResult:
    """Combined carry + event strategy result."""

    daily: pd.DataFrame
    carry: PortfolioResult
    event: EventEnsembleResult
    metrics: dict[str, float]
    metrics_2x: dict[str, float]
    yearly: pd.DataFrame
    monthly: pd.Series
    config: dict


def vwap_deviation(closes: pd.DataFrame, volumes: pd.DataFrame, window: int) -> pd.DataFrame:
    """Close relative to a trailing volume-weighted average price."""
    min_periods = max(1, window // 2)
    pv = (closes * volumes).rolling(window, min_periods=min_periods).sum()
    vv = volumes.rolling(window, min_periods=min_periods).sum()
    return closes / (pv / vv) - 1.0


def trend_mask(btc_close: pd.Series, kind: str) -> pd.Series:
    """Causal risk filter: only take long dip events in a BTC uptrend."""
    if kind in ("none", "", None):
        return pd.Series(True, index=btc_close.index)
    if kind == "sma1680":
        return btc_close > btc_close.rolling(1680, min_periods=400).mean()
    if kind == "sma2400":
        return btc_close > btc_close.rolling(2400, min_periods=600).mean()
    if kind == "ema2400":
        return btc_close > btc_close.ewm(span=2400, min_periods=1200, adjust=False).mean()
    if kind == "ema1680":
        return btc_close > btc_close.ewm(span=1680, min_periods=840, adjust=False).mean()
    raise ValueError(f"Unknown trend filter: {kind}")


def build_event_weights(
    dev: pd.DataFrame,
    threshold: float,
    hold: int,
    max_weight: float,
    mask: Optional[pd.Series] = None,
    entry_delay: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (target weights, entry flags) for one VWAP-dip event config.

    Entries fire on a crossing below ``-threshold``. The position is held for
    ``hold`` bars; simultaneous events share the available gross equally, and
    each symbol is capped at ``max_weight``.
    """
    cond = dev < -threshold
    raw = (cond & ~cond.shift(1, fill_value=False)).astype(float)
    if mask is not None:
        raw = raw.mul(mask.reindex(raw.index).fillna(False).astype(float), axis=0)
    if entry_delay:
        raw = raw.shift(entry_delay).fillna(0.0)
    active = raw.rolling(hold, min_periods=1).max()
    nactive = active.sum(axis=1)
    weights = active.div(nactive.replace(0.0, np.nan), axis=0).fillna(0.0)
    weights = weights.clip(upper=max_weight)
    return weights, raw


def make_walk_forward_folds(
    index: pd.DatetimeIndex,
    train_months: int = 12,
    val_months: int = 6,
    test_months: int = 6,
    step_months: int = 6,
    start: str = "2020-10-16",
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Return (validation_start, test_start, test_end) tuples for rolling folds.

    If the data end falls inside the next six-month test window, the final
    partial window is included (validation still ends before test_start).  This
    lets a refreshed backtest run through the latest available data without
    discarding the most recent weeks.
    """
    folds: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    cur = pd.Timestamp(start, tz="UTC")
    data_end = index.max() + pd.Timedelta(days=1)
    while True:
        train_end = cur + pd.DateOffset(months=train_months)
        val_end = train_end + pd.DateOffset(months=val_months)
        test_end = val_end + pd.DateOffset(months=test_months)
        if val_end >= data_end:
            break
        folds.append((train_end, val_end, min(test_end, data_end)))
        if test_end > data_end:
            break
        cur = cur + pd.DateOffset(months=step_months)
    return folds


def run_event_ensemble(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    funding: pd.DataFrame,
    config: EventEnsembleConfig,
) -> EventEnsembleResult:
    """Run the walk-forward VWAP-dip ensemble and return stitched OOS returns."""
    index = closes.index
    btc = closes["BTCUSDT"]
    mask = trend_mask(btc, config.trend_filter)
    devs = {w: vwap_deviation(closes, volumes, w) for w in (2, 4)}
    cost = CostConfig(
        fee_rate=PERP_FEE * config.cost_multiplier,
        slippage=PERP_SLIPPAGE * config.cost_multiplier,
    )

    returns: dict[tuple[int, float, int, float], pd.Series] = {}
    for cfg in config.grid:
        window, threshold, hold, cap = cfg
        weights, _ = build_event_weights(
            devs[window], threshold, hold, cap, mask, config.entry_delay
        )
        res = run_portfolio(closes, weights, funding=funding, cost=cost)
        returns[cfg] = res.returns

    folds = make_walk_forward_folds(
        index,
        train_months=config.train_months,
        val_months=config.val_months,
        test_months=config.test_months,
        step_months=config.step_months,
        start=config.start,
    )
    oos_parts: list[pd.Series] = []
    fold_info: list[dict] = []
    trade_rows: list[dict] = []

    for i, (val_start, test_start, test_end) in enumerate(folds):
        # Selection uses ONLY the validation window (never the test window).
        val_scores = {
            cfg: _sharpe(validation_window(returns[cfg], val_start, test_start), 365 * 24)
            for cfg in config.grid
        }
        selected = sorted(val_scores, key=val_scores.get, reverse=True)[: config.top_k]
        part = pd.concat([returns[cfg].loc[test_start:test_end] for cfg in selected], axis=1)
        ensemble = part.mean(axis=1)
        oos_parts.append(ensemble)
        fold_info.append(
            {
                "fold": i,
                "val_start": val_start,
                "test_start": test_start,
                "test_end": test_end,
                "selected": [list(cfg) for cfg in selected],
                "val_sharpe_best": val_scores[selected[0]],
                "test_sharpe": _sharpe(ensemble, 365 * 24),
            }
        )
        # Rebuild event rows for selected configs during the test window.
        for cfg in selected:
            window, threshold, hold, cap = cfg
            _, raw = build_event_weights(
                devs[window], threshold, hold, cap, mask, config.entry_delay
            )
            raw_test = raw.loc[test_start:test_end]
            for symbol in closes.columns:
                entry_times = raw_test.index[raw_test[symbol] > 0]
                for entry_time in entry_times:
                    pos = index.get_loc(entry_time)
                    exit_pos = pos + hold
                    if exit_pos >= len(index):
                        continue
                    entry_price = float(closes[symbol].iloc[pos])
                    exit_time = index[exit_pos]
                    exit_price = float(closes[symbol].iloc[exit_pos])
                    if not np.isfinite(entry_price) or not np.isfinite(exit_price):
                        continue
                    trade_rows.append(
                        {
                            "fold": i,
                            "config": f"vwap{window}_th{threshold:.3f}_h{hold}_cap{cap}",
                            "vwap_hours": window,
                            "threshold": threshold,
                            "hold_bars": hold,
                            "cap": cap,
                            "symbol": symbol,
                            "entry_time": entry_time,
                            "exit_time": exit_time,
                            "entry_price": entry_price,
                            "exit_price": exit_price,
                            "return_pct": (exit_price / entry_price - 1.0) * 100.0,
                        }
                    )

    oos = pd.concat(oos_parts).sort_index()
    oos = oos[~oos.index.duplicated(keep="first")]
    trades = pd.DataFrame(trade_rows)
    test_days = sum(
        (test_end - test_start).total_seconds() / 86400.0 for _, test_start, test_end in folds
    )
    activity: dict[str, float] = {}
    if len(trades):
        activity = {
            "entries": int(len(trades)),
            "entries_per_day": float(len(trades) / test_days) if test_days else 0.0,
            "entries_per_month": float(len(trades) / max(test_days / 30.4, 1e-9)),
            "median_hold_hours": float(trades["hold_bars"].median()),
            "mean_hold_hours": float(trades["hold_bars"].mean()),
            "long_share": 1.0,
            "symbols": int(trades["symbol"].nunique()),
        }
    return EventEnsembleResult(
        returns=oos,
        folds=fold_info,
        trades=trades,
        activity=activity,
        config=config,
    )


def run_carry_sleeve(
    symbols: Sequence[str] = ("BTCUSDT", "ETHUSDT"),
    carry_gross: Optional[float] = None,
    cost_multiplier: float = 1.0,
    cache_dir: str | Path = "data/historical",
) -> PortfolioResult:
    """Static equal-weight delta-neutral spot/perp carry on the given symbols."""
    panel = load_pair_panel(list(symbols), interval="1h", days=3650, cache_dir=cache_dir)
    spot_w, perp_w = static_basket_weights(
        panel, list(symbols), margin_fraction=0.20, gross=carry_gross
    )
    result = run_pair_portfolio(
        panel,
        spot_w,
        perp_w,
        cost_multiplier=cost_multiplier,
        name="delta_neutral_carry",
    )
    return result.portfolio


def _combine_returns(
    carry_returns: pd.Series,
    event_returns: pd.Series,
    carry_weight: float,
    event_weight: float,
    core_returns: Optional[pd.Series] = None,
    core_weight: float = 0.0,
) -> pd.DataFrame:
    """Align sleeves and build a daily combined return/equity frame."""
    daily = pd.DataFrame(
        {
            "carry": carry_returns.resample("1D").sum(),
            "event": event_returns.resample("1D").sum(),
        }
    )
    if core_returns is not None and core_weight > 0:
        daily["core"] = core_returns.resample("1D").sum()
    daily = daily.dropna(how="any")
    total = carry_weight + event_weight + (core_weight if core_returns is not None else 0.0)
    if abs(total - 1.0) > 1e-6:
        raise ValueError("Sleeve weights must sum to 1.0")
    daily["combined"] = carry_weight * daily["carry"] + event_weight * daily["event"]
    if "core" in daily:
        daily["combined"] = daily["combined"] + core_weight * daily["core"]
    daily["equity"] = (1.0 + daily["combined"]).cumprod()
    return daily


def run_combined_strategy(
    carry_weight: float = 0.70,
    event_weight: float = 0.30,
    carry_symbols: Sequence[str] = ("BTCUSDT", "ETHUSDT"),
    carry_gross: Optional[float] = None,
    event_config: Optional[EventEnsembleConfig] = None,
    cost_multiplier: float = 1.0,
    core_returns: Optional[pd.Series] = None,
    core_weight: float = 0.0,
    cache_dir: str | Path = "data/historical",
) -> CombinedResult:
    """Run the full carry-anchored event strategy."""
    event_config = event_config or EventEnsembleConfig(cost_multiplier=cost_multiplier)
    frames = {s: load_full(s, "1h", 3650, "perp", cache_dir) for s in CANDIDATES}
    closes = pd.concat({s: f["close"] for s, f in frames.items()}, axis=1).sort_index()
    closes.index = pd.to_datetime(closes.index, utc=True)
    volumes = pd.concat({s: f["volume"] for s, f in frames.items()}, axis=1).sort_index()
    volumes.index = pd.to_datetime(volumes.index, utc=True)
    funding = funding_matrix(CANDIDATES, closes.index, 3650, cache_dir)

    event = run_event_ensemble(closes, volumes, funding, event_config)
    carry = run_carry_sleeve(
        carry_symbols, carry_gross=carry_gross, cost_multiplier=cost_multiplier, cache_dir=cache_dir
    )
    daily = _combine_returns(
        carry.returns, event.returns, carry_weight, event_weight, core_returns, core_weight
    )
    daily.index = pd.to_datetime(daily.index, utc=True)

    metrics = series_metrics(daily["combined"])
    # 2x cost stress: carry and event costs both doubled.
    event_2x = run_event_ensemble(
        closes,
        volumes,
        funding,
        EventEnsembleConfig(
            trend_filter=event_config.trend_filter,
            entry_delay=event_config.entry_delay,
            top_k=event_config.top_k,
            train_months=event_config.train_months,
            val_months=event_config.val_months,
            test_months=event_config.test_months,
            step_months=event_config.step_months,
            cost_multiplier=event_config.cost_multiplier * 2.0,
            start=event_config.start,
            grid=event_config.grid,
        ),
    )
    carry_2x = run_carry_sleeve(
        carry_symbols,
        carry_gross=carry_gross,
        cost_multiplier=2.0,
        cache_dir=cache_dir,
    )
    daily_2x = _combine_returns(
        carry_2x.returns, event_2x.returns, carry_weight, event_weight, core_returns, core_weight
    )
    metrics_2x = series_metrics(daily_2x["combined"])

    yearly_frames = {}
    for column in daily.columns:
        if column in ("equity",):
            continue
        eq = (1.0 + daily[column]).cumprod()
        yearly_frames[column] = eq.resample("YE").last().pct_change()
        first = eq.resample("YE").last().index[0]
        yearly_frames[column].iloc[0] = eq.loc[:first].iloc[-1] / eq.iloc[0] - 1.0
    yearly = pd.DataFrame(yearly_frames)
    monthly = daily["combined"].resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)

    config = {
        "carry_weight": carry_weight,
        "event_weight": event_weight,
        "core_weight": core_weight,
        "carry_symbols": list(carry_symbols),
        "carry_gross": carry_gross if carry_gross is not None else "margin_optimized",
        "trend_filter": event_config.trend_filter,
        "entry_delay": event_config.entry_delay,
        "top_k": event_config.top_k,
        "train_months": event_config.train_months,
        "val_months": event_config.val_months,
        "test_months": event_config.test_months,
        "step_months": event_config.step_months,
        "cost_multiplier": cost_multiplier,
        "oos_start": str(daily.index.min()),
        "oos_end": str(daily.index.max()),
        "folds": event.folds,
    }
    return CombinedResult(
        daily=daily,
        carry=carry,
        event=event,
        metrics=metrics,
        metrics_2x=metrics_2x,
        yearly=yearly,
        monthly=monthly,
        config=config,
    )
