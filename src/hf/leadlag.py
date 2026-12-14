"""Lead-lag, pairs/residual mean-reversion and intraday seasonality research.

This module implements the strategy family helpers for the ``leadlag`` research
stream.  It deliberately uses only causal information: every signal at bar
``t`` is computed from data available at the close of bar ``t`` and is consumed
by :func:`hf.backtest.run_portfolio` for the bar ``t + 1`` return.

Three families are covered:

* Lead-lag: BTC/ETH short-horizon returns or taker flow used to trade an alt
  basket, plus a cross-sectional residual catch-up variant.
* Pairs / residual mean reversion: log-spread z-score pairs and rolling-beta
  residual z-score mean reversion against BTC.
* Intraday seasonality: day-of-week, hour-of-day blocks, session/overnight
  momentum and opening-range volatility breakouts around fixed UTC windows.

All final metrics are produced with the shared :mod:`hf.backtest` toolkit
(``run_portfolio``, ``CostConfig`` and ``period_metrics``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from hf.backtest import (
    CostConfig,
    PortfolioResult,
    apply_gross_cap,
    bars_per_year,
    period_metrics,
    run_portfolio,
)
from hf.data import (
    CANDIDATES,
    DEFAULT_UNIVERSE,
    closes_from_frames,
    funding_matrix,
    load_full,
)
from hf.signals import apply_rebalance, cross_sectional_zscore

LOGGER = logging.getLogger("hf.leadlag")

INTERVAL_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240}

# Base transaction cost assumptions from HF_STRATEGY_RESEARCH.md.
PERP_FEE = 0.0005
PERP_SLIPPAGE = 0.0002
SPOT_FEE = 0.0010
SPOT_SLIPPAGE = 0.0002


# --------------------------------------------------------------------------- data
@dataclass
class MarketData:
    """Aligned enriched market panels used by the lead-lag stream."""

    interval: str
    minutes: int
    days: int
    symbols: list[str]
    closes: pd.DataFrame
    returns: pd.DataFrame
    highs: pd.DataFrame
    lows: pd.DataFrame
    quote_volume: pd.DataFrame
    taker_imbalance: pd.DataFrame
    funding: pd.DataFrame
    frames: dict[str, pd.DataFrame] = field(repr=False)
    has_taker: bool = True


def _legacy_frame(
    symbol: str, interval: str, days: int, kind: str, cache_dir: str | Path
) -> Optional[pd.DataFrame]:
    """Load a legacy OHLCV-only cache (``<kind>_<SYM>_<interval>_<days>d.csv``)."""
    path = Path(cache_dir) / f"{kind}_{symbol.upper()}_{interval}_{days}d.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame.index.name = "timestamp"
    for column in ("quote_volume", "trades", "taker_buy_base", "taker_buy_quote"):
        if column not in frame.columns:
            frame[column] = np.nan
    return frame.sort_index()


def load_market(
    symbols: Sequence[str],
    interval: str,
    days: int,
    kind: str = "perp",
    cache_dir: str | Path = "data/historical",
    prefer_legacy: bool = False,
) -> MarketData:
    """Load an aligned market panel, falling back to legacy OHLCV caches.

    Enriched files (``perp_full_*``) are preferred unless ``prefer_legacy`` is
    set.  Legacy ``perp_<SYM>_<interval>_<days>d.csv`` files supply the long
    2019-2026 1h/4h history when enriched files are not yet available.
    """
    if interval not in INTERVAL_MINUTES:
        raise ValueError(f"Unsupported interval: {interval}")
    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        sym = symbol.upper()
        frame: Optional[pd.DataFrame] = None
        if prefer_legacy:
            frame = _legacy_frame(sym, interval, days, kind, cache_dir)
        if frame is None:
            try:
                frame = load_full(sym, interval, days, kind, cache_dir)
            except FileNotFoundError:
                frame = _legacy_frame(sym, interval, days, kind, cache_dir)
        if frame is None:
            LOGGER.warning("Missing %s %s %s data", kind, sym, interval)
            continue
        frames[sym] = frame
    if not frames:
        raise FileNotFoundError(
            f"No data loaded for {kind} {interval} {days}d; run scripts/fetch_hf_data.py"
        )
    present = list(frames)
    closes = closes_from_frames(frames)
    highs = pd.concat({s: f["high"] for s, f in frames.items()}, axis=1).sort_index()
    lows = pd.concat({s: f["low"] for s, f in frames.items()}, axis=1).sort_index()
    quotes = pd.concat({s: f["quote_volume"] for s, f in frames.items()}, axis=1).sort_index()
    imbalance = pd.concat(
        {
            s: 2.0 * f["taker_buy_quote"] / f["quote_volume"].replace(0.0, np.nan) - 1.0
            for s, f in frames.items()
        },
        axis=1,
    ).sort_index()
    imbalance = imbalance.clip(-1.0, 1.0).fillna(0.0)
    has_taker = bool(any(f["taker_buy_quote"].notna().any() for f in frames.values()))
    funding = funding_matrix(present, closes.index, days, cache_dir=cache_dir)
    returns = closes.pct_change(fill_method=None).where(closes.notna(), 0.0).fillna(0.0)
    return MarketData(
        interval=interval,
        minutes=INTERVAL_MINUTES[interval],
        days=days,
        symbols=present,
        closes=closes,
        returns=returns,
        highs=highs,
        lows=lows,
        quote_volume=quotes,
        taker_imbalance=imbalance,
        funding=funding,
        frames=frames,
        has_taker=has_taker,
    )


def make_cost(multiplier: float = 1.0, kind: str = "perp") -> CostConfig:
    """Build a per-side cost configuration (1x or 2x stress)."""
    fee = PERP_FEE if kind == "perp" else SPOT_FEE
    slip = PERP_SLIPPAGE if kind == "perp" else SPOT_SLIPPAGE
    return CostConfig(fee_rate=fee * multiplier, slippage=slip * multiplier)


# ------------------------------------------------------------------- diagnostics
def trade_statistics(weights: pd.DataFrame, interval_minutes: int) -> dict[str, float]:
    """Derive turnover-free trade frequency and holding statistics from weights.

    A trade is a maximal run of a non-zero position with a constant sign.  A
    sign flip counts as a new trade (the old position is closed and the new one
    opened at the same timestamp).  Holdings are measured in minutes.
    """
    if weights.empty:
        return {}
    w = weights.fillna(0.0).to_numpy(dtype=float)
    nz = np.abs(w) > 1e-12
    signed = np.sign(w) * nz
    index = weights.index
    total_days = max(
        (index[-1] - index[0]).total_seconds() / 86400.0 + interval_minutes / 1440.0,
        1e-9,
    )
    trades = 0
    flips = 0
    holds: list[np.ndarray] = []
    for j in range(signed.shape[1]):
        col = signed[:, j]
        if not nz[:, j].any():
            continue
        change = np.flatnonzero(col[1:] != col[:-1]) + 1
        starts = np.r_[0, change]
        ends = np.r_[change, len(col)]
        run_values = col[starts]
        active = run_values != 0
        trades += int(active.sum())
        if active.any():
            holds.append((ends - starts)[active] * interval_minutes)
        if col.size > 1:
            flips += int(((col[1:] * col[:-1]) < 0).sum())
    hold_all = np.concatenate(holds) if holds else np.array([], dtype=float)
    gross = np.abs(w).sum(axis=1)
    invested = gross > 1e-12
    long_gross = np.where(w > 0, w, 0.0).sum(axis=1)
    return {
        "trades": float(trades),
        "trades_per_day": float(trades / total_days),
        "flips_per_day": float(flips / total_days),
        "median_holding_hours": float(np.median(hold_all) / 60.0) if hold_all.size else 0.0,
        "p90_holding_hours": (float(np.percentile(hold_all, 90) / 60.0) if hold_all.size else 0.0),
        "avg_gross_exposure": float(gross.mean()),
        "pct_bars_invested": float(invested.mean() * 100.0),
        "long_share": float(long_gross.sum() / gross.sum() if gross.sum() > 0 else 0.0),
        "short_share": float((gross - long_gross).sum() / gross.sum() if gross.sum() > 0 else 0.0),
        "turnover_daily": float(np.abs(np.diff(w, axis=0)).sum(axis=1).mean()),
    }


def leg_attribution(result: PortfolioResult) -> dict[str, float]:
    """Annualized gross return split into long and short legs plus market beta."""
    years = max(float(result.metrics.get("years", 1.0)), 1e-9)
    w = result.weights.shift(1).fillna(0.0)
    pnl = w * result.asset_returns
    long_pnl = float(pnl.where(w > 0, 0.0).sum(axis=1).sum() / years)
    short_pnl = float(pnl.where(w < 0, 0.0).sum(axis=1).sum() / years)
    stats = {
        "long_leg_annual_pct": long_pnl * 100.0,
        "short_leg_annual_pct": short_pnl * 100.0,
    }
    if "BTCUSDT" in result.closes.columns:
        btc = (
            result.closes["BTCUSDT"]
            .pct_change(fill_method=None)
            .reindex(result.returns.index)
            .fillna(0.0)
        )
        var = float(btc.var())
        if var > 0:
            stats["beta_to_btc"] = float(
                np.cov(result.returns.to_numpy(), btc.to_numpy())[0, 1] / var
            )
            stats["corr_to_btc"] = float(result.returns.corr(btc))
    return stats


def breakeven_analysis(
    result: PortfolioResult, cost_multiplier: float = 1.0, kind: str = "perp"
) -> dict[str, float]:
    """Compute gross alpha per round trip and the cost level at which net = 0."""
    gross_total = float(result.gross_returns.sum())
    funding_total = float(result.funding_cost.sum())
    cost_total = float(result.costs.sum())
    turnover_total = float(result.turnover.sum())
    years = max(float(result.metrics.get("years", 1.0)), 1e-9)
    actual_per_side = make_cost(cost_multiplier, kind).per_side
    actual_total = actual_per_side * turnover_total
    if actual_total > 0:
        scale = cost_total / actual_total
    else:
        scale = 1.0
    # Per-side fee/slippage at which net PnL (before funding) is zero.
    breakeven_per_side = (
        (gross_total - funding_total) * scale / turnover_total
        if turnover_total > 0
        else float("nan")
    )
    round_trips = turnover_total / 2.0
    alpha_before_cost = gross_total - funding_total
    return {
        "gross_return_pct": float(gross_total * 100.0),
        "funding_return_pct": float(-funding_total * 100.0),
        "cost_drag_pct_total": float(cost_total * 100.0),
        "turnover_total": turnover_total,
        "round_trips": float(round_trips),
        "alpha_per_round_trip_bps": (
            float(alpha_before_cost / round_trips * 1e4) if round_trips > 0 else 0.0
        ),
        "breakeven_per_side_bps": float(breakeven_per_side * 1e4),
        "breakeven_roundtrip_bps": float(breakeven_per_side * 2e4),
        "actual_roundtrip_bps": float(actual_per_side * 2e4),
        "cost_headroom_x": (
            float(
                (breakeven_per_side * 2e4) / (actual_per_side * 2e4)
                if actual_per_side > 0
                else float("nan")
            )
        ),
        "gross_return_annual_pct": float(gross_total / years * 100.0),
    }


def evaluate_weights(
    weights: pd.DataFrame,
    market: MarketData,
    name: str = "strategy",
    cost_multiplier: float = 1.0,
    cost: Optional[CostConfig] = None,
    funding: bool = True,
) -> PortfolioResult:
    """Run the shared causal portfolio backtester on target weights."""
    aligned = weights.reindex(index=market.closes.index, columns=market.closes.columns)
    aligned = aligned.fillna(0.0).clip(-1.0, 1.0)
    cfg = cost or make_cost(cost_multiplier)
    return run_portfolio(
        market.closes,
        aligned,
        funding=market.funding if funding else None,
        cost=cfg,
        name=name,
    )


def summarize_result(
    result: PortfolioResult,
    market: MarketData,
    interval_minutes: Optional[int] = None,
) -> dict[str, float]:
    """Combine backtest metrics with trade statistics, attribution and breakeven."""
    minutes = interval_minutes or market.minutes
    stats = dict(result.metrics)
    stats.update(trade_statistics(result.weights, minutes))
    stats.update(leg_attribution(result))
    stats.update(breakeven_analysis(result))
    gross = result.gross_returns
    bpy = bars_per_year(result.equity.index)
    if len(gross) > 1 and gross.std() > 0 and bpy > 0:
        stats["gross_sharpe"] = float(gross.mean() / gross.std() * np.sqrt(bpy))
    else:
        stats["gross_sharpe"] = 0.0
    stats["name"] = result.name
    return stats


def period_summary(
    result: PortfolioResult,
    start: pd.Timestamp,
    end: pd.Timestamp,
    interval_minutes: Optional[int] = None,
) -> dict[str, float]:
    """Summarize one sub-period of a full-sample backtest via ``period_metrics``."""
    metrics = period_metrics(result, start, end)
    if not metrics:
        return {}
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    mask = (result.equity.index >= start_ts) & (result.equity.index < end_ts)
    idx = result.equity.index[mask]
    weights = result.weights.loc[idx]
    stats = dict(metrics)
    stats.update(trade_statistics(weights, interval_minutes or 15))
    gross = result.gross_returns.loc[idx]
    bpy = bars_per_year(idx)
    stats["gross_sharpe"] = (
        float(gross.mean() / gross.std() * np.sqrt(bpy))
        if len(gross) > 1 and gross.std() > 0 and bpy > 0
        else 0.0
    )
    return stats


def period_summary_at_cost(
    result: PortfolioResult,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cost_multiplier: float = 2.0,
    interval_minutes: Optional[int] = None,
) -> dict[str, float]:
    """Sub-period metrics with transaction costs scaled by ``cost_multiplier``.

    ``run_portfolio`` charges ``result.costs`` at 1x; scaling only the cost
    component is exact because costs are linear in the per-side rate.
    """
    from hf.backtest import _summary_stats  # local import

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    mask = (result.equity.index >= start_ts) & (result.equity.index < end_ts)
    idx = result.equity.index[mask]
    if len(idx) < 2:
        return {}
    gross = result.gross_returns.loc[idx]
    funding = result.funding_cost.loc[idx]
    turnover = result.turnover.loc[idx]
    weights = result.weights.loc[idx]
    costs = result.costs.loc[idx] * float(cost_multiplier)
    net = gross - costs - funding
    equity = 10_000.0 * (1.0 + net).cumprod()
    bpy = bars_per_year(idx)
    stats = _summary_stats(net, equity, gross, weights, turnover, costs, funding, bpy)
    stats.update(trade_statistics(weights, interval_minutes or 15))
    stats["gross_sharpe"] = (
        float(gross.mean() / gross.std() * np.sqrt(bpy))
        if len(gross) > 1 and gross.std() > 0 and bpy > 0
        else 0.0
    )
    return stats


# ----------------------------------------------------------------- signal helpers
def rolling_zscore(
    frame: pd.DataFrame,
    window: int,
    min_periods: Optional[int] = None,
    clip: Optional[float] = None,
) -> pd.DataFrame:
    """Causal rolling z-score (rolling mean/std including the current bar)."""
    if min_periods is None:
        min_periods = max(2, min(window, (window + 1) // 2))
    mean = frame.rolling(window, min_periods=min_periods).mean()
    std = frame.rolling(window, min_periods=min_periods).std()
    z = (frame - mean) / std.replace(0.0, np.nan)
    if clip is not None:
        z = z.clip(-clip, clip)
    return z


def ewm_beta(
    asset_returns: pd.DataFrame,
    market_returns: pd.Series,
    half_life: float = 96.0,
    min_periods: int = 24,
) -> pd.DataFrame:
    """Causal exponentially-weighted rolling beta against a market series."""
    mkt = market_returns.reindex(asset_returns.index)
    ma = asset_returns.ewm(halflife=half_life, min_periods=min_periods).mean()
    mm = mkt.ewm(halflife=half_life, min_periods=min_periods).mean()
    cov = asset_returns.mul(mkt, axis=0).ewm(
        halflife=half_life, min_periods=min_periods
    ).mean() - ma.mul(mm, axis=0)
    var = (mkt * mkt).ewm(halflife=half_life, min_periods=min_periods).mean() - mm * mm
    return cov.div(var.replace(0.0, np.nan), axis=0)


def residual_returns(
    asset_returns: pd.DataFrame,
    market_returns: pd.Series,
    half_life: float = 96.0,
    min_periods: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (beta, residual return) where residual = r_i - beta_i * r_mkt."""
    beta = ewm_beta(asset_returns, market_returns, half_life, min_periods)
    residual = asset_returns - beta.mul(market_returns, axis=0)
    return beta, residual


def event_state_positions(
    signal: pd.DataFrame,
    entry: float,
    exit_threshold: float = 0.0,
    max_hold: Optional[int] = None,
    stop: Optional[float] = None,
) -> pd.DataFrame:
    """Hysteresis state machine in {-1, 0, +1} driven by a z-score signal.

    A position is opened when ``signal >= entry`` (long) or ``signal <= -entry``
    (short).  It is closed when ``|signal| <= exit_threshold``, when the holding
    limit is reached, or when ``|signal| >= stop`` (optional stop-out).  The
    position set on bar ``t`` is decided at the close of bar ``t`` and earns the
    bar ``t + 1`` return inside the shared backtester.
    """
    if entry <= 0:
        raise ValueError("entry must be positive")
    if isinstance(signal, pd.Series):
        signal = signal.to_frame()
    vals = np.nan_to_num(signal.to_numpy(dtype=float), nan=0.0)
    exit_thr = abs(float(exit_threshold))
    stop_thr = abs(float(stop)) if stop is not None else None
    hold_limit = int(max_hold) if max_hold is not None and max_hold > 0 else 0
    out = np.zeros_like(vals)
    for j in range(vals.shape[1]):
        col = vals[:, j]
        pos = 0.0
        held = 0
        for t in range(col.shape[0]):
            value = col[t]
            if pos != 0.0:
                held += 1
                if (
                    (exit_thr > 0.0 and abs(value) <= exit_thr)
                    or (hold_limit and held >= hold_limit)
                    or (stop_thr is not None and abs(value) >= stop_thr)
                ):
                    pos = 0.0
                    held = 0
            if pos == 0.0:
                if value >= entry:
                    pos = 1.0
                    held = 0
                elif value <= -entry:
                    pos = -1.0
                    held = 0
            out[t, j] = pos
    return pd.DataFrame(out, index=signal.index, columns=signal.columns)


def _normalize_gross(weights: pd.DataFrame, gross: float, min_gross: float = 1e-9) -> pd.DataFrame:
    """Scale each row so sum(|w|) == gross when the row is active."""
    row_gross = weights.abs().sum(axis=1)
    scale = gross / row_gross.where(row_gross > min_gross)
    return weights.mul(scale.fillna(0.0), axis=0).fillna(0.0)


# --------------------------------------------------------------- lead-lag family
def _leader_signal(
    market: MarketData,
    leader: str,
    signal: str,
    lookback: int,
    vol_window: int,
    flow_lookback: int,
) -> pd.Series:
    """Causal leader z-score from short-horizon return or taker flow."""
    if leader not in market.closes.columns:
        raise ValueError(f"Leader {leader} not in market symbols")
    if signal == "return":
        raw = market.closes[leader].pct_change(lookback, fill_method=None)
    elif signal == "taker":
        raw = market.taker_imbalance[leader].rolling(flow_lookback, min_periods=1).mean()
    else:
        raise ValueError(f"Unknown leader signal: {signal}")
    z = rolling_zscore(raw.to_frame("leader"), vol_window, clip=5.0)["leader"]
    return z


def leadlag_weights(
    market: MarketData,
    leader: str = "BTCUSDT",
    signal: str = "return",
    lookback: int = 1,
    vol_window: int = 96,
    flow_lookback: int = 1,
    entry_z: float = 1.5,
    exit_z: float = 0.0,
    hold_bars: int = 4,
    mode: str = "alts_hedged",
    beta_half_life: float = 96.0,
    hedge_ratio: float = 1.0,
    gross: float = 1.0,
) -> pd.DataFrame:
    """Trade an alt basket after a large BTC/ETH short-horizon move or flow shock.

    ``mode``:

    * ``alts``: long/short every non-leader symbol equally, no market hedge.
    * ``alts_hedged``: as ``alts``, plus a BTC/leader hedge that neutralizes
      the portfolio's rolling-beta exposure to the leader.
    * ``leader_only``: trade the leader itself (diagnostic for continuation).
    """
    z = _leader_signal(market, leader, signal, lookback, vol_window, flow_lookback)
    state = event_state_positions(z.to_frame("state"), entry_z, exit_z, hold_bars)["state"]
    alts = [s for s in market.symbols if s != leader]
    if mode == "leader_only":
        weights = pd.DataFrame(0.0, index=market.closes.index, columns=market.symbols)
        weights[leader] = state * gross
        return weights
    if not alts:
        raise ValueError("No alt symbols available for lead-lag basket")
    weights = pd.DataFrame(0.0, index=market.closes.index, columns=market.symbols)
    per_alt = state * (gross / len(alts))
    weights.loc[:, alts] = np.repeat(per_alt.to_numpy()[:, None], len(alts), axis=1)
    if mode == "alts_hedged":
        beta = ewm_beta(market.returns[alts], market.returns[leader], beta_half_life).fillna(1.0)
        hedge = -(weights[alts] * beta).sum(axis=1) * hedge_ratio
        weights[leader] = hedge
        weights = apply_gross_cap(weights, gross)
    elif mode != "alts":
        raise ValueError(f"Unknown lead-lag mode: {mode}")
    return weights.fillna(0.0)


def leadlag_catchup_weights(
    market: MarketData,
    leader: str = "BTCUSDT",
    lookback: int = 3,
    vol_window: int = 96,
    rebalance_every: int = 1,
    entry_leader_z: float = 1.0,
    min_residual_z: float = 0.0,
    beta_half_life: float = 96.0,
    hedge: bool = True,
    gross: float = 1.0,
    cap: float = 3.0,
) -> pd.DataFrame:
    """Cross-sectional catch-up: long laggards / short leaders after a leader move.

    At each bar the leader's ``lookback``-bar return z-score gates trading.  The
    residual return of each alt versus its rolling beta to the leader is then
    z-scored; alts that under-reacted (negative residual z) are bought and alts
    that over-reacted are sold.  Weights are rebalanced every
    ``rebalance_every`` bars and optionally market-neutralized with the leader.
    """
    alts = [s for s in market.symbols if s != leader]
    leader_ret = market.closes[leader].pct_change(lookback, fill_method=None)
    leader_z = rolling_zscore(leader_ret.to_frame("leader"), vol_window, clip=5.0)["leader"]
    alt_ret = market.closes[alts].pct_change(lookback, fill_method=None)
    beta = ewm_beta(market.returns[alts], market.returns[leader], beta_half_life)
    residual = alt_ret - beta.mul(leader_ret, axis=0)
    residual_z = rolling_zscore(residual, vol_window, clip=cap)
    signal = -residual_z
    gate = (leader_z.abs() >= entry_leader_z).astype(float)
    if min_residual_z > 0:
        promote = (signal.abs() >= min_residual_z).astype(float)
        signal = signal.where(promote > 0, 0.0)
    signal = signal.mul(gate, axis=0)
    signal = signal.sub(signal.mean(axis=1), axis=0)
    weights_alts = _normalize_gross(signal, gross)
    if rebalance_every > 1:
        weights_alts = apply_rebalance(weights_alts, rebalance_every)
    weights = pd.DataFrame(0.0, index=market.closes.index, columns=market.symbols)
    weights[alts] = weights_alts
    if hedge:
        beta_now = ewm_beta(market.returns[alts], market.returns[leader], beta_half_life)
        weights[leader] = -(weights[alts] * beta_now.fillna(1.0)).sum(axis=1)
        weights = apply_gross_cap(weights, gross)
    return weights.fillna(0.0)


# -------------------------------------------------------- pairs / residual family
def pair_mr_weights(
    market: MarketData,
    pairs: Sequence[tuple[str, str]],
    window: int,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 4.0,
    max_hold: Optional[int] = None,
    hedge: str = "log_ratio",
    beta_half_life: float = 96.0,
    gross: float = 1.0,
    combine: str = "active_basket",
) -> pd.DataFrame:
    """Log-spread z-score mean reversion across a list of pairs.

    Each pair's spread is ``log(P_a) - beta * log(P_b)`` with ``beta = 1`` for
    ``hedge="log_ratio"`` or a causal EWM return beta for ``hedge="ewm"``.  A
    short-spread position is opened when ``z > entry_z`` and a long-spread
    position when ``z < -entry_z``; it closes when ``|z| <= exit_z``, after
    ``max_hold`` bars, or when ``|z| >= stop_z``.  Pair legs are dollar-neutral.
    """
    index = market.closes.index
    raw = pd.DataFrame(0.0, index=index, columns=market.symbols)
    for a, b in pairs:
        if a not in market.closes.columns or b not in market.closes.columns:
            LOGGER.warning("Skipping missing pair %s/%s", a, b)
            continue
        log_a = np.log(market.closes[a])
        log_b = np.log(market.closes[b])
        if hedge == "log_ratio":
            spread = log_a - log_b
        elif hedge == "ewm":
            beta = ewm_beta(market.returns[[a]], market.returns[b], beta_half_life).iloc[:, 0]
            spread = log_a - beta.fillna(1.0) * log_b
        else:
            raise ValueError(f"Unknown hedge mode: {hedge}")
        z = rolling_zscore(spread.to_frame("z"), window, clip=6.0)["z"]
        state = event_state_positions(z.to_frame("state"), entry_z, exit_z, max_hold, stop=stop_z)[
            "state"
        ]
        # Short the spread when z is high, long it when z is low.
        spread_pos = -state
        pair_w = spread_pos * (gross / len(pairs))
        raw[a] = raw[a] + 0.5 * pair_w
        raw[b] = raw[b] - 0.5 * pair_w
    if combine == "active_basket":
        active = raw.abs().sum(axis=1) > 1e-12
        # Renormalize active pairs to the target gross so capital is not idle
        # when only a subset of pairs is open.
        n_pairs = max(len(pairs), 1)
        scaled = raw * n_pairs
        scaled = _normalize_gross(scaled, gross)
        raw = scaled.where(active, 0.0)
    return raw.fillna(0.0)


def residual_mr_weights(
    market: MarketData,
    market_symbol: str = "BTCUSDT",
    window: int = 96,
    entry_z: float = 1.5,
    exit_z: float = 0.5,
    stop_z: float = 4.0,
    max_hold: Optional[int] = 24,
    beta_half_life: float = 96.0,
    hedge: bool = True,
    gross: float = 1.0,
    mode: str = "event",
    rebalance_every: int = 1,
    cap: float = 3.0,
) -> pd.DataFrame:
    """Market-neutral residual mean reversion of alts against BTC.

    Residual returns are computed versus a causal EWM beta.  They are z-scored
    over ``window`` bars and demeaned cross-sectionally so the trade is neutral
    to the alt-vs-BTC factor.  ``mode="event"`` uses hysteresis entry/exit
    thresholds with an optional holding limit; ``mode="continuous"`` uses the
    clipped negative z-score rebalanced every ``rebalance_every`` bars.
    """
    alts = [s for s in market.symbols if s != market_symbol]
    if not alts:
        raise ValueError("No alts available for residual mean reversion")
    beta, residual = residual_returns(
        market.returns[alts], market.returns[market_symbol], beta_half_life
    )
    z = rolling_zscore(residual, window, clip=cap)
    z_cs = z.sub(z.mean(axis=1), axis=0)
    if mode == "event":
        state = event_state_positions(z_cs, entry_z, exit_z, max_hold, stop=stop_z)
        raw = -state
        raw = raw.mask(raw.abs() > 0, raw)
    elif mode == "continuous":
        raw = -z_cs.where(z_cs.abs() >= entry_z, 0.0)
        raw = apply_rebalance(raw, rebalance_every)
    else:
        raise ValueError(f"Unknown residual MR mode: {mode}")
    weights_alts = _normalize_gross(raw, gross)
    weights = pd.DataFrame(0.0, index=market.closes.index, columns=market.symbols)
    weights[alts] = weights_alts
    if hedge:
        beta_now = ewm_beta(market.returns[alts], market.returns[market_symbol], beta_half_life)
        weights[market_symbol] = -(weights[alts] * beta_now.fillna(1.0)).sum(axis=1)
        weights = apply_gross_cap(weights, gross)
    return weights.fillna(0.0)


# ------------------------------------------------------- intraday seasonality
def ew_bar_returns(market: MarketData) -> pd.Series:
    """Equal-weight average bar return across the available universe."""
    return market.returns.mean(axis=1)


def ew_daily_returns(market: MarketData) -> pd.Series:
    """Equal-weight daily close-to-close returns indexed by UTC date."""
    daily = market.closes.resample("1D").last().pct_change(fill_method=None)
    return daily.mean(axis=1).dropna()


def fit_day_of_week_effects(
    market: MarketData, train_start: pd.Timestamp, train_end: pd.Timestamp
) -> pd.Series:
    """Mean equal-weight daily return (decimal) for each weekday on train data."""
    daily = ew_daily_returns(market)
    subset = daily.loc[(daily.index >= train_start) & (daily.index < train_end)]
    return subset.groupby(subset.index.dayofweek).mean()


def day_schedule_from_train(
    day_effects: pd.Series,
    n_short: int = 1,
    n_long: int = 0,
    min_abs_bps: float = 0.0,
) -> dict[int, float]:
    """Pick the most negative/positive weekdays from train effects."""
    effects = day_effects.dropna().sort_values()
    schedule: dict[int, float] = {}
    min_abs = min_abs_bps / 1e4
    if n_short > 0:
        for day in effects.index[:n_short]:
            if effects.loc[day] < -min_abs:
                schedule[int(day)] = -1.0
    if n_long > 0:
        for day in effects.index[::-1][:n_long]:
            if effects.loc[day] > min_abs and int(day) not in schedule:
                schedule[int(day)] = 1.0
    return schedule


def _ew_base_weights(market: MarketData) -> pd.DataFrame:
    """Equal-weight base weights across symbols with a price on each bar."""
    avail = market.closes.notna().astype(float)
    denom = avail.sum(axis=1).replace(0.0, np.nan)
    return avail.div(denom, axis=0).fillna(0.0)


def day_schedule_weights(
    market: MarketData,
    schedule: dict[int, float],
    gross: float = 1.0,
) -> pd.DataFrame:
    """Equal-weight long/short weights active on selected weekdays."""
    index = market.closes.index
    dow = pd.Series(index.dayofweek, index=index)
    # ``wanted`` marks bars whose return we want to earn; weights are placed one
    # bar earlier because weights at bar s earn the bar s+1 return.
    wanted = dow.map(schedule).fillna(0.0)
    pos = wanted.shift(-1).fillna(0.0)
    weights = _ew_base_weights(market).mul(pos, axis=0) * gross
    return weights.fillna(0.0)


def fit_hour_of_day_effects(
    market: MarketData,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    by_weekday: bool = False,
) -> pd.Series:
    """Mean equal-weight bar return (decimal) for each UTC hour on train data."""
    ew = ew_bar_returns(market)
    mask = (ew.index >= train_start) & (ew.index < train_end)
    subset = ew[mask]
    if by_weekday:
        return subset.groupby([subset.index.dayofweek, subset.index.hour]).mean()
    return subset.groupby(subset.index.hour).mean()


def hour_block_from_train(
    hour_effects: pd.Series,
    block_hours: int,
    min_abs_bps: float = 0.0,
    short_worst: bool = True,
    long_best: bool = False,
) -> list[tuple[int, int, float]]:
    """Select the best circular contiguous UTC hour block from train effects.

    Returns a list of ``(start_hour, end_hour, sign)`` tuples where the block
    covers hours ``[start_hour, end_hour)`` modulo 24.
    """
    effects = hour_effects.reindex(range(24)).fillna(0.0).to_numpy()
    best_start, best_sum = 0, 0.0
    for start in range(24):
        hours = [(start + i) % 24 for i in range(block_hours)]
        total = float(effects[hours].sum())
        if total < best_sum:
            best_start, best_sum = start, total
    blocks: list[tuple[int, int, float]] = []
    if short_worst and -best_sum * 1e4 >= min_abs_bps:
        blocks.append((best_start, (best_start + block_hours) % 24, -1.0))
    if long_best:
        best_start_long, best_sum_long = 0, 0.0
        for start in range(24):
            hours = [(start + i) % 24 for i in range(block_hours)]
            total = float(effects[hours].sum())
            if total > best_sum_long:
                best_start_long, best_sum_long = start, total
        if best_sum_long * 1e4 >= min_abs_bps:
            blocks.append((best_start_long, (best_start_long + block_hours) % 24, 1.0))
    return blocks


def hour_block_weights(
    market: MarketData,
    blocks: Sequence[tuple[int, int, float]],
    weekdays: Optional[Iterable[int]] = None,
    gross: float = 1.0,
) -> pd.DataFrame:
    """Equal-weight long/short weights active inside selected UTC hour blocks."""
    index = market.closes.index
    hour = pd.Series(index.hour, index=index)
    dow = pd.Series(index.dayofweek, index=index)
    pos = pd.Series(0.0, index=index)
    for start_h, end_h, sign in blocks:
        if start_h < end_h:
            mask = (hour >= start_h) & (hour < end_h)
        else:  # wraps midnight
            mask = (hour >= start_h) | (hour < end_h)
        if weekdays is not None:
            mask &= dow.isin(list(weekdays))
        pos = pos.mask(mask, sign)
    pos = pos.shift(-1).fillna(0.0)
    return (_ew_base_weights(market).mul(pos, axis=0) * gross).fillna(0.0)


def _session_label(index: pd.DatetimeIndex, session: str) -> pd.Series:
    """Map bar timestamps to session-day labels for non-overlapping sessions."""
    day = pd.Series(index.floor("D"), index=index)
    hour = pd.Series(index.hour, index=index)
    if session == "us":
        return day
    if session == "asia":
        return day
    if session == "overnight":
        return day + pd.Timedelta(days=1) * (hour >= 21).astype(int)
    if session == "eu":
        return day
    if session == "late":
        return day
    raise ValueError(f"Unknown session: {session}")


def session_mask(index: pd.DatetimeIndex, session: str) -> pd.Series:
    """Boolean mask of bars belonging to a named session."""
    hour = pd.Series(index.hour, index=index)
    if session == "overnight":
        return (hour >= 21) | (hour < 13)
    if session == "us":
        return (hour >= 13) & (hour < 21)
    if session == "asia":
        return hour < 13
    if session == "eu":
        return (hour >= 7) & (hour < 16)
    if session == "late":
        return hour >= 20
    raise ValueError(f"Unknown session: {session}")


def fit_session_effects(
    market: MarketData, train_start: pd.Timestamp, train_end: pd.Timestamp
) -> pd.DataFrame:
    """Mean equal-weight session return (decimal) for each session on train data."""
    ret = market.returns.mean(axis=1)
    index = ret.index
    day = pd.Series(index.floor("D"), index=index)
    hour = pd.Series(index.hour, index=index)
    rows: dict[str, pd.Series] = {}
    for session in ("us", "asia", "overnight", "eu", "late"):
        mask = session_mask(index, session)
        label = _session_label(index, session)
        grouped = ret[mask.values].groupby(label[mask.values]).sum()
        grouped = grouped.loc[(grouped.index >= train_start) & (grouped.index < train_end)]
        rows[session] = grouped
    return pd.DataFrame(rows)


def session_momentum_weights(
    market: MarketData,
    target: str,
    source: str,
    signal: str = "sign",
    lag_days: int = 0,
    gross: float = 1.0,
) -> pd.DataFrame:
    """Trade the target session in the direction of the most recent source session.

    ``source`` returns are aggregated per session-day; ``lag_days`` shifts the
    source signal (0 = most recent source session ending no later than the
    target session start, 1 = one session-day earlier).  Only 15m/5m bars are
    supported cleanly because the session boundaries align with bar opens.
    """
    ret = market.returns.mean(axis=1)
    index = ret.index
    if target == "us" and source == "asia":
        # Asia day-d return (00:00-13:00) known at 13:00 -> US 13:00-21:00 day d.
        src = _session_returns(market, "asia")
        sig = _session_signal(src, signal)
        day = pd.Series(index.floor("D"), index=index)
        hour = pd.Series(index.hour, index=index)
        mapped = day.map(sig.shift(lag_days))
        pos = pd.Series(np.where((hour >= 13) & (hour < 21), mapped, 0.0), index=index)
    elif target == "us" and source == "overnight":
        # Overnight label d = 21:00 d-1 -> 13:00 d; known at 13:00 d.
        src = _session_returns(market, "overnight")
        sig = _session_signal(src, signal)
        day = pd.Series(index.floor("D"), index=index)
        hour = pd.Series(index.hour, index=index)
        mapped = day.map(sig.shift(lag_days))
        pos = pd.Series(np.where((hour >= 13) & (hour < 21), mapped, 0.0), index=index)
    elif target == "overnight" and source == "us":
        # US day-d signal known at 21:00 d -> overnight 21:00 d .. 13:00 d+1.
        src = _session_returns(market, "us")
        sig = _session_signal(src, signal)
        day = pd.Series(index.floor("D"), index=index)
        hour = pd.Series(index.hour, index=index)
        same = day.map(sig.shift(lag_days))
        nxt = (day + pd.Timedelta(days=1)).map(sig.shift(lag_days))
        pos = pd.Series(np.where(hour >= 21, same, np.where(hour < 13, nxt, 0.0)), index=index)
    elif target == "overnight" and source == "asia":
        # Asia day-d return is known at 13:00 d: it can drive the 21:00-24:00
        # portion of overnight day d, while the 00:00-13:00 portion must use
        # the previous day's Asia return.
        src = _session_returns(market, "asia")
        sig = _session_signal(src, signal)
        day = pd.Series(index.floor("D"), index=index)
        hour = pd.Series(index.hour, index=index)
        same = day.map(sig.shift(lag_days))
        prev = (day - pd.Timedelta(days=1)).map(sig.shift(lag_days))
        pos = pd.Series(np.where(hour >= 21, same, np.where(hour < 13, prev, 0.0)), index=index)
    else:
        raise ValueError(f"Unsupported session momentum pair: {target}<-{source}")
    pos = pos.fillna(0.0).astype(float).shift(-1).fillna(0.0)
    return (_ew_base_weights(market).mul(pos, axis=0) * gross).fillna(0.0)


def _session_returns(market: MarketData, session: str) -> pd.Series:
    ret = market.returns.mean(axis=1)
    index = ret.index
    mask = session_mask(index, session)
    label = _session_label(index, session)
    return ret[mask.values].groupby(label[mask.values]).sum()


def _session_signal(series: pd.Series, signal: str) -> pd.Series:
    if signal == "sign":
        return np.sign(series)
    if signal == "zscore":
        std = series.rolling(60, min_periods=20).std()
        mean = series.rolling(60, min_periods=20).mean()
        return ((series - mean) / std.replace(0.0, np.nan)).clip(-2.0, 2.0).fillna(0.0)
    raise ValueError(f"Unknown session signal: {signal}")


def session_fixed_weights(
    market: MarketData, session: str, sign: float = 1.0, gross: float = 1.0
) -> pd.DataFrame:
    """Fixed long/short exposure during a named session every day."""
    index = market.closes.index
    mask = session_mask(index, session).astype(float) * sign
    pos = pd.Series(mask, index=index).shift(-1).fillna(0.0)
    return (_ew_base_weights(market).mul(pos, axis=0) * gross).fillna(0.0)


def bar_position_in_day(index: pd.DatetimeIndex, minutes: int) -> pd.Series:
    """Integer bar position within the UTC day for a fixed interval."""
    per_day = int(round(1440 / minutes))
    hour = pd.Series(index.hour, index=index)
    minute = pd.Series(index.minute, index=index)
    return ((hour * 60 + minute) // minutes).clip(0, per_day - 1)


def causal_vol_regime(
    market: MarketData,
    window_bars: int,
    mode: str = "high",
    min_history_days: int = 10,
) -> pd.Series:
    """Causal daily volatility regime filter (uses prior day's close only)."""
    ew = ew_bar_returns(market)
    rv = ew.rolling(window_bars, min_periods=max(5, window_bars // 2)).std()
    day = pd.Series(ew.index.floor("D"), index=ew.index)
    rv_day = rv.groupby(day).last()
    rv_prev = rv_day.shift(1)
    med = rv_prev.expanding(min_periods=min_history_days).median()
    if mode == "high":
        allowed = rv_prev >= med
    elif mode == "low":
        allowed = rv_prev <= med
    else:
        allowed = pd.Series(True, index=rv_day.index)
    allowed = allowed.fillna(False)  # known at the close of the prior UTC day
    bar_day = pd.Series(ew.index.floor("D"), index=ew.index)
    return bar_day.map(allowed).fillna(False).astype(float)


def opening_range_breakout_weights(
    market: MarketData,
    range_start_hour: int,
    range_bars: int,
    signal_offset: int,
    hold_bars: int,
    sides: str = "both",
    min_break_pct: float = 0.0,
    vol_filter: Optional[pd.Series] = None,
    range_source: str = "high_low",
    gross: float = 1.0,
) -> pd.DataFrame:
    """Causal opening-range breakout around a fixed UTC window.

    The range is built from ``range_bars`` bars starting at
    ``range_start_hour``.  The breakout is confirmed on the close of the bar
    ``signal_offset`` bars after the range ends (``signal_offset >= 1``).  A
    position is then opened at that close and held for ``hold_bars`` bars.
    Weights are equal among assets that break out; both-side breakouts can be
    enabled or restricted to ``"long"`` / ``"short"``.
    """
    if signal_offset < 1:
        raise ValueError("signal_offset must be >= 1 to avoid using the range bar")
    per_day = int(round(1440 / market.minutes))
    index = market.closes.index
    pos_in_day = bar_position_in_day(index, market.minutes)
    day = pd.Series(index.floor("D"), index=index)
    r0 = int(round(range_start_hour * 60 / market.minutes))
    range_positions = [r0 + i for i in range(range_bars)]
    signal_pos = r0 + range_bars - 1 + signal_offset
    hold_positions = [signal_pos + i for i in range(hold_bars)]
    if max(range_positions + hold_positions + [signal_pos]) >= per_day:
        raise ValueError("ORB window exceeds one UTC day for this interval")
    if range_source == "high_low":
        rhi = (
            market.highs[pos_in_day.isin(range_positions)]
            .groupby(day[pos_in_day.isin(range_positions)])
            .max()
        )
        rlo = (
            market.lows[pos_in_day.isin(range_positions)]
            .groupby(day[pos_in_day.isin(range_positions)])
            .min()
        )
    else:
        rhi = (
            market.closes[pos_in_day.isin(range_positions)]
            .groupby(day[pos_in_day.isin(range_positions)])
            .max()
        )
        rlo = (
            market.closes[pos_in_day.isin(range_positions)]
            .groupby(day[pos_in_day.isin(range_positions)])
            .min()
        )
    signal_close = (
        market.closes[pos_in_day == signal_pos].groupby(day[pos_in_day == signal_pos]).last()
    )
    common = rhi.index.intersection(signal_close.index)
    rhi = rhi.reindex(common)
    rlo = rlo.reindex(common)
    signal_close = signal_close.reindex(common)
    up = (signal_close > rhi * (1.0 + min_break_pct)).astype(float)
    down = (signal_close < rlo * (1.0 - min_break_pct)).astype(float)
    if sides == "long":
        direction = up
    elif sides == "short":
        direction = -down
    elif sides == "both":
        direction = up - down
    else:
        raise ValueError(f"Unknown sides: {sides}")
    if vol_filter is not None:
        direction = direction.mul(vol_filter.reindex(common).fillna(0.0).rename("filter"), axis=0)
    mapped = pd.DataFrame(
        {c: day.map(direction[c]).to_numpy() for c in market.symbols},
        index=index,
    )
    mask = np.repeat(
        pos_in_day.isin(hold_positions).to_numpy()[:, None], len(market.symbols), axis=1
    )
    weights = mapped.to_numpy(dtype=float) * mask
    weights = pd.DataFrame(weights, index=index, columns=market.symbols)
    return _normalize_gross(weights.fillna(0.0), gross)


# ------------------------------------------------------------------ validation
@dataclass
class Fold:
    """A chronological train/validation/test fold."""

    name: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_expanding_folds(
    start: pd.Timestamp,
    end: pd.Timestamp,
    train_months: int = 6,
    val_months: int = 2,
    test_months: int = 4,
) -> list[Fold]:
    """Expanding train / rolling validation / rolling test folds (non-overlapping test)."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    folds: list[Fold] = []
    fold_start = start
    idx = 0
    while True:
        train_end = fold_start + pd.DateOffset(months=train_months)
        val_end = train_end + pd.DateOffset(months=val_months)
        test_end = val_end + pd.DateOffset(months=test_months)
        if val_end >= end:
            break
        actual_test_end = min(test_end, end)
        folds.append(
            Fold(
                name=f"fold{idx}",
                train_start=start,
                train_end=train_end,
                val_start=train_end,
                val_end=val_end,
                test_start=val_end,
                test_end=actual_test_end,
            )
        )
        idx += 1
        fold_start = fold_start + pd.DateOffset(months=val_months + test_months)
    return folds


def make_long_history_folds(
    start: pd.Timestamp,
    end: pd.Timestamp,
    train_years: int = 2,
    val_months: int = 6,
    test_months: int = 6,
    initial_start: Optional[pd.Timestamp] = None,
) -> list[Fold]:
    """Rolling folds for the multi-year 1h/4h seasonality tests."""
    start = pd.Timestamp(start) if initial_start is None else pd.Timestamp(initial_start)
    end = pd.Timestamp(end)
    folds: list[Fold] = []
    fold_start = start
    idx = 0
    while True:
        train_end = fold_start + pd.DateOffset(years=train_years)
        val_end = train_end + pd.DateOffset(months=val_months)
        test_end = val_end + pd.DateOffset(months=test_months)
        if val_end >= end:
            break
        folds.append(
            Fold(
                name=f"fold{idx}",
                train_start=start,
                train_end=train_end,
                val_start=train_end,
                val_end=val_end,
                test_start=val_end,
                test_end=min(test_end, end),
            )
        )
        idx += 1
        fold_start = fold_start + pd.DateOffset(months=val_months + test_months)
    return folds


def _pct_change_safe(series: pd.Series) -> float:
    if len(series) < 2 or series.iloc[0] == 0:
        return 0.0
    return float(series.iloc[-1] / series.iloc[0] - 1.0)


def stitch_results(
    results: Sequence[PortfolioResult],
    intervals: Sequence[tuple[pd.Timestamp, pd.Timestamp]],
) -> PortfolioResult:
    """Stitch non-overlapping period results into a single continuous backtest."""
    from hf.backtest import _summary_stats  # local import

    returns = []
    gross_returns = []
    costs = []
    funding_cost = []
    turnover = []
    weights = []
    closes = []
    asset_returns = []
    for result, (start, end) in zip(results, intervals):
        mask = (result.returns.index >= pd.Timestamp(start)) & (
            result.returns.index < pd.Timestamp(end)
        )
        if not mask.any():
            continue
        returns.append(result.returns.loc[mask])
        gross_returns.append(result.gross_returns.loc[mask])
        costs.append(result.costs.loc[mask])
        funding_cost.append(result.funding_cost.loc[mask])
        turnover.append(result.turnover.loc[mask])
        weights.append(result.weights.loc[mask])
        closes.append(result.closes.loc[mask])
        asset_returns.append(result.asset_returns.loc[mask])
    if not returns:
        raise ValueError("No overlapping rows to stitch")
    net = pd.concat(returns).sort_index()
    net = net[~net.index.duplicated(keep="first")]
    gross = pd.concat(gross_returns).sort_index().reindex(net.index)
    cost_s = pd.concat(costs).sort_index().reindex(net.index)
    fund_s = pd.concat(funding_cost).sort_index().reindex(net.index)
    turn_s = pd.concat(turnover).sort_index().reindex(net.index)
    w = pd.concat(weights).sort_index()
    w = w[~w.index.duplicated(keep="first")].reindex(net.index)
    cl = pd.concat(closes).sort_index()
    cl = cl[~cl.index.duplicated(keep="first")].reindex(net.index)
    ar = pd.concat(asset_returns).sort_index()
    ar = ar[~ar.index.duplicated(keep="first")].reindex(net.index)
    if len(net) > 0:
        net.iloc[0] = 0.0
    equity = 10_000.0 * (1.0 + net).cumprod()
    bpy = bars_per_year(net.index)
    metrics = _summary_stats(net, equity, gross, w, turn_s, cost_s, fund_s, bpy)
    metrics["initial_capital"] = 10_000.0
    metrics["final_equity"] = float(equity.iloc[-1])
    yearly = equity.resample("YE").last().pct_change(fill_method=None)
    if len(equity) > 0:
        first_year_end = equity.resample("YE").last().index[0]
        yearly.iloc[0] = equity.loc[:first_year_end].iloc[-1] / equity.iloc[0] - 1.0
    monthly = equity.resample("ME").last().pct_change(fill_method=None)
    if len(equity) > 0:
        first_month_end = equity.resample("ME").last().index[0]
        monthly.iloc[0] = equity.loc[:first_month_end].iloc[-1] / equity.iloc[0] - 1.0
    return PortfolioResult(
        name="stitched",
        equity=equity,
        returns=net,
        gross_returns=gross,
        costs=cost_s,
        funding_cost=fund_s,
        turnover=turn_s,
        weights=w,
        closes=cl,
        asset_returns=ar,
        metrics=metrics,
        yearly=yearly,
        monthly=monthly,
    )


def year_breakdown(result: PortfolioResult) -> dict[int, dict[str, float]]:
    """Per-calendar-year metrics of a result using ``period_metrics``."""
    out: dict[int, dict[str, float]] = {}
    years = sorted(set(result.equity.index.year))
    for year in years:
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
        metrics = period_metrics(result, start, end)
        if metrics:
            out[int(year)] = metrics
    return out
