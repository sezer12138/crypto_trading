"""Funding, basis, and delta-neutral carry strategies for HF research.

The module has four layers:

1. Data alignment (:func:`load_perp_panel`, :func:`load_pair_panel`).
   Enriched kline caches are aligned to a regular UTC bar grid. Bars with
   missing or illiquid prices are excluded from trading; closes are
   forward-filled by at most ``max_ffill_bars`` for mark-to-market so that
   short exchange outages do not create spurious hedge PnL.
2. Causal feature builders (trailing funding, funding changes, basis level
   and basis changes).
3. Weight builders (ranked long/short, L1 z-score long/short, and the
   delta-neutral pair state machine with hysteresis and min-hold).
4. Backtest wrappers on top of :func:`hf.backtest.run_portfolio` with
   explicit spot and perp cost accounting, plus metrics, frequency
   diagnostics, cost-stress and breakeven helpers, and a walk-forward split
   generator.

Execution semantics follow :mod:`hf.backtest`: weights at bar ``t`` are
decided from the close of bar ``t`` and earn the bar ``t+1`` return. Funding
at settlement timestamp ``s`` is credited/charged to the position held into
that settlement (``weights[s - 1 bar]``), exactly as in the shared engine.
All features use only data up to and including the bar close.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from .backtest import (
    CostConfig,
    PortfolioResult,
    bars_per_year,
    period_metrics,
    run_portfolio,
)
from .data import CANDIDATES, DEFAULT_UNIVERSE, load_funding
from .signals import cross_sectional_zscore

LOGGER = logging.getLogger("hf.carry")

# ---------------------------------------------------------------------------
# Cost assumptions (base case per the research note).
# ---------------------------------------------------------------------------
PERP_FEE_RATE = 0.0005
PERP_SLIPPAGE = 0.0002
PERP_PER_SIDE = PERP_FEE_RATE + PERP_SLIPPAGE
SPOT_FEE_RATE = 0.0010
SPOT_SLIPPAGE = 0.0002
SPOT_PER_SIDE = SPOT_FEE_RATE + SPOT_SLIPPAGE

DEFAULT_MAJORS = list(DEFAULT_UNIVERSE)
DEFAULT_CANDIDATES = list(CANDIDATES)

INTERVAL_HOURS = {"1h": 1.0, "15m": 0.25, "4h": 4.0}
INTERVAL_FREQ = {"1h": "1h", "15m": "15min", "4h": "4h"}


# ---------------------------------------------------------------------------
# Data loading and alignment.
# ---------------------------------------------------------------------------
def _read_price_frame(path: Path, require_full_spot: bool) -> Optional[pd.DataFrame]:
    """Read a cached kline CSV, returning close and quote volume columns."""
    try:
        header = pd.read_csv(path, nrows=0).columns.tolist()
    except Exception:  # noqa: BLE001 - corrupt file or empty cache
        return None
    if "close" not in header:
        return None
    columns = ["timestamp", "close"]
    if "quote_volume" in header:
        columns.append("quote_volume")
    elif "volume" in header:
        columns.append("volume")
    try:
        frame = pd.read_csv(path, usecols=columns, index_col="timestamp", parse_dates=True)
    except Exception:  # noqa: BLE001
        return None
    if frame.empty:
        return None
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    if require_full_spot and len(frame) <= 1005:
        # Guard against the old truncated spot cache (spot klines max limit=1000).
        return None
    return frame


def _find_price_file(
    symbol: str, kind: str, interval: str, days: int, cache_dir: Path
) -> Optional[Path]:
    names = [f"{kind}_full_{symbol}_{interval}_{days}d.csv"]
    if kind == "perp":
        names.append(f"perp_{symbol}_{interval}_{days}d.csv")
    for name in names:
        path = cache_dir / name
        if path.exists():
            return path
    return None


def _load_raw_prices(
    symbols: Sequence[str], kind: str, interval: str, days: int, cache_dir: Path
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        path = _find_price_file(symbol, kind, interval, days, cache_dir)
        if path is None:
            LOGGER.warning("Missing %s %s %s data", kind, symbol, interval)
            continue
        frame = _read_price_frame(path, require_full_spot=(kind == "spot" and "full" in path.name))
        if frame is None:
            LOGGER.warning("Unusable %s %s %s cache: %s", kind, symbol, interval, path)
            continue
        out[symbol] = frame
    return out


def _prepare_close(
    raw: Optional[pd.DataFrame],
    grid: pd.DatetimeIndex,
    min_quote_volume: float,
    max_ffill_bars: int,
) -> tuple[pd.Series, pd.Series]:
    """Return (mark-to-market close, tradable flag) aligned to ``grid``."""
    if raw is None:
        return (
            pd.Series(np.nan, index=grid, dtype=float),
            pd.Series(False, index=grid, dtype=bool),
        )
    close = raw["close"].astype(float).reindex(grid)
    if "quote_volume" in raw.columns:
        quote = raw["quote_volume"].astype(float).reindex(grid)
    else:
        quote = (raw["volume"].astype(float) * raw["close"].astype(float)).reindex(grid)
    tradable = close.notna() & (close > 0) & (quote.fillna(0.0) >= min_quote_volume)
    clean = close.where(tradable)
    mark = clean.ffill(limit=max_ffill_bars)
    return mark, tradable


def _build_grid(index_candidates: Iterable[pd.DatetimeIndex], interval: str) -> pd.DatetimeIndex:
    starts = [idx.min() for idx in index_candidates if len(idx)]
    ends = [idx.max() for idx in index_candidates if len(idx)]
    if not starts:
        raise ValueError("No price data available")
    start = max(starts)
    end = min(ends)
    if end <= start:
        raise ValueError("No overlapping price history")
    return pd.date_range(start, end, freq=INTERVAL_FREQ[interval], tz="UTC")


def load_funding_aligned(
    symbols: Sequence[str],
    index: pd.DatetimeIndex,
    funding_days: int = 3650,
    cache_dir: str | Path = "data/historical",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (funding rate matrix, settlement mask) aligned to ``index``.

    The mask is essential because a settlement whose rate is exactly zero is
    still a settlement; deriving event counts from non-zero rates would
    misclassify zero-funding regimes (e.g. BNB in 2020-2021) as missing data.
    """
    cache_path = Path(cache_dir)
    rates: dict[str, pd.Series] = {}
    masks: dict[str, pd.Series] = {}
    for symbol in symbols:
        try:
            series = load_funding(symbol, funding_days, cache_path)
        except FileNotFoundError:
            LOGGER.warning("Missing funding data for %s", symbol)
            rates[symbol] = pd.Series(0.0, index=index)
            masks[symbol] = pd.Series(False, index=index)
            continue
        floored = series.copy()
        floored.index = floored.index.floor("h")
        aligned = floored.reindex(index)
        masks[symbol] = aligned.notna()
        rates[symbol] = aligned.fillna(0.0)
    return (
        pd.DataFrame(rates, index=index).fillna(0.0),
        pd.DataFrame(masks, index=index).fillna(False).astype(bool),
    )


def load_perp_panel(
    symbols: Sequence[str],
    interval: str = "1h",
    days: int = 3650,
    cache_dir: str | Path = "data/historical",
    min_quote_volume: float = 1e5,
    max_ffill_bars: int = 24,
    funding_days: int = 3650,
) -> "PerpPanel":
    """Load an aligned perp close panel and funding settlement matrix."""
    cache_path = Path(cache_dir)
    symbols = list(symbols)
    raw = _load_raw_prices(symbols, "perp", interval, days, cache_path)
    if not raw:
        raise FileNotFoundError(f"No perp {interval} data under {cache_path}")
    grid = _build_grid([f.index for f in raw.values()], interval)
    close_cols: dict[str, pd.Series] = {}
    valid_cols: dict[str, pd.Series] = {}
    for symbol in symbols:
        close, valid = _prepare_close(raw.get(symbol), grid, min_quote_volume, max_ffill_bars)
        close_cols[symbol] = close
        valid_cols[symbol] = valid
    funding, funding_mask = load_funding_aligned(symbols, grid, funding_days, cache_path)
    return PerpPanel(
        index=grid,
        close=pd.DataFrame(close_cols, index=grid),
        valid=pd.DataFrame(valid_cols, index=grid).fillna(False),
        funding_events=funding,
        funding_mask=funding_mask,
        interval=interval,
    )


def load_pair_panel(
    symbols: Sequence[str],
    interval: str = "1h",
    days: int = 3650,
    cache_dir: str | Path = "data/historical",
    min_quote_volume: float = 1e5,
    max_ffill_bars: int = 24,
    funding_days: int = 3650,
) -> "PairPanel":
    """Load aligned spot and perp closes for delta-neutral pair research."""
    cache_path = Path(cache_dir)
    symbols = list(symbols)
    spot_raw = _load_raw_prices(symbols, "spot", interval, days, cache_path)
    perp_raw = _load_raw_prices(symbols, "perp", interval, days, cache_path)
    if not spot_raw or not perp_raw:
        raise FileNotFoundError(f"Missing spot or perp {interval} data under {cache_path}")
    common = [s for s in symbols if s in spot_raw and s in perp_raw]
    if not common:
        raise FileNotFoundError("No symbol has both spot and perp data")
    grid = _build_grid(
        [spot_raw[s].index for s in common] + [perp_raw[s].index for s in common], interval
    )
    spot_cols: dict[str, pd.Series] = {}
    perp_cols: dict[str, pd.Series] = {}
    spot_valid_cols: dict[str, pd.Series] = {}
    perp_valid_cols: dict[str, pd.Series] = {}
    for symbol in common:
        spot, spot_valid = _prepare_close(
            spot_raw.get(symbol), grid, min_quote_volume, max_ffill_bars
        )
        perp, perp_valid = _prepare_close(
            perp_raw.get(symbol), grid, min_quote_volume, max_ffill_bars
        )
        spot_cols[symbol] = spot
        perp_cols[symbol] = perp
        spot_valid_cols[symbol] = spot_valid
        perp_valid_cols[symbol] = perp_valid
    funding, funding_mask = load_funding_aligned(common, grid, funding_days, cache_path)
    return PairPanel(
        index=grid,
        spot=pd.DataFrame(spot_cols, index=grid),
        perp=pd.DataFrame(perp_cols, index=grid),
        spot_valid=pd.DataFrame(spot_valid_cols, index=grid).fillna(False),
        perp_valid=pd.DataFrame(perp_valid_cols, index=grid).fillna(False),
        funding_events=funding,
        funding_mask=funding_mask,
        interval=interval,
    )


@dataclass
class PerpPanel:
    """Aligned perp close/funding panel."""

    index: pd.DatetimeIndex
    close: pd.DataFrame
    valid: pd.DataFrame
    funding_events: pd.DataFrame
    funding_mask: pd.DataFrame
    interval: str = "1h"

    @property
    def hours_per_bar(self) -> float:
        return INTERVAL_HOURS[self.interval]


@dataclass
class PairPanel:
    """Aligned spot/perp close panel for delta-neutral pairs."""

    index: pd.DatetimeIndex
    spot: pd.DataFrame
    perp: pd.DataFrame
    spot_valid: pd.DataFrame
    perp_valid: pd.DataFrame
    funding_events: pd.DataFrame
    funding_mask: pd.DataFrame
    interval: str = "1h"

    @property
    def hours_per_bar(self) -> float:
        return INTERVAL_HOURS[self.interval]

    @property
    def trade_valid(self) -> pd.DataFrame:
        return self.spot_valid & self.perp_valid

    @property
    def basis(self) -> pd.DataFrame:
        return self.perp / self.spot - 1.0


# ---------------------------------------------------------------------------
# Causal feature builders.
# ---------------------------------------------------------------------------
def trailing_funding(
    F: pd.DataFrame,
    lookback_bars: int,
    mask: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Mean funding per settlement over the trailing ``lookback_bars`` bars.

    ``F`` holds funding rates on settlement bars and zero elsewhere (as
    produced by :func:`hf.data.funding_matrix`). The returned value is the
    average rate per settlement, so 1e-4 means 1 bp per 8h settlement.
    """
    if lookback_bars < 1:
        raise ValueError("lookback_bars must be >= 1")
    if mask is None:
        mask = F != 0.0
    total = (F * mask.astype(float)).rolling(lookback_bars, min_periods=1).sum()
    count = mask.astype(float).rolling(lookback_bars, min_periods=1).sum()
    return total / count.replace(0.0, np.nan)


def last_funding(F: pd.DataFrame, mask: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Most recent settled funding rate (carried forward between settlements)."""
    if mask is None:
        mask = F != 0.0
    return F.where(mask).ffill()


def funding_change(
    F: pd.DataFrame,
    short_bars: int = 8,
    long_bars: int = 24,
    mask: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Change in trailing funding: short-window mean minus long-window mean."""
    return trailing_funding(F, short_bars, mask) - trailing_funding(F, long_bars, mask)


def funding_acceleration(F: pd.DataFrame, mask: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Second difference of funding: short mean - 2 * mid mean + long mean."""
    return (
        trailing_funding(F, 8, mask)
        - 2.0 * trailing_funding(F, 24, mask)
        + trailing_funding(F, 72, mask)
    )


def time_series_zscore(
    frame: pd.DataFrame, window_bars: int, min_periods: Optional[int] = None
) -> pd.DataFrame:
    """Rolling time-series z-score per symbol (uses data up to each bar)."""
    if min_periods is None:
        min_periods = max(24, window_bars // 5)
    mean = frame.rolling(window_bars, min_periods=min_periods).mean()
    std = frame.rolling(window_bars, min_periods=min_periods).std()
    return (frame - mean) / std.replace(0.0, np.nan)


def basis_panel(perp: pd.DataFrame, spot: pd.DataFrame) -> pd.DataFrame:
    """Perp-spot basis as a fraction of spot (perp / spot - 1)."""
    return perp.reindex(columns=spot.columns) / spot - 1.0


def basis_zscore(
    basis: pd.DataFrame, window_bars: int, min_periods: Optional[int] = None
) -> pd.DataFrame:
    """Time-series z-score of the basis level."""
    return time_series_zscore(basis, window_bars, min_periods)


def basis_change(basis: pd.DataFrame, bars: int) -> pd.DataFrame:
    """Change in basis over ``bars`` bars."""
    return basis.diff(bars)


# ---------------------------------------------------------------------------
# Rebalance events and weight builders.
# ---------------------------------------------------------------------------
def make_events(
    index: pd.DatetimeIndex,
    every_bars: Optional[int] = None,
    hours: Optional[Sequence[int]] = None,
    minute: int = 0,
    every_n: int = 1,
) -> pd.DatetimeIndex:
    """Build causal rebalance timestamps.

    ``hours`` selects top-of-hour bars (e.g. ``(0, 8, 16)`` aligns with 8h
    funding settlements); ``every_n`` takes every N-th selected bar. If
    ``hours`` is None, simply take every ``every_bars``-th bar.
    """
    if hours is not None:
        mask = index.hour.isin(list(hours)) & (index.minute == minute)
        selected = index[mask]
        return selected[::every_n]
    step = every_bars or 1
    return index[::step]


def _apply_event_mask(
    target: pd.DataFrame, index: pd.DatetimeIndex, events: pd.DatetimeIndex
) -> pd.DataFrame:
    """Keep target rows only on events and forward-fill between them."""
    out = pd.DataFrame(np.nan, index=index, columns=target.columns)
    shared = events.intersection(target.index)
    out.loc[shared] = target.loc[shared].to_numpy()
    return out.ffill().fillna(0.0)


def rank_ls_weights(
    signal: pd.DataFrame,
    events: pd.DatetimeIndex,
    n_long: int,
    n_short: int = 0,
    gross: float = 1.0,
    entry_rank: Optional[int] = None,
    exit_rank: Optional[int] = None,
    long_only: bool = False,
) -> pd.DataFrame:
    """Ranked long/short target weights with optional rank hysteresis.

    Higher signal values are long. Without hysteresis the selection is fully
    vectorized. With hysteresis, held names remain while their rank stays
    within ``exit_rank``; new names enter only inside ``entry_rank``. Long and
    short books are disjoint.
    """
    if long_only:
        n_short = 0
    if n_long < 0 or n_short < 0 or n_long + n_short < 1:
        raise ValueError("At least one long or short slot is required")
    sub = signal.loc[events]
    if entry_rank is None:
        entry_rank = max(n_long, n_short, 1)
    if exit_rank is None:
        exit_rank = max(2 * entry_rank, n_long, n_short)
    if exit_rank < entry_rank:
        raise ValueError("exit_rank must be >= entry_rank")

    required = n_long if long_only else n_long + n_short
    values = sub.to_numpy(float)
    n_rows, n_cols = values.shape
    valid = ~np.isnan(values)
    inf_values = np.where(valid, values, np.inf)
    order = np.argsort(inf_values, axis=1)
    ranks = np.empty_like(values)
    ranks[np.arange(n_rows)[:, None], order] = np.where(
        valid[np.arange(n_rows)[:, None], order], np.arange(n_cols) + 1, np.nan
    )
    out = np.zeros((n_rows, n_cols))
    held_long = np.zeros(n_cols, dtype=bool)
    held_short = np.zeros(n_cols, dtype=bool)
    for row in range(n_rows):
        r = ranks[row]
        v = valid[row]
        nv = int(v.sum())
        if nv < required:
            held_long[:] = False
            held_short[:] = False
            continue

        # Longs: top of the cross-section. Ranks are 1 = lowest signal, so the
        # long entry/exit bands are ranks above nv - entry_rank / nv - exit_rank.
        long_exit_floor = nv - exit_rank
        long_entry_floor = nv - entry_rank
        long_candidates = np.where(held_long & v & (r > long_exit_floor))[0]
        long_candidates = long_candidates[np.argsort(-r[long_candidates])]
        new_longs = np.where(~held_long & v & (r > long_entry_floor) & ~held_short)[0]
        new_longs = new_longs[np.argsort(-r[new_longs])]
        selected_long = np.concatenate([long_candidates, new_longs])[:n_long]
        held_long[:] = False
        held_long[selected_long] = True
        if n_short > 0:
            # Shorts: bottom of the cross-section, disjoint from longs.
            short_candidates = np.where(held_short & v & (r <= exit_rank) & ~held_long)[0]
            short_candidates = short_candidates[np.argsort(r[short_candidates])]
            new_shorts = np.where(~held_short & v & (r <= entry_rank) & ~held_long)[0]
            new_shorts = new_shorts[np.argsort(r[new_shorts])]
            selected_short = np.concatenate([short_candidates, new_shorts])[:n_short]
            held_short[:] = False
            held_short[selected_short] = True
        else:
            selected_short = np.array([], dtype=int)
        if len(selected_long):
            out[row, selected_long] = gross / (n_long if long_only else 2.0 * n_long)
        if len(selected_short):
            out[row, selected_short] = -gross / (2.0 * n_short)

    target = pd.DataFrame(out, index=sub.index, columns=sub.columns)
    return _apply_event_mask(target, signal.index, events)


def zscore_ls_weights(
    signal: pd.DataFrame,
    events: pd.DatetimeIndex,
    gross: float = 1.0,
    max_weight: Optional[float] = None,
    top_n_long: Optional[int] = None,
    top_n_short: Optional[int] = None,
    long_only: bool = False,
    clip: float = 3.0,
    min_valid: int = 4,
) -> pd.DataFrame:
    """L1-normalized cross-sectional z-score weights applied on events."""
    z = cross_sectional_zscore(signal, clip=clip)
    if long_only:
        z = z.clip(lower=0.0)
    nvalid = signal.notna().sum(axis=1)
    z = z.where(signal.notna() & (nvalid >= min_valid).to_numpy()[:, None], 0.0)
    if top_n_long is not None:
        long_rank = signal.rank(axis=1, ascending=False)
        z = z.where(long_rank <= top_n_long, 0.0)
    if top_n_short is not None and not long_only:
        short_rank = signal.rank(axis=1, ascending=True)
        z = z.where(short_rank <= top_n_short, 0.0)
    z = z.fillna(0.0)
    denom = z.abs().sum(axis=1).replace(0.0, np.nan)
    w = z.div(denom, axis=0).fillna(0.0) * gross
    if max_weight is not None:
        w = w.clip(-max_weight, max_weight)
        denom = w.abs().sum(axis=1).replace(0.0, np.nan)
        w = w.div(denom, axis=0).fillna(0.0) * gross
    return _apply_event_mask(w, signal.index, events)


# ---------------------------------------------------------------------------
# Delta-neutral spot/perp carry state machine.
# ---------------------------------------------------------------------------
@dataclass
class CarryConfig:
    """Entry/exit configuration for delta-neutral funding carry."""

    entry_bps: float = 1.0
    exit_bps: float = 0.0
    max_names: int = 5
    margin_fraction: float = 0.20
    min_hold_hours: float = 24.0
    check_hours: tuple[int, ...] = (0, 8, 16)
    check_every_n: int = 1
    capital_mode: str = "fixed_slots"  # "fixed_slots" or "all_in"
    basis_stop_bps: Optional[float] = None
    basis_entry_max_bps: Optional[float] = None
    basis_entry_min_bps: Optional[float] = None
    rank_rotation: bool = False
    stop_cooldown_hours: float = 24.0
    min_signal_valid: int = 1


@dataclass
class CarryTradeLog:
    """Per-symbol activity log for a delta-neutral carry run."""

    entries: list[dict] = field(default_factory=list)
    exits: list[dict] = field(default_factory=list)
    stops: list[dict] = field(default_factory=list)


@dataclass
class CarryWeights:
    """Spot/perp pair weights and trade log."""

    spot: pd.DataFrame
    perp: pd.DataFrame
    log: CarryTradeLog = field(default_factory=CarryTradeLog)


def carry_pair_weights(
    panel: PairPanel,
    signal: pd.DataFrame,
    config: CarryConfig,
    start: Optional[pd.Timestamp] = None,
) -> CarryWeights:
    """Build causal delta-neutral pair weights from a funding signal.

    For each active symbol the portfolio is long spot and short perp with the
    same notional. With ``capital_mode="fixed_slots"`` each of the
    ``max_names`` slots receives ``1 / (max_names * (1 + margin))`` of equity
    for each leg (remaining slots stay in cash); with ``"all_in"`` the active
    slots share all equity. ``margin`` is the initial margin fraction required
    for the short perp notional, so capital used by a full slot is
    ``spot notional * (1 + margin)``.

    Entry/exit checks occur on ``check_hours`` aligned to funding settlements.
    Optional basis filters and a basis stop-loss are applied causally; the
    stop can trigger on any bar where both spot and perp are tradable.
    """
    index = panel.index
    symbols = list(panel.spot.columns)
    signal = signal.reindex(index=index, columns=symbols)
    basis = panel.basis
    tradable = panel.trade_valid
    hours_per_bar = panel.hours_per_bar
    entry_thr = config.entry_bps / 1e4
    exit_thr = config.exit_bps / 1e4

    events = make_events(
        index,
        hours=config.check_hours,
        every_n=config.check_every_n,
    )
    if start is not None:
        events = events[events >= pd.Timestamp(start)]
    if len(events) == 0:
        empty = pd.DataFrame(0.0, index=index, columns=symbols)
        return CarryWeights(spot=empty.copy(), perp=empty.copy())

    log = CarryTradeLog()
    active: dict[str, dict] = {}
    cooldown_until: dict[str, pd.Timestamp] = {}
    changes: dict[pd.Timestamp, pd.Series] = {}
    current = pd.Series(0.0, index=symbols)

    def _pair_weight(n_active: int) -> float:
        if config.capital_mode == "all_in":
            return 1.0 / (max(n_active, 1) * (1.0 + config.margin_fraction))
        return 1.0 / (config.max_names * (1.0 + config.margin_fraction))

    def _row_for_active() -> pd.Series:
        row = pd.Series(0.0, index=symbols)
        if not active:
            return row
        weight = _pair_weight(len(active))
        for name in active:
            row[name] = weight
        return row

    def _apply_stops(lo: pd.Timestamp, hi: pd.Timestamp) -> None:
        """Flatten positions whose adverse basis move exceeds the stop."""
        nonlocal current
        if config.basis_stop_bps is None or not active:
            return
        window = index[(index > lo) & (index <= hi)]
        if len(window) == 0:
            return
        stop_hits: dict[pd.Timestamp, list[str]] = {}
        for name in list(active):
            info = active[name]
            entry_basis = info["entry_basis"]
            if not np.isfinite(entry_basis):
                continue
            b = basis[name].reindex(window)
            valid = tradable[name].reindex(window).fillna(False)
            adverse = (b - entry_basis) * 1e4
            hit = adverse.where(valid).dropna()
            hit = hit[hit >= config.basis_stop_bps]
            if len(hit):
                stop_time = hit.index[0]
                stop_hits.setdefault(stop_time, []).append(name)
        for stop_time in sorted(stop_hits):
            stopped = stop_hits[stop_time]
            new_row = current.copy()
            for name in stopped:
                if name in active:
                    info = active.pop(name)
                    new_row[name] = 0.0
                    cooldown_until[name] = stop_time + pd.Timedelta(
                        hours=config.stop_cooldown_hours
                    )
                    log.stops.append(
                        {
                            "time": stop_time,
                            "symbol": name,
                            "entry_time": info["entry_time"],
                            "entry_basis_bps": info["entry_basis"] * 1e4,
                            "stop_basis_bps": float(basis[name].loc[stop_time] * 1e4),
                        }
                    )
            changes[stop_time] = new_row
            current = new_row

    prev_event: Optional[pd.Timestamp] = None
    for event_time in events:
        if prev_event is not None:
            _apply_stops(prev_event, event_time)

        at_time_valid = tradable.loc[event_time].fillna(False)
        sig_now = signal.loc[event_time]

        # Exits at this event.
        for name in list(active):
            info = active[name]
            if not at_time_valid.get(name, False):
                # Cannot trade while the market is not tradable; keep position.
                continue
            held_hours = (event_time - info["entry_time"]).total_seconds() / 3600.0
            if config.rank_rotation:
                continue  # handled below against the target ranking
            value = sig_now.get(name, np.nan)
            # A missing signal is not an exit reason: funding history can be
            # sparse or transiently unavailable while the pair is still held.
            if held_hours >= config.min_hold_hours and np.isfinite(value) and value < exit_thr:
                active.pop(name)
                current[name] = 0.0
                log.exits.append({"time": event_time, "symbol": name, "reason": "funding"})

        # Candidate pool for entries.
        eligible: list[str] = []
        for name in symbols:
            if name in active:
                continue
            if not at_time_valid.get(name, False):
                continue
            if name in cooldown_until and event_time <= cooldown_until[name]:
                continue
            value = sig_now.get(name, np.nan)
            if not np.isfinite(value):
                continue
            if config.rank_rotation:
                if value < entry_thr:
                    continue
            else:
                if value < entry_thr:
                    continue
            b_now = basis[name].loc[event_time]
            if config.basis_entry_max_bps is not None and np.isfinite(b_now):
                if b_now * 1e4 > config.basis_entry_max_bps:
                    continue
            if config.basis_entry_min_bps is not None and np.isfinite(b_now):
                if b_now * 1e4 < config.basis_entry_min_bps:
                    continue
            eligible.append(name)

        if config.rank_rotation:
            # Rotation: target set is the top max_names valid names by signal;
            # exit names that fall out (subject to min hold), then fill.
            ranking = [
                (name, sig_now[name])
                for name in symbols
                if at_time_valid.get(name, False) and np.isfinite(sig_now.get(name, np.nan))
            ]
            ranking.sort(key=lambda item: item[1], reverse=True)
            target_names = [name for name, _ in ranking[: config.max_names]]
            for name in list(active):
                info = active[name]
                held_hours = (event_time - info["entry_time"]).total_seconds() / 3600.0
                if name not in target_names and held_hours >= config.min_hold_hours:
                    active.pop(name)
                    current[name] = 0.0
                    log.exits.append({"time": event_time, "symbol": name, "reason": "rotation"})
            eligible = [name for name in target_names if name in eligible or name in active]
            eligible = [name for name in eligible if name not in active]
            # Fill in signal order.
            order = {name: sig_now.get(name, -np.inf) for name in eligible}
            eligible.sort(key=lambda name: order.get(name, -np.inf), reverse=True)

        slots = config.max_names - len(active)
        for name in eligible[: max(slots, 0)]:
            active[name] = {
                "entry_time": event_time,
                "entry_basis": float(basis[name].loc[event_time]),
            }
            log.entries.append(
                {
                    "time": event_time,
                    "symbol": name,
                    "signal_bps": float(sig_now[name] * 1e4),
                    "basis_bps": float(basis[name].loc[event_time] * 1e4),
                }
            )

        new_row = _row_for_active()
        changes[event_time] = new_row
        current = new_row
        prev_event = event_time

    # Materialize target weights by forward-filling change rows. Explicit
    # zero rows (exits and stops) are kept because only missing rows are NaN.
    pair = pd.DataFrame(np.nan, index=index, columns=symbols)
    for timestamp in sorted(changes):
        pair.loc[timestamp] = changes[timestamp].to_numpy()
    pair = pair.ffill().fillna(0.0)

    return CarryWeights(spot=pair.copy(), perp=-pair.copy(), log=log)


# ---------------------------------------------------------------------------
# Calendar baskets and basis mean-reversion pair weights.
# ---------------------------------------------------------------------------
def calendar_events(index: pd.DatetimeIndex, frequency: str = "MS") -> pd.DatetimeIndex:
    """First bar at or after each calendar boundary (MS/W/D)."""
    if frequency == "MS":
        boundaries = pd.date_range(
            index.min().normalize().replace(day=1), index.max(), freq="MS", tz="UTC"
        )
    elif frequency == "W":
        boundaries = pd.date_range(index.min().normalize(), index.max(), freq="7D", tz="UTC")
    elif frequency == "D":
        boundaries = pd.date_range(index.min().normalize(), index.max(), freq="D", tz="UTC")
    else:
        raise ValueError(f"Unsupported calendar frequency: {frequency}")
    events = []
    for boundary in boundaries:
        position = int(index.searchsorted(boundary))
        if position < len(index):
            events.append(index[position])
    return pd.DatetimeIndex(sorted(set(events)))


def static_basket_weights(
    panel: PairPanel,
    names: Sequence[str],
    margin_fraction: float = 0.20,
    start: Optional[pd.Timestamp] = None,
    gross: Optional[float] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Equal-weight static always-on pair basket.

    With ``gross=None`` each name receives ``1 / (K * (1 + margin))`` of
    equity on each leg (fully deployed with margin). If ``gross`` is given
    (e.g. 1.0), ``gross / (2K)`` is used per leg so total gross exposure is
    exactly ``gross``.
    """
    names = list(names)
    symbols = list(panel.spot.columns)
    missing = [name for name in names if name not in symbols]
    if missing:
        raise ValueError(f"Unknown symbols: {missing}")
    if gross is not None:
        pair_weight = gross / (2.0 * len(names))
    else:
        pair_weight = 1.0 / (len(names) * (1.0 + margin_fraction))
    events = make_events(panel.index, hours=(0, 8, 16))
    if start is not None:
        events = events[events >= pd.Timestamp(start)]
    tradable = panel.trade_valid
    enter_time = None
    for timestamp in events:
        if tradable.loc[timestamp, names].all():
            enter_time = timestamp
            break
    target = pd.DataFrame(0.0, index=panel.index, columns=symbols)
    if enter_time is not None:
        target.loc[enter_time:, names] = pair_weight
    return target.copy(), -target.copy()


def dynamic_basket_weights(
    panel: PairPanel,
    score: pd.DataFrame,
    events: pd.DatetimeIndex,
    max_names: int = 5,
    margin_fraction: float = 0.20,
    bvol: Optional[pd.DataFrame] = None,
    bvol_max: Optional[float] = None,
    min_score_bps: Optional[float] = None,
    basis_min_bps: Optional[float] = None,
    basis_max_bps: Optional[float] = None,
    always_include: Sequence[str] = (),
    all_in: bool = False,
    weight_mode: str = "equal",
    start: Optional[pd.Timestamp] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causal periodic top-N basket selection (equal or inverse-vol weights).

    At each event, names are filtered by tradability, optional trailing
    basis-vol cap, optional basis band and optional minimum score; the highest
    scores fill the remaining slots. Fixed slots keep unused capital in cash;
    ``all_in`` shares all equity across the active names. ``weight_mode``
    ``"invvol"`` sizes active names inversely to trailing basis volatility.
    """
    symbols = list(panel.spot.columns)
    index = panel.index
    basis = panel.basis
    tradable = panel.trade_valid
    rows: list[pd.Series] = []
    row_times: list[pd.Timestamp] = []
    for timestamp in events:
        if start is not None and timestamp < pd.Timestamp(start):
            continue
        if timestamp not in index:
            continue
        eligible: list[tuple[float, str]] = []
        for symbol in symbols:
            if not bool(tradable.at[timestamp, symbol]):
                continue
            value = score.at[timestamp, symbol]
            if not np.isfinite(value):
                continue
            if bvol is not None and bvol_max is not None:
                vol = bvol.at[timestamp, symbol]
                if not np.isfinite(vol) or vol > bvol_max:
                    continue
            b = basis.at[timestamp, symbol]
            if basis_min_bps is not None and np.isfinite(b) and b * 1e4 < basis_min_bps:
                continue
            if basis_max_bps is not None and np.isfinite(b) and b * 1e4 > basis_max_bps:
                continue
            if min_score_bps is not None and value * 1e4 < min_score_bps:
                continue
            eligible.append((float(value), symbol))
        eligible.sort(reverse=True)
        chosen: list[str] = []
        for symbol in always_include:
            if (
                symbol in symbols
                and bool(tradable.at[timestamp, symbol])
                and np.isfinite(score.at[timestamp, symbol])
            ):
                chosen.append(symbol)
        for _, symbol in eligible:
            if len(chosen) >= max_names:
                break
            if symbol not in chosen:
                chosen.append(symbol)
        chosen = chosen[:max_names]
        row = pd.Series(0.0, index=symbols)
        if chosen:
            if weight_mode == "invvol" and bvol is not None:
                inverse = np.array([1.0 / max(float(bvol.at[timestamp, s]), 1e-4) for s in chosen])
                inverse = inverse / inverse.sum()
                for symbol, weight in zip(chosen, inverse):
                    row[symbol] = weight / (1.0 + margin_fraction)
            elif all_in:
                pair_weight = 1.0 / (len(chosen) * (1.0 + margin_fraction))
                for symbol in chosen:
                    row[symbol] = pair_weight
            else:
                pair_weight = 1.0 / (max_names * (1.0 + margin_fraction))
                for symbol in chosen:
                    row[symbol] = pair_weight
        rows.append(row)
        row_times.append(timestamp)
    if not rows:
        empty = pd.DataFrame(0.0, index=index, columns=symbols)
        return empty.copy(), empty.copy()
    target = pd.DataFrame(rows, index=pd.DatetimeIndex(row_times), columns=symbols)
    target = target.reindex(index).ffill().fillna(0.0)
    return target.copy(), -target.copy()


@dataclass
class BasisConfig:
    """Entry/exit configuration for perp-spot basis mean-reversion pairs."""

    entry_z: float = 2.5
    exit_z: float = 0.5
    max_hold_hours: float = 24.0
    min_hold_hours: float = 0.0
    max_names: int = 3
    margin_fraction: float = 0.20
    z_window_bars: int = 720
    z_min_periods: int = 240
    check_hours: tuple[int, ...] = (0, 4, 8, 12, 16, 20)
    check_every_n: int = 1
    capital_mode: str = "fixed_slots"


def basis_pair_weights(
    panel: PairPanel,
    config: BasisConfig,
    start: Optional[pd.Timestamp] = None,
) -> CarryWeights:
    """Long-spot/short-perp basis mean-reversion state machine.

    Only the implementable direction is traded: when the perp trades rich
    versus spot (basis z-score above ``entry_z``), the book is long spot and
    short perp, earning funding when positive and profiting if the basis
    reverts. The mirror trade (short spot) is not modelled because spot
    borrowing is not available. Positions exit when the z-score falls to
    ``exit_z`` or after ``max_hold_hours``.
    """
    index = panel.index
    symbols = list(panel.spot.columns)
    basis = panel.basis.where(panel.trade_valid)
    zb = time_series_zscore(basis, config.z_window_bars, min_periods=config.z_min_periods)
    tradable = panel.trade_valid
    hours_per_bar = panel.hours_per_bar
    events = make_events(index, hours=config.check_hours, every_n=config.check_every_n)
    if start is not None:
        events = events[events >= pd.Timestamp(start)]
    log = CarryTradeLog()
    active: dict[str, dict] = {}
    changes: dict[pd.Timestamp, pd.Series] = {}
    rows: list[pd.Series] = []
    times: list[pd.Timestamp] = []
    for timestamp in events:
        # Exits.
        for symbol in list(active):
            if not bool(tradable.at[timestamp, symbol]):
                continue
            z = zb.at[timestamp, symbol]
            held_hours = (timestamp - active[symbol]["entry_time"]).total_seconds() / 3600.0
            if held_hours < config.min_hold_hours:
                continue
            if (np.isfinite(z) and z <= config.exit_z) or (held_hours >= config.max_hold_hours):
                active.pop(symbol)
                log.exits.append(
                    {
                        "time": timestamp,
                        "symbol": symbol,
                        "reason": (
                            "reversion" if np.isfinite(z) and z <= config.exit_z else "max_hold"
                        ),
                    }
                )
        # Entries: richest basis first.
        candidates: list[tuple[float, str]] = []
        for symbol in symbols:
            if symbol in active or not bool(tradable.at[timestamp, symbol]):
                continue
            z = zb.at[timestamp, symbol]
            if np.isfinite(z) and z >= config.entry_z:
                candidates.append((float(z), symbol))
        candidates.sort(reverse=True)
        slots = config.max_names - len(active)
        for z, symbol in candidates[: max(slots, 0)]:
            active[symbol] = {
                "entry_time": timestamp,
                "entry_z": z,
                "entry_basis": float(basis.at[timestamp, symbol]),
            }
            log.entries.append(
                {
                    "time": timestamp,
                    "symbol": symbol,
                    "entry_z": z,
                    "entry_basis_bps": float(basis.at[timestamp, symbol] * 1e4),
                }
            )
        row = pd.Series(0.0, index=symbols)
        if active:
            pair_weight = 1.0 / (config.max_names * (1.0 + config.margin_fraction))
            for symbol in active:
                row[symbol] = pair_weight
        rows.append(row)
        times.append(timestamp)
    if not rows:
        empty = pd.DataFrame(0.0, index=index, columns=symbols)
        return CarryWeights(spot=empty.copy(), perp=empty.copy())
    target = pd.DataFrame(rows, index=pd.DatetimeIndex(times), columns=symbols)
    target = target.reindex(index).ffill().fillna(0.0)
    return CarryWeights(spot=target.copy(), perp=-target.copy(), log=log)


# ---------------------------------------------------------------------------
# Backtest wrappers with explicit cost accounting.
# ---------------------------------------------------------------------------
@dataclass
class XsBacktestResult:
    """Perp-only cross-sectional backtest output."""

    name: str
    portfolio: PortfolioResult
    total_costs: pd.Series


@dataclass
class PairBacktestResult:
    """Delta-neutral spot/perp backtest output."""

    name: str
    portfolio: PortfolioResult
    total_costs: pd.Series
    extra_costs: pd.Series
    spot_weights: pd.DataFrame
    perp_weights: pd.DataFrame


def run_xs_portfolio(
    panel: PerpPanel,
    weights: pd.DataFrame,
    cost_multiplier: float = 1.0,
    name: str = "carry_xs",
    initial_capital: float = 10_000.0,
) -> XsBacktestResult:
    """Run a perp-only portfolio through the shared backtester."""
    weights = weights.reindex(index=panel.index, columns=panel.close.columns).fillna(0.0)
    cost = CostConfig(
        fee_rate=PERP_FEE_RATE * cost_multiplier,
        slippage=PERP_SLIPPAGE * cost_multiplier,
    )
    portfolio = run_portfolio(
        panel.close,
        weights,
        funding=panel.funding_events,
        cost=cost,
        initial_capital=initial_capital,
        name=name,
    )
    return XsBacktestResult(name=name, portfolio=portfolio, total_costs=portfolio.costs.copy())


def run_pair_portfolio(
    panel: PairPanel,
    spot_weights: pd.DataFrame,
    perp_weights: pd.DataFrame,
    cost_multiplier: float = 1.0,
    name: str = "carry_pair",
    initial_capital: float = 10_000.0,
) -> PairBacktestResult:
    """Run a spot+perp pair portfolio with both legs' costs and funding.

    The shared engine charges the perp cost on total turnover (both legs).
    The extra spot cost differential is passed through ``extra_cost_series``
    so total transaction cost equals ``spot_turnover * spot_per_side +
    perp_turnover * perp_per_side``. Funding is applied only to perp legs.
    """
    symbols = list(panel.spot.columns)
    spot_w = spot_weights.reindex(index=panel.index, columns=symbols).fillna(0.0)
    perp_w = perp_weights.reindex(index=panel.index, columns=symbols).fillna(0.0)
    spot_cols = [f"{s}@spot" for s in symbols]
    perp_cols = [f"{s}@perp" for s in symbols]
    closes = pd.concat(
        [
            panel.spot.rename(columns=lambda s: f"{s}@spot"),
            panel.perp.rename(columns=lambda s: f"{s}@perp"),
        ],
        axis=1,
    )
    weights = pd.concat(
        [
            spot_w.rename(columns=lambda s: f"{s}@spot"),
            perp_w.rename(columns=lambda s: f"{s}@perp"),
        ],
        axis=1,
    )
    funding = pd.concat(
        [
            pd.DataFrame(0.0, index=panel.index, columns=spot_cols),
            panel.funding_events.rename(columns=lambda s: f"{s}@perp"),
        ],
        axis=1,
    )
    perp_side = PERP_PER_SIDE * cost_multiplier
    spot_side = SPOT_PER_SIDE * cost_multiplier
    previous_spot = spot_w.shift(1).fillna(0.0)
    spot_turnover = (spot_w - previous_spot).abs().sum(axis=1)
    extra = spot_turnover.shift(1).fillna(0.0) * (spot_side - perp_side)
    cost = CostConfig(
        fee_rate=PERP_FEE_RATE * cost_multiplier,
        slippage=PERP_SLIPPAGE * cost_multiplier,
    )
    portfolio = run_portfolio(
        closes,
        weights,
        funding=funding,
        cost=cost,
        initial_capital=initial_capital,
        name=name,
        extra_cost_series=extra,
    )
    total_costs = portfolio.costs + extra
    return PairBacktestResult(
        name=name,
        portfolio=portfolio,
        total_costs=total_costs,
        extra_costs=extra,
        spot_weights=spot_w,
        perp_weights=perp_w,
    )


# ---------------------------------------------------------------------------
# Metrics, frequency diagnostics, stress and breakeven.
# ---------------------------------------------------------------------------
def _window_mask(
    index: pd.DatetimeIndex, start: Optional[pd.Timestamp], end: Optional[pd.Timestamp]
) -> pd.Series:
    mask = pd.Series(True, index=index)
    if start is not None:
        mask &= index >= pd.Timestamp(start)
    if end is not None:
        mask &= index <= pd.Timestamp(end)
    return mask


def activity_stats(
    weights: pd.DataFrame,
    hours_per_bar: float = 1.0,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> dict[str, float]:
    """Count position episodes, holding times and rebalance activity.

    A position episode starts when a symbol's weight becomes non-zero and
    ends when it returns to zero (or flips sign). Weight changes while a
    position remains open count as rebalance actions, not new entries.
    """
    mask = _window_mask(weights.index, start, end)
    w = weights.loc[mask].fillna(0.0)
    if w.empty:
        return {}
    active = w.abs().to_numpy() > 1e-9
    signs = np.sign(w.to_numpy())
    prev_active = np.vstack([np.zeros((1, active.shape[1]), dtype=bool), active[:-1]])
    prev_sign = np.vstack([np.zeros((1, active.shape[1])), signs[:-1]])
    entries = active & (~prev_active | (signs != prev_sign))
    exits = (~active) & prev_active
    n_entries = int(entries.sum())
    n_exits = int(exits.sum())
    durations: list[float] = []
    open_positions = 0
    open_durations: list[float] = []
    n_bars = len(w)
    for col in range(w.shape[1]):
        starts = np.flatnonzero(entries[:, col])
        if len(starts) == 0:
            continue
        ends = np.flatnonzero(exits[:, col])
        for start_idx in starts:
            later = ends[ends > start_idx]
            if len(later):
                durations.append((later[0] - start_idx) * hours_per_bar)
            else:
                open_positions += 1
                open_durations.append((n_bars - 1 - start_idx) * hours_per_bar)
    all_durations = durations + open_durations
    days = max(n_bars * hours_per_bar / 24.0, 1e-9)
    any_change = w.diff().abs().sum(axis=1).to_numpy() > 1e-12
    return {
        "entries": n_entries,
        "exits": n_exits,
        "open_positions_end": open_positions,
        "closed_episodes": len(durations),
        "median_holding_hours": float(np.median(all_durations)) if all_durations else 0.0,
        "mean_holding_hours": float(np.mean(all_durations)) if all_durations else 0.0,
        "p25_holding_hours": float(np.percentile(all_durations, 25)) if all_durations else 0.0,
        "trades_per_day": n_entries / days,
        "trades_per_month": n_entries / days * 30.4375,
        "rebalance_actions": int(any_change.sum()),
        "rebalance_actions_per_day": float(any_change.sum()) / days,
        "avg_active_names": float(active.sum(axis=1).mean()),
    }


def _return_metrics(
    portfolio: PortfolioResult,
    total_costs: pd.Series,
    activity_weights: pd.DataFrame,
    hours_per_bar: float,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    is_pair: bool = False,
    include_activity: bool = True,
) -> dict[str, float]:
    """Combine shared period metrics with carry-specific attribution."""
    metrics = period_metrics(portfolio, start=start, end=end)
    if not metrics:
        return {}
    mask = _window_mask(portfolio.equity.index, start, end)
    idx = portfolio.equity.index[mask]
    years = float(metrics.get("years", 1.0)) or 1.0
    costs_window = total_costs.reindex(idx).fillna(0.0)
    returns = portfolio.returns.reindex(idx).fillna(0.0)
    gross = portfolio.gross_returns.reindex(idx).fillna(0.0)
    funding = portfolio.funding_cost.reindex(idx).fillna(0.0)
    turnover_window = portfolio.turnover.reindex(idx).fillna(0.0)
    cost_sum = float(costs_window.sum())
    pre_cost_edge_sum = float((returns + costs_window).sum())
    turnover_sum = float(turnover_window.sum())
    metrics = dict(metrics)
    metrics.update(
        {
            "total_cost_drag_pct_annual": cost_sum / years * 100.0,
            "gross_sum_pct_annual": float(gross.sum() / years * 100.0),
            "gross_arithmetic_pct_annual": float(gross.mean() * bars_per_year(idx) * 100.0),
            "net_arithmetic_pct_annual": float(returns.mean() * bars_per_year(idx) * 100.0),
            "funding_income_pct_annual": float(-funding.sum() / years * 100.0),
            "net_ex_funding_pct_annual": float((gross - costs_window).sum() / years * 100.0),
            "pre_cost_edge_pct_annual": pre_cost_edge_sum / years * 100.0,
            "breakeven_per_side_bps": (
                pre_cost_edge_sum / turnover_sum * 1e4 if turnover_sum > 1e-12 else np.nan
            ),
            "breakeven_cost_multiplier": (
                pre_cost_edge_sum / cost_sum if cost_sum > 1e-12 else np.nan
            ),
            "funding_income_share_of_edge": (
                float(-funding.sum() / pre_cost_edge_sum)
                if abs(pre_cost_edge_sum) > 1e-12
                else np.nan
            ),
        }
    )
    if include_activity:
        stats = activity_stats(activity_weights, hours_per_bar, start=start, end=end)
        metrics.update(stats)
    if is_pair:
        exposure = activity_weights.reindex(idx).abs()
        metrics["avg_pair_notional"] = float(exposure.sum(axis=1).mean())
        metrics["max_pair_notional"] = float(exposure.sum(axis=1).max())
    return metrics


def evaluate_xs(
    result: XsBacktestResult,
    hours_per_bar: float = 1.0,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    include_activity: bool = True,
) -> dict[str, float]:
    """Metrics for a perp-only cross-sectional result."""
    return _return_metrics(
        result.portfolio,
        result.total_costs,
        result.portfolio.weights,
        hours_per_bar,
        start=start,
        end=end,
        is_pair=False,
        include_activity=include_activity,
    )


def evaluate_pair(
    result: PairBacktestResult,
    hours_per_bar: float = 1.0,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    include_activity: bool = True,
) -> dict[str, float]:
    """Metrics for a delta-neutral pair result."""
    return _return_metrics(
        result.portfolio,
        result.total_costs,
        result.spot_weights,
        hours_per_bar,
        start=start,
        end=end,
        is_pair=True,
        include_activity=include_activity,
    )


def stitched_result(
    name: str,
    returns: pd.Series,
    gross_returns: pd.Series,
    total_costs: pd.Series,
    funding_cost: pd.Series,
    turnover: pd.Series,
    weights: pd.DataFrame,
    initial_capital: float = 10_000.0,
) -> PortfolioResult:
    """Assemble a PortfolioResult from stitched out-of-sample slices.

    The resulting object can be passed to the shared :func:`period_metrics`
    and :func:`evaluate_xs` / :func:`evaluate_pair` helpers so stitched OOS
    numbers use exactly the same annualization and drawdown code.
    """
    index = returns.index
    equity = initial_capital * (1.0 + returns).cumprod()
    empty = pd.DataFrame(index=index)
    return PortfolioResult(
        name=name,
        equity=equity,
        returns=returns,
        gross_returns=gross_returns,
        costs=total_costs,
        funding_cost=funding_cost,
        turnover=turnover,
        weights=weights,
        closes=empty,
        asset_returns=empty,
        metrics={},
    )


def generate_folds(
    data_start: pd.Timestamp,
    data_end: pd.Timestamp,
    train_months: int = 24,
    val_months: int = 6,
    test_months: int = 6,
    step_months: int = 6,
) -> list[dict[str, pd.Timestamp]]:
    """Generate chronological rolling walk-forward folds.

    Each fold has ``train``, ``validation`` and ``test`` windows. Selection
    uses only the validation window; the test window is evaluated once with
    the selected candidate. Folds stop when the validation window would reach
    the end of available data.
    """
    folds: list[dict[str, pd.Timestamp]] = []
    start = pd.Timestamp(data_start)
    end_limit = pd.Timestamp(data_end)
    while True:
        train_end = start + pd.DateOffset(months=train_months)
        val_end = train_end + pd.DateOffset(months=val_months)
        test_end = val_end + pd.DateOffset(months=test_months)
        if val_end >= end_limit:
            break
        actual_test_end = min(test_end, end_limit)
        folds.append(
            {
                "train_start": start,
                "train_end": train_end,
                "validation_end": val_end,
                "test_end": actual_test_end,
            }
        )
        start = start + pd.DateOffset(months=step_months)
    return folds


def select_on_validation(
    candidates: dict[str, dict[str, float]],
    min_return_pct: float = 0.0,
    min_sharpe: float = 0.0,
    max_drawdown_pct: float = -60.0,
    min_pct_invested: float = 0.0,
) -> tuple[str, dict[str, float]]:
    """Pick the best validation candidate with simple sanity guardrails."""
    eligible = [
        (name, metrics)
        for name, metrics in candidates.items()
        if metrics.get("cagr_pct", -1e9) > min_return_pct
        and metrics.get("sharpe", -1e9) > min_sharpe
        and metrics.get("max_drawdown_pct", -1e9) >= max_drawdown_pct
        and metrics.get("pct_invested", 0.0) >= min_pct_invested
    ]
    pool = eligible or list(candidates.items())
    if not pool:
        raise ValueError("No candidates supplied")
    name, metrics = max(
        pool,
        key=lambda item: (
            item[1].get("sharpe", -1e9),
            item[1].get("cagr_pct", -1e9),
        ),
    )
    return name, metrics


def summarise_metrics(metrics: dict[str, float]) -> str:
    """Compact one-line log format for carry research tables."""
    return (
        f"sharpe={metrics.get('sharpe', float('nan')):.2f} "
        f"cagr={metrics.get('cagr_pct', float('nan')):.1f}% "
        f"vol={metrics.get('annual_vol_pct', float('nan')):.1f}% "
        f"dd={metrics.get('max_drawdown_pct', float('nan')):.1f}% "
        f"turn={metrics.get('turnover_annual', float('nan')):.0f}/y "
        f"cost={metrics.get('total_cost_drag_pct_annual', float('nan')):.1f}%/y "
        f"fund={metrics.get('funding_income_pct_annual', float('nan')):.1f}%/y "
        f"trades/d={metrics.get('trades_per_day', float('nan')):.2f} "
        f"hold={metrics.get('median_holding_hours', float('nan')):.1f}h"
    )
