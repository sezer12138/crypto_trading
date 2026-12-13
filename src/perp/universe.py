"""Point-in-time dynamic universe selection for perp Momentum."""

from typing import Dict, Optional

import numpy as np
import pandas as pd


def _daily_dollar_volume(frame: pd.DataFrame) -> pd.Series:
    volume = frame["volume"]
    if "quote_volume" in frame.columns:
        dollar = frame["quote_volume"]
    else:
        dollar = frame["close"] * volume
    return dollar.resample("1D").sum()


def build_dynamic_universe(
    prices: Dict[str, pd.DataFrame],
    top_n: int = 10,
    lookback_days: int = 30,
    min_history_days: int = 30,
    entry_rank: Optional[int] = None,
    exit_rank: Optional[int] = None,
    min_hold_months: int = 0,
) -> pd.DataFrame:
    """Select the top-N symbols each month by trailing dollar volume.

    The selection at a month start uses only the trailing window ending the day before,
    so the mask is causal. Symbols with fewer than ``min_history_days`` daily observations
    in the window are excluded (new listings).

    Stability controls:
    - ``entry_rank``: a non-held symbol must rank at or above this to enter (default top_n).
    - ``exit_rank``: a held symbol is kept while ranked at or above this (default top_n).
    - ``min_hold_months``: do not remove a holding before this many completed months.
    """
    entry_rank = top_n if entry_rank is None else entry_rank
    exit_rank = top_n if exit_rank is None else exit_rank
    if not prices:
        raise ValueError("prices must not be empty")
    daily = pd.DataFrame({symbol: _daily_dollar_volume(frame) for symbol, frame in prices.items()})
    daily = daily.sort_index()
    first = daily.index.min()
    last = daily.index.max()
    month_starts = pd.date_range(
        start=(first + pd.Timedelta(days=lookback_days)).normalize().replace(day=1),
        end=last,
        freq="MS",
        tz="UTC" if daily.index.tz is not None else None,
    )
    rows = []
    selected = set()
    held_months: Dict[str, int] = {}
    previous_month = None
    for month_start in month_starts:
        window_start = month_start - pd.Timedelta(days=lookback_days)
        window = daily.loc[(daily.index >= window_start) & (daily.index < month_start)]
        counts = window.count()
        averages = window.mean()
        eligible_series = averages.where(counts >= min_history_days)
        ranks = eligible_series.rank(ascending=False, method="first")
        eligible = set(eligible_series.dropna().index)

        if previous_month is not None:
            for symbol in list(selected):
                held_months[symbol] = held_months.get(symbol, 0) + 1

        removals = []
        for symbol in list(selected):
            if symbol not in eligible:
                removals.append(symbol)
                continue
            rank = ranks.get(symbol, float("inf"))
            if rank > exit_rank and held_months.get(symbol, 0) >= min_hold_months:
                removals.append(symbol)
        for symbol in removals:
            selected.discard(symbol)
            held_months.pop(symbol, None)

        # Enter only names inside the entry buffer; fill remaining slots with the best
        # eligible names so the portfolio can still reach top_n in early months.
        candidates = [
            symbol for symbol in eligible if symbol not in selected and ranks[symbol] <= entry_rank
        ]
        candidates.sort(key=lambda symbol: ranks[symbol])
        for symbol in candidates:
            if len(selected) >= top_n:
                break
            selected.add(symbol)
            held_months[symbol] = 0
        if len(selected) < top_n:
            fill = [symbol for symbol in eligible if symbol not in selected]
            fill.sort(key=lambda symbol: ranks[symbol])
            for symbol in fill:
                if len(selected) >= top_n:
                    break
                selected.add(symbol)
                held_months[symbol] = 0

        # Min-hold can temporarily push the count above top_n. Trim the worst names that
        # have completed their minimum hold; only violate min-hold if unavoidable.
        while len(selected) > top_n:
            removable = [
                symbol for symbol in selected if held_months.get(symbol, 0) >= min_hold_months
            ]
            pool = removable or list(selected)
            worst = max(pool, key=lambda symbol: ranks.get(symbol, float("inf")))
            selected.discard(worst)
            held_months.pop(worst, None)

        row = pd.Series(False, index=daily.columns)
        row.loc[sorted(selected)] = True
        rows.append(row.rename(month_start))
        previous_month = month_start
    if not rows:
        return pd.DataFrame(False, index=daily.index[:0], columns=daily.columns)
    return pd.DataFrame(rows).fillna(False).astype(bool)


def expand_universe_mask(mask: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Forward-fill a monthly universe mask onto an intraday strategy index."""
    expanded = mask.reindex(index, method="ffill")
    expanded = expanded.fillna(False).infer_objects(copy=False).astype(bool)
    return expanded
