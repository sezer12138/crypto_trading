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
) -> pd.DataFrame:
    """Select the top-N symbols each month by trailing dollar volume.

    The selection at a month start uses only the trailing window ending the day before,
    so the mask is causal. Symbols with fewer than ``min_history_days`` daily observations
    in the window are excluded (new listings).
    """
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
    for month_start in month_starts:
        window_start = month_start - pd.Timedelta(days=lookback_days)
        window = daily.loc[(daily.index >= window_start) & (daily.index < month_start)]
        counts = window.count()
        averages = window.mean()
        eligible = averages.where(counts >= min_history_days)
        selected = eligible.nlargest(min(top_n, int(eligible.notna().sum()))).index
        row = pd.Series(False, index=daily.columns)
        row.loc[selected] = True
        rows.append(row.rename(month_start))
    if not rows:
        return pd.DataFrame(False, index=daily.index[:0], columns=daily.columns)
    return pd.DataFrame(rows).fillna(False).astype(bool)


def expand_universe_mask(mask: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Forward-fill a monthly universe mask onto an intraday strategy index."""
    expanded = mask.reindex(index, method="ffill")
    expanded = expanded.fillna(False).astype(bool)
    return expanded
