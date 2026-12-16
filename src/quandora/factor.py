"""Quandora cross-sectional factor reconstruction.

The factor combines three daily signals:

* participation: taker-buy imbalance weighted by abnormal volume activity;
* tail stability: short-window distribution robustness and volatility-of-volatility;
* large-order crowding: change in the large-trade buy/sell share imbalance.

The public Binance archive only provides bar-level taker volumes, not
trade-level large orders. Large-order crowding is therefore proxied by hourly
volume bars above a same-day notional quantile (top 10% by default).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd

from .data import KLINE_COLUMNS


@dataclass(frozen=True)
class FactorConfig:
    """Window and proxy choices used to reconstruct the Quandora formula."""

    flow_window: int = 7
    activity_short_window: int = 7
    activity_long_window: int = 28
    participation_smooth_window: int = 7
    dist_window: int = 28
    jump_smooth_window: int = 28
    vol_of_vol_window: int = 28
    crowding_short_window: int = 14
    crowding_long_window: int = 28
    crowding_lag: int = 14
    large_order_quantile: float = 0.90
    kurtosis_mode: str = "excess"


@dataclass
class FactorPanels:
    """Aligned daily panels for cross-sectional factor research."""

    close: pd.DataFrame
    quote_volume: pd.DataFrame
    volume: pd.DataFrame
    participation: pd.DataFrame
    tail_stability: pd.DataFrame
    crowding: pd.DataFrame
    alpha: pd.DataFrame

    @property
    def components(self) -> Dict[str, pd.DataFrame]:
        return {
            "P": self.participation,
            "T": self.tail_stability,
            "L": self.crowding,
            "Alpha": self.alpha,
        }


def aggregate_hourly_to_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate complete 24-hour trading days from 1h klines.

    Days with fewer than 24 hourly bars (listing day, delisting day, exchange
    outage) are dropped so the rolling distribution statistics are not polluted
    by partial sessions.
    """
    if hourly.empty:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    frame = hourly.copy()
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame.sort_index()
    day = frame.index.floor("D")
    grouped = frame.groupby(day)
    daily = pd.DataFrame(
        {
            "open": grouped["open"].first(),
            "high": grouped["high"].max(),
            "low": grouped["low"].min(),
            "close": grouped["close"].last(),
            "volume": grouped["volume"].sum(),
            "quote_volume": grouped["quote_volume"].sum(),
            "trades": grouped["trades"].sum(),
            "taker_buy_base": grouped["taker_buy_base"].sum(),
            "taker_buy_quote": grouped["taker_buy_quote"].sum(),
            "hours": grouped["close"].count(),
        }
    )
    daily = daily[daily["hours"] == 24].drop(columns=["hours"])
    daily.index.name = "date"
    return daily[KLINE_COLUMNS]


def large_order_crowding_flow(hourly: pd.DataFrame, quantile: float = 0.90) -> pd.Series:
    """Proxy daily large-order buy/sell share imbalance from hourly bars.

    A bar is treated as "large" when its quote volume is at or above the same
    UTC day's ``quantile``. ``D_t = BigBuy_t / Buy_t - BigSell_t / Sell_t`` is
    then computed on daily aggregated quote notional.
    """
    if hourly.empty:
        return pd.Series(dtype=float)
    frame = hourly.copy()
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame.sort_index()
    day = frame.index.floor("D")
    frame["_day"] = day
    grouped = frame.groupby("_day")
    threshold = grouped["quote_volume"].transform(lambda values: values.quantile(quantile))
    large = frame["quote_volume"] > threshold
    sell_quote = frame["quote_volume"] - frame["taker_buy_quote"]
    frame["_sell_quote"] = sell_quote
    frame["_big_buy"] = frame["taker_buy_quote"].where(large, 0.0)
    frame["_big_sell"] = sell_quote.where(large, 0.0)
    frame["_hours"] = 1.0
    daily = frame.groupby("_day")[
        ["_hours", "taker_buy_quote", "_sell_quote", "_big_buy", "_big_sell"]
    ].sum()
    daily = daily[daily["_hours"] >= 24.0]
    buy = daily["taker_buy_quote"].replace(0.0, np.nan)
    sell = daily["_sell_quote"].replace(0.0, np.nan)
    flow = daily["_big_buy"] / buy - daily["_big_sell"] / sell
    flow.index.name = "date"
    return flow.astype(float)


def compute_symbol_factor(
    hourly: pd.DataFrame,
    config: Optional[FactorConfig] = None,
) -> pd.DataFrame:
    """Compute all daily factor pieces for one symbol.

    Returns a frame indexed by UTC day with columns ``P``, ``T``, ``L``,
    ``alpha`` and the intermediate distribution diagnostics.
    """
    config = config or FactorConfig()
    daily = aggregate_hourly_to_daily(hourly)
    if daily.empty:
        return pd.DataFrame(
            columns=[
                "P",
                "T",
                "L",
                "alpha",
                "activity",
                "core",
                "excess_kurtosis",
                "jump",
                "vol_of_vol",
                "large_flow",
            ]
        )
    buy = daily["taker_buy_base"]
    sell = daily["volume"] - buy
    denominator = (buy + sell).replace(0.0, np.nan)
    flow = (buy - sell) / denominator
    log_volume = np.log(daily["volume"].where(daily["volume"] > 0.0))
    short_mean = log_volume.rolling(config.activity_short_window).mean()
    long_mean = log_volume.rolling(config.activity_long_window).mean()
    long_std = log_volume.rolling(config.activity_long_window).std().replace(0.0, np.nan)
    activity = (short_mean - long_mean) / long_std
    weighted_flow = flow.rolling(config.flow_window).mean() * (1.0 + np.tanh(activity)) / 2.0
    participation = weighted_flow.rolling(config.participation_smooth_window).mean()

    returns = daily["close"].pct_change(fill_method=None)
    window = config.dist_window
    rolling = returns.rolling(window)
    q90 = rolling.quantile(0.90)
    q10 = rolling.quantile(0.10)
    sigma = returns.rolling(window).std().replace(0.0, np.nan)
    core = (q90 - q10) / (2.5631 * sigma)
    excess_kurtosis = returns.rolling(window).kurt()
    if config.kurtosis_mode == "excess":
        k_plus = excess_kurtosis.clip(lower=0.0)
    elif config.kurtosis_mode == "raw":
        k_plus = (excess_kurtosis + 3.0).clip(lower=0.0)
    else:
        raise ValueError(f"Unknown kurtosis mode: {config.kurtosis_mode!r}")
    jump = (np.tanh((1.0 - core) / 0.3) + 0.5 * np.tanh(np.log1p(k_plus) / 2.0)) / 1.5
    log_sigma = np.log(sigma)
    vol_of_vol = log_sigma.rolling(config.vol_of_vol_window).std()
    tail = -0.55 * jump.rolling(config.jump_smooth_window).mean() - 0.45 * np.tanh(vol_of_vol / 0.5)
    large_flow = large_order_crowding_flow(hourly, config.large_order_quantile)
    large_flow = large_flow.reindex(daily.index)
    crowding = (
        large_flow.rolling(config.crowding_short_window).mean()
        - large_flow.shift(config.crowding_lag).rolling(config.crowding_long_window).mean()
    )
    alpha = (np.tanh(10.0 * participation) + tail - np.tanh(10.0 * crowding)) / 3.0
    return pd.DataFrame(
        {
            "P": participation,
            "T": tail,
            "L": crowding,
            "alpha": alpha,
            "activity": activity,
            "core": core,
            "excess_kurtosis": excess_kurtosis,
            "jump": jump,
            "vol_of_vol": vol_of_vol,
            "large_flow": large_flow,
        },
        index=daily.index,
    )


def compute_factor_panels(
    hourly_frames: Mapping[str, pd.DataFrame],
    config: Optional[FactorConfig] = None,
) -> FactorPanels:
    """Compute aligned daily factor panels from a symbol -> 1h frame mapping."""
    config = config or FactorConfig()
    close_frames: Dict[str, pd.Series] = {}
    quote_frames: Dict[str, pd.Series] = {}
    volume_frames: Dict[str, pd.Series] = {}
    factor_frames: Dict[str, pd.DataFrame] = {}
    for symbol, hourly in hourly_frames.items():
        daily = aggregate_hourly_to_daily(hourly)
        if daily.empty:
            continue
        close_frames[symbol] = daily["close"]
        quote_frames[symbol] = daily["quote_volume"]
        volume_frames[symbol] = daily["volume"]
        factor_frames[symbol] = compute_symbol_factor(hourly, config)

    if not factor_frames:
        raise ValueError("No usable daily history was produced from the input frames")

    def _column(name: str) -> pd.DataFrame:
        return pd.concat(
            {symbol: frame[name] for symbol, frame in factor_frames.items()}, axis=1
        ).sort_index()

    return FactorPanels(
        close=pd.concat(close_frames, axis=1).sort_index(),
        quote_volume=pd.concat(quote_frames, axis=1).sort_index(),
        volume=pd.concat(volume_frames, axis=1).sort_index(),
        participation=_column("P"),
        tail_stability=_column("T"),
        crowding=_column("L"),
        alpha=_column("alpha"),
    )
