"""Order-flow / microstructure research for medium/high-frequency perp strategies.

The enriched Binance klines cached by ``scripts/fetch_hf_data.py`` expose, for
every bar:

    open, high, low, close, volume, quote_volume, trades,
    taker_buy_base, taker_buy_quote

From these we build causal bar-level order-flow features (taker-buy imbalance,
volume/trade shocks, average trade size, close location, flow divergence,
residual flow) and convert them into two families of target weights:

* time-series (TS) event strategies: enter on a threshold event, hold for a
  fixed number of bars (the event refreshes if the same direction fires again);
* cross-sectional (CS) rank strategies: long the strongest / short the weakest
  symbols on a schedule, optionally with entry/exit rank buffers.

Execution semantics follow :func:`hf.backtest.run_portfolio`: a target weight
decided from information at the close of bar ``t`` earns the bar ``t+1``
return and pays trading costs at the start of bar ``t+1``. Funding settled at
``t`` is charged to the position held into the settlement.

All features are causal: rolling statistics use only bars up to and including
each bar close, and no full-sample scalar is used for normalisation. Walk-
forward folds are built so that parameters are selected on a validation window
that strictly precedes the test window; the test window is never inspected
during selection.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from hf.backtest import (
    CostConfig,
    PortfolioResult,
    apply_gross_cap,
    bars_per_year,
    max_drawdown,
    period_metrics,
    run_portfolio,
)
from hf.data import (
    CANDIDATES,
    DEFAULT_UNIVERSE,
    funding_matrix,
    load_full,
)
from hf.signals import (
    buffered_rank_target_weights,
    rank_target_weights,
)

LOGGER = logging.getLogger("hf.orderflow")

INTERVAL_MINUTES: dict[str, int] = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}
INTERVAL_DAYS: dict[str, int] = {"5m": 730, "15m": 730, "1h": 3650, "4h": 3650}

UNIVERSE_BY_INTERVAL: dict[str, tuple[str, ...]] = {
    "5m": tuple(DEFAULT_UNIVERSE),
    "15m": tuple(DEFAULT_UNIVERSE),
    "1h": tuple(CANDIDATES),
    "4h": tuple(CANDIDATES),
}

# Rolling feature windows in bars. ``short`` is the intraday shock window,
# ``day`` the normalisation window (roughly one day) and ``long`` a multi-day
# regime window.
FEATURE_WINDOWS: dict[str, dict[str, int]] = {
    "5m": {"short": 12, "day": 288, "long": 864},
    "15m": {"short": 4, "day": 96, "long": 288},
    "1h": {"short": 4, "day": 24, "long": 72},
    "4h": {"short": 3, "day": 30, "long": 90},
}

ENRICHED_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
]

# Selection defaults shared by the CLI and the walk-forward engine.
DEFAULT_SELECTION = {
    "min_entries": 10,
    "min_trades_per_day": 0.5,
    "min_avg_gross": 0.0,
    "max_median_hold_hours": 12.0,
}


# ---------------------------------------------------------------------------
# Data loading and feature construction
# ---------------------------------------------------------------------------
def align_frames(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Align enriched frames onto a common timestamp index and symbol order."""
    if not frames:
        raise ValueError("No frames supplied")
    symbols = sorted(frames)
    panels: dict[str, pd.DataFrame] = {}
    for column in ENRICHED_COLUMNS:
        panels[column] = pd.concat(
            {symbol: frames[symbol][column] for symbol in symbols}, axis=1
        ).sort_index()
    return panels


@dataclass
class OrderflowFeatures:
    """Causal feature panels for one interval and symbol universe."""

    interval: str
    symbols: list[str]
    index: pd.DatetimeIndex
    bars_per_day: int
    windows: dict[str, int]
    frames: dict[str, pd.DataFrame]

    def __getitem__(self, key: str) -> pd.DataFrame:
        return self.frames[key]

    @property
    def close(self) -> pd.DataFrame:
        return self.frames["close"]

    @property
    def ret(self) -> pd.DataFrame:
        return self.frames["ret"]

    @property
    def flow(self) -> pd.DataFrame:
        return self.frames["flow"]

    def columns(self, key: str) -> pd.DataFrame:
        return self.frames[key]


def _rolling_z(frame: pd.DataFrame, window: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    min_periods = max(5, window // 2)
    mean = frame.rolling(window, min_periods=min_periods).mean()
    std = frame.rolling(window, min_periods=min_periods).std()
    return mean, std.replace(0.0, np.nan)


def build_features(
    frames: dict[str, pd.DataFrame],
    interval: str,
    windows: Optional[dict[str, int]] = None,
) -> OrderflowFeatures:
    """Build causal order-flow features from enriched perp frames."""
    if interval not in INTERVAL_MINUTES:
        raise ValueError(f"Unsupported interval: {interval}")
    w = dict(windows or FEATURE_WINDOWS[interval])
    short, day, long = int(w["short"]), int(w["day"]), int(w["long"])
    panels = align_frames(frames)
    symbols = sorted(frames)

    close = panels["close"]
    high = panels["high"]
    low = panels["low"]
    volume = panels["volume"]
    qvol = panels["quote_volume"]
    trades = panels["trades"].astype(float)
    tbb = panels["taker_buy_base"]
    tbq = panels["taker_buy_quote"]

    f: dict[str, pd.DataFrame] = {}
    for key in ENRICHED_COLUMNS:
        f[key] = panels[key]

    # Bar return and rolling volatility regimes.
    ret = close.pct_change(fill_method=None)
    f["ret"] = ret
    rv_short = ret.rolling(short, min_periods=max(2, short // 2)).std()
    rv_day = ret.rolling(day, min_periods=max(5, day // 2)).std()
    rv_long = ret.rolling(long, min_periods=max(5, long // 2)).std()
    f["rv_short"] = rv_short
    f["rv_day"] = rv_day
    f["rv_long"] = rv_long
    f["rz"] = ret / rv_day.replace(0.0, np.nan)
    f["abs_rz"] = f["rz"].abs()
    f["rv_ratio"] = rv_short / rv_day.replace(0.0, np.nan)

    # Taker-buy imbalance (order flow): +1 = all aggressive buying, -1 = all
    # aggressive selling. Quote-based version uses notional weights.
    f["flow"] = ((2.0 * tbb - volume) / volume.replace(0.0, np.nan)).clip(-1.0, 1.0)
    f["flow_quote"] = ((2.0 * tbq - qvol) / qvol.replace(0.0, np.nan)).clip(-1.0, 1.0)
    flow = f["flow"]

    # Volume, trade count and average trade size shocks.
    qvol_log = np.log(qvol.clip(lower=1.0))
    q_mean, q_std = _rolling_z(qvol_log, day)
    f["qvol_shock"] = qvol_log - q_mean
    f["qvol_z"] = (qvol_log - q_mean) / q_std
    trades_log = np.log(trades.clip(lower=1.0))
    t_mean, t_std = _rolling_z(trades_log, day)
    f["trades_shock"] = trades_log - t_mean
    f["trades_z"] = (trades_log - t_mean) / t_std
    avg_size = qvol / trades.replace(0.0, np.nan)
    avg_log = np.log(avg_size.clip(lower=1e-9))
    a_mean, a_std = _rolling_z(avg_log, day)
    f["avg_size"] = avg_size
    f["avg_size_shock"] = avg_log - a_mean
    f["avg_size_z"] = (avg_log - a_mean) / a_std

    # Close location within the bar range: 1 = close at high, 0 = close at low.
    hl = (high - low).replace(0.0, np.nan)
    f["close_loc"] = ((close - low) / hl).clip(0.0, 1.0)

    # Flow z-score, short-window flow, divergence and residual flow.
    f_mean, f_std = _rolling_z(flow, day)
    f["flow_z"] = (flow - f_mean) / f_std
    f["flow_shock"] = flow - flow.rolling(short, min_periods=max(2, short // 2)).mean()
    f["flow_short"] = flow.rolling(short, min_periods=max(2, short // 2)).mean()
    f["flow_ret"] = flow * np.sign(ret)

    # Rolling beta of flow on standardised return (uses past bars only).
    min_periods = max(5, day // 2)
    m_f = flow.rolling(day, min_periods=min_periods).mean()
    m_r = f["rz"].rolling(day, min_periods=min_periods).mean()
    m_fr = (flow * f["rz"]).rolling(day, min_periods=min_periods).mean()
    m_rr = (f["rz"] * f["rz"]).rolling(day, min_periods=min_periods).mean()
    var_r = (m_rr - m_r * m_r).replace(0.0, np.nan)
    cov_fr = m_fr - m_f * m_r
    beta = (cov_fr / var_r).shift(1)
    f["flow_beta"] = beta
    f["resid_flow"] = flow - beta * f["rz"]

    # Flow divergence: cumulative flow minus the price move over the window,
    # scaled by one-day return volatility (positive = flow stronger than price).
    for label, k in (("short", short), ("day", day)):
        min_k = max(2, k // 2)
        cum_flow = flow.rolling(k, min_periods=min_k).sum()
        price_move = close / close.shift(k) - 1.0
        f[f"flow_div_{label}"] = cum_flow - price_move / rv_day.replace(0.0, np.nan)

    # Rolling VWAP deviation: price rich/cheap versus recent traded VWAP.
    min_day = max(5, day // 2)
    vwap = qvol.rolling(day, min_periods=min_day).sum() / volume.rolling(
        day, min_periods=min_day
    ).sum().replace(0.0, np.nan)
    f["vwap_dev"] = close / vwap.replace(0.0, np.nan) - 1.0
    f["range_pct"] = (high - low) / close.replace(0.0, np.nan)

    bars_per_day = int(round(24 * 60 / INTERVAL_MINUTES[interval]))

    # Multi-horizon VWAP deviation: close relative to the traded VWAP over
    # 1h, 2h, 4h and 8h windows (the core oversold/overbought event feature).
    for hours in (1, 2, 4, 8):
        vbar = max(1, int(round(hours * bars_per_day / 24.0)))
        vmin = max(1, min(vbar, max(2, vbar // 2)))
        vq = qvol.rolling(vbar, min_periods=vmin).sum()
        vv = volume.rolling(vbar, min_periods=vmin).sum()
        f[f"vwap_dev_{hours}"] = close / (vq / vv.replace(0.0, np.nan)) - 1.0

    # Trend and systemic-crash context (causal, broadcast across symbols).
    fast_bars = max(5, int(round(200.0 * bars_per_day / 24.0)))
    slow_bars = max(10, int(round(720.0 * bars_per_day / 24.0)))
    sma_fast = close.rolling(fast_bars, min_periods=max(5, fast_bars // 2)).mean()
    sma_slow = close.rolling(slow_bars, min_periods=max(10, slow_bars // 2)).mean()
    f["trend_sym_fast"] = close / sma_fast.replace(0.0, np.nan) - 1.0
    f["trend_sym_slow"] = close / sma_slow.replace(0.0, np.nan) - 1.0
    btc_close = close["BTCUSDT"] if "BTCUSDT" in close.columns else close.mean(axis=1)
    btc_fast = (
        f["trend_sym_fast"]["BTCUSDT"]
        if "BTCUSDT" in close.columns
        else f["trend_sym_fast"].mean(axis=1)
    )
    btc_slow = (
        f["trend_sym_slow"]["BTCUSDT"]
        if "BTCUSDT" in close.columns
        else f["trend_sym_slow"].mean(axis=1)
    )
    crash_bars = max(2, int(round(2.0 * bars_per_day / 24.0)))
    crash_ret = close / close.shift(crash_bars) - 1.0
    btc_crash_ret = btc_close / btc_close.shift(crash_bars) - 1.0

    def _broadcast(series: pd.Series) -> pd.DataFrame:
        return pd.DataFrame(
            np.repeat(series.to_numpy()[:, None], close.shape[1], axis=1),
            index=close.index,
            columns=close.columns,
        )

    f["trend_btc_fast"] = _broadcast(btc_fast)
    f["trend_btc_slow"] = _broadcast(btc_slow)
    f["breadth_fast"] = _broadcast((f["trend_sym_fast"] > 0.0).mean(axis=1))
    f["btc_ret_crash"] = _broadcast(btc_crash_ret)
    f["mkt_ret_crash"] = _broadcast(crash_ret.mean(axis=1))
    f["breadth_down_crash"] = _broadcast((crash_ret < 0.0).mean(axis=1))

    index = close.index
    return OrderflowFeatures(
        interval=interval,
        symbols=symbols,
        index=index,
        bars_per_day=bars_per_day,
        windows=w,
        frames=f,
    )


def load_orderflow_features(
    interval: str,
    symbols: Optional[Sequence[str]] = None,
    days: Optional[int] = None,
    cache_dir: str = "data/historical",
) -> tuple[OrderflowFeatures, dict[str, pd.DataFrame]]:
    """Load cached enriched frames and build causal order-flow features."""
    symbols = list(symbols or UNIVERSE_BY_INTERVAL[interval])
    days = int(days or INTERVAL_DAYS[interval])
    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        try:
            frames[symbol] = load_full(symbol, interval, days, kind="perp", cache_dir=cache_dir)
        except FileNotFoundError:
            LOGGER.warning("Missing perp %s %s data; skipping", symbol, interval)
    if not frames:
        raise FileNotFoundError(f"No perp {interval} data cached for {symbols}")
    features = build_features(frames, interval)
    return features, frames


def load_funding_for_features(
    features: OrderflowFeatures,
    days: Optional[int] = None,
    cache_dir: str = "data/historical",
) -> pd.DataFrame:
    """Align historical funding events onto the feature bar index."""
    days = int(days or INTERVAL_DAYS[features.interval])
    return funding_matrix(features.symbols, features.index, days, cache_dir=cache_dir)


# ---------------------------------------------------------------------------
# Trade activity statistics
# ---------------------------------------------------------------------------
def trade_activity(weights: pd.DataFrame, bar_minutes: float, threshold: float = 1e-9) -> dict:
    """Summarise entries, holding spells and round-trip frequency from weights.

    A holding spell starts when an asset's target weight becomes non-zero or
    flips sign, and ends when the weight returns to zero, flips sign, or the
    sample ends. Each spell counts as one entry (one leg of a round trip); the
    reported ``entries_per_day`` is entries per day, which equals completed
    round trips when every spell is eventually closed.
    """
    w = weights.fillna(0.0)
    n_bars = len(w)
    if n_bars == 0:
        return {
            "entries": 0,
            "completed_spells": 0,
            "entries_per_day": 0.0,
            "entries_per_month": 0.0,
            "median_hold_hours": 0.0,
            "avg_hold_hours": 0.0,
            "pct_bars_in_market": 0.0,
        }
    days = max(n_bars * bar_minutes / (24.0 * 60.0), 1e-9)
    vals = w.to_numpy()
    signs = np.sign(vals)
    signs[np.abs(vals) <= threshold] = 0.0
    active_bars = int(np.count_nonzero(signs))
    entries = 0
    completed = 0
    durations: list[int] = []
    for j in range(signs.shape[1]):
        s = signs[:, j]
        if not np.any(s):
            continue
        change = np.empty(n_bars, dtype=bool)
        change[0] = True
        change[1:] = s[1:] != s[:-1]
        bounds = np.flatnonzero(change)
        bounds = np.append(bounds, n_bars)
        for k in range(len(bounds) - 1):
            a = int(bounds[k])
            e = int(bounds[k + 1])
            if s[a] != 0.0:
                entries += 1
                durations.append(e - a)
                if e < n_bars:
                    completed += 1
    hold_hours = np.asarray(durations, dtype=float) * bar_minutes / 60.0
    return {
        "entries": int(entries),
        "completed_spells": int(completed),
        "entries_per_day": float(entries / days),
        "entries_per_month": float(entries / days * 30.4375),
        "median_hold_hours": float(np.median(hold_hours)) if len(hold_hours) else 0.0,
        "avg_hold_hours": float(np.mean(hold_hours)) if len(hold_hours) else 0.0,
        "pct_bars_in_market": float(active_bars / (n_bars * max(len(w.columns), 1))),
    }


# ---------------------------------------------------------------------------
# Signal families
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    """A named, fully specified order-flow strategy configuration."""

    name: str
    kind: str  # "ts" (event/hold) or "cs" (ranked cross-section)
    family: str
    params: dict = field(default_factory=dict)


def _empty_mask(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(False, index=frame.index, columns=frame.columns)


def _ts_entries(f: OrderflowFeatures, family: str, p: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return causal long/short entry masks for a time-series event family.

    Price moves are normalised as ``rz`` (bar return / one-day return
    volatility), volume shocks as ``qvol_z``, order flow as raw taker-buy
    imbalance ``flow`` in [-1, 1] and ``flow_z`` (one-day z-score), and close
    location as ``close_loc`` in [0, 1].
    """
    rz = f["rz"]
    fz = f["flow_z"]
    qz = f["qvol_z"]
    flow = f["flow"]
    cl = f["close_loc"]
    az = f["avg_size_z"]
    tz = f["trades_z"]

    rz_thr = float(p.get("rz_thr", 1.5))
    qz_thr = float(p.get("qvol_z_thr", 1.0))
    fz_thr = float(p.get("flow_z_thr", 1.0))
    flow_thr = float(p.get("flow_thr", 0.1))
    cl_thr = float(p.get("close_loc_thr", 0.15))

    if family in ("ts_vol_momo", "ts_vol_breakout"):
        # Big move backed by a volume shock: continuation of the move.
        long = (rz > rz_thr) & (qz > qz_thr)
        short = (rz < -rz_thr) & (qz > qz_thr)
    elif family == "ts_vol_rev":
        long = (rz < -rz_thr) & (qz > qz_thr)
        short = (rz > rz_thr) & (qz > qz_thr)
    elif family == "ts_ret_rev":
        long = rz < -rz_thr
        short = rz > rz_thr
    elif family == "ts_ret_momo":
        long = rz > rz_thr
        short = rz < -rz_thr
    elif family == "ts_flow_exhaust":
        # Extreme taker-buy imbalance fades over the next hours.
        long = fz < -fz_thr
        short = fz > fz_thr
    elif family == "ts_flow_z_momo":
        long = fz > fz_thr
        short = fz < -fz_thr
    elif family == "ts_flow_momo":
        # Price move confirmed by aggressive flow in the same direction.
        long = (rz > rz_thr) & (flow > flow_thr)
        short = (rz < -rz_thr) & (flow < -flow_thr)
    elif family == "ts_flow_rev":
        # Price move against aggressive flow (absorption divergence).
        long = (rz < -rz_thr) & (flow > flow_thr)
        short = (rz > rz_thr) & (flow < -flow_thr)
    elif family == "ts_up_flow":
        # Conditional on an up move: follow buying, fade selling.
        long = (rz > rz_thr) & (flow > flow_thr)
        short = (rz > rz_thr) & (flow < -flow_thr)
    elif family == "ts_down_flow":
        # Conditional on a down move: fade buying, follow selling.
        long = (rz < -rz_thr) & (flow < -flow_thr)
        short = (rz < -rz_thr) & (flow > flow_thr)
    elif family == "ts_absorb_bear":
        # Both divergence cells are bearish: up move on selling, down move on
        # aggressive buying that fails to lift price.
        long = _empty_mask(f["close"])
        short = ((rz > rz_thr) & (flow < -flow_thr)) | ((rz < -rz_thr) & (flow > flow_thr))
    elif family == "ts_absorb_bull":
        # Both confirmation cells are bullish: up move on buying, down move
        # on selling (capitulation).
        long = ((rz > rz_thr) & (flow > flow_thr)) | ((rz < -rz_thr) & (flow < -flow_thr))
        short = _empty_mask(f["close"])
    elif family == "ts_close_bounce":
        # Weak close with aggressive buying (buyers absorbed the low) bounces;
        # strong close with aggressive selling is distribution.
        long = (cl < cl_thr) & (fz > fz_thr)
        short = (cl > 1.0 - cl_thr) & (fz < -fz_thr)
    elif family == "ts_vol_flow":
        long = (rz > rz_thr) & (qz > qz_thr) & (flow > flow_thr)
        short = (rz < -rz_thr) & (qz > qz_thr) & (flow < -flow_thr)
    elif family == "ts_vol_absorb":
        long = (rz < -rz_thr) & (qz > qz_thr) & (fz > fz_thr)
        short = (rz > rz_thr) & (qz > qz_thr) & (fz < -fz_thr)
    elif family == "ts_div":
        div = f["flow_div_short"]
        d = float(p.get("div_thr", 1.0))
        long = div > d
        short = div < -d
    elif family == "ts_div_day":
        div = f["flow_div_day"]
        d = float(p.get("div_thr", 1.0))
        long = div > d
        short = div < -d
    elif family == "ts_vol_dir":
        long = (qz > qz_thr) & (rz > 0.0)
        short = (qz > qz_thr) & (rz < 0.0)
    elif family == "ts_size_dir":
        sz = float(p.get("size_z_thr", 1.0))
        long = (az > sz) & (rz > 0.0)
        short = (az > sz) & (rz < 0.0)
    elif family == "ts_trades_dir":
        sz = float(p.get("trades_z_thr", 1.0))
        long = (tz > sz) & (rz > 0.0)
        short = (tz > sz) & (rz < 0.0)
    elif family == "ts_vwap_rev":
        vd = f["vwap_dev"]
        t = float(p.get("vwap_thr", 0.01))
        long = vd < -t
        short = vd > t
    elif family == "ts_close_loc":
        cl_hi = float(p.get("close_loc_hi", 0.85))
        long = (cl > cl_hi) & (fz < -fz_thr)
        short = (cl < 1.0 - cl_hi) & (fz > fz_thr)
    else:
        raise ValueError(f"Unknown TS family: {family}")

    # Optional regime filters shared by every TS family.
    if p.get("rv_ratio_max") is not None:
        keep = f["rv_ratio"] <= float(p["rv_ratio_max"])
        long &= keep
        short &= keep
    if p.get("rv_ratio_min") is not None:
        keep = f["rv_ratio"] >= float(p["rv_ratio_min"])
        long &= keep
        short &= keep
    if p.get("qvol_z_max") is not None:
        keep = qz <= float(p["qvol_z_max"])
        long &= keep
        short &= keep
    if p.get("qvol_z_min") is not None:
        keep = qz >= float(p["qvol_z_min"])
        long &= keep
        short &= keep

    side = p.get("side", "both")
    if side == "long":
        short = _empty_mask(f["close"])
    elif side == "short":
        long = _empty_mask(f["close"])
    elif side != "both":
        raise ValueError(f"Unknown side: {side}")

    valid = f["close"].notna() & f["ret"].notna()
    long = (long & valid).fillna(False)
    short = (short & valid).fillna(False)
    return long, short


def _cs_score(f: OrderflowFeatures, family: str, p: dict) -> pd.DataFrame:
    """Return the causal cross-sectional score (higher = more long)."""
    smooth = int(p.get("smooth", 1))
    if family == "cs_ret_rev":
        score = -f["rz"]
    elif family == "cs_ret_momo":
        score = f["rz"]
    elif family == "cs_flow_rev":
        score = -f["flow_z"]
    elif family == "cs_flow_momo":
        score = f["flow_z"]
    elif family == "cs_flow_raw_rev":
        score = -f["flow"]
    elif family == "cs_resid_flow":
        score = f["resid_flow"]
    elif family == "cs_div":
        score = f["flow_div_short"]
    elif family == "cs_div_day":
        score = f["flow_div_day"]
    elif family == "cs_qvol":
        score = f["qvol_z"]
    elif family == "cs_avg_size":
        score = f["avg_size_z"]
    elif family == "cs_trades":
        score = f["trades_z"]
    elif family == "cs_rev_flow":
        score = -f["rz"] + float(p.get("flow_w", 0.5)) * f["flow_z"]
    elif family == "cs_rev_vol":
        score = -f["rz"] * (1.0 + float(p.get("qvol_w", 0.0)) * f["qvol_z"].clip(-3, 3))
    elif family == "cs_ret_momo_vol":
        score = f["rz"] * (1.0 + float(p.get("qvol_w", 0.0)) * f["qvol_z"].clip(-3, 3))
    elif family == "cs_rev_div":
        score = -f["rz"] + float(p.get("div_w", 1.0)) * f["flow_div_short"]
    elif family == "cs_vwap_rev":
        score = -f["vwap_dev"]
    elif family == "cs_close_loc":
        score = f["close_loc"]
    elif family == "cs_absorb":
        # Residual flow: buying that is not explained by the contemporaneous move.
        score = f["resid_flow"]
    else:
        raise ValueError(f"Unknown CS family: {family}")

    if smooth > 1:
        score = score.rolling(smooth, min_periods=max(1, smooth // 2)).mean()
    return score


def candidate_signal(f: OrderflowFeatures, candidate: Candidate) -> object:
    """Precompute a candidate's causal entry masks or score on the full index."""
    if candidate.kind == "ts":
        return _ts_entries(f, candidate.family, candidate.params)
    if candidate.kind == "cs":
        return _cs_score(f, candidate.family, candidate.params)
    if candidate.kind == "vwap":
        return None  # VWAP events are built per window in weights_from_signal
    raise ValueError(f"Unknown candidate kind: {candidate.kind}")


def normalize_ts_weights(
    raw: pd.DataFrame,
    event_weight: float = 0.2,
    max_gross: float = 1.0,
    max_weight: float = 0.5,
) -> pd.DataFrame:
    """Give every active event a fixed weight, capping only when gross is high.

    Fixed event sizing keeps turnover proportional to entries (per-name target
    weights do not re-scale every time another symbol enters or exits). Scaling
    is scale-invariant for Sharpe, so the fixed weight mainly sets gross
    exposure and how quickly the gross cap binds.
    """
    w = raw * float(event_weight)
    gross = w.abs().sum(axis=1)
    scale = (float(max_gross) / gross.replace(0.0, np.nan)).clip(upper=1.0).fillna(0.0)
    w = w.mul(scale, axis=0)
    return w.clip(-float(max_weight), float(max_weight)).fillna(0.0)


# ---------------------------------------------------------------------------
# VWAP-deviation crossing event strategies
# ---------------------------------------------------------------------------
def apply_hedge(
    weights: pd.DataFrame,
    mode: str = "none",
    beta: float = 1.0,
    hedge_symbol: str = "BTCUSDT",
) -> pd.DataFrame:
    """Add an optional market hedge to a target-weight panel.

    ``hedge_symbol`` subtracts ``beta * net_exposure`` from that asset (usually
    BTC). ``equal`` shorts ``beta * net_exposure / N`` in every asset instead.
    """
    if mode in (None, "none"):
        return weights
    w = weights.copy()
    net = w.sum(axis=1)
    if mode == "btc":
        if hedge_symbol not in w.columns:
            raise ValueError(f"{hedge_symbol} not in weight columns")
        w[hedge_symbol] = w[hedge_symbol] - float(beta) * net
    elif mode == "equal":
        w = w.sub((float(beta) * net / max(len(w.columns), 1)).to_numpy()[:, None], axis=0)
    else:
        raise ValueError(f"Unknown hedge mode: {mode}")
    return w


def _crossings(signal: np.ndarray) -> np.ndarray:
    """True where a boolean signal turns on (first bar of a new episode)."""
    cross = np.zeros_like(signal, dtype=bool)
    cross[1:] = signal[1:] & ~signal[:-1]
    return cross


def vwap_events(
    features: OrderflowFeatures,
    params: dict,
    start_pos: int,
    end_pos: int,
) -> list[dict]:
    """Find causal VWAP-deviation crossing events inside [start_pos, end_pos].

    An event is a bar where the chosen VWAP deviation crosses from above the
    oversold threshold to below it (``side='dip'``), or either tail for
    ``side='both'`` (long both), or crosses either tail in opposite directions
    for ``side='ls'``. Positions are one-per-symbol; optional crash/trend
    filters and stops are evaluated causally at each bar close.
    """
    hours = int(params.get("vwap_hours", 4))
    vd = features[f"vwap_dev_{hours}"].to_numpy()
    close = features.close.to_numpy()
    rr = features["rv_ratio"].to_numpy()
    btc_crash = features["btc_ret_crash"].to_numpy()[:, 0]
    mkt_crash = features["mkt_ret_crash"].to_numpy()[:, 0]
    breadth_down = features["breadth_down_crash"].to_numpy()[:, 0]
    thr = float(params.get("vwap_thr", 0.03))
    hold = max(1, int(params.get("hold_bars", 2)))
    side = params.get("side", "dip")
    n_total, ncols = vd.shape

    if side == "dip":
        long_sig = vd < -thr
        short_sig = np.zeros_like(long_sig)
    elif side == "both":
        long_sig = (vd < -thr) | (vd > thr)
        short_sig = np.zeros_like(long_sig)
    elif side == "ls":
        long_sig = vd < -thr
        short_sig = vd > thr
    else:
        raise ValueError(f"Unknown VWAP side: {side}")
    cross_long = _crossings(long_sig)
    cross_short = _crossings(short_sig)

    btc_skip = params.get("btc_skip")
    mkt_skip = params.get("mkt_skip")
    breadth_skip = params.get("breadth_skip")
    halve_btc = params.get("halve_btc")
    stop_loss = params.get("stop_loss")
    cooldown = int(params.get("cooldown_bars", 0))
    vol_scale = params.get("vol_scale", "none")
    exit_on_rev = bool(params.get("exit_on_reversion", False))
    trend_filter = params.get("trend_filter", "none")
    trend_ok = None
    if trend_filter and trend_filter != "none":
        mapping = {
            "btc_fast_pos": (features["trend_btc_fast"].to_numpy() > 0.0),
            "btc_fast_neg": (features["trend_btc_fast"].to_numpy() < 0.0),
            "btc_slow_pos": (features["trend_btc_slow"].to_numpy() > 0.0),
            "btc_slow_neg": (features["trend_btc_slow"].to_numpy() < 0.0),
            "sym_fast_pos": (features["trend_sym_fast"].to_numpy() > 0.0),
            "sym_fast_neg": (features["trend_sym_fast"].to_numpy() < 0.0),
            "sym_slow_pos": (features["trend_sym_slow"].to_numpy() > 0.0),
        }
        if trend_filter not in mapping:
            raise ValueError(f"Unknown trend filter: {trend_filter}")
        trend_ok = mapping[trend_filter]

    events: list[dict] = []
    for j in range(ncols):
        for cross, direction in ((cross_long[:, j], +1), (cross_short[:, j], -1)):
            pos_all = np.flatnonzero(cross)
            pos_all = pos_all[(pos_all >= start_pos) & (pos_all <= end_pos)]
            next_free = start_pos
            for p in pos_all:
                if p < next_free:
                    continue
                if not (np.isfinite(close[p, j]) and np.isfinite(vd[p, j])):
                    continue
                if btc_skip is not None and btc_crash[p] < -float(btc_skip):
                    continue
                if mkt_skip is not None and mkt_crash[p] < -float(mkt_skip):
                    continue
                if breadth_skip is not None and breadth_down[p] > float(breadth_skip):
                    continue
                if trend_ok is not None and not trend_ok[p, j]:
                    continue
                scale = 1.0
                if halve_btc is not None and btc_crash[p] < -float(halve_btc):
                    scale *= 0.5
                if vol_scale == "low_vol_only":
                    if not np.isfinite(rr[p, j]) or rr[p, j] > 1.0:
                        continue
                elif vol_scale == "inv_rv":
                    if np.isfinite(rr[p, j]):
                        scale *= float(min(1.5, 1.0 / max(rr[p, j], 0.5)))
                base_exit = min(p + hold - 1, end_pos)
                exit_idx = base_exit
                if stop_loss is not None:
                    for q in range(p + 1, base_exit + 1):
                        if direction * (close[q, j] / close[p, j] - 1.0) <= -float(stop_loss):
                            exit_idx = q - 1
                            break
                if exit_on_rev:
                    for q in range(p + 1, base_exit + 1):
                        if direction * vd[q, j] >= 0.0:
                            exit_idx = q - 1
                            break
                if exit_idx < p:
                    exit_idx = p - 1
                events.append(
                    {
                        "symbol": features.symbols[j],
                        "col": int(j),
                        "direction": int(direction),
                        "entry_pos": int(p),
                        "exit_pos": int(exit_idx),
                        "entry_time": features.index[p],
                        "exit_time": features.index[max(exit_idx, p)],
                        "scale": float(scale),
                    }
                )
                next_free = exit_idx + 1 + cooldown
    return events


def vwap_event_weights(
    features: OrderflowFeatures,
    events: list[dict],
    start_pos: int,
    end_pos: int,
    params: dict,
) -> pd.DataFrame:
    """Convert VWAP crossing events to target weights on [start_pos, end_pos]."""
    idx = features.index[start_pos : end_pos + 1]
    cols = features.symbols
    raw = np.zeros((len(idx), len(cols)), dtype=float)
    for e in events:
        a = e["entry_pos"] - start_pos
        b = e["exit_pos"] - start_pos
        if b >= a:
            raw[a : b + 1, e["col"]] = e["direction"] * e["scale"]
    raw_df = pd.DataFrame(raw, index=idx, columns=cols)
    active = (raw_df.abs() > 0).sum(axis=1).replace(0.0, np.nan)
    w = raw_df.div(active, axis=0)
    broad = params.get("broad_scale")
    if broad is not None:
        k, g = int(broad[0]), float(broad[1])
        w = w.mul(np.where(active.fillna(0.0).to_numpy() >= k, g, 1.0), axis=0)
    max_weight = float(params.get("max_weight", 0.2))
    w = w.clip(-max_weight, max_weight)
    gross = w.abs().sum(axis=1)
    gross_cap = float(params.get("gross_cap", 1.0))
    scale = (gross_cap / gross.replace(0.0, np.nan)).clip(upper=1.0).fillna(0.0)
    w = w.mul(scale, axis=0).fillna(0.0)
    w = apply_hedge(w, params.get("hedge", "none"), float(params.get("hedge_beta", 1.0)))
    return w


def vwap_candidate_weights(
    features: OrderflowFeatures, candidate: Candidate, index: pd.DatetimeIndex
) -> pd.DataFrame:
    """Build VWAP event weights on an arbitrary contiguous window of the index."""
    idx = pd.DatetimeIndex(index)
    if len(idx) == 0:
        return pd.DataFrame(0.0, index=idx, columns=features.symbols)
    start_pos = int(features.index.searchsorted(idx[0], side="left"))
    end_pos = int(features.index.searchsorted(idx[-1], side="right")) - 1
    start_pos = max(0, min(start_pos, len(features.index) - 1))
    end_pos = max(start_pos, min(end_pos, len(features.index) - 1))
    events = vwap_events(features, candidate.params, start_pos, end_pos)
    return vwap_event_weights(features, events, start_pos, end_pos, candidate.params)


def spell_table(
    weights: pd.DataFrame,
    closes: pd.DataFrame,
    bar_minutes: float,
    threshold: float = 1e-9,
) -> pd.DataFrame:
    """Extract per-asset holding spells (trades) from a target-weight panel.

    A spell is a maximal run of bars with the same non-zero sign. The reported
    return is close-to-close from the decision bar to the bar after the last
    held bar (matching the backtester's one-bar decision delay). ``pnl_contrib``
    is the actual weighted contribution of the spell to gross portfolio return.
    """
    w = weights.fillna(0.0)
    closes = closes.reindex(index=w.index, columns=w.columns)
    ar = closes.pct_change(fill_method=None).fillna(0.0).to_numpy()
    w_np = w.to_numpy()
    c_np = closes.to_numpy()
    idx = w.index
    n = len(idx)
    rows: list[dict] = []
    for j, sym in enumerate(w.columns):
        s = np.sign(w_np[:, j])
        s[np.abs(w_np[:, j]) <= threshold] = 0.0
        if not np.any(s):
            continue
        change = np.empty(n, dtype=bool)
        change[0] = True
        change[1:] = s[1:] != s[:-1]
        bounds = np.flatnonzero(change)
        bounds = np.append(bounds, n)
        for k in range(len(bounds) - 1):
            a = int(bounds[k])
            e = int(bounds[k + 1])
            if s[a] == 0.0:
                continue
            held = w_np[a:e, j]
            rets = ar[a + 1 : e + 1, j]
            m = min(len(held), len(rets))
            pnl = float((held[:m] * rets[:m]).sum())
            exit_pos = min(e, n - 1)
            event_ret = (
                float(c_np[exit_pos, j] / c_np[a, j] - 1.0)
                if np.isfinite(c_np[exit_pos, j]) and np.isfinite(c_np[a, j])
                else np.nan
            )
            rows.append(
                {
                    "symbol": sym,
                    "side": "long" if s[a] > 0 else "short",
                    "entry_time": idx[a],
                    "exit_time": idx[exit_pos],
                    "hold_bars": int(e - a),
                    "hold_hours": float((e - a) * bar_minutes / 60.0),
                    "avg_weight": float(np.abs(held).mean()),
                    "event_return_pct": event_ret * 100.0,
                    "pnl_contrib_pct": pnl * 100.0,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("entry_time").reset_index(drop=True)
    return out


def event_concentration(trades: pd.DataFrame) -> dict:
    """Event-level win rate, return quantiles and top-event PnL concentration."""
    if trades.empty:
        return {
            "events": 0,
            "win_rate_pct": np.nan,
            "mean_event_return_pct": np.nan,
            "median_event_return_pct": np.nan,
            "top1_pnl_share_pct": np.nan,
            "top5_pnl_share_pct": np.nan,
            "top10_pnl_share_pct": np.nan,
            "worst_event_pct": np.nan,
            "worst5_mean_pct": np.nan,
        }
    pnl = trades["pnl_contrib_pct"].sort_values(ascending=False)
    total = float(pnl.sum())
    ret = trades["event_return_pct"]
    return {
        "events": int(len(trades)),
        "win_rate_pct": float((ret > 0).mean() * 100.0),
        "mean_event_return_pct": float(ret.mean()),
        "median_event_return_pct": float(ret.median()),
        "top1_pnl_share_pct": float(pnl.head(1).sum() / total * 100.0) if total > 0 else np.nan,
        "top5_pnl_share_pct": float(pnl.head(5).sum() / total * 100.0) if total > 0 else np.nan,
        "top10_pnl_share_pct": float(pnl.head(10).sum() / total * 100.0) if total > 0 else np.nan,
        "worst_event_pct": float(ret.min()),
        "worst5_mean_pct": float(ret.nsmallest(5).mean()),
    }


def symbol_attribution(result: PortfolioResult) -> pd.DataFrame:
    """Per-symbol gross PnL contribution and exposure for a portfolio run."""
    w_lag = result.weights.shift(1).fillna(0.0)
    ar = result.asset_returns
    rows: list[dict] = []
    for sym in w_lag.columns:
        w = w_lag[sym]
        c = w * ar[sym]
        rows.append(
            {
                "symbol": sym,
                "gross_pnl_pct": float(c.sum() * 100.0),
                "long_pnl_pct": float((w.clip(lower=0.0) * ar[sym]).sum() * 100.0),
                "short_pnl_pct": float((w.clip(upper=0.0) * ar[sym]).sum() * 100.0),
                "avg_abs_weight": float(w.abs().mean()),
                "active_bars_pct": float((w.abs() > 1e-9).mean() * 100.0),
            }
        )
    return pd.DataFrame(rows).sort_values("gross_pnl_pct", ascending=False).reset_index(drop=True)


def _cs_weights(score: pd.DataFrame, p: dict) -> pd.DataFrame:
    n_long = int(p.get("n_long", 3))
    n_short = int(p.get("n_short", n_long))
    rebalance_every = int(p.get("rebalance_every", 1))
    gross = float(p.get("gross", 1.0))
    min_valid = p.get("min_valid")
    if min_valid is None:
        min_valid = max(n_long + n_short, 4)
    if p.get("buffered", False):
        return buffered_rank_target_weights(
            score,
            n_long=n_long,
            n_short=n_short,
            entry_rank=int(p.get("entry_rank", n_long)),
            exit_rank=int(p.get("exit_rank", max(n_long, 2 * n_long))),
            rebalance_every=rebalance_every,
            gross=gross,
            min_valid=int(min_valid),
        )
    return rank_target_weights(
        score,
        n_long=n_long,
        n_short=n_short,
        rebalance_every=rebalance_every,
        gross=gross,
        min_valid=int(min_valid),
    )


def weights_from_signal(
    features: OrderflowFeatures,
    candidate: Candidate,
    signal: object,
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build target weights on ``index`` from a precomputed causal signal.

    Event positions are only opened by events inside ``index``; no position is
    carried in from before the window, so every walk-forward window starts
    flat. Cross-sectional scores are sliced to the window and rebalance
    scheduling is anchored at the window start.
    """
    idx = pd.DatetimeIndex(index)
    if candidate.kind == "vwap":
        return vwap_candidate_weights(features, candidate, idx)
    if candidate.kind == "ts":
        long_m, short_m = signal  # type: ignore[misc]
        raw = long_m.loc[idx].astype(float) - short_m.loc[idx].astype(float)
        raw = raw.replace(0.0, np.nan)
        hold = max(1, int(candidate.params.get("hold_bars", 1)))
        held = raw.ffill(limit=hold - 1).fillna(0.0)
        event_weight = candidate.params.get("event_weight")
        if event_weight is None:
            event_weight = 2.0 / max(len(features.symbols), 1)
        return normalize_ts_weights(
            held,
            event_weight=float(event_weight),
            max_gross=float(candidate.params.get("max_gross", 1.0)),
            max_weight=float(candidate.params.get("max_weight", 0.5)),
        )
    if candidate.kind == "cs":
        score = signal.loc[idx]  # type: ignore[union-attr]
        return _cs_weights(score, candidate.params)
    raise ValueError(f"Unknown candidate kind: {candidate.kind}")


def candidate_weights(
    features: OrderflowFeatures,
    candidate: Candidate,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Convenience helper: build weights on an optional date window."""
    idx = features.index
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    if end is not None:
        idx = idx[idx <= pd.Timestamp(end)]
    signal = candidate_signal(features, candidate)
    return weights_from_signal(features, candidate, signal, idx)


# ---------------------------------------------------------------------------
# Walk-forward folds and selection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Fold:
    """One rolling walk-forward fold (all boundaries inclusive bar timestamps)."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def train_index(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return index[(index >= self.train_start) & (index <= self.train_end)]

    def val_index(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return index[(index >= self.val_start) & (index <= self.val_end)]

    def test_index(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return index[(index >= self.test_start) & (index <= self.test_end)]


def make_walk_forward_folds(
    index: pd.DatetimeIndex,
    initial_train_months: int = 6,
    val_months: int = 3,
    test_months: int = 3,
    step_months: int = 3,
    start: Optional[pd.Timestamp | str] = None,
    min_test_fraction: float = 0.5,
) -> list[Fold]:
    """Generate rolling (expanding-train) walk-forward folds.

    The first fold trains from ``start`` (or the data start) until the
    validation window, validates for ``val_months`` and then tests on the
    following ``test_months``. Each subsequent fold advances by ``step_months``
    and keeps the training start fixed (expanding train). With
    ``step_months == test_months`` the test windows are contiguous.
    """
    idx = pd.DatetimeIndex(index).sort_values()
    if len(idx) < 2:
        return []
    anchor = pd.Timestamp(start) if start is not None else idx.min()
    anchor = anchor.tz_localize("UTC") if anchor.tzinfo is None else anchor
    end = idx.max()
    folds: list[Fold] = []
    k = 0
    expected_test_bars = None
    while True:
        val_start_ts = anchor + pd.DateOffset(months=initial_train_months + k * step_months)
        if val_start_ts >= end:
            break
        val_end_ts = val_start_ts + pd.DateOffset(months=val_months)
        test_start_ts = val_end_ts
        test_end_ts = test_start_ts + pd.DateOffset(months=test_months)
        if test_start_ts > end:
            break
        train_idx = idx[(idx >= anchor) & (idx < val_start_ts)]
        val_idx = idx[(idx >= val_start_ts) & (idx < val_end_ts)]
        test_idx = idx[(idx >= test_start_ts) & (idx < test_end_ts)]
        if len(train_idx) < 20 or len(val_idx) < 20:
            k += 1
            continue
        if expected_test_bars is None and len(test_idx) > 0:
            expected_test_bars = len(test_idx)
        min_bars = max(20, int((expected_test_bars or 20) * min_test_fraction))
        if len(test_idx) < min_bars:
            break
        folds.append(
            Fold(
                fold=len(folds) + 1,
                train_start=train_idx[0],
                train_end=train_idx[-1],
                val_start=val_idx[0],
                val_end=val_idx[-1],
                test_start=test_idx[0],
                test_end=test_idx[-1],
            )
        )
        k += 1
    return folds


def _select_best(
    rows: list[dict],
    selection: dict,
    score_column: str = "val_sharpe",
) -> Optional[dict]:
    """Pick the best candidate on validation metrics subject to activity gates."""
    if not rows:
        return None
    min_entries = int(selection.get("min_entries", 0))
    min_tpd = float(selection.get("min_trades_per_day", 0.0))
    min_gross = float(selection.get("min_avg_gross", 0.0))
    max_hold = float(selection.get("max_median_hold_hours", 1e9))

    def ok(row: dict) -> bool:
        return (
            row.get("val_entries", 0) >= min_entries
            and row.get("val_trades_per_day", 0.0) >= min_tpd
            and row.get("val_avg_gross", 0.0) >= min_gross
            and row.get("val_median_hold_hours", 1e9) <= max_hold
            and np.isfinite(row.get(score_column, np.nan))
        )

    eligible = [row for row in rows if ok(row)]
    pool = (
        eligible
        if eligible
        else [row for row in rows if np.isfinite(row.get(score_column, np.nan))]
    )
    if not pool:
        return None
    return max(pool, key=lambda row: row.get(score_column, -1e9))


def run_walk_forward(
    features: OrderflowFeatures,
    candidates: Sequence[Candidate],
    closes: pd.DataFrame,
    funding: Optional[pd.DataFrame],
    folds: Sequence[Fold],
    cost: CostConfig,
    selection: Optional[dict] = None,
    stress_cost: Optional[CostConfig] = None,
    verbose: bool = True,
) -> dict:
    """Run honest rolling walk-forward selection and stitched OOS evaluation.

    Parameters
    ----------
    features:
        Precomputed causal feature panels on the full history.
    candidates:
        Candidate configurations (all fixed in advance; no test peeking).
    closes, funding:
        Aligned close and funding panels on the full history.
    folds:
        Walk-forward folds from :func:`make_walk_forward_folds`.
    cost:
        Base-case cost configuration used for validation selection and OOS.
    selection:
        Activity gate thresholds (see ``DEFAULT_SELECTION``).
    stress_cost:
        Optional second cost configuration (e.g. 2x) evaluated for the
        selected OOS weights. Candidate selection is not repeated unless
        ``stress_select`` is requested through the selection dict.
    """
    selection = {**DEFAULT_SELECTION, **(selection or {})}
    bar_minutes = float(INTERVAL_MINUTES[features.interval])
    signals = {c.name: candidate_signal(features, c) for c in candidates}

    selection_rows: list[dict] = []
    chosen_rows: list[dict] = []
    stitched = pd.DataFrame(0.0, index=features.index, columns=closes.columns)
    stitched_source = pd.Series("", index=features.index, dtype=object)

    for fold in folds:
        val_idx = fold.val_index(features.index)
        test_idx = fold.test_index(features.index)
        fold_rows: list[dict] = []
        for cand in candidates:
            sig = signals[cand.name]
            w_val = weights_from_signal(features, cand, sig, val_idx)
            res_val = run_portfolio(
                closes.loc[val_idx],
                w_val,
                funding=funding.loc[val_idx] if funding is not None else None,
                cost=cost,
                name=f"{cand.name}-val",
            )
            act_val = trade_activity(w_val, bar_minutes)
            edge_val = edge_stats(res_val)
            row = {
                "fold": fold.fold,
                "candidate": cand.name,
                "kind": cand.kind,
                "family": cand.family,
                "val_start": fold.val_start,
                "val_end": fold.val_end,
                "val_sharpe": res_val.metrics.get("sharpe", np.nan),
                "val_gross_sharpe": _gross_sharpe(res_val),
                "val_cagr_pct": res_val.metrics.get("cagr_pct", np.nan),
                "val_max_drawdown_pct": res_val.metrics.get("max_drawdown_pct", np.nan),
                "val_avg_gross": res_val.metrics.get("avg_gross", np.nan),
                "val_turnover_annual": res_val.metrics.get("turnover_annual", np.nan),
                "val_cost_drag_pct_annual": res_val.metrics.get("cost_drag_pct_annual", np.nan),
                "val_entries": act_val["entries"],
                "val_trades_per_day": act_val["entries_per_day"],
                "val_median_hold_hours": act_val["median_hold_hours"],
                "val_avg_hold_hours": act_val["avg_hold_hours"],
                "val_pct_bars_in_market": act_val["pct_bars_in_market"],
                "val_breakeven_per_side_bps": edge_val["breakeven_per_side_bps"],
                "val_breakeven_fee_bps": edge_val["breakeven_fee_bps"],
                "val_gross_edge_bps_per_rt": edge_val["gross_edge_bps_per_rt"],
            }
            # Train-window metrics are diagnostic only (never used to rank).
            fold_rows.append(row)
        best = _select_best(fold_rows, selection)
        if best is None:
            chosen_rows.append({"fold": fold.fold, "selected": None})
            selection_rows.extend(fold_rows)
            continue

        chosen = next(c for c in candidates if c.name == best["candidate"])
        sig = signals[chosen.name]
        w_test = weights_from_signal(features, chosen, sig, test_idx)
        res_test = run_portfolio(
            closes.loc[test_idx],
            w_test,
            funding=funding.loc[test_idx] if funding is not None else None,
            cost=cost,
            name=f"{chosen.name}-test",
        )
        act_test = trade_activity(w_test, bar_minutes)
        chosen_row = {
            "fold": fold.fold,
            "selected": chosen.name,
            "kind": chosen.kind,
            "family": chosen.family,
            "val_sharpe": best["val_sharpe"],
            "test_start": fold.test_start,
            "test_end": fold.test_end,
            "test_sharpe": res_test.metrics.get("sharpe", np.nan),
            "test_gross_sharpe": _gross_sharpe(res_test),
            "test_cagr_pct": res_test.metrics.get("cagr_pct", np.nan),
            "test_max_drawdown_pct": res_test.metrics.get("max_drawdown_pct", np.nan),
            "test_avg_gross": res_test.metrics.get("avg_gross", np.nan),
            "test_entries": act_test["entries"],
            "test_trades_per_day": act_test["entries_per_day"],
            "test_median_hold_hours": act_test["median_hold_hours"],
        }
        chosen_rows.append(chosen_row)
        selection_rows.extend(fold_rows)
        stitched.loc[test_idx, w_test.columns] = w_test.to_numpy()
        stitched_source.loc[test_idx] = chosen.name
        if verbose:
            LOGGER.info(
                "fold %d [%s..%s] selected %s (val sharpe %.2f) -> test sharpe %.2f, gross %.2f",
                fold.fold,
                fold.test_start.date(),
                fold.test_end.date(),
                chosen.name,
                best["val_sharpe"],
                chosen_row["test_sharpe"],
                chosen_row["test_gross_sharpe"],
            )

    # Stitched OOS backtest on the full index (weights are zero outside test folds).
    oos = run_portfolio(closes, stitched, funding=funding, cost=cost, name="orderflow-oos-stitched")
    oos_stress = None
    if stress_cost is not None:
        oos_stress = run_portfolio(
            closes,
            stitched,
            funding=funding,
            cost=stress_cost,
            name="orderflow-oos-stitched-stress",
        )
    oos_gross_free = run_portfolio(
        closes,
        stitched,
        funding=None,
        cost=CostConfig(fee_rate=0.0, slippage=0.0),
        name="oos-gross",
    )

    # Also evaluate every candidate as a fixed (unselected) strategy on the
    # stitched OOS windows: a family-stability diagnostic, not used for selection.
    fixed_rows: list[dict] = []
    for cand in candidates:
        w = pd.DataFrame(0.0, index=features.index, columns=closes.columns)
        sig = signals[cand.name]
        for fold in folds:
            test_idx = fold.test_index(features.index)
            w.loc[test_idx, closes.columns] = weights_from_signal(
                features, cand, sig, test_idx
            ).to_numpy()
        res = run_portfolio(
            closes,
            w,
            funding=funding,
            cost=cost,
            name=f"{cand.name}-fixed-oos",
        )
        act = trade_activity(w, bar_minutes)
        edge = edge_stats(res)
        fixed_rows.append(
            {
                "candidate": cand.name,
                "kind": cand.kind,
                "family": cand.family,
                "sharpe": res.metrics.get("sharpe", np.nan),
                "gross_sharpe": _gross_sharpe(res),
                "cagr_pct": res.metrics.get("cagr_pct", np.nan),
                "max_drawdown_pct": res.metrics.get("max_drawdown_pct", np.nan),
                "avg_gross": res.metrics.get("avg_gross", np.nan),
                "turnover_annual": res.metrics.get("turnover_annual", np.nan),
                "cost_drag_pct_annual": res.metrics.get("cost_drag_pct_annual", np.nan),
                "funding_drag_pct_annual": res.metrics.get("funding_drag_pct_annual", np.nan),
                "entries_per_day": act["entries_per_day"],
                "median_hold_hours": act["median_hold_hours"],
                "breakeven_per_side_bps": edge["breakeven_per_side_bps"],
                "breakeven_fee_bps": edge["breakeven_fee_bps"],
                "gross_edge_bps_per_rt": edge["gross_edge_bps_per_rt"],
            }
        )

    return {
        "selection": pd.DataFrame(selection_rows),
        "chosen": pd.DataFrame(chosen_rows),
        "stitched_weights": stitched,
        "stitched_source": stitched_source,
        "oos": oos,
        "oos_stress": oos_stress,
        "oos_gross_free": oos_gross_free,
        "fixed_oos": pd.DataFrame(fixed_rows),
        "signals": signals,
        "folds": list(folds),
    }


def _gross_sharpe(result: PortfolioResult, annualization: Optional[float] = None) -> float:
    """Sharpe of gross returns (before costs and funding)."""
    g = result.gross_returns
    if len(g) < 2 or g.std() == 0:
        return 0.0
    bpy = annualization or bars_per_year(g.index)
    return float(g.mean() / g.std() * np.sqrt(bpy))


def edge_stats(result: PortfolioResult, slippage_bps: float = 2.0) -> dict:
    """Per-round-trip edge diagnostics implied by gross returns and turnover.

    ``breakeven_per_side_bps`` is the per-side cost at which net PnL before
    financing is zero: ``(gross - funding) / turnover``. The gross edge earned
    per round trip is twice that value because a round trip turns over twice
    its notional. Compare with the base-case 7 bps per side (14 bps round trip).
    """
    turnover_for_cost = result.turnover.shift(1).fillna(0.0)
    total_turnover = float(turnover_for_cost.sum())
    if total_turnover <= 0:
        return {
            "breakeven_per_side_bps": np.nan,
            "breakeven_fee_bps": np.nan,
            "gross_edge_bps_per_rt": np.nan,
            "net_edge_bps_per_rt": np.nan,
        }
    pnl_before_cost = float((result.gross_returns - result.funding_cost).sum())
    breakeven = pnl_before_cost / total_turnover * 1e4
    return {
        "breakeven_per_side_bps": breakeven,
        "breakeven_fee_bps": breakeven - float(slippage_bps),
        "gross_edge_bps_per_rt": 2.0 * breakeven,
        "net_edge_bps_per_rt": 2.0 * breakeven - 14.0,
    }


# ---------------------------------------------------------------------------
# Analysis helpers: period tables, attribution, cost stress
# ---------------------------------------------------------------------------
def period_table(
    result: PortfolioResult,
    index: pd.DatetimeIndex,
    freq: str = "year",
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Per-calendar-year (or month) metrics using shared ``period_metrics``."""
    rows: list[dict] = []
    idx = pd.DatetimeIndex(index)
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    if end is not None:
        idx = idx[idx <= pd.Timestamp(end)]
    if freq == "year":
        groups = sorted(pd.Series(idx).dt.year.unique())
        for year in groups:
            y_idx = idx[idx.year == year]
            if len(y_idx) < 2:
                continue
            m = period_metrics(result, y_idx.min(), y_idx.max())
            rows.append(
                {
                    "year": int(year),
                    "start": y_idx.min(),
                    "end": y_idx.max(),
                    "sharpe": m.get("sharpe", np.nan),
                    "cagr_pct": m.get("cagr_pct", np.nan),
                    "total_return_pct": m.get("total_return_pct", np.nan),
                    "annual_vol_pct": m.get("annual_vol_pct", np.nan),
                    "max_drawdown_pct": m.get("max_drawdown_pct", np.nan),
                    "avg_gross": m.get("avg_gross", np.nan),
                    "turnover_annual": m.get("turnover_annual", np.nan),
                    "cost_drag_pct_annual": m.get("cost_drag_pct_annual", np.nan),
                    "funding_drag_pct_annual": m.get("funding_drag_pct_annual", np.nan),
                }
            )
    else:
        months = sorted(set(zip(idx.year, idx.month)))
        for year, month in months:
            m_idx = idx[(idx.year == year) & (idx.month == month)]
            if len(m_idx) < 2:
                continue
            m = period_metrics(result, m_idx.min(), m_idx.max())
            rows.append(
                {
                    "year": int(year),
                    "month": int(month),
                    "sharpe": m.get("sharpe", np.nan),
                    "total_return_pct": m.get("total_return_pct", np.nan),
                    "max_drawdown_pct": m.get("max_drawdown_pct", np.nan),
                    "avg_gross": m.get("avg_gross", np.nan),
                }
            )
    return pd.DataFrame(rows)


def long_short_attribution(result: PortfolioResult) -> dict:
    """Split gross PnL into long and short legs using lagged target weights."""
    w_lag = result.weights.shift(1).fillna(0.0)
    ar = result.asset_returns
    long_gross = (w_lag.clip(lower=0.0) * ar).sum(axis=1)
    short_gross = (w_lag.clip(upper=0.0) * ar).sum(axis=1)
    bpy = bars_per_year(result.returns.index)
    out = {
        "long_gross_per_year_pct": float(long_gross.mean() * bpy * 100.0),
        "short_gross_per_year_pct": float(short_gross.mean() * bpy * 100.0),
        "long_gross_sharpe": (
            float(long_gross.mean() / long_gross.std() * np.sqrt(bpy))
            if long_gross.std() > 0
            else 0.0
        ),
        "short_gross_sharpe": (
            float(short_gross.mean() / short_gross.std() * np.sqrt(bpy))
            if short_gross.std() > 0
            else 0.0
        ),
        "avg_long_exposure": float(w_lag.clip(lower=0.0).sum(axis=1).mean()),
        "avg_short_exposure": float(w_lag.clip(upper=0.0).abs().sum(axis=1).mean()),
        "avg_net_exposure": float(w_lag.sum(axis=1).mean()),
        "cost_drag_per_year_pct": float(result.costs.mean() * bpy * 100.0),
        "funding_drag_per_year_pct": float(result.funding_cost.mean() * bpy * 100.0),
    }
    if out["avg_short_exposure"] < 1e-9:
        out["short_gross_per_year_pct"] = 0.0
        out["short_gross_sharpe"] = 0.0
    return out


def cost_stress_table(
    closes: pd.DataFrame,
    weights: pd.DataFrame,
    funding: Optional[pd.DataFrame],
    base_cost: CostConfig,
    multiples: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0),
    index: Optional[pd.DatetimeIndex] = None,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Evaluate the same weights at scaled transaction costs."""
    if index is not None:
        closes = closes.loc[index]
        weights = weights.loc[index]
        if funding is not None:
            funding = funding.loc[index]
    rows: list[dict] = []
    for mult in multiples:
        cost = CostConfig(
            fee_rate=base_cost.fee_rate * float(mult),
            slippage=base_cost.slippage * float(mult),
        )
        res = run_portfolio(closes, weights, funding=funding, cost=cost, name=f"cost-{mult}x")
        m = res.metrics
        rows.append(
            {
                "cost_mult": float(mult),
                "per_side_bps": float(cost.per_side * 1e4),
                "sharpe": m.get("sharpe", np.nan),
                "gross_sharpe": _gross_sharpe(res),
                "cagr_pct": m.get("cagr_pct", np.nan),
                "annual_vol_pct": m.get("annual_vol_pct", np.nan),
                "max_drawdown_pct": m.get("max_drawdown_pct", np.nan),
                "avg_gross": m.get("avg_gross", np.nan),
                "turnover_annual": m.get("turnover_annual", np.nan),
                "cost_drag_pct_annual": m.get("cost_drag_pct_annual", np.nan),
                "funding_drag_pct_annual": m.get("funding_drag_pct_annual", np.nan),
            }
        )
    return pd.DataFrame(rows)


def cost_breakeven(result: PortfolioResult, slippage_bps: float = 2.0) -> dict:
    """Fee/slippage breakeven implied by gross returns, costs and turnover.

    Returns the per-side cost (in bps) at which net PnL before financing is
    zero, plus the implied fee breakeven after keeping slippage fixed.
    """
    stats = edge_stats(result, slippage_bps=slippage_bps)
    return {
        "breakeven_per_side_bps": stats["breakeven_per_side_bps"],
        "breakeven_fee_bps": stats["breakeven_fee_bps"],
    }


def summarize_result(result: PortfolioResult, weights: pd.DataFrame, interval: str) -> dict:
    """Flatten key metrics plus activity stats for artifact tables."""
    bar_minutes = float(INTERVAL_MINUTES[interval])
    act = trade_activity(weights, bar_minutes)
    m = result.metrics
    return {
        "sharpe": m.get("sharpe", np.nan),
        "gross_sharpe": _gross_sharpe(result),
        "cagr_pct": m.get("cagr_pct", np.nan),
        "total_return_pct": m.get("total_return_pct", np.nan),
        "annual_vol_pct": m.get("annual_vol_pct", np.nan),
        "max_drawdown_pct": m.get("max_drawdown_pct", np.nan),
        "avg_gross": m.get("avg_gross", np.nan),
        "turnover_annual": m.get("turnover_annual", np.nan),
        "cost_drag_pct_annual": m.get("cost_drag_pct_annual", np.nan),
        "funding_drag_pct_annual": m.get("funding_drag_pct_annual", np.nan),
        "entries": act["entries"],
        "trades_per_day": act["entries_per_day"],
        "trades_per_month": act["entries_per_month"],
        "median_hold_hours": act["median_hold_hours"],
        "avg_hold_hours": act["avg_hold_hours"],
        "pct_bars_in_market": act["pct_bars_in_market"],
    }


# ---------------------------------------------------------------------------
# Candidate grids
# ---------------------------------------------------------------------------
def _ts(name: str, family: str, **params) -> Candidate:
    return Candidate(name=name, kind="ts", family=family, params=params)


def _cs(name: str, family: str, **params) -> Candidate:
    return Candidate(name=name, kind="cs", family=family, params=params)


def _vwap_candidate(
    hours: int,
    thr: float,
    hold: int,
    *,
    side: str = "dip",
    mkt_skip: Optional[float] = None,
    extra: Optional[dict] = None,
    suffix: str = "",
) -> Candidate:
    """Build a named VWAP crossing-event candidate."""
    params: dict = {
        "vwap_hours": int(hours),
        "vwap_thr": float(thr),
        "hold_bars": int(hold),
        "side": side,
        "max_weight": 0.2,
        "gross_cap": 1.0,
    }
    if mkt_skip is not None:
        params["mkt_skip"] = float(mkt_skip)
    if extra:
        params.update(extra)
    family = {"dip": "vwap_dip", "both": "vwap_both", "ls": "vwap_ls"}[side]
    thr_label = f"{thr * 100:.1f}".rstrip("0").rstrip(".")
    name = f"vwap_h{hours}_{side}_{thr_label}pct_h{hold}"
    if mkt_skip is not None:
        name += f"_mkt{mkt_skip * 100:.1f}"
    if suffix:
        name += f"_{suffix}"
    return Candidate(name=name, kind="vwap", family=family, params=params)


def default_candidates(interval: str) -> list[Candidate]:
    """Hand-specified, modest candidate grid per interval.

    The grid has two parts:

    1. VWAP-deviation crossing event strategies (long dips below a multi-hour
       VWAP, short holds, optional market-crash entry filter, diversification
       cap and risk-control variants). These are the main HF sleeve.
    2. A compact reference set of bar-level order-flow families (volume
       breakouts, taker-flow exhaustion, flow/price divergence, close-location
       absorption, cross-sectional reversal) used as baselines.

    Thresholds, windows and holds are deliberately limited to a few values so
    validation selection is not a large search; the roll-forward test window is
    never inspected.
    """
    if interval not in INTERVAL_MINUTES:
        raise ValueError(f"Unsupported interval: {interval}")
    bpd = {"5m": 288, "15m": 96, "1h": 24, "4h": 6}[interval]
    h1 = max(1, bpd // 24)  # bars per hour
    hold4, hold8 = 4 * h1, 8 * h1
    cands: list[Candidate] = []

    # ------------------------------------------------------------------
    # 1. VWAP-deviation crossing event strategies
    # ------------------------------------------------------------------
    if interval == "1h":
        core = [
            (4, 0.03, (2, 4), (None, 0.03, 0.035, 0.04)),
            (4, 0.04, (2, 4), (None, 0.03, 0.035)),
            (4, 0.05, (2, 4), (None, 0.03)),
            (2, 0.03, (2, 4), (None, 0.03)),
            (2, 0.04, (4, 8), (None, 0.03)),
            (8, 0.04, (2, 4), (None, 0.03)),
        ]
    elif interval == "4h":
        core = [
            (4, 0.03, (1, 2), (None, 0.03)),
            (4, 0.04, (1, 2), (None, 0.03)),
            (8, 0.03, (1, 2), (None, 0.03)),
            (8, 0.04, (1, 2), (None, 0.03)),
        ]
    elif interval == "15m":
        core = [
            (2, 0.02, (8, 16, 32), (None, 0.03)),
            (2, 0.03, (8, 16, 32), (None, 0.03)),
            (4, 0.02, (8, 16, 32), (None, 0.03)),
            (4, 0.03, (8, 16, 32), (None, 0.03)),
        ]
    else:  # 5m
        core = [
            (2, 0.015, (48, 96), (None, 0.03)),
            (2, 0.02, (48, 96), (None, 0.03)),
            (4, 0.015, (48, 96), (None, 0.03)),
            (4, 0.02, (48, 96), (None, 0.03)),
        ]
    for hours, thr, holds, mkts in core:
        for hold in holds:
            for mkt in mkts:
                cands.append(_vwap_candidate(hours, thr, hold, side="dip", mkt_skip=mkt))

    # Risk-control variants on the core 1h/4h-style dip configuration.
    if interval in ("1h", "4h"):
        base_hours, base_thr, base_hold, base_mkt = (
            (4, 0.03, 2, 0.03) if interval == "1h" else (4, 0.03, 1, 0.03)
        )
        variants = [
            ("mw0.1", {"max_weight": 0.1}),
            ("mw0.3", {"max_weight": 0.3}),
            ("broad5", {"broad_scale": (5, 0.5)}),
            ("volinv", {"vol_scale": "inv_rv"}),
            ("hedgebtc", {"hedge": "btc"}),
            ("trendbtc", {"trend_filter": "btc_slow_pos"}),
        ]
        for suffix, extra in variants:
            cands.append(
                _vwap_candidate(
                    base_hours,
                    base_thr,
                    base_hold,
                    side="dip",
                    mkt_skip=base_mkt,
                    extra=extra,
                    suffix=suffix,
                )
            )
    if interval == "1h":
        for hold in (4, 8):
            for mkt in (None, 0.03):
                cands.append(_vwap_candidate(4, 0.04, hold, side="both", mkt_skip=mkt))
        cands.append(_vwap_candidate(4, 0.04, 2, side="ls"))

    # ------------------------------------------------------------------
    # 2. Compact bar-level order-flow reference families
    # ------------------------------------------------------------------
    for hold in [hold8]:
        cands.append(
            _ts(
                f"ts_vol_breakout_long_h{hold}",
                "ts_vol_breakout",
                rz_thr=1.0,
                qvol_z_thr=1.5,
                hold_bars=hold,
                side="long",
            )
        )
        cands.append(
            _ts(
                f"ts_vol_breakout_both_h{hold}",
                "ts_vol_breakout",
                rz_thr=1.0,
                qvol_z_thr=2.0,
                hold_bars=hold,
                side="both",
            )
        )
        cands.append(
            _ts(
                f"ts_up_flow_short_h{hold}",
                "ts_up_flow",
                rz_thr=1.0,
                flow_thr=0.1,
                hold_bars=hold,
                side="short",
            )
        )
    cands.append(
        _ts(
            f"ts_flow_exhaust_short_h{hold8}",
            "ts_flow_exhaust",
            flow_z_thr=1.5,
            hold_bars=hold8,
            side="short",
        )
    )
    cands.append(
        _ts(
            f"ts_absorb_bear_h{hold8}",
            "ts_absorb_bear",
            rz_thr=1.0,
            flow_thr=0.1,
            hold_bars=hold8,
            side="short",
        )
    )
    cands.append(
        _ts(
            f"ts_close_bounce_long_h{hold8}",
            "ts_close_bounce",
            close_loc_thr=0.15,
            flow_z_thr=1.0,
            hold_bars=hold8,
            side="long",
        )
    )

    # Cross-sectional reference strategies.
    if interval == "1h":
        n_side, min_valid, rebs = 4, 8, [8, 24]
    elif interval == "4h":
        n_side, min_valid, rebs = 5, 10, [1, 2]
    elif interval == "15m":
        n_side, min_valid, rebs = 3, 6, [16, 32]
    else:
        n_side, min_valid, rebs = 3, 6, [48]
    for family in ("cs_flow_rev", "cs_qvol"):
        for reb in rebs:
            cands.append(
                _cs(
                    f"{family}_n{n_side}_reb{reb}",
                    family,
                    n_long=n_side,
                    n_short=n_side,
                    rebalance_every=reb,
                    min_valid=min_valid,
                )
            )
    return cands
