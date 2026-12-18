"""Nine additional Turtle-style strategy factors (2026-12-18).

The builders return target-weight panels for the existing margin-aware
``ContractBacktestEngine``.  A weight row at date ``t`` is computed from
information available at the close of ``t`` and is executed at the open of
``t + 1`` by the engine.  No builder looks ahead.

These factors were selected by a multi-agent mining round.  Each builder keeps
the parameterisation that produced the reported development-period result;
the holdout period was not used for fitting.  The module contains strategy
logic only; data loading, portfolio construction diagnostics and metrics live
in ``scripts/backtest_factor_zoo.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

MAJOR_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
CARRY_PERP_SYMBOLS = ("BTCUSDT", "ETHUSDT")
SPOT_SYMBOL_BY_PERP = {"BTCUSDT": "SPOTBTC", "ETHUSDT": "SPOTETH"}
ANN_SQRT = np.sqrt(365.0)


@dataclass(frozen=True)
class FactorSpec:
    """Metadata used by the factor backtest runner and reports."""

    name: str
    title: str
    universe: str  # "majors" | "all20" | "spot_carry"


def _panel(bars: Mapping[str, pd.DataFrame], column: str, symbols: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({symbol: bars[symbol][column] for symbol in symbols}).astype(float)


def _cap_gross(
    weights: pd.DataFrame, max_gross: float, max_abs: float | None = None
) -> pd.DataFrame:
    w = weights.astype(float)
    if max_abs is not None:
        w = w.clip(lower=-max_abs, upper=max_abs)
    gross = w.abs().sum(axis=1)
    scale = (max_gross / gross.where(gross > max_gross)).fillna(1.0)
    return w.mul(scale, axis=0)


# ---------------------------------------------------------------------------
# 1. Spot-perp funding carry
# ---------------------------------------------------------------------------
def spot_perp_carry(
    bars: Mapping[str, pd.DataFrame],
    *,
    gross: float = 2.0,
    rebalance_days: int = 7,
    reset_alternation: float = 0.01,
) -> pd.DataFrame:
    """Long spot / short perp on BTC and ETH, collecting positive funding.

    The synthetic spot symbols are supplied by the caller.  Their funding is
    zero.  Every ``rebalance_days`` the target is nudged by alternating
    ``reset_alternation`` so the ON_CHANGE engine resets the dollar-neutral
    quantities to the target instead of letting quantities drift indefinitely.
    This alternation is an execution detail, not a return signal.
    """
    perp = bars[CARRY_PERP_SYMBOLS[0]]
    index = perp.index
    perp_close = pd.DataFrame(
        {s: bars[s]["close"] for s in CARRY_PERP_SYMBOLS}, index=index
    ).astype(float)
    spot_close = pd.DataFrame(
        {s: bars[SPOT_SYMBOL_BY_PERP[s]]["close"] for s in CARRY_PERP_SYMBOLS},
        index=index,
    ).astype(float)
    available = perp_close.notna() & spot_close.notna()

    week = np.arange(len(index)) // rebalance_days
    scale = 1.0 + reset_alternation * (week % 2)
    weights = pd.DataFrame(
        0.0, index=index, columns=[*CARRY_PERP_SYMBOLS, *SPOT_SYMBOL_BY_PERP.values()]
    )
    for symbol in CARRY_PERP_SYMBOLS:
        leg = gross / 4.0 * scale * available[symbol].to_numpy(dtype=float)
        weights[symbol] = -leg
        weights[SPOT_SYMBOL_BY_PERP[symbol]] = leg
    return weights


# ---------------------------------------------------------------------------
# 2. Reversion / order-flow triple blend (20 perps)
# ---------------------------------------------------------------------------
def _hold_weights(
    triggers: pd.DataFrame, hold: int, weight: float, max_gross: float
) -> pd.DataFrame:
    """Hold a close-t trigger for ``hold`` target rows (entered at t+1 open)."""
    cols = list(triggers.columns)
    index = triggers.index
    vals = triggers.to_numpy(dtype=float)
    out = np.zeros_like(vals)
    remaining = np.zeros(vals.shape[1], dtype=int)
    for i in range(len(index)):
        remaining = np.maximum(remaining - 1, 0)
        for j in range(vals.shape[1]):
            if np.isfinite(vals[i, j]) and vals[i, j] != 0:
                remaining[j] = hold
        for j in range(vals.shape[1]):
            if remaining[j] > 0:
                out[i, j] = weight
    out_df = pd.DataFrame(out, index=index, columns=cols)
    gross = out_df.abs().sum(axis=1)
    scale = (max_gross / gross.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
    return out_df.mul(scale, axis=0)


def _rank_dollar_neutral(signal: pd.DataFrame, gross: float = 1.0) -> pd.DataFrame:
    """Demeaned percentile ranks, normalised to absolute gross ``gross``."""
    ranked = signal.rank(axis=1, pct=True) - 0.5
    denom = ranked.abs().sum(axis=1).replace(0, np.nan)
    return ranked.div(denom, axis=0).fillna(0.0) * gross


def _rebalance_hold(weights: pd.DataFrame, every: int, valid: pd.DataFrame) -> pd.DataFrame:
    mask = pd.Series(False, index=weights.index)
    mask.iloc[::every] = True
    return weights.where(mask).ffill().fillna(0.0).where(valid).fillna(0.0)


def triple_reversion_flow(
    bars: Mapping[str, pd.DataFrame],
    taker_buy_share: pd.DataFrame,
) -> pd.DataFrame:
    """0.12 capitulation bounce + 0.41 XS band momentum + 0.47 taker flow.

    All three legs use the full 20-perp universe and are dollar-neutral.
    ``taker_buy_share`` is the daily quote-weighted taker-buy ratio computed
    from the hourly archive (sum(taker_buy_quote) / sum(quote_volume)).
    """
    symbols = list(bars)
    close = _panel(bars, "close", symbols)
    volume = _panel(bars, "volume", symbols)
    valid = close.notna()
    ret1 = close.pct_change()
    vol_ratio20 = volume / volume.rolling(20).median()

    trigger = ((ret1 < -0.05) & (vol_ratio20 > 3.0) & valid).astype(float)
    capitulation = _hold_weights(trigger, hold=20, weight=0.25, max_gross=3.0)

    z20 = (close - close.rolling(20).mean()) / close.rolling(20).std().replace(0, np.nan)
    band = _rebalance_hold(_rank_dollar_neutral(z20), 3, valid)

    flow = taker_buy_share.reindex(index=close.index, columns=symbols)
    flow = _rebalance_hold(_rank_dollar_neutral(flow), 7, valid)

    weights = 0.12 * capitulation + 0.41 * band + 0.47 * flow
    return weights.fillna(0.0).where(valid, 0.0).fillna(0.0)


# ---------------------------------------------------------------------------
# 3. Trend-gated quality momentum in a low-volatility regime
# ---------------------------------------------------------------------------
def quality_momentum_lowvol(
    bars: Mapping[str, pd.DataFrame], symbols: Sequence[str] = MAJOR_SYMBOLS
) -> pd.DataFrame:
    """Long risk-adjusted 30d momentum while in uptrend and low-vol regime."""
    close = _panel(bars, "close", symbols)
    valid = close.notna()
    ret = close.pct_change()
    r30 = close / close.shift(30) - 1.0
    s30 = r30 / (ret.rolling(30, min_periods=30).std() * np.sqrt(30.0))
    quality = s30.clip(0.0, 1.0)
    vol60 = ret.rolling(60, min_periods=60).std() * ANN_SQRT
    lowvol = (vol60 < vol60.rolling(250, min_periods=125).median()).astype(float)
    uptrend = (close > close.rolling(200, min_periods=200).mean()).astype(float)
    score = quality * lowvol * uptrend
    return _cap_gross(score.where(valid, 0.0).fillna(0.0).clip(0.0, 1.0), 3.0)


# ---------------------------------------------------------------------------
# 4. Regime-trend blend with a no-trade band
# ---------------------------------------------------------------------------
def _inv_vol_weights(close: pd.DataFrame, lookback: int = 30) -> pd.DataFrame:
    ret = close.pct_change(fill_method=None)
    rv = ret.rolling(lookback, min_periods=max(5, lookback // 3)).std() * np.sqrt(365.25)
    inv = (1.0 / rv).replace([np.inf, -np.inf], np.nan).where(close.notna())
    denom = inv.sum(axis=1)
    return inv.div(denom.where(denom > 0), axis=0).fillna(0.0)


def _normalise_abs(weights: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    w = weights.reindex(index=close.index, columns=close.columns).fillna(
        0.0
    ) * close.notna().astype(float)
    total = w.abs().sum(axis=1)
    return w.div(total.where(total > 0, 1.0), axis=0).fillna(0.0)


def _vol_target_weights(
    base: pd.DataFrame,
    close: pd.DataFrame,
    target_vol: float,
    lookback: int,
    gross_cap: float,
) -> pd.DataFrame:
    ret = close.pct_change(fill_method=None)
    base = _normalise_abs(base, close)
    portfolio_return = (base * ret).sum(axis=1)
    pv = portfolio_return.rolling(lookback, min_periods=max(5, lookback // 3)).std() * np.sqrt(
        365.25
    )
    scale = (target_vol / pv).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = base.mul(scale, axis=0)
    gross = w.abs().sum(axis=1)
    shrink = (gross_cap / gross.where(gross > gross_cap, np.nan)).fillna(1.0).clip(upper=1.0)
    return w.mul(shrink, axis=0)


def _sma(close: pd.DataFrame, n: int) -> pd.DataFrame:
    return close.rolling(n, min_periods=max(5, n // 2)).mean()


def _no_trade_band(weights: pd.DataFrame, band: float = 0.05) -> pd.DataFrame:
    values = weights.to_numpy(dtype=float)
    out = np.zeros_like(values)
    out[0] = values[0]
    for i in range(1, len(values)):
        if np.abs(values[i] - out[i - 1]).sum() > band:
            out[i] = values[i]
        else:
            out[i] = out[i - 1]
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


def regime_trend_blend(
    bars: Mapping[str, pd.DataFrame],
    symbols: Sequence[str] = MAJOR_SYMBOLS,
    *,
    band: float = 0.05,
) -> pd.DataFrame:
    """50/50 blend of BTC regime-gated long-only and per-asset LS trend sleeves.

    Both sleeves use inverse-vol weights and are scaled to a 30% vol target.
    A 5% L1 target-weight no-trade band reduces turnover.
    """
    close = _panel(bars, "close", symbols)
    base = _inv_vol_weights(close, 30)
    gate = (
        (close["BTCUSDT"] > _sma(close, 50)["BTCUSDT"])
        .astype(float)
        .where(_sma(close, 50)["BTCUSDT"].notna(), 0.0)
    )
    w_long = _vol_target_weights(base.mul(gate, axis=0), close, 0.30, 30, 2.0)
    sm = _sma(close, 50)
    signal = np.sign(close - sm).where(sm.notna(), 0.0).astype(float)
    w_ls = _vol_target_weights(signal * base, close, 0.30, 30, 3.0)
    return _no_trade_band(0.5 * w_long + 0.5 * w_ls, band)


# ---------------------------------------------------------------------------
# 5. Low-beta long-only factor gated by BTC trend and market breadth
# ---------------------------------------------------------------------------
def low_beta_trend(
    bars: Mapping[str, pd.DataFrame], *, lookback: int = 60, k: int = 5
) -> pd.DataFrame:
    """Long the five lowest-BTC-beta names while BTC trend and breadth are on."""
    symbols = list(bars)
    close = _panel(bars, "close", symbols)
    ret = close.pct_change(fill_method=None)
    rb = ret["BTCUSDT"]
    cov = ret.rolling(lookback, min_periods=lookback // 2).cov(rb)
    var = rb.rolling(lookback, min_periods=lookback // 2).var()
    beta = cov.div(var, axis=0)
    score = -beta
    ranks = score.rank(axis=1, ascending=False, method="first").to_numpy()
    has = score.notna().to_numpy()
    n = has.sum(axis=1)
    long = (ranks <= k) & (n >= k)[:, None] & has
    weights = pd.DataFrame(long.astype(float), index=close.index, columns=close.columns)
    weights = weights.div(weights.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    keep = np.zeros(len(weights), dtype=bool)
    keep[::7] = True
    weights = weights.where(pd.Series(keep, index=weights.index), np.nan).ffill().fillna(0.0)
    btc = close["BTCUSDT"]
    gate = (btc > btc.rolling(200, min_periods=100).mean()).astype(float)
    breadth = (close > close.rolling(50, min_periods=50).mean()).mean(axis=1)
    gate = gate * (breadth > 0.55).astype(float)
    return weights.mul(gate, axis=0).where(close.notna(), 0.0).fillna(0.0)


# ---------------------------------------------------------------------------
# 6. Multi-horizon trend agreement
# ---------------------------------------------------------------------------
def multihorizon_trend(
    bars: Mapping[str, pd.DataFrame], symbols: Sequence[str] = MAJOR_SYMBOLS
) -> pd.DataFrame:
    close = _panel(bars, "close", symbols)
    valid = close.notna()
    signs = sum(np.sign(close / close.shift(lag) - 1.0) for lag in (10, 20, 30, 60)) / 4.0
    score = signs.clip(lower=0.0).where(valid, 0.0).fillna(0.0)
    return _cap_gross(score.clip(0.0, 1.0), 3.0)


# ---------------------------------------------------------------------------
# 7. Keltner / ATR channel breakout (long only)
# ---------------------------------------------------------------------------
def _true_range(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    prev_close = close.shift(1)
    return pd.DataFrame(
        np.fmax(
            np.fmax((high - low).to_numpy(), (high - prev_close).abs().to_numpy()),
            (low - prev_close).abs().to_numpy(),
        ),
        index=close.index,
        columns=close.columns,
    )


def _atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, n: int) -> pd.DataFrame:
    return _true_range(high, low, close).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _ema(close: pd.DataFrame, n: int) -> pd.DataFrame:
    return close.ewm(span=n, adjust=False, min_periods=n).mean()


def _state_from_events(
    entry_long: pd.DataFrame,
    exit_long: pd.DataFrame,
    entry_short: pd.DataFrame,
    exit_short: pd.DataFrame,
) -> pd.DataFrame:
    cols = list(entry_long.columns)
    el = entry_long.to_numpy(dtype=bool)
    xl = exit_long.to_numpy(dtype=bool)
    es = entry_short.to_numpy(dtype=bool)
    xs = exit_short.to_numpy(dtype=bool)
    out = np.zeros(el.shape, dtype=float)
    prev = np.zeros(el.shape[1], dtype=float)
    for i in range(el.shape[0]):
        cur = prev.copy()
        cur = np.where((cur > 0) & xl[i], 0.0, cur)
        cur = np.where((cur < 0) & xs[i], 0.0, cur)
        cur = np.where(es[i], -1.0, cur)
        cur = np.where(el[i], 1.0, cur)
        out[i] = cur
        prev = cur
    return pd.DataFrame(out, index=entry_long.index, columns=cols)


def keltner_breakout(
    bars: Mapping[str, pd.DataFrame], symbols: Sequence[str] = MAJOR_SYMBOLS
) -> pd.DataFrame:
    close = _panel(bars, "close", symbols)
    high = _panel(bars, "high", symbols)
    low = _panel(bars, "low", symbols)
    midline = _ema(close, 50)
    atr = _atr(high, low, close, 10)
    state = _state_from_events(
        close > midline + 2.0 * atr,
        close < midline,
        close < midline - 2.0 * atr,
        close > midline,
    )
    return state.clip(lower=0.0).where(close.notna(), 0.0).fillna(0.0)


# ---------------------------------------------------------------------------
# 8. Dual momentum: weekly top-1 by 30d return with absolute filter
# ---------------------------------------------------------------------------
def _week_end_mask(index: pd.DatetimeIndex) -> pd.Series:
    series = pd.Series(index, index=index)
    iso = index.isocalendar()
    return series.groupby([iso.year, iso.week]).transform("max") == series


def dual_momentum(
    bars: Mapping[str, pd.DataFrame], symbols: Sequence[str] = MAJOR_SYMBOLS
) -> pd.DataFrame:
    close = _panel(bars, "close", symbols)
    valid = close.notna()
    ret = close.pct_change()
    vol30 = ret.rolling(30, min_periods=30).std() * ANN_SQRT
    mask = _week_end_mask(close.index)
    momentum = (close / close.shift(30) - 1.0).where(mask)
    rank = momentum.rank(axis=1, ascending=False, method="first")
    selected = (rank <= 1) & (momentum > 0)
    score = selected.astype(float).where(mask)
    weights = (score * (0.30 / vol30)).where(mask).ffill().fillna(0.0)
    weights = weights.clip(0.0, 1.0).where(valid, 0.0)
    return _cap_gross(weights, 3.0)


# ---------------------------------------------------------------------------
# 9. Range-expansion continuation breakout (long only)
# ---------------------------------------------------------------------------
def _time_stop(state: pd.DataFrame, hold: int) -> pd.DataFrame:
    arr = state.to_numpy()
    out = np.zeros_like(arr)
    for j in range(arr.shape[1]):
        position = 0.0
        age = 0
        cooldown = False
        for i in range(arr.shape[0]):
            value = arr[i, j]
            if position != 0.0:
                age += 1
                if age >= hold or value != position:
                    position = 0.0
                    cooldown = value != 0.0
                else:
                    out[i, j] = position
                    continue
            if position == 0.0:
                if value == 0.0:
                    cooldown = False
                elif not cooldown:
                    position = value
                    age = 0
                    out[i, j] = position
    return pd.DataFrame(out, index=state.index, columns=state.columns)


def range_expansion(
    bars: Mapping[str, pd.DataFrame], symbols: Sequence[str] = MAJOR_SYMBOLS
) -> pd.DataFrame:
    close = _panel(bars, "close", symbols)
    high = _panel(bars, "high", symbols)
    low = _panel(bars, "low", symbols)
    rng = high - low
    atr20 = _atr(high, low, close, 20)
    setup = (rng.shift(1) > atr20.shift(1)).fillna(False)
    prior_high = high.shift(1).rolling(1, min_periods=1).max()
    prior_low = low.shift(1).rolling(1, min_periods=1).min()
    close_pos = (close - low) / rng.replace(0.0, np.nan)
    entry_long = setup & (close > prior_high) & (close_pos >= 0.8)
    entry_short = setup & (close < prior_low) & (close_pos <= 0.2)
    exit_ema = _ema(close, 20)
    state = _state_from_events(entry_long, close < exit_ema, entry_short, close > exit_ema)
    state = _time_stop(state, 15)
    rv = np.log(close).diff().rolling(20, min_periods=20).std() * ANN_SQRT
    scalar = (1.0 / rv.clip(lower=0.05)).clip(upper=0.5).fillna(0.0)
    return (state * scalar).clip(lower=0.0).where(close.notna(), 0.0).fillna(0.0)


def build_factor_weights(
    name: str,
    bars: Mapping[str, pd.DataFrame],
    taker_buy_share: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Dispatch a named factor builder.

    ``bars`` must contain the factor's universe.  For the spot-perp carry it
    must also include ``SPOTBTC`` and ``SPOTETH``.  For the triple reversion /
    flow blend, pass the daily quote-weighted taker-buy share panel.
    """
    builders = {
        "spot_perp_carry": lambda: spot_perp_carry(bars),
        "triple_reversion_flow": lambda: triple_reversion_flow(bars, taker_buy_share),
        "quality_momentum_lowvol": lambda: quality_momentum_lowvol(bars),
        "regime_trend_blend": lambda: regime_trend_blend(bars),
        "low_beta_trend": lambda: low_beta_trend(bars),
        "multihorizon_trend": lambda: multihorizon_trend(bars),
        "keltner_breakout": lambda: keltner_breakout(bars),
        "dual_momentum": lambda: dual_momentum(bars),
        "range_expansion": lambda: range_expansion(bars),
    }
    if name not in builders:
        raise KeyError(f"unknown factor: {name}")
    return builders[name]()


FACTOR_SPECS = {
    spec.name: spec
    for spec in (
        FactorSpec("spot_perp_carry", "Spot-perp funding carry", "spot_carry"),
        FactorSpec("triple_reversion_flow", "Triple reversion / order-flow blend", "all20"),
        FactorSpec("quality_momentum_lowvol", "Quality momentum + low-vol regime", "majors"),
        FactorSpec("regime_trend_blend", "Regime-trend blend", "majors"),
        FactorSpec("low_beta_trend", "Low-beta trend + breadth", "all20"),
        FactorSpec("multihorizon_trend", "Multi-horizon trend consensus", "majors"),
        FactorSpec("keltner_breakout", "Keltner long-only breakout", "majors"),
        FactorSpec("dual_momentum", "Dual momentum top-1", "majors"),
        FactorSpec("range_expansion", "Range-expansion breakout", "majors"),
    )
}
FACTOR_NAMES = tuple(FACTOR_SPECS)


__all__ = [
    "CARRY_PERP_SYMBOLS",
    "FACTOR_NAMES",
    "FACTOR_SPECS",
    "FactorSpec",
    "MAJOR_SYMBOLS",
    "SPOT_SYMBOL_BY_PERP",
    "build_factor_weights",
    "dual_momentum",
    "keltner_breakout",
    "low_beta_trend",
    "multihorizon_trend",
    "quality_momentum_lowvol",
    "range_expansion",
    "regime_trend_blend",
    "spot_perp_carry",
    "triple_reversion_flow",
]
