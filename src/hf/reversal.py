"""Short-horizon reversal and residual statistical-arbitrage research toolkit.

This module implements causal signal construction, turnover-aware portfolio
construction, and evaluation helpers for the reversal / residual stat-arb
research stream (``HF_STRATEGY_RESEARCH.md``, family D).

Conventions
-----------
* All signals are computed from data available at the close of each bar.
* A weight decided at close ``t`` earns the bar ``t + 1`` return through
  :func:`hf.backtest.run_portfolio`.
* Rebalance schedules can be anchored to UTC clock time so that results do not
  depend on the first timestamp of the loaded CSV (``apply_rebalance_utc``).
* Transaction costs are per side as fractions of notional, matching
  :class:`hf.backtest.CostConfig` (``fee_rate + slippage``).
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from .backtest import (
    CostConfig,
    PortfolioResult,
    bars_per_year,
    max_drawdown,
    period_metrics,
    run_portfolio,
)

# A Monday 00:00 UTC anchor that is aligned with 1m/5m/15m/1h/4h bar grids.
DEFAULT_ANCHOR = pd.Timestamp("2020-10-19 00:00:00", tz="UTC")


# --------------------------------------------------------------------------- #
# Return and signal construction
# --------------------------------------------------------------------------- #
def simple_returns(closes: pd.DataFrame) -> pd.DataFrame:
    """Simple close-to-close returns with NaNs preserved for missing prices."""
    return closes.pct_change(fill_method=None)


def market_return(closes: pd.DataFrame) -> pd.Series:
    """Equal-weight cross-sectional mean return."""
    return simple_returns(closes).mean(axis=1)


def reversal_signal(
    closes: pd.DataFrame,
    lookback: int,
    demean: bool = True,
    standardize: bool = False,
    clip: float = 3.0,
) -> pd.DataFrame:
    """Cross-sectional short-horizon reversal signal.

    The raw signal is minus the past ``lookback``-bar simple return. When
    ``demean`` is True the cross-sectional mean is removed so the signal is
    market-neutral; ``standardize`` additionally divides by the cross-sectional
    dispersion and clips the result.
    """
    past = closes.pct_change(lookback, fill_method=None)
    if demean:
        past = past.sub(past.mean(axis=1), axis=0)
    sig = -past
    if standardize:
        std = past.std(axis=1).replace(0.0, np.nan)
        sig = sig.div(std, axis=0).clip(-clip, clip)
    return sig


def residual_returns(
    closes: pd.DataFrame,
    lookback: int = 1,
    method: str = "rolling_beta",
    window: int = 168,
    beta_lag: int = 1,
) -> pd.DataFrame:
    """Return cross-sectionally residualized ``lookback``-bar returns.

    Parameters
    ----------
    closes:
        Close-price panel.
    lookback:
        Return horizon in bars.
    method:
        ``"market"`` removes the equal-weight cross-sectional mean return;
        ``"rolling_beta"`` removes a rolling-beta market component. Betas are
        estimated on overlapping ``lookback``-bar returns over ``window`` bars
        and lagged by ``beta_lag`` bars so the current return does not shrink
        its own residual.
    window:
        Rolling beta estimation window in bars.
    beta_lag:
        Number of bars to lag the beta estimate (default 1, strictly causal).
    """
    r_long = closes.pct_change(lookback, fill_method=None)
    if method == "market":
        return r_long.sub(r_long.mean(axis=1), axis=0)
    if method != "rolling_beta":
        raise ValueError(f"Unsupported residual method: {method}")
    mkt = r_long.mean(axis=1)
    min_periods = max(10, window // 2)
    cov = r_long.rolling(window, min_periods=min_periods).cov(mkt)
    var = mkt.rolling(window, min_periods=min_periods).var()
    beta = cov.div(var.replace(0.0, np.nan), axis=0)
    if beta_lag:
        beta = beta.shift(beta_lag)
    return r_long.sub(beta.mul(mkt, axis=0), axis=0)


def pca_residual_returns(
    closes: pd.DataFrame,
    window: int = 720,
    refit: int = 168,
    n_components: int = 1,
    min_assets: int = 5,
) -> pd.DataFrame:
    """Causal block-refit PCA residual single-bar returns.

    Loadings are estimated on the ``window`` bars strictly before each refit
    block and applied to the following ``refit`` bars. Returns are standardized
    per asset inside the training window before the eigen-decomposition and the
    residual is mapped back to return units.
    """
    returns = simple_returns(closes)
    out = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    if returns.empty:
        return out
    n = len(returns)
    n_cols = returns.shape[1]
    for start in range(window, n, refit):
        end = min(start + refit, n)
        train = returns.iloc[start - window : start]
        block = returns.iloc[start:end]
        valid_cols = train.columns[train.notna().sum() >= int(0.8 * window)]
        if len(valid_cols) < min_assets:
            out.iloc[start:end] = block.fillna(0.0)
            continue
        train_v = train[valid_cols].fillna(0.0)
        mu = train_v.mean(axis=0)
        sd = train_v.std(axis=0).replace(0.0, np.nan)
        std_cols = sd.dropna().index
        if len(std_cols) < min_assets:
            out.iloc[start:end] = block.fillna(0.0)
            continue
        z_train = (train_v[std_cols] - mu[std_cols]) / sd[std_cols]
        cov = np.cov(z_train.values, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1][: min(n_components, len(std_cols))]
        loadings = eigvecs[:, order]
        block_v = block[std_cols].fillna(0.0)
        z_block = (block_v - mu[std_cols]) / sd[std_cols]
        proj = (z_block.values @ loadings) @ loadings.T
        resid = (z_block.values - proj) * sd[std_cols].values
        out.loc[block.index, std_cols] = resid
        other_cols = block.columns.difference(std_cols)
        if len(other_cols):
            out.loc[block.index, other_cols] = block[other_cols].fillna(0.0)
    first = min(window, n)
    out.iloc[:first] = np.nan
    return out


def pca_residual_reversal_signal(
    closes: pd.DataFrame,
    lookback: int = 4,
    window: int = 720,
    refit: int = 168,
    n_components: int = 1,
    demean: bool = True,
    standardize: bool = False,
    clip: float = 3.0,
) -> pd.DataFrame:
    """PCA residual short-horizon reversal signal."""
    resid = pca_residual_returns(closes, window=window, refit=refit, n_components=n_components)
    past = resid.rolling(lookback, min_periods=lookback).sum()
    if demean:
        past = past.sub(past.mean(axis=1), axis=0)
    sig = -past
    if standardize:
        std = past.std(axis=1).replace(0.0, np.nan)
        sig = sig.div(std, axis=0).clip(-clip, clip)
    return sig


def time_series_zscore(
    closes: pd.DataFrame,
    lookback: int = 1,
    vol_window: int = 720,
    min_periods: Optional[int] = None,
    clip: float = 4.0,
) -> pd.DataFrame:
    """Per-asset z-score of the past ``lookback``-bar return.

    The rolling volatility is lagged one bar so the current move does not
    influence its own scale. Positive values mean the asset rallied.
    """
    r_long = closes.pct_change(lookback, fill_method=None)
    if min_periods is None:
        min_periods = max(10, vol_window // 3)
    vol = r_long.rolling(vol_window, min_periods=min_periods).std().shift(1)
    z = r_long.div(vol.replace(0.0, np.nan), axis=0)
    return z.clip(-clip, clip)


def time_series_reversal_signal(
    closes: pd.DataFrame,
    lookback: int = 1,
    vol_window: int = 720,
    clip: float = 4.0,
) -> pd.DataFrame:
    """Per-asset reversal signal: negative z-score of past return."""
    return -time_series_zscore(closes, lookback=lookback, vol_window=vol_window, clip=clip)


def composite_reversal_signal(
    closes: pd.DataFrame,
    lookbacks: Sequence[int],
    weights: Optional[Sequence[float]] = None,
    demean: bool = True,
    standardize: bool = True,
) -> pd.DataFrame:
    """Average standardized reversal signals over several lookbacks."""
    if not lookbacks:
        raise ValueError("At least one lookback is required")
    if weights is None:
        weights = [1.0] * len(lookbacks)
    if len(weights) != len(lookbacks):
        raise ValueError("weights must match lookbacks")
    parts = []
    for lb, wt in zip(lookbacks, weights):
        s = reversal_signal(closes, lookback=lb, demean=demean, standardize=standardize)
        parts.append(s * float(wt))
    return sum(parts) / float(sum(abs(w) for w in weights))


def volume_spike_ratio(
    volume: pd.DataFrame,
    window: int = 96,
    min_periods: Optional[int] = None,
) -> pd.DataFrame:
    """Current volume divided by its trailing average (causal, shifted)."""
    if min_periods is None:
        min_periods = max(5, window // 4)
    avg = volume.rolling(window, min_periods=min_periods).mean().shift(1)
    return volume.div(avg.replace(0.0, np.nan))


def capitulation_score(
    frames: dict[str, pd.DataFrame],
    lookback: int = 4,
    vol_window: int = 672,
) -> pd.DataFrame:
    """Score oversized down moves closing near the bar low.

    Positive values identify capitulation-style bars (large negative return on
    above-average volume with a close in the lower part of the bar range).
    """
    closes = pd.DataFrame({s: f["close"] for s, f in frames.items()}).sort_index()
    highs = pd.DataFrame({s: f["high"] for s, f in frames.items()}).sort_index()
    lows = pd.DataFrame({s: f["low"] for s, f in frames.items()}).sort_index()
    volumes = pd.DataFrame({s: f["volume"] for s, f in frames.items()}).sort_index()
    r_long = closes.pct_change(lookback, fill_method=None)
    z = time_series_zscore(closes, lookback=lookback, vol_window=vol_window, clip=4.0)
    rng = (highs - lows).replace(0.0, np.nan)
    close_loc = (closes - lows) / rng
    close_loc = close_loc.rolling(lookback, min_periods=lookback).mean()
    vol_ratio = volume_spike_ratio(volumes, window=vol_window)
    down = (-z).clip(lower=0.0)
    near_low = (1.0 - close_loc).clip(lower=0.0)
    vol_boost = np.log1p(vol_ratio.clip(lower=0.0, upper=10.0))
    return (down * (0.5 + near_low) * (0.5 + 0.5 * vol_boost)).fillna(0.0)


def time_of_day_mask(
    index: pd.DatetimeIndex,
    allowed_hours: Optional[Iterable[int]] = None,
    excluded_hours: Optional[Iterable[int]] = None,
) -> pd.Series:
    """Boolean mask of bars whose UTC hour is allowed."""
    hours = pd.Series(index.hour, index=index)
    mask = pd.Series(True, index=index)
    if allowed_hours is not None:
        mask &= hours.isin(list(allowed_hours))
    if excluded_hours is not None:
        mask &= ~hours.isin(list(excluded_hours))
    return mask


# --------------------------------------------------------------------------- #
# Weight construction
# --------------------------------------------------------------------------- #
def _clean_weights(weights: pd.DataFrame) -> pd.DataFrame:
    return weights.reindex(columns=weights.columns).fillna(0.0)


def rank_long_short_weights(
    signal: pd.DataFrame,
    n_long: int,
    n_short: int = 0,
    gross: float = 1.0,
    min_valid: Optional[int] = None,
) -> pd.DataFrame:
    """Equal-weight ranked long/short target weights.

    Higher signal values are long. This is a vectorized equivalent of
    :func:`hf.signals.rank_target_weights` for a single rebalance decision.
    """
    if n_long < 0 or n_short < 0 or n_long + n_short < 1:
        raise ValueError("At least one long or short slot is required")
    if min_valid is None:
        min_valid = n_long + n_short
    ranks = signal.rank(axis=1, ascending=True)
    nvalid = signal.notna().sum(axis=1)
    ok = (nvalid >= min_valid).values[:, None]
    valid = signal.notna().values
    long_mask = (ranks > (nvalid - n_long).values[:, None]).values & valid & ok
    if n_short == 0:
        return pd.DataFrame(
            long_mask.astype(float) * (gross / n_long),
            index=signal.index,
            columns=signal.columns,
        )
    short_mask = (ranks <= n_short).values & valid & ok
    return pd.DataFrame(
        long_mask.astype(float) * (0.5 * gross / n_long)
        - short_mask.astype(float) * (0.5 * gross / n_short),
        index=signal.index,
        columns=signal.columns,
    )


def buffered_long_short_weights(
    signal: pd.DataFrame,
    n_long: int,
    n_short: int = 0,
    entry_rank: Optional[int] = None,
    exit_rank: Optional[int] = None,
    rebalance_every: int = 1,
    anchor: pd.Timestamp = DEFAULT_ANCHOR,
    gross: float = 1.0,
    min_valid: Optional[int] = None,
) -> pd.DataFrame:
    """Ranked weights with entry/exit rank buffers (hysteresis).

    Higher signal values are long. New longs need rank in the top
    ``entry_rank`` names; held longs stay while rank stays in the top
    ``exit_rank`` names. Shorts are symmetric (lowest ranks). Buffers cut
    turnover relative to a plain rank strategy.

    This is a corrected, UTC-anchored version of the shared buffered helper
    (which selected the low-rank side for both longs and shorts).
    """
    if n_long < 0 or n_short < 0 or n_long + n_short < 1:
        raise ValueError("At least one long or short slot is required")
    if entry_rank is None:
        entry_rank = max(n_long, n_short, 1)
    if exit_rank is None:
        exit_rank = max(entry_rank, 2 * max(n_long, n_short, 1))
    if exit_rank < entry_rank:
        raise ValueError("exit_rank must be >= entry_rank")
    if min_valid is None:
        min_valid = n_long + n_short

    reb_mask = rebalance_mask(signal.index, rebalance_every, anchor=anchor)
    reb_rows = np.flatnonzero(reb_mask.values)
    ranks_all = signal.rank(axis=1, ascending=True).values
    vals = signal.values
    valid_all = ~np.isnan(vals)
    nvalid_all = valid_all.sum(axis=1)
    cols = signal.columns
    targets = np.zeros((len(signal), signal.shape[1]), dtype=float)
    held_long: set[int] = set()
    held_short: set[int] = set()
    for row in reb_rows:
        nv = int(nvalid_all[row])
        if nv < min_valid:
            held_long.clear()
            held_short.clear()
            continue
        ranks = ranks_all[row]
        valid = valid_all[row]
        long_keep = sorted(
            (j for j in held_long if valid[j] and ranks[j] > nv - exit_rank),
            key=lambda j: -ranks[j],
        )
        long_new = [
            j
            for j in np.argsort(-ranks)
            if valid[j]
            and ranks[j] > nv - entry_rank
            and j not in long_keep
            and j not in held_short
        ]
        selected_long = (long_keep + long_new)[:n_long]
        held_long = set(selected_long)

        selected_short: list[int] = []
        if n_short > 0:
            short_keep = sorted(
                (j for j in held_short if valid[j] and ranks[j] <= exit_rank),
                key=lambda j: ranks[j],
            )
            short_new = [
                j
                for j in np.argsort(ranks)
                if valid[j]
                and ranks[j] <= entry_rank
                and j not in short_keep
                and j not in held_long
            ]
            selected_short = (short_keep + short_new)[:n_short]
            held_short = set(selected_short)

        if n_short == 0:
            for j in selected_long:
                targets[row, j] = gross / n_long
        else:
            for j in selected_long:
                targets[row, j] = 0.5 * gross / n_long
            for j in selected_short:
                targets[row, j] = -0.5 * gross / n_short

    out = pd.DataFrame(targets, index=signal.index, columns=cols)
    if rebalance_every > 1:
        out = out.where(pd.Series(reb_mask.values, index=signal.index), axis=0)
        out = out.ffill().fillna(0.0)
    return out


def soft_reversal_weights(
    signal: pd.DataFrame,
    gross: float = 1.0,
    max_weight: Optional[float] = None,
    long_only: bool = False,
    min_valid: int = 5,
    clip: float = 3.0,
) -> pd.DataFrame:
    """Cross-sectional z-score weights proportional to signal strength."""
    demeaned = signal.sub(signal.mean(axis=1), axis=0)
    std = demeaned.std(axis=1).replace(0.0, np.nan)
    z = demeaned.div(std, axis=0).clip(-clip, clip)
    if long_only:
        z = z.clip(lower=0.0)
    nvalid = signal.notna().sum(axis=1)
    z = z.where(signal.notna() & (nvalid >= min_valid).values[:, None], 0.0)
    denom = z.abs().sum(axis=1).replace(0.0, np.nan)
    w = z.div(denom, axis=0).fillna(0.0) * gross
    if max_weight is not None:
        w = w.clip(-max_weight, max_weight)
        denom = w.abs().sum(axis=1).replace(0.0, np.nan)
        w = w.div(denom, axis=0).fillna(0.0) * gross
    return w


def rebalance_mask(
    index: pd.DatetimeIndex,
    rebalance_every: int,
    anchor: pd.Timestamp = DEFAULT_ANCHOR,
) -> pd.Series:
    """Boolean mask of bars on a UTC-anchored rebalance grid."""
    if rebalance_every <= 1:
        return pd.Series(True, index=index)
    if len(index) < 2:
        return pd.Series(True, index=index)
    bar_seconds = float(pd.Series(index).diff().median().total_seconds())
    if bar_seconds <= 0:
        raise ValueError("Cannot infer bar duration")
    hours = (index - anchor).total_seconds() / 3600.0
    bars_from_anchor = hours / (bar_seconds / 3600.0)
    rounded = np.round(bars_from_anchor.values * 1e6) / 1e6
    mask = np.isclose(rounded % rebalance_every, 0.0, atol=1e-5)
    return pd.Series(mask, index=index)


def apply_rebalance_utc(
    weights: pd.DataFrame,
    rebalance_every: int,
    anchor: pd.Timestamp = DEFAULT_ANCHOR,
) -> pd.DataFrame:
    """Hold weights constant between UTC-anchored rebalance bars."""
    if rebalance_every <= 1:
        return weights
    mask = rebalance_mask(weights.index, rebalance_every, anchor=anchor)
    held = weights.where(mask, axis=0).ffill().fillna(0.0)
    return held


def apply_no_trade_band(weights: pd.DataFrame, band: float) -> pd.DataFrame:
    """Only update an asset weight when the target moves by more than ``band``.

    Weights are fractions of equity. A band of 0.02 skips rebalances smaller
    than 2% of equity per asset, which cuts turnover at the cost of tracking
    error to the target.
    """
    if band <= 0:
        return weights
    arr = weights.values
    n, m = arr.shape
    out = np.empty_like(arr)
    current = np.zeros(m, dtype=float)
    for i in range(n):
        target = arr[i]
        change = np.abs(target - current) > band
        current = np.where(change, target, current)
        out[i] = current
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


def stateful_event_weights(
    long_entry: pd.DataFrame,
    short_entry: Optional[pd.DataFrame] = None,
    long_exit: Optional[pd.DataFrame] = None,
    short_exit: Optional[pd.DataFrame] = None,
    min_hold: int = 1,
    max_hold: Optional[int] = None,
    one_sided_gross: float = 0.5,
    max_positions: Optional[int] = None,
    strength: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Stateful event-driven positions with minimum and maximum holding.

    Each asset independently enters long/short when its entry condition fires,
    stays for at least ``min_hold`` bars, and exits when its exit condition
    fires, when ``max_hold`` bars have elapsed, or when the opposite entry
    fires. Active names are equal-weighted; a two-sided book splits gross
    exposure 50/50, while a one-sided book uses ``one_sided_gross``.

    ``exit`` conditions default to "never" (so ``max_hold`` or a sign flip is
    the only exit). ``strength`` optionally ranks candidates when more than
    ``max_positions`` names are active at the same time.
    """
    if min_hold < 1:
        raise ValueError("min_hold must be >= 1")
    if long_exit is None:
        long_exit = pd.DataFrame(False, index=long_entry.index, columns=long_entry.columns)
    if short_exit is None:
        short_exit = pd.DataFrame(False, index=long_entry.index, columns=long_entry.columns)
    if short_entry is None:
        short_entry = pd.DataFrame(False, index=long_entry.index, columns=long_entry.columns)

    index = long_entry.index
    cols = long_entry.columns
    l_entry = long_entry.fillna(False).astype(bool).values
    s_entry = short_entry.fillna(False).astype(bool).values
    l_exit = long_exit.fillna(False).astype(bool).values
    s_exit = short_exit.fillna(False).astype(bool).values
    if strength is not None:
        str_rank = strength.rank(axis=1, ascending=False).values
    else:
        str_rank = None

    n_bars, n_assets = l_entry.shape
    state = np.zeros(n_assets, dtype=int)
    entry_bar = np.full(n_assets, -1, dtype=int)
    out = np.zeros((n_bars, n_assets), dtype=float)

    for t in range(n_bars):
        held_long = state > 0
        held_short = state < 0
        can_exit = (t - entry_bar) >= min_hold
        long_exit_now = held_long & can_exit & l_exit[t]
        short_exit_now = held_short & can_exit & s_exit[t]
        if max_hold is not None:
            long_exit_now |= held_long & can_exit & ((t - entry_bar) >= max_hold)
            short_exit_now |= held_short & can_exit & ((t - entry_bar) >= max_hold)
        # A fresh opposite entry closes the existing position.
        long_flip = held_long & s_entry[t]
        short_flip = held_short & l_entry[t]
        long_exit_now |= long_flip
        short_exit_now |= short_flip
        state[long_exit_now | short_exit_now] = 0
        entry_bar[long_exit_now | short_exit_now] = -1

        flat = state == 0
        new_long = flat & l_entry[t] & ~s_entry[t]
        new_short = flat & s_entry[t] & ~l_entry[t]
        state[new_long] = 1
        state[new_short] = -1
        entry_bar[new_long | new_short] = t

        longs = np.flatnonzero(state > 0)
        shorts = np.flatnonzero(state < 0)
        if max_positions is not None and str_rank is not None:
            if len(longs) > max_positions:
                longs = longs[np.argsort(str_rank[t, longs])[:max_positions]]
            if len(shorts) > max_positions:
                shorts = shorts[np.argsort(str_rank[t, shorts])[:max_positions]]
        if len(longs) and len(shorts):
            out[t, longs] = 0.5 / len(longs)
            out[t, shorts] = -0.5 / len(shorts)
        elif len(longs):
            out[t, longs] = one_sided_gross / len(longs)
        elif len(shorts):
            out[t, shorts] = -one_sided_gross / len(shorts)

    return pd.DataFrame(out, index=index, columns=cols)


def vol_scaled_weights(
    weights: pd.DataFrame,
    closes: pd.DataFrame,
    target_vol: float = 0.20,
    vol_window: int = 168,
    max_scale: float = 3.0,
    min_scale: float = 0.0,
) -> pd.DataFrame:
    """Scale weights toward a target annualized volatility using past vol.

    The risk proxy is ``sum(|w_i| * sigma_i)`` where ``sigma_i`` is the lagged
    annualized rolling volatility of each asset.
    """
    bpy = bars_per_year(closes.index)
    asset_vol = simple_returns(closes).rolling(
        vol_window, min_periods=max(10, vol_window // 3)
    ).std().shift(1) * np.sqrt(bpy if bpy > 0 else 1.0)
    proxy = (weights.abs() * asset_vol.reindex_like(weights)).sum(axis=1)
    scale = (target_vol / proxy.replace(0.0, np.nan)).clip(lower=min_scale, upper=max_scale)
    return weights.mul(scale.fillna(0.0), axis=0).fillna(0.0)


def beta_hedged_weights(
    weights: pd.DataFrame,
    closes: pd.DataFrame,
    window: int = 720,
    hedge_symbol: str = "BTCUSDT",
    max_hedge: Optional[float] = None,
) -> pd.DataFrame:
    """Hedge net market beta with a single asset, using causal rolling betas."""
    if hedge_symbol not in weights.columns:
        raise ValueError(f"{hedge_symbol} not in weights columns")
    returns = simple_returns(closes).reindex_like(weights)
    mkt = returns.mean(axis=1)
    min_periods = max(10, window // 3)
    betas = {}
    for col in weights.columns:
        cov = returns[col].rolling(window, min_periods=min_periods).cov(mkt)
        var = mkt.rolling(window, min_periods=min_periods).var()
        betas[col] = cov.div(var.replace(0.0, np.nan)).shift(1)
    beta_frame = pd.DataFrame(betas)
    other = weights.drop(columns=[hedge_symbol])
    beta_exposure = (other * beta_frame[other.columns]).sum(axis=1)
    hedge = -beta_exposure
    if max_hedge is not None:
        hedge = hedge.clip(-max_hedge, max_hedge)
    out = weights.copy()
    out[hedge_symbol] = hedge.fillna(0.0)
    return out


# --------------------------------------------------------------------------- #
# Pairs / residual stat-arb
# --------------------------------------------------------------------------- #
def pair_spread_zscore(
    log_prices: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    window: int = 168,
    beta: float = 1.0,
    min_periods: Optional[int] = None,
) -> pd.DataFrame:
    """Rolling z-score of beta-adjusted log-price spreads for a pair list.

    Each column of the result is a pair named ``"A|B"`` whose spread is
    ``log(P_A) - beta * log(P_B)``. The rolling mean and standard deviation use
    information available at the bar close; no future bars are required.
    """
    if min_periods is None:
        min_periods = max(10, window // 2)
    cols: dict[str, pd.Series] = {}
    for a, b in pairs:
        if a not in log_prices.columns or b not in log_prices.columns:
            continue
        spread = log_prices[a] - beta * log_prices[b]
        mean = spread.rolling(window, min_periods=min_periods).mean().shift(1)
        std = spread.rolling(window, min_periods=min_periods).std().shift(1)
        cols[f"{a}|{b}"] = spread.sub(mean).div(std.replace(0.0, np.nan))
    return pd.DataFrame(cols, index=log_prices.index)


def pair_state_weights(
    z: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    assets: Sequence[str],
    entry_z: float = 2.0,
    exit_z: float = 0.0,
    min_hold: int = 1,
    max_hold: Optional[int] = 120,
    allocation: str = "fixed",
    gross: float = 1.0,
    beta: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert pair spread z-scores into asset weights via a band state machine.

    A pair enters long-spread (long A, short B) when ``z < -entry_z`` and
    short-spread when ``z > entry_z``. It exits once the spread has reverted to
    ``z >= -exit_z`` (long) or ``z <= exit_z`` (short), after ``max_hold`` bars,
    or when the opposite entry fires. ``allocation="fixed"`` gives every pair a
    constant ``gross / len(pairs)`` slice so total gross never exceeds
    ``gross``; ``"active"`` renormalizes active pairs to ``gross``.

    Returns the asset weight panel and the pair state panel.
    """
    if min_hold < 1:
        raise ValueError("min_hold must be >= 1")
    pair_names = [f"{a}|{b}" for a, b in pairs if f"{a}|{b}" in z.columns]
    pair_list = [(a, b) for a, b in pairs if f"{a}|{b}" in z.columns]
    zz = z[pair_names].fillna(0.0).values
    n_bars, n_pairs = zz.shape
    state = np.zeros(n_pairs, dtype=int)
    entry_bar = np.full(n_pairs, -1, dtype=int)
    states_out = np.zeros((n_bars, n_pairs), dtype=int)
    for t in range(n_bars):
        row = zz[t]
        long_entry = row < -entry_z
        short_entry = row > entry_z
        held_long = state > 0
        held_short = state < 0
        can_exit = (t - entry_bar) >= min_hold
        long_exit = held_long & can_exit & (row >= -exit_z)
        short_exit = held_short & can_exit & (row <= exit_z)
        if max_hold is not None:
            long_exit |= held_long & can_exit & ((t - entry_bar) >= max_hold)
            short_exit |= held_short & can_exit & ((t - entry_bar) >= max_hold)
        long_exit |= held_long & short_entry
        short_exit |= held_short & long_entry
        state[long_exit | short_exit] = 0
        entry_bar[long_exit | short_exit] = -1
        flat = state == 0
        new_long = flat & long_entry & ~short_entry
        new_short = flat & short_entry & ~long_entry
        state[new_long] = 1
        state[new_short] = -1
        entry_bar[new_long | new_short] = t
        states_out[t] = state

    pair_states = pd.DataFrame(states_out, index=z.index, columns=pair_names)
    weights = pd.DataFrame(0.0, index=z.index, columns=list(assets))
    for p_idx, (a, b) in enumerate(pair_list):
        s = pair_states.iloc[:, p_idx]
        weights[a] = weights[a] + 0.5 * s * beta
        weights[b] = weights[b] - 0.5 * s
    if allocation == "active":
        active = (pair_states != 0).sum(axis=1).clip(lower=1)
        scale = (gross / active).astype(float)
    elif allocation == "fixed":
        scale = pd.Series(gross / max(len(pair_list), 1), index=z.index)
    else:
        raise ValueError(f"Unsupported allocation: {allocation}")
    weights = weights.mul(scale, axis=0).fillna(0.0)
    return weights, pair_states


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def bars_in_years(index: pd.DatetimeIndex) -> tuple[float, float]:
    """Return ``(bars_per_year, years)`` for an index."""
    bpy = bars_per_year(index)
    years = len(index) / bpy if bpy > 0 else 0.0
    return bpy, years


def evaluate_fast(
    closes: pd.DataFrame,
    weights: pd.DataFrame,
    funding: Optional[pd.DataFrame] = None,
    per_side: float = 0.0007,
    asset_returns: Optional[pd.DataFrame] = None,
) -> dict[str, float]:
    """Lightweight vectorized evaluation matching ``run_portfolio`` semantics.

    Used for large grid scans. Final candidate metrics are re-run through
    :func:`hf.backtest.run_portfolio` and :func:`hf.backtest.period_metrics`.
    """
    closes = closes.sort_index()
    weights = weights.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    if asset_returns is None:
        asset_returns = closes.pct_change(fill_method=None).fillna(0.0).where(closes.notna(), 0.0)
    else:
        asset_returns = asset_returns.reindex(index=closes.index, columns=closes.columns).fillna(
            0.0
        )
    weights_lag = weights.shift(1).fillna(0.0)
    gross = (weights_lag * asset_returns).sum(axis=1)
    # Match current run_portfolio semantics: start from zero weights so the
    # initial entry is charged too.
    prev_weights = weights.shift(1).fillna(0.0)
    turnover = (weights - prev_weights).abs().sum(axis=1)
    costs = turnover.shift(1).fillna(0.0) * per_side
    if funding is not None:
        fund = funding.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    else:
        fund = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    funding_cost = (weights_lag * fund).sum(axis=1)
    net = gross - costs - funding_cost
    if len(net):
        net.iloc[0] = 0.0
    bpy, years = bars_in_years(closes.index)
    if bpy <= 0 or len(net) < 2:
        return {}
    gross_ann = float(gross.mean() * bpy)
    gross_vol = float(gross.std() * np.sqrt(bpy))
    net_ann = float(net.mean() * bpy)
    net_vol = float(net.std() * np.sqrt(bpy))
    turnover_annual = float(turnover.sum() / max(years, 1e-9))
    cost_annual = float(costs.sum() / max(years, 1e-9))
    funding_annual = float(funding_cost.sum() / max(years, 1e-9))
    be_bps = (
        (gross_ann - funding_annual) / turnover_annual * 1e4
        if turnover_annual > 0
        else float("nan")
    )
    gross_exposure = weights.abs().sum(axis=1)
    equity = (1.0 + net).cumprod()
    return {
        "gross_sharpe": gross_ann / gross_vol if gross_vol > 0 else float("nan"),
        "net_sharpe": net_ann / net_vol if net_vol > 0 else float("nan"),
        "gross_ann_pct": gross_ann * 100.0,
        "net_ann_pct": net_ann * 100.0,
        "gross_vol_pct": gross_vol * 100.0,
        "net_vol_pct": net_vol * 100.0,
        "max_drawdown_pct": max_drawdown(equity) * 100.0,
        "turnover_annual": turnover_annual,
        "cost_drag_pct_annual": cost_annual * 100.0,
        "funding_drag_pct_annual": funding_annual * 100.0,
        "breakeven_per_side_bps": be_bps,
        "avg_gross": float(gross_exposure.mean()),
        "pct_invested": float((gross_exposure > 1e-9).mean() * 100.0),
        "bars": int(len(net)),
        "years": float(years),
    }


def run_candidate(
    closes: pd.DataFrame,
    weights: pd.DataFrame,
    funding: Optional[pd.DataFrame] = None,
    cost: Optional[CostConfig] = None,
    name: str = "reversal",
    initial_capital: float = 10_000.0,
) -> PortfolioResult:
    """Run a candidate through the shared portfolio backtester."""
    return run_portfolio(
        closes,
        weights,
        funding=funding,
        cost=cost or CostConfig(),
        initial_capital=initial_capital,
        name=name,
    )


def breakeven_per_side_bps(result: PortfolioResult) -> float:
    """Per-side cost (in bps) at which the strategy's gross PnL is break-even."""
    bpy, years = bars_in_years(result.equity.index)
    if years <= 0 or bpy <= 0:
        return float("nan")
    gross_ann = float(result.gross_returns.mean() * bpy)
    funding_ann = float(result.funding_cost.mean() * bpy)
    turnover_annual = float(result.turnover.sum() / years)
    if turnover_annual <= 0:
        return float("nan")
    return (gross_ann - funding_ann) / turnover_annual * 1e4


def fee_breakeven_curve(
    result: PortfolioResult,
    fees: Sequence[float] = (0.0, 0.0001, 0.0002, 0.0003, 0.0005, 0.0007, 0.0010),
    slippage: float = 0.0002,
) -> pd.DataFrame:
    """Net Sharpe / return as a function of the taker fee level."""
    bpy, years = bars_in_years(result.equity.index)
    rows = []
    for fee in fees:
        per_side = float(fee) + slippage
        costs = result.turnover.shift(1).fillna(0.0) * per_side
        net = result.gross_returns - costs - result.funding_cost
        if len(net):
            net.iloc[0] = 0.0
        vol = float(net.std() * np.sqrt(bpy))
        ann = float(net.mean() * bpy)
        equity = (1.0 + net).cumprod()
        rows.append(
            {
                "fee_rate": float(fee),
                "slippage": float(slippage),
                "per_side": per_side,
                "net_ann_pct": ann * 100.0,
                "net_vol_pct": vol * 100.0,
                "net_sharpe": ann / vol if vol > 0 else float("nan"),
                "max_drawdown_pct": max_drawdown(equity) * 100.0,
                "cost_drag_pct_annual": float(costs.sum() / max(years, 1e-9)) * 100.0,
            }
        )
    return pd.DataFrame(rows)


def long_short_attribution(result: PortfolioResult) -> dict[str, float]:
    """Decompose gross PnL into long and short legs and measure market beta."""
    weights_lag = result.weights.shift(1).fillna(0.0)
    asset_returns = result.asset_returns.reindex_like(weights_lag).fillna(0.0)
    bpy, years = bars_in_years(result.equity.index)
    long_contrib = (weights_lag.clip(lower=0.0) * asset_returns).sum(axis=1)
    short_contrib = (weights_lag.clip(upper=0.0) * asset_returns).sum(axis=1)
    total_ann = float(result.gross_returns.mean() * bpy)
    long_ann = float(long_contrib.mean() * bpy)
    short_ann = float(short_contrib.mean() * bpy)
    mkt = asset_returns.mean(axis=1)
    net = result.returns
    var = float(mkt.var())
    beta = float(np.cov(net, mkt)[0, 1] / var) if var > 0 else float("nan")
    corr = float(net.corr(mkt)) if var > 0 else float("nan")
    return {
        "long_ann_pct": long_ann * 100.0,
        "short_ann_pct": short_ann * 100.0,
        "total_gross_ann_pct": total_ann * 100.0,
        "long_share_pct": (
            long_ann / (long_ann + short_ann) * 100.0
            if abs(long_ann + short_ann) > 1e-12
            else float("nan")
        ),
        "avg_long_gross": float(weights_lag.clip(lower=0.0).abs().sum(axis=1).mean()),
        "avg_short_gross": float(weights_lag.clip(upper=0.0).abs().sum(axis=1).mean()),
        "net_market_beta": beta,
        "market_corr": corr,
    }


def trade_and_holding_stats(
    weights: pd.DataFrame,
    bar_minutes: float,
) -> dict[str, float]:
    """Frequency, holding-time, and exposure statistics from a weight panel."""
    arr = weights.fillna(0.0).values
    sign = np.sign(arr)
    sign[np.abs(arr) < 1e-12] = 0.0
    n_bars, n_assets = sign.shape
    entries = 0
    long_entries = 0
    short_entries = 0
    holds: list[float] = []
    for j in range(n_assets):
        col = sign[:, j]
        prev = 0.0
        entry_t = -1
        for t in range(n_bars):
            cur = col[t]
            if cur != prev:
                if prev != 0.0 and entry_t >= 0:
                    holds.append((t - entry_t) * bar_minutes)
                if cur != 0.0:
                    entries += 1
                    if cur > 0:
                        long_entries += 1
                    else:
                        short_entries += 1
                    entry_t = t
                else:
                    entry_t = -1
                prev = cur
        if prev != 0.0 and entry_t >= 0:
            holds.append((n_bars - entry_t) * bar_minutes)
    total_minutes = n_bars * bar_minutes
    days = total_minutes / 1440.0 if total_minutes > 0 else 0.0
    gross = weights.abs().sum(axis=1)
    hold_arr = np.array(holds) if holds else np.array([np.nan])
    return {
        "n_entries": float(entries),
        "n_long_entries": float(long_entries),
        "n_short_entries": float(short_entries),
        "trades_per_day": entries / days if days > 0 else float("nan"),
        "round_trips_per_day": entries / days if days > 0 else float("nan"),
        "median_holding_hours": float(np.nanmedian(hold_arr)),
        "mean_holding_hours": float(np.nanmean(hold_arr)),
        "p90_holding_hours": float(np.nanpercentile(hold_arr, 90)) if len(holds) else float("nan"),
        "avg_gross": float(gross.mean()),
        "pct_invested": float((gross > 1e-9).mean() * 100.0),
        "days": float(days),
    }


def yearly_metrics(result: PortfolioResult) -> pd.DataFrame:
    """Calendar-year performance table built with ``period_metrics``."""
    rows = []
    years = sorted({ts.year for ts in result.equity.index})
    for year in years:
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        end = pd.Timestamp(f"{year}-12-31 23:59:59", tz="UTC")
        stats = period_metrics(result, start=start, end=end)
        if stats:
            rows.append({"year": year, **stats})
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).set_index("year")
    cols = [
        "sharpe",
        "total_return_pct",
        "cagr_pct",
        "annual_vol_pct",
        "max_drawdown_pct",
        "turnover_annual",
        "cost_drag_pct_annual",
        "funding_drag_pct_annual",
        "avg_gross",
        "bars",
    ]
    return out[[c for c in cols if c in out.columns]]


def make_walk_forward_folds(
    index: pd.DatetimeIndex,
    train_periods: int,
    validation_periods: int,
    test_periods: int,
    step_periods: Optional[int] = None,
) -> list[dict[str, pd.Timestamp]]:
    """Generate chronological rolling folds measured in bars.

    Returns a list of dicts with ``train_start``, ``train_end``,
    ``validation_start``, ``validation_end``, ``test_start``, ``test_end``.
    Windows are contiguous and test windows do not overlap when
    ``step_periods >= test_periods``.
    """
    if step_periods is None:
        step_periods = test_periods
    n = len(index)
    folds: list[dict[str, pd.Timestamp]] = []
    start = 0
    while True:
        tr_end = start + train_periods
        va_end = tr_end + validation_periods
        te_end = va_end + test_periods
        if te_end > n:
            break
        folds.append(
            {
                "train_start": index[start],
                "train_end": index[tr_end - 1],
                "validation_start": index[tr_end],
                "validation_end": index[va_end - 1],
                "test_start": index[va_end],
                "test_end": index[te_end - 1],
            }
        )
        start += step_periods
    return folds


def window_metrics(
    result: PortfolioResult,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, float]:
    """Metrics for a single window using the shared ``period_metrics``."""
    return period_metrics(result, start=start, end=end)


def stitch_windows(
    result: PortfolioResult,
    windows: Sequence[tuple[pd.Timestamp, pd.Timestamp]],
) -> dict[str, object]:
    """Stitch non-overlapping test windows into a single OOS series.

    Returns summary metrics over the concatenated OOS returns plus per-window
    statistics. Windows are assumed chronological and mutually non-overlapping.
    """
    parts = []
    per_window = []
    for i, (start, end) in enumerate(windows):
        mask = (result.equity.index >= start) & (result.equity.index <= end)
        net = result.returns.loc[mask]
        if len(net) < 2:
            continue
        parts.append(net)
        stats = period_metrics(result, start=start, end=end)
        stats["window"] = i
        stats["start"] = start
        stats["end"] = end
        per_window.append(stats)
    if not parts:
        return {"metrics": {}, "per_window": pd.DataFrame()}
    stitched = pd.concat(parts).sort_index()
    stitched = stitched[~stitched.index.duplicated(keep="first")]
    bpy = bars_per_year(stitched.index)
    years = len(stitched) / bpy if bpy > 0 else 0.0
    equity = (1.0 + stitched).cumprod()
    vol = float(stitched.std() * np.sqrt(bpy))
    ann = float(stitched.mean() * bpy)
    total_return = float(equity.iloc[-1] - 1.0)
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    metrics = {
        "sharpe": ann / vol if vol > 0 else float("nan"),
        "cagr_pct": cagr * 100.0,
        "total_return_pct": total_return * 100.0,
        "annual_vol_pct": vol * 100.0,
        "max_drawdown_pct": max_drawdown(equity) * 100.0,
        "oob_bars": int(len(stitched)),
        "oob_years": float(years),
    }
    per_df = pd.DataFrame(per_window)
    return {"metrics": metrics, "per_window": per_df}


def slice_weights_for_window(
    weights: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Convenience slice helper."""
    mask = (weights.index >= start) & (weights.index <= end)
    return weights.loc[mask]
