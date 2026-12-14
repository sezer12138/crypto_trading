"""Signal-to-weight utilities shared across HF strategy families."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def cross_sectional_zscore(frame: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Z-score each row across symbols, clipping extreme values."""
    mean = frame.mean(axis=1)
    std = frame.std(axis=1).replace(0.0, np.nan)
    z = frame.sub(mean, axis=0).div(std, axis=0)
    if clip:
        z = z.clip(-clip, clip)
    return z


def cross_sectional_rank(frame: pd.DataFrame, ascending: bool = True) -> pd.DataFrame:
    """Percentile rank in [0, 1] within each row (higher = stronger signal)."""
    ranks = frame.rank(axis=1, ascending=ascending, pct=True)
    return ranks


def apply_rebalance(weights: pd.DataFrame, rebalance_every: int) -> pd.DataFrame:
    """Keep target weights only on every N-th bar and forward-fill elsewhere."""
    if rebalance_every <= 1:
        return weights
    mask = pd.Series(False, index=weights.index)
    mask.iloc[rebalance_every - 1 :: rebalance_every] = True
    return weights.where(mask, axis=0).ffill().fillna(0.0)


def rank_target_weights(
    signal: pd.DataFrame,
    n_long: int,
    n_short: int = 0,
    rebalance_every: int = 1,
    gross: float = 1.0,
    min_valid: Optional[int] = None,
    signal_lag: int = 0,
) -> pd.DataFrame:
    """Build equal-weight ranked long/short target weights.

    Higher signal values are long. ``signal`` must be causal (computed from data
    up to and including each bar close). Weights are decided at the close of
    bar ``t`` and consumed by ``run_portfolio`` for bar ``t+1``.
    """
    if n_long < 0 or n_short < 0 or n_long + n_short < 1:
        raise ValueError("At least one long or short slot is required")
    long_only = n_short == 0
    required = n_long if long_only else n_long + n_short
    if min_valid is None:
        min_valid = required

    sig = signal.shift(signal_lag) if signal_lag else signal
    reb_idx = np.arange(rebalance_every - 1, len(sig), rebalance_every)
    sub = sig.iloc[reb_idx]
    ranks = sub.rank(axis=1, ascending=True)
    nvalid = sub.notna().sum(axis=1)
    target = pd.DataFrame(0.0, index=sub.index, columns=sub.columns)
    ok = (nvalid >= min_valid).values[:, None]

    if long_only:
        long_mask = (ranks > (nvalid - n_long).values[:, None]) & sub.notna() & ok
        target = long_mask.astype(float) * (gross / n_long)
    else:
        long_mask = (ranks > (nvalid - n_long).values[:, None]) & sub.notna() & ok
        short_mask = (ranks <= n_short) & sub.notna() & ok
        target = long_mask.astype(float) * (gross / (2.0 * n_long)) - short_mask.astype(float) * (
            gross / (2.0 * n_short)
        )
    return target.reindex(sig.index).ffill().fillna(0.0)


def buffered_rank_target_weights(
    signal: pd.DataFrame,
    n_long: int,
    n_short: int = 0,
    entry_rank: Optional[int] = None,
    exit_rank: Optional[int] = None,
    rebalance_every: int = 1,
    gross: float = 1.0,
    min_valid: Optional[int] = None,
) -> pd.DataFrame:
    """Ranked weights with entry/exit rank buffers to damp turnover.

    ``entry_rank`` / ``exit_rank`` are counts from the relevant end of the
    cross-section: top ranks for longs and bottom ranks for shorts. New names
    need a rank within ``entry_rank`` to enter; held names stay while their
    rank remains within ``exit_rank``. Only active names are counted, so a held
    name is never displaced by an ineligible challenger.
    """
    if entry_rank is None:
        entry_rank = max(n_long, n_short, 1)
    if exit_rank is None:
        exit_rank = max(2 * entry_rank, n_long, n_short)
    if exit_rank < entry_rank:
        raise ValueError("exit_rank must be >= entry_rank")

    sig = signal
    reb_idx = np.arange(rebalance_every - 1, len(sig), rebalance_every)
    sub = sig.iloc[reb_idx]
    ranks = sub.rank(axis=1, ascending=True)
    nvalid = sub.notna().sum(axis=1)
    if min_valid is None:
        min_valid = n_long + n_short

    held_long: set[str] = set()
    held_short: set[str] = set()
    targets: list[pd.Series] = []

    for i in range(len(sub)):
        row_rank = ranks.iloc[i]
        row_sig = sub.iloc[i]
        valid_mask = row_sig.notna()
        valid_count = int(nvalid.iloc[i])
        if valid_count < min_valid:
            held_long = set()
            held_short = set()
            targets.append(pd.Series(0.0, index=sub.columns))
            continue

        long_held_floor = valid_count - exit_rank
        long_entry_floor = valid_count - entry_rank
        # Long side: retain held names still inside the top exit_rank band, then
        # fill slots with the best new names inside the top entry_rank band.
        long_candidates = [
            name
            for name in held_long
            if valid_mask.get(name, False) and row_rank.get(name, -np.inf) > long_held_floor
        ]
        long_candidates.sort(key=lambda name: row_rank.get(name, -np.inf), reverse=True)
        new_longs = [
            name
            for name in row_rank[row_rank > long_entry_floor].sort_values(ascending=False).index
            if name not in long_candidates and name not in held_short
        ]
        selected_long = (long_candidates + new_longs)[:n_long]
        held_long = set(selected_long)

        selected_short: list[str] = []
        if n_short > 0:
            short_held_ceiling = exit_rank
            short_entry_ceiling = entry_rank
            short_candidates = [
                name
                for name in held_short
                if valid_mask.get(name, False) and row_rank.get(name, np.inf) <= short_held_ceiling
            ]
            short_candidates.sort(key=lambda name: row_rank.get(name, np.inf))
            new_shorts = [
                name
                for name in row_rank[row_rank <= short_entry_ceiling].sort_values().index
                if name not in short_candidates and name not in held_long
            ]
            selected_short = (short_candidates + new_shorts)[:n_short]
            held_short = set(selected_short)

        row = pd.Series(0.0, index=sub.columns)
        if n_short == 0:
            if selected_long:
                row[selected_long] = gross / n_long
        else:
            if selected_long:
                row[selected_long] = gross / (2.0 * n_long)
            if selected_short:
                row[selected_short] = -gross / (2.0 * n_short)
        targets.append(row)

    target = pd.DataFrame(targets, index=sub.index, columns=sub.columns)
    return target.reindex(sig.index).ffill().fillna(0.0)


def soft_zscore_weights(
    signal: pd.DataFrame,
    gross: float = 1.0,
    max_weight: Optional[float] = None,
    long_only: bool = False,
    top_n: Optional[int] = None,
    min_valid: int = 5,
) -> pd.DataFrame:
    """Convert a cross-sectional signal to demeaned z-score weights."""
    z = cross_sectional_zscore(signal)
    if long_only:
        z = z.clip(lower=0.0)
    nvalid = signal.notna().sum(axis=1)
    z = z.where(signal.notna() & (nvalid >= min_valid).values[:, None], 0.0)
    if top_n is not None:
        ranks = signal.rank(axis=1, ascending=False)
        z = z.where(ranks <= top_n, 0.0)
    denom = z.abs().sum(axis=1).replace(0.0, np.nan)
    w = z.div(denom, axis=0).fillna(0.0) * gross
    if max_weight is not None:
        w = w.clip(-max_weight, max_weight)
        denom = w.abs().sum(axis=1).replace(0.0, np.nan)
        w = w.div(denom, axis=0).fillna(0.0) * gross
    return w


def rolling_beta(
    asset_returns: pd.DataFrame,
    market_returns: pd.Series,
    lookback: int,
    min_periods: Optional[int] = None,
) -> pd.DataFrame:
    """Rolling OLS beta of each asset against the market return series."""
    if min_periods is None:
        min_periods = max(5, lookback // 2)
    mkt = market_returns.reindex(asset_returns.index)
    var = mkt.rolling(lookback, min_periods=min_periods).var()
    out = {}
    for column in asset_returns.columns:
        cov = asset_returns[column].rolling(lookback, min_periods=min_periods).cov(mkt)
        out[column] = cov / var
    return pd.DataFrame(out, index=asset_returns.index)


def beta_hedged_weights(
    weights: pd.DataFrame,
    betas: pd.DataFrame,
    hedge_symbol: str,
    max_hedge: Optional[float] = None,
) -> pd.DataFrame:
    """Add a market hedge so that net portfolio beta is approximately zero."""
    if hedge_symbol not in weights.columns:
        raise ValueError(f"{hedge_symbol} not in weights columns")
    w = weights.copy()
    other = w.drop(columns=[hedge_symbol])
    beta_exposure = (other * betas[other.columns]).sum(axis=1)
    hedge = -beta_exposure
    if max_hedge is not None:
        hedge = hedge.clip(-max_hedge, max_hedge)
    w[hedge_symbol] = hedge
    return w
