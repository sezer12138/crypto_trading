"""Sleeve blending, risk allocation, and walk-forward weight selection."""

from __future__ import annotations

import itertools
import math
from typing import Iterable, Optional

import numpy as np
import pandas as pd


def returns_from_equity(equity: pd.Series) -> pd.Series:
    """Convert an equity series to simple per-bar returns."""
    return equity.pct_change().dropna()


def align_returns(returns: dict[str, pd.Series]) -> pd.DataFrame:
    """Align sleeve return series on their common timestamps."""
    frame = pd.concat(returns, axis=1).sort_index()
    return frame.dropna(how="any")


def blend_returns(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Fixed-weight daily (or per-bar) rebalanced blend with no extra cost."""
    cols = [c for c in weights if c in returns.columns]
    w = pd.Series({c: weights[c] for c in cols}, dtype=float)
    total = w.sum()
    if total == 0:
        return pd.Series(0.0, index=returns.index)
    w = w / total
    return (returns[cols] * w).sum(axis=1)


def max_drawdown(returns: pd.Series) -> float:
    equity = (1.0 + returns).cumprod()
    return float((equity / equity.cummax() - 1.0).min())


def series_metrics(returns: pd.Series, periods_per_year: float = 365.0) -> dict[str, float]:
    """Compact performance metrics for a return series."""
    r = returns.dropna()
    if len(r) < 2:
        return {}
    equity = (1.0 + r).cumprod()
    years = len(r) / periods_per_year
    total = equity.iloc[-1] - 1.0
    cagr = (1.0 + total) ** (1.0 / max(years, 1e-9)) - 1.0
    vol = r.std() * math.sqrt(periods_per_year)
    sharpe = r.mean() / r.std() * math.sqrt(periods_per_year) if r.std() > 0 else 0.0
    return {
        "sharpe": float(sharpe),
        "cagr_pct": float(cagr * 100.0),
        "annual_vol_pct": float(vol * 100.0),
        "max_drawdown_pct": float(max_drawdown(r) * 100.0),
        "total_return_pct": float(total * 100.0),
        "avg_daily_bps": float(r.mean() * 10_000.0),
    }


def _sharpe(r: pd.Series) -> float:
    std = r.std()
    return float(r.mean() / std * math.sqrt(365.0)) if std > 0 else 0.0


def grid_blend_weights(
    returns: pd.DataFrame,
    step: float = 0.05,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
    sum_to_one: bool = True,
) -> tuple[dict[str, float], dict[str, float]]:
    """Grid-search long-only blend weights maximizing in-sample Sharpe."""
    cols = list(returns.columns)
    if len(cols) == 1:
        w = {cols[0]: 1.0}
        return w, series_metrics(returns[cols[0]])
    steps = int(round(1.0 / step))
    best_w: dict[str, float] = {}
    best_m: dict[str, float] = {}
    best_sharpe = -np.inf
    for combo in itertools.product(range(steps + 1), repeat=len(cols)):
        raw = np.array(combo, dtype=float) / steps
        if sum_to_one and abs(raw.sum() - 1.0) > 1e-9:
            continue
        if raw.max() > max_weight + 1e-9 or raw.min() < min_weight - 1e-9:
            continue
        if raw.sum() == 0:
            continue
        blend = (returns * raw).sum(axis=1)
        sharpe = _sharpe(blend)
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_w = {c: float(v) for c, v in zip(cols, raw)}
            best_m = series_metrics(blend)
    return best_w, best_m


def rolling_blend(
    returns: pd.DataFrame,
    lookback_days: int = 365,
    rebalance_days: int = 30,
    step: float = 0.05,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
    warmup_days: Optional[int] = None,
    weight_mode: str = "sharpe",
) -> tuple[pd.Series, pd.DataFrame]:
    """Walk-forward blend where weights are chosen on trailing data only.

    ``weight_mode``:
      * ``"sharpe"`` — grid search maximizing trailing Sharpe;
      * ``"equal"`` — equal weight;
      * ``"inverse_vol"`` — inverse-volatility risk parity.
    """
    if warmup_days is None:
        warmup_days = lookback_days
    cols = list(returns.columns)
    weights_log: list[pd.Series] = []
    blended = pd.Series(0.0, index=returns.index)
    rebal_dates = returns.index[warmup_days::rebalance_days]
    current_w = pd.Series(1.0 / len(cols), index=cols)
    schedule: list[tuple[pd.Timestamp, pd.Series]] = []

    for date in rebal_dates:
        hist = returns.loc[:date].iloc[-lookback_days:]
        if len(hist) < max(20, lookback_days // 4):
            continue
        if weight_mode == "equal":
            w = pd.Series(1.0 / len(cols), index=cols)
        elif weight_mode == "inverse_vol":
            vol = hist.std().replace(0.0, np.nan)
            inv = 1.0 / vol
            w = (inv / inv.sum()).fillna(1.0 / len(cols))
        else:
            best_w, _ = grid_blend_weights(
                hist, step=step, max_weight=max_weight, min_weight=min_weight
            )
            w = pd.Series(best_w).reindex(cols).fillna(0.0)
        current_w = w
        schedule.append((date, w))

    for i, (date, w) in enumerate(schedule):
        end = schedule[i + 1][0] if i + 1 < len(schedule) else returns.index[-1]
        mask = (returns.index >= date) & (returns.index < end)
        blended.loc[mask] = (returns.loc[mask, cols] * w).sum(axis=1)
        row = w.copy()
        row.name = date
        weights_log.append(row)

    weights_df = pd.DataFrame(weights_log)
    return blended, weights_df


def combine_sleeves(
    sleeves: dict[str, pd.Series],
    weights: dict[str, float],
    rebalance_cost_per_turnover: float = 0.0,
    periods_per_year: float = 365.0,
) -> tuple[pd.Series, dict[str, float]]:
    """Blend sleeve return series, optionally charging weight-change costs."""
    aligned = align_returns(sleeves)
    cols = list(aligned.columns)
    w = pd.Series({c: weights.get(c, 0.0) for c in cols}, dtype=float)
    if rebalance_cost_per_turnover <= 0:
        combined = (aligned * w).sum(axis=1)
    else:
        # Track drifting sleeve weights and charge turnover at each rebalance.
        n = len(aligned)
        equity_sleeves = (1.0 + aligned).cumprod()
        current = w.copy()
        out = []
        prev_values = None
        for i in range(n):
            r = aligned.iloc[i]
            port_ret = float((current * r).sum())
            out.append(port_ret)
            # Update sleeve dollar values and drift weights.
            if prev_values is None:
                prev_values = current.copy()
            else:
                prev_values = prev_values * (1.0 + r)
            total = float(prev_values.sum())
            if total > 0:
                drifted = prev_values / total
                cost = float((drifted - w).abs().sum()) * rebalance_cost_per_turnover
                out[-1] -= cost
                # Rebalance dollar values back to target weights after cost.
                prev_values = w * (total * (1.0 - cost))
        combined = pd.Series(out, index=aligned.index)
    metrics = series_metrics(combined, periods_per_year)
    return combined, metrics
