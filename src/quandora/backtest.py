"""Cross-sectional portfolio and IC backtests for the Quandora factor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    """Universe, portfolio construction, and cost assumptions."""

    universe_size: int = 30
    universe_refresh_days: int = 30
    adv_window: int = 30
    adv_min_periods: int = 20
    quantile: float = 0.20
    gross_exposure: float = 1.0
    cost_per_side: float = 0.0007
    holding_days: int = 1
    min_names: int = 10


def rolling_adv(
    quote_volume: pd.DataFrame, window: int = 30, min_periods: int = 20
) -> pd.DataFrame:
    """Trailing average quote volume, known at each day's close."""
    return quote_volume.rolling(window=window, min_periods=min_periods).mean()


def select_universe(
    adv: pd.DataFrame,
    close: pd.DataFrame,
    size: int = 30,
    refresh_days: int = 30,
    min_names: int = 10,
) -> pd.DataFrame:
    """Point-in-time liquidity-screened universe membership.

    The universe is re-ranked every ``refresh_days`` using only ADV and prices
    available at that date. Between refresh dates the membership is fixed.
    """
    if adv.empty:
        return pd.DataFrame(False, index=adv.index, columns=adv.columns)
    members = pd.DataFrame(False, index=adv.index, columns=adv.columns)
    current = pd.Series(False, index=adv.columns)
    last_refresh: Optional[pd.Timestamp] = None
    for date in adv.index:
        refresh = last_refresh is None or (date - last_refresh).days >= refresh_days
        if refresh:
            valid = adv.loc[date].notna() & (adv.loc[date] > 0.0) & close.loc[date].notna()
            ranked = adv.loc[date].where(valid).dropna().sort_values(ascending=False)
            chosen = ranked.head(size).index
            current = pd.Series(False, index=adv.columns)
            if len(chosen) >= min_names:
                current.loc[chosen] = True
            last_refresh = date
        members.loc[date] = current
    return members


def target_weights(
    signal: pd.DataFrame,
    membership: pd.DataFrame,
    close: pd.DataFrame,
    quantile: float = 0.20,
    gross_exposure: float = 1.0,
    min_names: int = 10,
) -> pd.DataFrame:
    """Dollar-neutral top/bottom quantile weights decided at each close."""
    eligible = membership.reindex_like(signal).fillna(False) & signal.notna() & close.notna()
    weights = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    for date in signal.index:
        row = signal.loc[date]
        valid = eligible.loc[date]
        names = row[valid].dropna()
        n = len(names)
        if n < min_names:
            continue
        k = max(1, int(math.floor(n * quantile)))
        k = min(k, n // 2)
        if k < 1:
            continue
        ordered = names.sort_values(ascending=False, kind="mergesort")
        long_names = ordered.index[:k]
        short_names = ordered.index[-k:]
        long_weight = 0.5 * gross_exposure / k
        weights.loc[date, long_names] = long_weight
        weights.loc[date, short_names] = -long_weight
    return weights


def apply_holding_period(weights: pd.DataFrame, holding_days: int = 1) -> pd.DataFrame:
    """Hold target weights for ``holding_days`` bars before rebalancing."""
    if holding_days <= 1 or weights.empty:
        return weights.copy()
    held = weights.copy()
    last = weights.iloc[0].copy()
    for i in range(len(weights)):
        if i % holding_days == 0:
            last = weights.iloc[i].copy()
        held.iloc[i] = last
    return held


def asset_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Daily close-to-close simple returns."""
    return close.pct_change(fill_method=None)


def portfolio_returns(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    cost_per_side: float = 0.0007,
    funding: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Causal daily long-short returns with turnover costs and optional funding.

    Weights are decided at the close of day ``t`` and earn the day ``t+1``
    return. Trading cost is charged when the new target is executed, i.e. on
    the following day. Funding is a daily rate matrix and is received/paid on
    the position held into the day.
    """
    w = weights.reindex(index=returns.index, columns=returns.columns).fillna(0.0)
    rets = returns.reindex(index=w.index, columns=w.columns).fillna(0.0)
    w_lag = w.shift(1).fillna(0.0)
    gross = (w_lag * rets).sum(axis=1)
    turnover = (w - w.shift(1).fillna(0.0)).abs().sum(axis=1)
    costs = turnover.shift(1).fillna(0.0) * cost_per_side
    funding_pnl = pd.Series(0.0, index=w.index)
    if funding is not None:
        funding_aligned = funding.reindex(index=w.index, columns=w.columns).fillna(0.0)
        funding_pnl = -(w_lag * funding_aligned).sum(axis=1)
    net = gross - costs + funding_pnl
    if len(net):
        net.iloc[0] = 0.0
    equity = (1.0 + net).cumprod()
    return pd.DataFrame(
        {
            "gross": gross,
            "net": net,
            "cost": costs,
            "turnover": turnover,
            "funding_pnl": funding_pnl,
            "equity": equity,
        }
    )


def forward_returns(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Forward close-to-close return over ``horizon`` days."""
    return close.shift(-horizon) / close - 1.0


def rank_ic(
    signal: pd.DataFrame,
    forward: pd.DataFrame,
    membership: pd.DataFrame,
    min_names: int = 8,
) -> pd.Series:
    """Daily Spearman rank IC between signal and forward returns."""
    mask = (
        membership.reindex(index=signal.index, columns=signal.columns).fillna(False)
        & signal.notna()
        & forward.notna()
    )
    x = signal.where(mask).rank(axis=1, method="average")
    y = forward.where(mask).rank(axis=1, method="average")
    xc = x.sub(x.mean(axis=1), axis=0)
    yc = y.sub(y.mean(axis=1), axis=0)
    numerator = (xc * yc).sum(axis=1)
    denominator = np.sqrt((xc * xc).sum(axis=1) * (yc * yc).sum(axis=1))
    ic = numerator / denominator.replace(0.0, np.nan)
    ic[mask.sum(axis=1) < min_names] = np.nan
    return ic.astype(float)


def newey_west_tstat(series: pd.Series, lag: int) -> float:
    """Newey-West t-statistic for the mean of a possibly-overlapping series."""
    x = series.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 2:
        return float("nan")
    mu = float(x.mean())
    errors = x - mu
    gamma0 = float(np.dot(errors, errors) / n)
    variance = gamma0
    max_lag = min(max(int(lag), 0), n - 1)
    for order in range(1, max_lag + 1):
        gamma = float(np.dot(errors[order:], errors[:-order]) / n)
        variance += 2.0 * (1.0 - order / (max_lag + 1.0)) * gamma
    if variance <= 0.0:
        return float("nan")
    return mu / math.sqrt(variance / n)


def ic_summary(ic: pd.Series, horizon: int) -> Dict[str, float]:
    """Compact IC statistics; the t-stat uses a horizon-aware HAC lag."""
    values = ic.dropna()
    n = len(values)
    if n < 2:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "icir": float("nan"),
            "t_stat": float("nan"),
            "t_stat_nw": float("nan"),
            "win_rate": float("nan"),
            "observations": int(n),
        }
    mean = float(values.mean())
    std = float(values.std())
    icir = mean / std if std > 0 else float("nan")
    return {
        "mean": mean,
        "std": std,
        "icir": icir,
        "t_stat": float(icir * math.sqrt(n)) if np.isfinite(icir) else float("nan"),
        "t_stat_nw": newey_west_tstat(values, max(horizon - 1, 0)),
        "win_rate": float((values > 0.0).mean()),
        "observations": int(n),
    }


def performance_summary(
    returns: pd.Series, turnover: Optional[pd.Series] = None, periods_per_year: int = 365
) -> Dict[str, float]:
    """Annualized return/risk statistics for a daily return series."""
    r = returns.dropna()
    if len(r) < 2:
        return {}
    equity = (1.0 + r).cumprod()
    years = len(r) / float(periods_per_year)
    total = float(equity.iloc[-1] - 1.0)
    cagr = float((1.0 + total) ** (1.0 / max(years, 1e-9)) - 1.0)
    vol = float(r.std() * math.sqrt(periods_per_year))
    sharpe = float(r.mean() / r.std() * math.sqrt(periods_per_year)) if r.std() > 0 else 0.0
    drawdown = equity / equity.cummax() - 1.0
    summary = {
        "total_return_pct": total * 100.0,
        "cagr_pct": cagr * 100.0,
        "annual_vol_pct": vol * 100.0,
        "sharpe": sharpe,
        "max_drawdown_pct": float(drawdown.min() * 100.0),
        "avg_daily_bps": float(r.mean() * 10_000.0),
        "days": int(len(r)),
        "years": float(years),
    }
    if turnover is not None:
        aligned = turnover.reindex(r.index).fillna(0.0)
        summary["annual_turnover"] = float(aligned.sum() / max(years, 1e-9))
        summary["avg_daily_turnover"] = float(aligned.mean())
    return summary


def yearly_summary(returns: pd.Series) -> pd.DataFrame:
    """Per-calendar-year return, Sharpe, volatility, and drawdown."""
    r = returns.dropna()
    if r.empty:
        return pd.DataFrame()
    rows = []
    for year, group in r.groupby(r.index.year):
        equity = (1.0 + group).cumprod()
        drawdown = equity / equity.cummax() - 1.0
        rows.append(
            {
                "year": int(year),
                "return_pct": float((equity.iloc[-1] - 1.0) * 100.0),
                "sharpe": (
                    float(group.mean() / group.std() * math.sqrt(365.0)) if group.std() > 0 else 0.0
                ),
                "vol_pct": float(group.std() * math.sqrt(365.0) * 100.0),
                "max_drawdown_pct": float(drawdown.min() * 100.0),
                "days": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def cross_sectional_rank_correlation(
    left: pd.DataFrame,
    right: pd.DataFrame,
    membership: pd.DataFrame,
    min_names: int = 8,
) -> pd.Series:
    """Average daily rank correlation between two cross-sectional signals."""
    mask = (
        membership.reindex(index=left.index, columns=left.columns).fillna(False)
        & left.notna()
        & right.notna()
    )
    x = left.where(mask).rank(axis=1, method="average")
    y = right.where(mask).rank(axis=1, method="average")
    xc = x.sub(x.mean(axis=1), axis=0)
    yc = y.sub(y.mean(axis=1), axis=0)
    numerator = (xc * yc).sum(axis=1)
    denominator = np.sqrt((xc * xc).sum(axis=1) * (yc * yc).sum(axis=1))
    corr = numerator / denominator.replace(0.0, np.nan)
    corr[mask.sum(axis=1) < min_names] = np.nan
    return corr.astype(float)


def residualize_cross_section(
    signal: pd.DataFrame,
    control: pd.DataFrame,
    membership: pd.DataFrame,
    min_names: int = 8,
) -> pd.DataFrame:
    """Remove each day's cross-sectional rank exposure to ``control``."""
    mask = (
        membership.reindex(index=signal.index, columns=signal.columns).fillna(False)
        & signal.notna()
        & control.notna()
    )
    x = control.where(mask).rank(axis=1, method="average")
    y = signal.where(mask).rank(axis=1, method="average")
    xd = x.sub(x.mean(axis=1), axis=0)
    yd = y.sub(y.mean(axis=1), axis=0)
    denominator = (xd * xd).sum(axis=1).replace(0.0, np.nan)
    beta = (xd * yd).sum(axis=1) / denominator
    residual = yd - xd.mul(beta, axis=0)
    residual[mask.sum(axis=1) < min_names] = np.nan
    return residual


def overlapping_horizon_sharpe(
    returns: pd.Series, horizon: int = 7, periods_per_year: int = 365
) -> Dict[str, float]:
    """Show how overlapping multi-day returns distort annualized Sharpe.

    The naive number treats every overlapping h-day return as a daily
    observation and annualizes with sqrt(periods_per_year). The horizon-aware
    number uses sqrt(periods_per_year / h), and the non-overlapping number
    samples every h-th return.
    """
    r = returns.dropna()
    if len(r) <= horizon:
        return {}
    trailing = (1.0 + r).rolling(horizon).apply(np.prod, raw=True) - 1.0
    forward = trailing.shift(-horizon).dropna()
    non_overlapping = forward.iloc[::horizon]

    def _sharpe(values: pd.Series, periods: float) -> float:
        std = values.std()
        if len(values) < 2 or std <= 0:
            return float("nan")
        return float(values.mean() / std * math.sqrt(periods))

    return {
        "horizon_days": int(horizon),
        "overlapping_naive_sharpe": _sharpe(forward, float(periods_per_year)),
        "overlapping_horizon_annualized_sharpe": _sharpe(
            forward, float(periods_per_year) / horizon
        ),
        "non_overlapping_sharpe": _sharpe(non_overlapping, float(periods_per_year) / horizon),
        "observations": int(len(forward)),
    }


__all__ = [
    "BacktestConfig",
    "apply_holding_period",
    "asset_returns",
    "cross_sectional_rank_correlation",
    "forward_returns",
    "ic_summary",
    "newey_west_tstat",
    "overlapping_horizon_sharpe",
    "performance_summary",
    "portfolio_returns",
    "rank_ic",
    "residualize_cross_section",
    "rolling_adv",
    "select_universe",
    "target_weights",
    "yearly_summary",
]
