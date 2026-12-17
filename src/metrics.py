"""Shared performance statistics for the repository's backtest engines.

Definitions used by every engine:

* Returns are simple periodic returns.
* CAGR is geometric: ``(1 + total_return) ** (periods_per_year / periods) - 1``.
* Annualized volatility is the sample standard deviation of periodic returns
  multiplied by ``sqrt(periods_per_year)``.
* Sharpe is the arithmetic mean of periodic excess returns divided by their
  sample standard deviation, annualized with ``sqrt(periods_per_year)``.
* Sortino uses the sample standard deviation of negative excess returns.
* Max drawdown is measured from the supplied mark-to-market equity curve.
* Calmar is CAGR divided by the absolute max drawdown.

The risk-free rate is annual and converted to a periodic rate. It defaults to
zero so crypto research results are comparable across engines and periods.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

DEFAULT_PERIODS_PER_YEAR = 365.0
DEFAULT_RISK_FREE_RATE = 0.0
MIN_PERIODS = 2


def infer_periods_per_year(index: pd.DatetimeIndex) -> float:
    """Infer an annualization factor from the median spacing of a date index."""
    if len(index) < 2:
        return 0.0
    deltas = pd.Series(index).diff().dropna()
    if deltas.empty:
        return 0.0
    seconds = float(deltas.median().total_seconds())
    if not math.isfinite(seconds) or seconds <= 0:
        return 0.0
    return 365.0 * 24.0 * 60.0 * 60.0 / seconds


def max_drawdown_from_equity(equity: pd.Series, starting_equity: Optional[float] = None) -> float:
    """Return the worst peak-to-trough drawdown as a decimal (e.g. -0.12)."""
    values = pd.Series(equity, dtype=float).dropna()
    if values.empty:
        return 0.0
    peak = values.cummax()
    if starting_equity is not None:
        peak = peak.clip(lower=float(starting_equity))
    return float((values / peak - 1.0).min())


def periodic_risk_free_rate(annual_rate: float, periods_per_year: float) -> float:
    """Convert an annual risk-free rate to a simple per-period rate."""
    if annual_rate == 0.0 or periods_per_year <= 0:
        return 0.0
    return float((1.0 + annual_rate) ** (1.0 / periods_per_year) - 1.0)


def sharpe_ratio(
    returns: pd.Series,
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> float:
    """Arithmetic annualized Sharpe ratio with periodic risk-free subtraction."""
    r = pd.Series(returns, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) < MIN_PERIODS or periods_per_year <= 0:
        return 0.0
    std = float(r.std())
    if not math.isfinite(std) or std <= 0:
        return 0.0
    rf = periodic_risk_free_rate(risk_free_rate, periods_per_year)
    return float((r.mean() - rf) / std * math.sqrt(periods_per_year))


def performance_metrics(
    returns: pd.Series,
    *,
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    equity: Optional[pd.Series] = None,
    starting_equity: Optional[float] = None,
) -> dict[str, float]:
    """Compute the canonical return, risk, and risk-adjusted metrics."""
    r = pd.Series(returns, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) < MIN_PERIODS or periods_per_year <= 0:
        return {}

    equity_series: Optional[pd.Series] = None
    if equity is not None:
        candidate = pd.Series(equity, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
        if len(candidate) >= MIN_PERIODS:
            equity_series = candidate

    if equity_series is not None:
        if starting_equity is None:
            starting_equity = float(equity_series.iloc[0])
        if starting_equity == 0 or not math.isfinite(starting_equity):
            starting_equity = float(equity_series.iloc[0])
        total_return = float(equity_series.iloc[-1] / starting_equity - 1.0)
        drawdown = max_drawdown_from_equity(equity_series, starting_equity)
    else:
        derived = (1.0 + r).cumprod()
        total_return = float(derived.iloc[-1] - 1.0)
        drawdown = max_drawdown_from_equity(derived)

    years = len(r) / periods_per_year
    if 1.0 + total_return <= 0:
        cagr = -1.0
    else:
        cagr = float((1.0 + total_return) ** (1.0 / max(years, 1e-9)) - 1.0)

    volatility = float(r.std() * math.sqrt(periods_per_year))
    rf_period = periodic_risk_free_rate(risk_free_rate, periods_per_year)
    excess = r - rf_period
    excess_std = float(excess.std())
    sharpe = (
        float(excess.mean() / excess_std * math.sqrt(periods_per_year)) if excess_std > 0 else 0.0
    )
    downside = excess[excess < 0.0]
    sortino = 0.0
    if len(downside) > 1:
        downside_std = float(downside.std())
        if downside_std > 0:
            sortino = float(excess.mean() / downside_std * math.sqrt(periods_per_year))
    calmar = float(cagr / abs(drawdown)) if drawdown < 0 else 0.0

    return {
        "total_return_pct": total_return * 100.0,
        "cagr_pct": cagr * 100.0,
        "annual_vol_pct": volatility * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown_pct": drawdown * 100.0,
        "calmar": calmar,
        "avg_period_bps": float(r.mean() * 10_000.0),
        "periods": int(len(r)),
        "years": float(years),
    }


__all__ = [
    "DEFAULT_PERIODS_PER_YEAR",
    "DEFAULT_RISK_FREE_RATE",
    "infer_periods_per_year",
    "max_drawdown_from_equity",
    "performance_metrics",
    "periodic_risk_free_rate",
    "sharpe_ratio",
]
