"""Causal vectorized portfolio backtesting for medium/high-frequency strategies.

This is the simplified weight engine behind the published HF research.  It
models fees, slippage and funding, but not explicit margin, forced liquidation
or intrabar stop fills.  For those scenarios use ``perp_backtest`` (see
``PERP_CONTRACT_BACKTEST.md``).  Keep this engine unchanged for HF
reproducibility.

Execution semantics (close-to-close, one-bar decision delay):

* ``weights[t]`` is the target portfolio decided from information at the close
  of bar ``t`` and executed at that close (i.e. the start of bar ``t+1``).
* The return realized during bar ``t`` is earned by ``weights[t-1]``.
* Trading cost for changing to ``weights[t]`` is charged at the start of bar
  ``t+1``.
* Funding settled at time ``t`` is charged to ``weights[t-1]`` (position held
  into the settlement).

All inputs are plain DataFrames; the caller is responsible for making sure
signals only use information available at the bar close.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from metrics import infer_periods_per_year, performance_metrics


@dataclass
class CostConfig:
    """Transaction cost assumptions, per side, as fractions of notional."""

    fee_rate: float = 0.0005
    slippage: float = 0.0002

    def __post_init__(self) -> None:
        if not np.isfinite(self.fee_rate) or not 0 <= self.fee_rate < 1:
            raise ValueError("fee_rate must be in [0, 1)")
        if not np.isfinite(self.slippage) or not 0 <= self.slippage < 1:
            raise ValueError("slippage must be in [0, 1)")

    @property
    def per_side(self) -> float:
        return self.fee_rate + self.slippage


@dataclass
class PortfolioResult:
    """Equity, attribution, and summary statistics of a portfolio run."""

    name: str
    equity: pd.Series
    returns: pd.Series
    gross_returns: pd.Series
    costs: pd.Series
    funding_cost: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame
    closes: pd.DataFrame
    asset_returns: pd.DataFrame
    metrics: dict[str, float] = field(default_factory=dict)
    yearly: pd.Series = field(default_factory=pd.Series)
    monthly: pd.Series = field(default_factory=pd.Series)

    def summary(self) -> str:
        keys = [
            "total_return_pct",
            "cagr_pct",
            "annual_vol_pct",
            "sharpe",
            "sortino",
            "max_drawdown_pct",
            "calmar",
            "avg_gross",
            "max_gross",
            "pct_invested",
            "turnover_annual",
            "cost_drag_pct_annual",
            "funding_drag_pct_annual",
        ]
        return "\n".join(f"{key}: {self.metrics.get(key, float('nan')):.4f}" for key in keys)


def bars_per_year(index: pd.DatetimeIndex) -> float:
    """Infer annualization factor from the median bar spacing."""
    return infer_periods_per_year(index)


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    return float((equity / equity.cummax() - 1.0).min())


def _summary_stats(
    net: pd.Series,
    equity: pd.Series,
    gross: pd.Series,
    weights: pd.DataFrame,
    turnover: pd.Series,
    costs: pd.Series,
    funding: pd.Series,
    bpy: float,
) -> dict[str, float]:
    if len(equity) < 2 or bpy <= 0:
        return {}
    performance = performance_metrics(
        net,
        periods_per_year=bpy,
        risk_free_rate=0.0,
        equity=equity,
        starting_equity=float(equity.iloc[0]),
    )
    if not performance:
        return {}
    years = float(performance["years"])
    gross_exposure = weights.abs().sum(axis=1)
    return {
        "total_return_pct": performance["total_return_pct"],
        "cagr_pct": performance["cagr_pct"],
        "annual_vol_pct": performance["annual_vol_pct"],
        "sharpe": performance["sharpe"],
        "sortino": performance["sortino"],
        "max_drawdown_pct": performance["max_drawdown_pct"],
        "calmar": performance["calmar"],
        "avg_gross": float(gross_exposure.mean()),
        "max_gross": float(gross_exposure.max()),
        "pct_invested": float((gross_exposure > 1e-9).mean() * 100.0),
        "turnover_annual": float(turnover.sum() / years),
        "cost_drag_pct_annual": float(costs.sum() / years * 100.0),
        "funding_drag_pct_annual": float(funding.sum() / years * 100.0),
        "avg_daily_net_bps": float(
            net.resample("1D").sum().mean() * 10_000.0 if len(net.index) > 0 else 0.0
        ),
        "bars": int(len(equity)),
        "years": years,
    }


def run_portfolio(
    closes: pd.DataFrame,
    weights: pd.DataFrame,
    funding: Optional[pd.DataFrame] = None,
    cost: Optional[CostConfig] = None,
    initial_capital: float = 10_000.0,
    name: str = "portfolio",
    extra_cost_series: Optional[pd.Series] = None,
) -> PortfolioResult:
    """Run a causal close-to-close portfolio backtest.

    Parameters
    ----------
    closes:
        Close prices, one column per symbol. NaNs are allowed for symbols that
        list later; their returns are zero and target weights should be zero.
    weights:
        Target weights aligned to ``closes.index`` and ``closes.columns``. A
        weight of +0.5 means 50% of equity long, -0.5 means 50% short.
    funding:
        Funding rates aligned to bar timestamps (zero on non-settlement bars),
        same shape as ``closes``.
    cost:
        Per-side fee/slippage assumption.
    extra_cost_series:
        Optional per-bar additional return drag (e.g. borrow or spread cost).
    """
    if closes.empty:
        raise ValueError("closes must not be empty")
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be finite and positive")
    closes = closes.sort_index()
    if closes.index.has_duplicates:
        raise ValueError("closes index must not contain duplicate timestamps")
    weights = weights.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    cost = cost or CostConfig()
    bpy = bars_per_year(closes.index)

    asset_returns = closes.pct_change(fill_method=None).fillna(0.0)
    # Returns for symbols with no price history stay zero.
    asset_returns = asset_returns.where(closes.notna(), 0.0)

    weights_lag = weights.shift(1).fillna(0.0)
    gross = (weights_lag * asset_returns).sum(axis=1)

    # Treat the portfolio as starting from zero weights, so the initial entry is
    # also charged (``weights.diff`` alone would drop the first transition).
    prev_weights = weights.shift(1).fillna(0.0)
    turnover_by_asset = (weights - prev_weights).abs()
    turnover = turnover_by_asset.sum(axis=1)
    # Trade at close t is executed at start of bar t+1, so cost is charged on
    # the next row.
    costs = turnover.shift(1).fillna(0.0) * cost.per_side

    funding_frame = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    if funding is not None:
        funding_frame = funding.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    funding_cost = (weights_lag * funding_frame).sum(axis=1)

    extra = (
        extra_cost_series.reindex(closes.index).fillna(0.0)
        if extra_cost_series is not None
        else 0.0
    )
    net = gross - costs - funding_cost - extra
    # Keep the first row neutral (no prior position).
    if len(net) > 0:
        net.iloc[0] = 0.0
    equity = initial_capital * (1.0 + net).cumprod()
    metrics = _summary_stats(net, equity, gross, weights, turnover, costs, funding_cost, bpy)
    if "sharpe" in metrics:
        metrics["initial_capital"] = initial_capital
        metrics["final_equity"] = float(equity.iloc[-1])

    yearly = equity.resample("YE").last().pct_change()
    if len(equity) > 0:
        first_year_end = equity.resample("YE").last().index[0]
        yearly.iloc[0] = equity.loc[:first_year_end].iloc[-1] / equity.iloc[0] - 1.0
    monthly = equity.resample("ME").last().pct_change()
    if len(equity) > 0:
        first_month_end = equity.resample("ME").last().index[0]
        monthly.iloc[0] = equity.loc[:first_month_end].iloc[-1] / equity.iloc[0] - 1.0

    return PortfolioResult(
        name=name,
        equity=equity,
        returns=net,
        gross_returns=gross,
        costs=costs,
        funding_cost=funding_cost,
        turnover=turnover,
        weights=weights,
        closes=closes,
        asset_returns=asset_returns,
        metrics=metrics,
        yearly=yearly,
        monthly=monthly,
    )


def period_metrics(
    result: PortfolioResult,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> dict[str, float]:
    """Summary metrics for a sub-period without rerunning the strategy."""
    mask = pd.Series(True, index=result.equity.index)
    if start is not None:
        mask &= result.equity.index >= pd.Timestamp(start)
    if end is not None:
        mask &= result.equity.index <= pd.Timestamp(end)
    idx = result.equity.index[mask]
    if len(idx) < 2:
        return {}
    equity = result.equity.loc[idx]
    net = result.returns.loc[idx]
    gross = result.gross_returns.loc[idx]
    weights = result.weights.loc[idx]
    turnover = result.turnover.loc[idx]
    costs = result.costs.loc[idx]
    funding = result.funding_cost.loc[idx]
    bpy = bars_per_year(idx)
    stats = _summary_stats(net, equity, gross, weights, turnover, costs, funding, bpy)
    stats["start"] = idx.min()
    stats["end"] = idx.max()
    return stats


def format_metrics_row(metrics: dict[str, float]) -> str:
    """Compact one-line summary used in research logs."""
    return (
        f"sharpe={metrics.get('sharpe', float('nan')):.2f} "
        f"cagr={metrics.get('cagr_pct', float('nan')):.1f}% "
        f"vol={metrics.get('annual_vol_pct', float('nan')):.1f}% "
        f"dd={metrics.get('max_drawdown_pct', float('nan')):.1f}% "
        f"gross={metrics.get('avg_gross', float('nan')):.2f} "
        f"turn={metrics.get('turnover_annual', float('nan')):.0f}/y"
    )


def print_result(result: PortfolioResult) -> None:
    print(f"=== {result.name} ===")
    print(result.summary())
    if len(result.yearly):
        print("yearly:")
        for ts, value in result.yearly.items():
            print(f"  {ts.year}: {value * 100:+.2f}%")


def apply_gross_cap(weights: pd.DataFrame, max_gross: float) -> pd.DataFrame:
    """Scale each row down so that sum(|w|) <= max_gross."""
    gross = weights.abs().sum(axis=1)
    scale = (max_gross / gross.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0)
    return weights.mul(scale, axis=0).fillna(0.0)


def apply_vol_target(
    weights: pd.DataFrame,
    asset_vol: pd.DataFrame,
    target_vol: float,
    max_scale: float = 5.0,
    min_scale: float = 0.0,
) -> pd.DataFrame:
    """Scale portfolio weights toward a target annualized volatility.

    Uses ``sum(|w_i| * vol_i)`` as a simple (correlation-agnostic) risk proxy.
    """
    proxy = (weights.abs() * asset_vol).sum(axis=1)
    scale = (target_vol / proxy.replace(0.0, np.nan)).clip(lower=min_scale, upper=max_scale)
    return weights.mul(scale.fillna(0.0), axis=0).fillna(0.0)
