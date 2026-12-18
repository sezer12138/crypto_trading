"""Legacy vectorized long-only Momentum backtest for perpetual futures.

Fees and funding are modelled on a close-to-close path, but margin calls,
liquidations and intrabar stops are not.  For those scenarios use the
margin-aware engine in ``perp_backtest`` (see ``PERP_CONTRACT_BACKTEST.md``).
"""

from dataclasses import dataclass
import math
from typing import Dict, Optional

import numpy as np
import pandas as pd

from metrics import infer_periods_per_year, performance_metrics


@dataclass(frozen=True)
class PerpBacktestConfig:
    """Configuration for the long-only cross-sectional perp Momentum study."""

    initial_capital: float = 10_000.0
    fee_rate: float = 0.0005
    slippage: float = 0.0002
    gross_leverage: float = 1.0
    roc_period: int = 4
    threshold: float = 0.055
    trend_window: int = 375
    vol_lookback: int = 180
    n_long: int = 3
    portfolio_target_vol: float = 0.0
    rebalance_every: int = 1

    def validate(self) -> None:
        if not math.isfinite(self.initial_capital) or self.initial_capital <= 0:
            raise ValueError("initial_capital must be finite and positive")
        if self.gross_leverage <= 0:
            raise ValueError("gross_leverage must be positive")
        if not 0 <= self.fee_rate < 1 or not 0 <= self.slippage < 1:
            raise ValueError("fees and slippage must be in [0, 1)")
        if self.roc_period < 1:
            raise ValueError("roc_period must be positive")
        if self.trend_window < 1:
            raise ValueError("trend_window must be positive")
        if self.vol_lookback < 1:
            raise ValueError("vol_lookback must be positive")
        if self.portfolio_target_vol < 0:
            raise ValueError("portfolio_target_vol cannot be negative")
        if self.n_long < 1:
            raise ValueError("n_long must be positive")
        if self.rebalance_every < 1:
            raise ValueError("rebalance_every must be positive")


@dataclass
class PerpBacktestResult:
    """Equity, weights, and summary metrics for a perp Momentum run."""

    equity: pd.Series
    returns: pd.Series
    gross_returns: pd.Series
    costs: pd.Series
    funding_cost: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame
    closes: pd.DataFrame
    asset_returns: pd.DataFrame
    funding_rates: pd.DataFrame
    costs_by_asset: pd.DataFrame
    funding_by_asset: pd.DataFrame
    pnl_by_asset: pd.DataFrame
    metrics: Dict[str, float]
    per_year: pd.Series
    config: PerpBacktestConfig

    def summary(self) -> str:
        keys = [
            "total_return_pct",
            "annual_return_pct",
            "annual_vol_pct",
            "sharpe_ratio",
            "max_drawdown_pct",
            "calmar_ratio",
            "avg_gross_exposure",
            "turnover_annual",
            "fee_drag_pct",
            "funding_drag_pct",
            "position_changes",
            "buy_hold_btc_pct",
        ]
        return "\n".join(f"{key}: {self.metrics.get(key, float('nan')):.4f}" for key in keys)


def _bars_per_year(index: pd.DatetimeIndex) -> float:
    return infer_periods_per_year(index)


def _long_only_weights(
    closes: pd.DataFrame,
    config: PerpBacktestConfig,
    universe_mask: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Select the strongest eligible names and hold equal long weights."""
    scores = pd.DataFrame(index=closes.index, columns=closes.columns, dtype=float)
    long_ok = pd.DataFrame(False, index=closes.index, columns=closes.columns)
    for symbol in closes.columns:
        close = closes[symbol]
        roc = close.pct_change(config.roc_period)
        vol = close.pct_change().rolling(config.vol_lookback).std()
        trend = close.rolling(config.trend_window, min_periods=config.trend_window).mean()
        scores[symbol] = roc / vol.replace(0.0, np.nan)
        long_ok[symbol] = (roc > config.threshold) & (close > trend)
        if universe_mask is not None:
            long_ok[symbol] &= universe_mask[symbol]

    scores = scores.where(long_ok)
    ranks = scores.rank(axis=1, ascending=False)
    n_long = min(config.n_long, len(closes.columns))
    long_mask = (ranks <= n_long) & long_ok
    unit = config.gross_leverage / n_long
    return (long_mask.astype(float) * unit).fillna(0.0)


def build_weights(
    closes: pd.DataFrame,
    config: PerpBacktestConfig,
    bars_per_year: float,
    universe_mask: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build target portfolio weights from close prices."""
    if universe_mask is not None:
        universe_mask = universe_mask.reindex(closes.index, method="ffill")
        universe_mask = universe_mask.reindex(columns=closes.columns).fillna(False).astype(bool)
    weights = _long_only_weights(closes, config, universe_mask)

    if config.rebalance_every > 1:
        mask = pd.Series(False, index=weights.index)
        mask.iloc[:: config.rebalance_every] = True
        weights = weights.where(mask, axis=0).ffill().fillna(0.0)

    if config.portfolio_target_vol > 0:
        asset_vol = closes.pct_change().rolling(config.vol_lookback).std()
        asset_vol *= math.sqrt(bars_per_year)
        proxy = (weights * asset_vol).sum(axis=1)
        scale = (config.portfolio_target_vol / proxy.replace(0.0, np.nan)).clip(upper=3.0)
        weights = weights.mul(scale.fillna(1.0), axis=0).fillna(0.0)

    gross = weights.sum(axis=1)
    cap = (config.gross_leverage / gross.replace(0.0, np.nan)).clip(upper=1.0)
    return weights.mul(cap.fillna(1.0), axis=0).fillna(0.0)


def metrics_for_period(
    result: PerpBacktestResult, start: pd.Timestamp, end: pd.Timestamp
) -> Dict[str, float]:
    """Compute summary metrics for a sub-period without re-running the strategy."""
    mask = (result.equity.index >= start) & (result.equity.index <= end)
    equity = result.equity[mask]
    returns = result.returns[mask]
    weights = result.weights[mask]
    costs = result.costs[mask]
    funding = result.funding_cost[mask]
    if len(equity) < 2:
        return {}

    bars_per_year = _bars_per_year(equity.index)
    performance = performance_metrics(
        returns,
        periods_per_year=bars_per_year,
        risk_free_rate=0.0,
        equity=equity,
        starting_equity=float(equity.iloc[0]),
    )
    if not performance:
        return {}
    gross = weights.sum(axis=1)
    return {
        "total_return_pct": performance["total_return_pct"],
        "annual_return_pct": performance["cagr_pct"],
        "annual_vol_pct": performance["annual_vol_pct"],
        "sharpe_ratio": performance["sharpe"],
        "max_drawdown_pct": performance["max_drawdown_pct"],
        "avg_gross_exposure": float(gross.mean()),
        "max_gross_exposure": float(gross.max()),
        "pct_time_invested": float((gross > 1e-9).mean() * 100),
        "fee_drag_pct": float(costs.sum() * 100),
        "funding_drag_pct": float(funding.sum() * 100),
        "bars": int(len(equity)),
    }


def run_perp_momentum_backtest(
    prices: Dict[str, pd.DataFrame],
    funding: Dict[str, pd.Series],
    config: PerpBacktestConfig,
    universe_mask: Optional[pd.DataFrame] = None,
) -> PerpBacktestResult:
    """Run a causal close-to-close long-only perp Momentum portfolio backtest."""
    config.validate()
    if not prices:
        raise ValueError("prices must not be empty")

    closes = pd.concat(
        {symbol: frame["close"].rename(symbol) for symbol, frame in prices.items()}, axis=1
    ).sort_index()
    closes = closes.ffill().dropna(how="all")
    lookback = max(config.roc_period, config.vol_lookback, config.trend_window)
    if len(closes) < lookback + 2:
        raise ValueError("Not enough price history for the configured lookbacks")

    bars_per_year = _bars_per_year(closes.index)
    weights = build_weights(closes, config, bars_per_year, universe_mask)
    asset_returns = closes.pct_change().fillna(0.0)

    funding_frame = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for symbol in closes.columns:
        series = funding.get(symbol)
        if series is not None and not series.empty:
            funding_frame[symbol] = series.reindex(closes.index).fillna(0.0)

    weights_lag = weights.shift(1).fillna(0.0)
    gross_returns = (weights_lag * asset_returns).sum(axis=1)
    turnover_by_asset = weights.diff().abs().fillna(0.0)
    turnover = turnover_by_asset.sum(axis=1)
    cost_rate = config.fee_rate + config.slippage
    costs_by_asset = turnover_by_asset.shift(1).fillna(0.0) * cost_rate
    costs = costs_by_asset.sum(axis=1)
    funding_by_asset = weights_lag * funding_frame
    funding_cost = funding_by_asset.sum(axis=1)
    pnl_by_asset = weights_lag * asset_returns - costs_by_asset - funding_by_asset
    net_returns = gross_returns - costs - funding_cost
    equity = config.initial_capital * (1.0 + net_returns).cumprod()

    performance = performance_metrics(
        net_returns,
        periods_per_year=bars_per_year,
        risk_free_rate=0.0,
        equity=equity,
        starting_equity=config.initial_capital,
    )
    if not performance:
        raise ValueError("Not enough return observations to calculate performance metrics")
    years = performance["years"]
    buy_hold = (
        closes["BTCUSDT"].pct_change().fillna(0.0)
        if "BTCUSDT" in closes
        else pd.Series(0.0, index=closes.index)
    )
    metrics = {
        "total_return_pct": performance["total_return_pct"],
        "annual_return_pct": performance["cagr_pct"],
        "annual_vol_pct": performance["annual_vol_pct"],
        "sharpe_ratio": performance["sharpe"],
        "max_drawdown_pct": performance["max_drawdown_pct"],
        "calmar_ratio": performance["calmar"],
        "avg_gross_exposure": float(weights_lag.sum(axis=1).mean()),
        "max_gross_exposure": float(weights_lag.sum(axis=1).max()),
        "pct_time_invested": float((weights_lag.sum(axis=1) > 1e-9).mean() * 100),
        "turnover_annual": float(turnover.sum() / years),
        "fee_drag_pct": float(costs.sum() * 100),
        "funding_drag_pct": float(funding_cost.sum() * 100),
        "position_changes": int((weights.diff().abs().sum(axis=1) > 1e-9).sum()),
        "buy_hold_btc_pct": float((1.0 + buy_hold).prod() - 1.0) * 100,
        "bars": int(len(closes)),
        "years": float(years),
    }
    per_year = equity.resample("YE").last().pct_change()
    if not per_year.empty:
        first_year = equity.loc[: per_year.index[0]]
        if len(first_year):
            per_year.iloc[0] = first_year.iloc[-1] / config.initial_capital - 1.0

    return PerpBacktestResult(
        equity=equity,
        returns=net_returns,
        gross_returns=gross_returns,
        costs=costs,
        funding_cost=funding_cost,
        turnover=turnover,
        weights=weights,
        closes=closes,
        asset_returns=asset_returns,
        funding_rates=funding_frame,
        costs_by_asset=costs_by_asset,
        funding_by_asset=funding_by_asset,
        pnl_by_asset=pnl_by_asset,
        metrics=metrics,
        per_year=per_year,
        config=config,
    )
