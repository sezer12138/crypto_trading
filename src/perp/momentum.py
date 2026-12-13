"""Multi-asset long/short Momentum research backtest for perpetual futures."""

from dataclasses import dataclass
import math
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PerpBacktestConfig:
    """Configuration for the long/short perpetual Momentum study."""

    initial_capital: float = 10_000.0
    fee_rate: float = 0.0005
    slippage: float = 0.0002
    gross_leverage: float = 1.0
    target_vol: float = 0.30
    max_asset_weight: float = 0.35
    roc_period: int = 4
    momentum_period: int = 3
    threshold: float = 0.055
    trend_window: int = 375
    vol_lookback: int = 180
    mode: str = "ts"  # "ts" time-series long/short, "xs" cross-sectional
    n_long: int = 3
    n_short: int = 3
    hold_until_opposite: bool = True
    portfolio_target_vol: float = 0.0
    rebalance_every: int = 1
    allow_short: bool = True

    def validate(self) -> None:
        if self.mode not in {"ts", "xs"}:
            raise ValueError("mode must be ts or xs")
        if self.gross_leverage <= 0:
            raise ValueError("gross_leverage must be positive")
        if self.fee_rate < 0 or self.slippage < 0:
            raise ValueError("fees and slippage must be non-negative")
        if self.roc_period < 1 or self.momentum_period < 1:
            raise ValueError("momentum periods must be positive")
        if self.n_long < 1 or self.n_short < 1:
            raise ValueError("n_long and n_short must be positive")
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
            "avg_net_exposure",
            "turnover_annual",
            "fee_drag_pct",
            "funding_drag_pct",
            "position_changes",
            "buy_hold_btc_pct",
        ]
        return "\n".join(f"{key}: {self.metrics.get(key, float('nan')):.4f}" for key in keys)


def _bars_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return 0.0
    minutes = (index[1] - index[0]).total_seconds() / 60.0
    return 365.0 * 24.0 * 60.0 / minutes


def _momentum_state(close: pd.Series, config: PerpBacktestConfig) -> tuple[pd.Series, pd.Series]:
    """Return target state (+1/-1/0) and ROC score for one asset."""
    roc = close.pct_change(config.roc_period)
    momentum = close.pct_change(config.momentum_period)
    sma = close.rolling(config.trend_window, min_periods=config.trend_window).mean()

    long_condition = (roc > config.threshold) & (momentum > 0)
    short_condition = (roc < -config.threshold) & (momentum < 0)
    if not config.allow_short:
        short_condition[:] = False
    if config.trend_window > 0:
        long_condition &= close > sma
        short_condition &= close < sma

    raw = pd.Series(np.nan, index=close.index, dtype=float)
    raw[long_condition] = 1.0
    raw[short_condition] = -1.0
    if config.hold_until_opposite and config.allow_short:
        state = raw.ffill().fillna(0.0)
    else:
        state = raw.fillna(0.0)
    return state, roc


def _volatility_weight(
    close: pd.Series, config: PerpBacktestConfig, bars_per_year: float
) -> pd.Series:
    returns = close.pct_change()
    realized = returns.rolling(config.vol_lookback, min_periods=config.vol_lookback).std()
    realized *= math.sqrt(bars_per_year)
    weight = config.target_vol / realized.replace(0.0, np.nan)
    return weight.clip(upper=config.max_asset_weight).fillna(0.0)


def _time_series_weights(
    closes: pd.DataFrame,
    config: PerpBacktestConfig,
    bars_per_year: float,
    universe_mask: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    raw = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for symbol in closes.columns:
        state, _ = _momentum_state(closes[symbol], config)
        raw[symbol] = state * _volatility_weight(closes[symbol], config, bars_per_year)
    if universe_mask is not None:
        raw = raw.where(universe_mask, 0.0)
    raw = raw.clip(-config.max_asset_weight, config.max_asset_weight)
    gross = raw.abs().sum(axis=1)
    scale = pd.Series(1.0, index=closes.index)
    scale[gross > config.gross_leverage] = (
        config.gross_leverage / gross[gross > config.gross_leverage]
    )
    return raw.mul(scale, axis=0).fillna(0.0)


def _cross_sectional_weights(
    closes: pd.DataFrame,
    config: PerpBacktestConfig,
    universe_mask: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    scores = pd.DataFrame(index=closes.index, columns=closes.columns, dtype=float)
    long_ok = pd.DataFrame(False, index=closes.index, columns=closes.columns)
    short_ok = pd.DataFrame(False, index=closes.index, columns=closes.columns)
    for symbol in closes.columns:
        close = closes[symbol]
        _, roc = _momentum_state(close, config)
        vol = close.pct_change().rolling(config.vol_lookback).std()
        trend = close.rolling(config.trend_window, min_periods=config.trend_window).mean()
        scores[symbol] = roc / vol.replace(0.0, np.nan)
        long_ok[symbol] = (roc > config.threshold) & (close > trend)
        short_ok[symbol] = (roc < -config.threshold) & (close < trend)
        if universe_mask is not None:
            long_ok[symbol] &= universe_mask[symbol]
            short_ok[symbol] &= universe_mask[symbol]
    weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    n_assets = len(closes.columns)
    n_long = min(config.n_long, n_assets // 2)
    n_short = min(config.n_short, n_assets // 2) if config.allow_short else 0
    if n_long == 0 or (config.allow_short and n_short == 0):
        return weights

    # Rank only eligible names. Filling ineligible names with -inf would let them occupy
    # the bottom ranks and silently prevent every short from being selected.
    long_scores = scores.where(long_ok)
    long_ranks = long_scores.rank(axis=1, ascending=False)
    long_mask = (long_ranks <= n_long) & long_ok
    unit = config.gross_leverage / (n_long + n_short)
    weights = long_mask.astype(float) * unit
    if n_short:
        short_scores = scores.where(short_ok)
        short_ranks = short_scores.rank(axis=1, ascending=True)
        short_mask = (short_ranks <= n_short) & short_ok
        weights = weights - short_mask.astype(float) * unit
    return weights.fillna(0.0)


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
    if config.mode == "ts":
        weights = _time_series_weights(closes, config, bars_per_year, universe_mask)
    else:
        weights = _cross_sectional_weights(closes, config, universe_mask)

    if config.rebalance_every > 1:
        mask = pd.Series(False, index=weights.index)
        mask.iloc[:: config.rebalance_every] = True
        weights = weights.where(mask, axis=0).ffill().fillna(0.0)

    if config.portfolio_target_vol > 0:
        asset_vol = closes.pct_change().rolling(config.vol_lookback).std()
        asset_vol *= math.sqrt(bars_per_year)
        proxy = (weights.abs() * asset_vol).sum(axis=1)
        scale = (config.portfolio_target_vol / proxy.replace(0.0, np.nan)).clip(upper=3.0)
        weights = weights.mul(scale.fillna(1.0), axis=0).fillna(0.0)

    # gross_leverage is a hard cap even when portfolio volatility targeting wants to scale up.
    gross = weights.abs().sum(axis=1)
    cap = (config.gross_leverage / gross.replace(0.0, np.nan)).clip(upper=1.0)
    return weights.mul(cap.fillna(1.0), axis=0).fillna(0.0)


def _max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min())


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
    rebased = equity / equity.iloc[0]
    total_return = rebased.iloc[-1] - 1.0
    years = max(len(equity) / bars_per_year, 1e-9) if bars_per_year else 1e-9
    annual_return = (1.0 + total_return) ** (1.0 / years) - 1.0
    annual_vol = returns.std() * math.sqrt(bars_per_year) if bars_per_year else 0.0
    sharpe = (
        returns.mean() / returns.std() * math.sqrt(bars_per_year)
        if returns.std() > 0 and bars_per_year
        else 0.0
    )
    drawdown = float((rebased / rebased.cummax() - 1.0).min())
    gross = weights.abs().sum(axis=1)
    return {
        "total_return_pct": float(total_return * 100),
        "annual_return_pct": float(annual_return * 100),
        "annual_vol_pct": float(annual_vol * 100),
        "sharpe_ratio": float(sharpe),
        "max_drawdown_pct": float(drawdown * 100),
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
    """Run a causal close-to-close long/short perp Momentum portfolio backtest."""
    config.validate()
    if not prices:
        raise ValueError("prices must not be empty")

    closes = pd.concat(
        {symbol: frame["close"].rename(symbol) for symbol, frame in prices.items()}, axis=1
    ).sort_index()
    closes = closes.ffill()
    closes = closes.dropna(how="all")
    closes = closes.loc[closes.index >= min(frame.index.min() for frame in prices.values())]
    if len(closes) < max(config.roc_period, config.momentum_period, config.vol_lookback) + 2:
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

    years = max(len(closes) / bars_per_year, 1e-9) if bars_per_year else 1e-9
    total_return = equity.iloc[-1] / config.initial_capital - 1.0
    annual_return = (1.0 + total_return) ** (1.0 / years) - 1.0
    annual_vol = net_returns.std() * math.sqrt(bars_per_year) if bars_per_year else 0.0
    sharpe = (
        net_returns.mean() / net_returns.std() * math.sqrt(bars_per_year)
        if net_returns.std() > 0 and bars_per_year
        else 0.0
    )
    drawdown = _max_drawdown(equity)
    calmar = annual_return / abs(drawdown) if drawdown < 0 else 0.0
    buy_hold = (
        closes["BTCUSDT"].pct_change().fillna(0.0)
        if "BTCUSDT" in closes
        else pd.Series(0.0, index=closes.index)
    )
    buy_hold_total = float((1.0 + buy_hold).prod() - 1.0)

    metrics = {
        "total_return_pct": float(total_return * 100),
        "annual_return_pct": float(annual_return * 100),
        "annual_vol_pct": float(annual_vol * 100),
        "sharpe_ratio": float(sharpe),
        "max_drawdown_pct": float(drawdown * 100),
        "calmar_ratio": float(calmar),
        "avg_gross_exposure": float(weights_lag.abs().sum(axis=1).mean()),
        "avg_net_exposure": float(weights_lag.sum(axis=1).mean()),
        "avg_long_exposure": float(weights_lag.clip(lower=0).sum(axis=1).mean()),
        "avg_short_exposure": float((-weights_lag.clip(upper=0)).sum(axis=1).mean()),
        "max_gross_exposure": float(weights_lag.abs().sum(axis=1).max()),
        "pct_time_invested": float((weights_lag.abs().sum(axis=1) > 1e-9).mean() * 100),
        "turnover_annual": float(turnover.sum() / years),
        "fee_drag_pct": float(costs.sum() * 100),
        "funding_drag_pct": float(funding_cost.sum() * 100),
        "position_changes": int((weights.diff().abs().sum(axis=1) > 1e-9).sum()),
        "buy_hold_btc_pct": buy_hold_total * 100,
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
