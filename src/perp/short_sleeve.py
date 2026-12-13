"""Independent short sleeve research with separate entry, stop, holding, and regime rules."""

from dataclasses import dataclass
import math
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ShortSleeveConfig:
    threshold: float = 0.035
    exit_threshold: float = 0.0
    stop_loss_pct: float = 0.05
    max_hold_bars: int = 42
    n_short: int = 3
    short_gross: float = 0.25
    fee_rate: float = 0.0005
    slippage: float = 0.0002
    use_regime: bool = True
    vol_min: float = 0.0
    vol_max: float = float("inf")
    btc_trend_window: int = 1500
    roc_period: int = 4
    momentum_period: int = 3
    trend_window: int = 375
    vol_lookback: int = 180


@dataclass
class ShortSleeveResult:
    equity: pd.Series
    returns: pd.Series
    trades: pd.DataFrame
    metrics: dict


def _bars_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return 0.0
    minutes = (index[1] - index[0]).total_seconds() / 60.0
    return 365.0 * 24.0 * 60.0 / minutes


def run_short_sleeve(
    prices: Dict[str, pd.DataFrame],
    funding: Dict[str, pd.Series],
    universe_mask: Optional[pd.DataFrame],
    config: ShortSleeveConfig,
    initial_capital: float = 10_000.0,
) -> ShortSleeveResult:
    """Event-driven short-only sleeve on 4h bars."""
    closes = pd.concat({s: f["close"] for s, f in prices.items()}, axis=1).sort_index().ffill()
    highs = pd.concat({s: f["high"] for s, f in prices.items()}, axis=1).reindex(closes.index)
    index = closes.index
    bars = _bars_per_year(index)
    btc = closes["BTCUSDT"] if "BTCUSDT" in closes else closes.mean(axis=1)
    btc_trend = btc.rolling(config.btc_trend_window).mean()
    regime = (btc < btc_trend) if config.use_regime else pd.Series(True, index=index)

    roc = closes.pct_change(config.roc_period)
    momentum = closes.pct_change(config.momentum_period)
    trend = closes.rolling(config.trend_window).mean()
    vol = closes.pct_change().rolling(config.vol_lookback).std()
    eligible = (roc < -config.threshold) & (momentum < 0) & (closes < trend)
    if config.vol_min > 0:
        eligible &= vol >= config.vol_min
    if np.isfinite(config.vol_max):
        eligible &= vol <= config.vol_max
    if universe_mask is not None:
        mask = (
            universe_mask.reindex(index, method="ffill")
            .reindex(columns=closes.columns)
            .fillna(False)
        )
        eligible &= mask
    eligible = eligible & regime.reindex(index).fillna(False).to_numpy()[:, None]

    funding_frame = pd.DataFrame(0.0, index=index, columns=closes.columns)
    for symbol in closes.columns:
        series = funding.get(symbol)
        if series is not None and not series.empty:
            funding_frame[symbol] = series.reindex(index).fillna(0.0)

    positions = {}
    equity = initial_capital
    equity_curve = []
    trade_rows = []
    returns = []

    for i in range(config.vol_lookback + config.trend_window + 2, len(index)):
        timestamp = index[i]
        # Mark existing shorts from previous close to current close.
        bar_return = 0.0
        for symbol, pos in list(positions.items()):
            prev_close = closes[symbol].iloc[i - 1]
            close = closes[symbol].iloc[i]
            if prev_close > 0 and np.isfinite(prev_close) and np.isfinite(close):
                short_return = (prev_close - close) / prev_close
                bar_return += pos["weight"] * short_return
                pos["pnl"] += pos["weight"] * short_return
            rate = float(funding_frame[symbol].iloc[i])
            bar_return += pos["weight"] * rate
            pos["pnl"] += pos["weight"] * rate

        # Exit on stop, max holding, or signal reversal.
        for symbol, pos in list(positions.items()):
            close = float(closes[symbol].iloc[i])
            hit_stop = config.stop_loss_pct > 0 and close >= pos["entry_price"] * (
                1.0 + config.stop_loss_pct
            )
            held = i - pos["index"]
            reversed_signal = bool(roc[symbol].iloc[i] > -config.exit_threshold)
            too_long = config.max_hold_bars > 0 and held >= config.max_hold_bars
            if hit_stop or reversed_signal or too_long:
                exit_cost = pos["weight"] * (config.fee_rate + config.slippage)
                bar_return -= exit_cost
                pos["pnl"] -= exit_cost
                trade_rows.append(
                    {
                        "symbol": symbol,
                        "entry": index[pos["index"]],
                        "exit": timestamp,
                        "bars": held,
                        "entry_price": pos["entry_price"],
                        "exit_price": close,
                        "pnl": pos["pnl"],
                        "reason": "stop" if hit_stop else ("time" if too_long else "signal"),
                    }
                )
                del positions[symbol]

        # New entries after exits.
        candidates = eligible.iloc[i]
        candidates = candidates[candidates].index
        if len(positions) < config.n_short and len(candidates):
            ranked = roc.loc[timestamp, candidates] / vol.loc[timestamp, candidates].replace(
                0.0, np.nan
            )
            ranked = ranked.dropna().sort_values()
            for symbol in ranked.index:
                if len(positions) >= config.n_short:
                    break
                if symbol in positions:
                    continue
                weight = config.short_gross / config.n_short
                entry_cost = weight * (config.fee_rate + config.slippage)
                bar_return -= entry_cost
                positions[symbol] = {
                    "index": i,
                    "entry_price": float(closes[symbol].iloc[i]),
                    "weight": weight,
                    "pnl": -entry_cost,
                }

        equity *= 1.0 + bar_return
        equity_curve.append(equity)
        returns.append(bar_return)

    equity_series = pd.Series(
        equity_curve, index=index[config.vol_lookback + config.trend_window + 2 :]
    )
    return_series = pd.Series(returns, index=equity_series.index)
    trades = pd.DataFrame(trade_rows)
    years = max(len(return_series) / bars, 1e-9) if bars else 1e-9
    total = equity_series.iloc[-1] / initial_capital - 1.0 if len(equity_series) else 0.0
    cagr = (1.0 + total) ** (1.0 / years) - 1.0 if total > -1 else -1.0
    vol_annual = return_series.std() * math.sqrt(bars) if len(return_series) > 1 else 0.0
    sharpe = (
        return_series.mean() / return_series.std() * math.sqrt(bars)
        if len(return_series) > 1 and return_series.std() > 0
        else 0.0
    )
    drawdown = (equity_series / equity_series.cummax() - 1.0).min() if len(equity_series) else 0.0
    wins = trades[trades["pnl"] > 0] if not trades.empty else trades
    losses = trades[trades["pnl"] < 0] if not trades.empty else trades
    gross_win = wins["pnl"].sum() if len(wins) else 0.0
    gross_loss = losses["pnl"].sum() if len(losses) else 0.0
    metrics = {
        "total_return_pct": total * 100.0,
        "annual_return_pct": cagr * 100.0,
        "annual_vol_pct": vol_annual * 100.0,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": drawdown * 100.0,
        "trades": len(trades),
        "win_rate_pct": (trades["pnl"] > 0).mean() * 100.0 if len(trades) else 0.0,
        "profit_factor": gross_win / abs(gross_loss) if gross_loss < 0 else float("inf"),
        "avg_hold_bars": trades["bars"].mean() if len(trades) else 0.0,
        "final_equity": equity_series.iloc[-1] if len(equity_series) else initial_capital,
    }
    return ShortSleeveResult(equity_series, return_series, trades, metrics)
