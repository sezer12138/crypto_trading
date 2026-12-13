"""Trade-level PnL attribution for the perp Momentum research backtest."""

from typing import Any

import numpy as np
import pandas as pd


def extract_trades(result: Any, scale: float = 1.0) -> pd.DataFrame:
    """Split per-asset position episodes into trade records.

    A trade starts when an asset's target weight changes from zero/opposite sign and ends when
    the sign changes again. Size changes within the same sign are not new trades.
    """
    records = []
    weights = result.weights
    pnl_by_asset = result.pnl_by_asset
    for symbol in weights.columns:
        signs = np.sign(weights[symbol].fillna(0.0).to_numpy())
        current_sign = 0
        start = None
        accumulated = 0.0
        for i, timestamp in enumerate(weights.index):
            sign = signs[i]
            row_pnl = float(pnl_by_asset[symbol].iloc[i])
            if sign != current_sign:
                if current_sign != 0 and start is not None:
                    accumulated += row_pnl * scale
                    records.append(
                        {
                            "symbol": symbol,
                            "direction": "long" if current_sign > 0 else "short",
                            "entry": start,
                            "exit": timestamp,
                            "bars": i - weights.index.get_loc(start),
                            "pnl": accumulated,
                        }
                    )
                current_sign = sign
                start = timestamp if sign != 0 else None
                accumulated = 0.0
            elif current_sign != 0:
                accumulated += row_pnl * scale
        if current_sign != 0 and start is not None:
            records.append(
                {
                    "symbol": symbol,
                    "direction": "long" if current_sign > 0 else "short",
                    "entry": start,
                    "exit": weights.index[-1],
                    "bars": len(weights) - weights.index.get_loc(start),
                    "pnl": accumulated,
                }
            )
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    frame["pnl_usdt"] = frame["pnl"] * result.config.initial_capital
    frame["return_pct"] = frame["pnl"] * 100.0
    return frame.sort_values("entry").reset_index(drop=True)


def concentration_stats(trades: pd.DataFrame) -> dict:
    """Summarize how much of total PnL comes from the largest trades."""
    if trades.empty:
        return {
            "trades": 0,
            "total_pnl_usdt": 0.0,
            "top5_pnl_usdt": 0.0,
            "top10_pnl_usdt": 0.0,
            "top5_share_pct": 0.0,
            "top10_share_pct": 0.0,
            "positive_pnl_usdt": 0.0,
            "top5_positive_share_pct": 0.0,
            "win_rate_pct": 0.0,
        }
    total = float(trades["pnl_usdt"].sum())
    top5 = float(trades.nlargest(5, "pnl_usdt")["pnl_usdt"].sum())
    top10 = float(trades.nlargest(10, "pnl_usdt")["pnl_usdt"].sum())
    positive = float(trades.loc[trades["pnl_usdt"] > 0, "pnl_usdt"].sum())
    return {
        "trades": int(len(trades)),
        "total_pnl_usdt": total,
        "top5_pnl_usdt": top5,
        "top10_pnl_usdt": top10,
        "top5_share_pct": top5 / total * 100.0 if total != 0 else 0.0,
        "top10_share_pct": top10 / total * 100.0 if total != 0 else 0.0,
        "positive_pnl_usdt": positive,
        "top5_positive_share_pct": top5 / positive * 100.0 if positive > 0 else 0.0,
        "win_rate_pct": float((trades["pnl_usdt"] > 0).mean() * 100.0),
    }
