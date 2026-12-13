"""Coin-and-interval-specific Momentum parameter profiles."""

from typing import Dict, Optional, Tuple, TypedDict

from strategies._base import TradingStrategy
from strategies.momentum import MomentumStrategy
from strategies.overlays import TrendFilterOverlay, VolatilityTargetOverlay


class MomentumProfile(TypedDict, total=False):
    """Six explicit Momentum parameters for one coin and candle interval."""

    buy_roc_period: int
    buy_momentum_period: int
    buy_threshold: float
    sell_roc_period: int
    sell_momentum_period: int
    sell_threshold: float


class MomentumOverlayProfile(TypedDict, total=False):
    """Optional regime-filter and volatility-target settings for Momentum."""

    trend_filter_window: int
    target_vol: float
    vol_lookback: int
    max_weight: float
    rebalance_band: float


MOMENTUM_PROFILES: Dict[Tuple[str, str], MomentumProfile] = {
    # Explicit experimental override from the expanded BTC/5m 1,800-day search.
    # It ranked first on training stability but failed the validation adoption guard.
    ("btc", "5m"): {
        "buy_roc_period": 4032,
        "buy_momentum_period": 12,
        "buy_threshold": 0.055,
        "sell_roc_period": 48,
        "sell_momentum_period": 864,
        "sell_threshold": 0.035,
    },
    # Previous BTC/1h defaults made explicit for interval-aware runtime resolution.
    ("btc", "1h"): {
        "buy_roc_period": 16,
        "buy_momentum_period": 12,
        "buy_threshold": 0.055,
        "sell_roc_period": 16,
        "sell_momentum_period": 12,
        "sell_threshold": 0.055,
    },
    # Plumbing-test profiles: short horizons, not validated for profitability.
    ("btc", "1m"): {
        "buy_roc_period": 16,
        "buy_momentum_period": 12,
        "buy_threshold": 0.003,
        "sell_roc_period": 16,
        "sell_momentum_period": 12,
        "sell_threshold": 0.003,
    },
    ("eth", "1m"): {
        "buy_roc_period": 16,
        "buy_momentum_period": 12,
        "buy_threshold": 0.003,
        "sell_roc_period": 16,
        "sell_momentum_period": 12,
        "sell_threshold": 0.003,
    },
    ("sol", "1m"): {
        "buy_roc_period": 16,
        "buy_momentum_period": 12,
        "buy_threshold": 0.003,
        "sell_roc_period": 16,
        "sell_momentum_period": 12,
        "sell_threshold": 0.003,
    },
}


# Selected on 5 years (2021-11 to 2026-11) of 1h data with a 4-year chronological
# train split (three folds) and a frozen final year. The 1500-hour regime filter plus
# a 30% annualized volatility target was positive on all three assets' last-year
# holdout. Five-year full-sample results: BTC +95.7% / Sharpe 0.71 / drawdown -15.4%,
# ETH +70.1% / 0.52 / -27.8%, SOL +108.5% / 0.83 / -15.2%, versus raw-signal drawdowns
# of -50% to -83%. BTC/1h still produces only ~21 round trips over five years, so this
# is a risk overlay with limited statistical power, not proven alpha.
MOMENTUM_OVERLAY_PROFILES: Dict[Tuple[str, str], MomentumOverlayProfile] = {
    ("btc", "1h"): {
        "trend_filter_window": 1500,
        "target_vol": 0.30,
        "vol_lookback": 720,
        "max_weight": 0.95,
        "rebalance_band": 0.10,
    },
    ("eth", "1h"): {
        "trend_filter_window": 1500,
        "target_vol": 0.30,
        "vol_lookback": 720,
        "max_weight": 0.95,
        "rebalance_band": 0.10,
    },
    ("sol", "1h"): {
        "trend_filter_window": 1500,
        "target_vol": 0.30,
        "vol_lookback": 720,
        "max_weight": 0.95,
        "rebalance_band": 0.10,
    },
    # Plumbing-test overlay: 120 one-minute bars = 2 hours.
    ("btc", "1m"): {
        "trend_filter_window": 120,
        "target_vol": 0.30,
        "vol_lookback": 120,
        "max_weight": 0.95,
        "rebalance_band": 0.10,
    },
    ("eth", "1m"): {
        "trend_filter_window": 120,
        "target_vol": 0.30,
        "vol_lookback": 120,
        "max_weight": 0.95,
        "rebalance_band": 0.10,
    },
    ("sol", "1m"): {
        "trend_filter_window": 120,
        "target_vol": 0.30,
        "vol_lookback": 120,
        "max_weight": 0.95,
        "rebalance_band": 0.10,
    },
}


def get_momentum_profile(coin: str, interval: str) -> MomentumProfile:
    """Return an independent copy of a matching Momentum profile or an empty mapping."""
    key = (coin.strip().lower(), interval.strip().lower())
    return MOMENTUM_PROFILES.get(key, {}).copy()


def get_momentum_overlay_profile(coin: str, interval: str) -> MomentumOverlayProfile:
    """Return an independent copy of a matching overlay profile or an empty mapping."""
    key = (coin.strip().lower(), interval.strip().lower())
    return MOMENTUM_OVERLAY_PROFILES.get(key, {}).copy()


def build_momentum_strategy(
    coin: str,
    interval: str,
    parameters: Optional[dict] = None,
    use_overlays: bool = True,
) -> TradingStrategy:
    """Build Momentum with optional trend-filter and volatility-target overlays."""
    base = {**get_momentum_profile(coin, interval), **(parameters or {})}
    strategy: TradingStrategy = MomentumStrategy(**base)
    overlay = get_momentum_overlay_profile(coin, interval)

    if not use_overlays or not overlay:
        return strategy
    window = int(overlay.get("trend_filter_window", 0))
    if window > 0:
        strategy = TrendFilterOverlay(strategy, window=window)
    target = float(overlay.get("target_vol", 0.0))
    if target > 0:
        strategy = VolatilityTargetOverlay(
            strategy,
            target_vol=target,
            lookback=int(overlay.get("vol_lookback", 720)),
            max_weight=float(overlay.get("max_weight", 0.95)),
            rebalance_band=float(overlay.get("rebalance_band", 0.10)),
        )
    return strategy
