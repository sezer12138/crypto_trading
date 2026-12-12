"""Composable strategy overlays for regime filtering and risk-based sizing.

Overlays wrap an existing signal-based strategy without changing its entry or exit
logic. They are intentionally independent of the backtest engine so the same overlay
can be evaluated by the optimizer, the walk-forward harness, or a manual backtest.

Supported overlays:
    TrendFilterOverlay: suppress new long entries unless price is above a long MA.
    VolatilityTargetOverlay: size entries by a volatility target and trim exposure
        when realized volatility rises.

Both overlays prefer precomputed columns when present (``trend_<window>`` and
``vol_<lookback>``) so a walk-forward slice does not lose its indicator warmup.
"""

from typing import Optional

import numpy as np
import pandas as pd

from strategies._base import PortfolioState, TradeOrder, TradingStrategy
from strategies._helpers import forward_fill_position


def _infer_bars_per_year(index: pd.Index) -> float:
    """Infer annualization factor from a DatetimeIndex with a stable cadence."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
        return 365.0 * 24
    deltas = index.to_series().diff().dropna().dt.total_seconds()
    deltas = deltas[deltas > 0]
    if deltas.empty:
        return 365.0 * 24
    median = float(deltas.median())
    if median <= 0:
        return 365.0 * 24
    return 365.0 * 24 * 60 * 60 / median


class StrategyOverlay(TradingStrategy):
    """Base class that forwards signal generation to a wrapped strategy."""

    def __init__(self, strategy: TradingStrategy, name: Optional[str] = None):
        super().__init__(name or strategy.name)
        self.strategy = strategy

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Delegate indicator calculation to the wrapped strategy."""
        return self.strategy.calculate_indicators(df)

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Delegate signal generation to the wrapped strategy."""
        return self.strategy.generate_signals(df)


class TrendFilterOverlay(StrategyOverlay):
    """Only allow new long entries while price is above a long moving average.

    The filter never blocks exits: a position opened in an uptrend can always close
    on the wrapped strategy's sell signal or on an engine protective stop.

    Args:
        strategy: Wrapped signal-based strategy.
        window: Moving-average window in bars (e.g. 1500 or 2000 hours).
        column: Optional precomputed boolean regime column. Defaults to
            ``trend_<window>`` when that column exists.
    """

    def __init__(
        self,
        strategy: TradingStrategy,
        window: int = 2000,
        column: Optional[str] = None,
    ):
        if window < 2:
            raise ValueError("Trend filter window must be at least 2 bars")
        super().__init__(strategy, name=f"{strategy.name}+TrendFilter{window}")
        self.window = window
        self.column = column or f"trend_{window}"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mask buy signals that occur below the regime filter."""
        df = self.strategy.generate_signals(df.copy())
        if self.column in df.columns:
            regime = df[self.column].astype(bool)
        else:
            close = df["close"]
            regime = close > close.rolling(self.window).mean()

        df.loc[(df["signal"] == 1) & (~regime.fillna(False)), "signal"] = 0
        return forward_fill_position(df)


class VolatilityTargetOverlay(StrategyOverlay):
    """Size entries by a volatility target and trim exposure when volatility rises.

    Target weight is ``min(max_weight, target_vol / realized_vol)``. When realized
    volatility is unavailable (indicator warmup), the target weight is zero and no
    entry is opened. Trimming only fires when actual weight exceeds target weight by
    more than ``rebalance_band``, which avoids daily rebalancing churn.

    Args:
        strategy: Wrapped signal-based strategy.
        target_vol: Annualized volatility target (e.g. 0.20 for 20%).
        lookback: Rolling volatility lookback in bars.
        max_weight: Maximum equity fraction allocated to the position.
        rebalance_band: Absolute weight deviation required before trimming.
        bars_per_year: Optional annualization factor; inferred from the index when
            omitted.
        vol_column: Optional precomputed annualized volatility column. Defaults to
            ``vol_<lookback>`` when that column exists.
    """

    def __init__(
        self,
        strategy: TradingStrategy,
        target_vol: float = 0.20,
        lookback: int = 720,
        max_weight: float = 0.95,
        rebalance_band: float = 0.10,
        bars_per_year: Optional[float] = None,
        vol_column: Optional[str] = None,
    ):
        if target_vol <= 0:
            raise ValueError("Volatility target must be positive")
        if lookback < 2:
            raise ValueError("Volatility lookback must be at least 2 bars")
        if not 0 < max_weight <= 1:
            raise ValueError("Maximum weight must be in (0, 1]")
        if rebalance_band < 0:
            raise ValueError("Rebalance band cannot be negative")
        super().__init__(strategy, name=f"{strategy.name}+VolTarget{target_vol:.0%}")
        self.target_vol = target_vol
        self.lookback = lookback
        self.max_weight = max_weight
        self.rebalance_band = rebalance_band
        self.bars_per_year = bars_per_year
        self.vol_column = vol_column or f"vol_{lookback}"
        self._signals: Optional[np.ndarray] = None
        self._weights: Optional[np.ndarray] = None

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Store per-bar signals and target weights for order generation."""
        df = self.strategy.generate_signals(df.copy())
        if self.vol_column in df.columns:
            realized = df[self.vol_column].astype(float)
        else:
            bars_per_year = self.bars_per_year or _infer_bars_per_year(df.index)
            realized = df["close"].pct_change().rolling(self.lookback).std() * np.sqrt(
                bars_per_year
            )
        weights = (self.target_vol / realized.replace(0, np.nan)).clip(upper=self.max_weight)
        weights = weights.fillna(0.0).clip(lower=0.0)

        self._signals = df["signal"].to_numpy(dtype=int)
        self._weights = weights.to_numpy(dtype=float)
        return df

    def generate_order(
        self,
        bar: pd.Series,
        previous_bar: Optional[pd.Series],
        portfolio: PortfolioState,
        bar_index: int,
    ) -> Optional[TradeOrder]:
        """Create an entry, trim, or full-exit order from the cached target weight."""
        if self._signals is None or self._weights is None:
            return None
        if bar_index < 0 or bar_index >= len(self._signals):
            return None

        signal = int(self._signals[bar_index])
        weight = float(self._weights[bar_index])
        if not np.isfinite(weight):
            weight = 0.0
        close = float(bar["close"])
        if close <= 0:
            return None

        equity = portfolio.cash + portfolio.quantity * close
        if equity <= 0:
            return None
        current_value = portfolio.quantity * close
        current_weight = current_value / equity

        if signal == -1 and portfolio.quantity > 1e-12:
            return TradeOrder(-1)
        if signal == 1 and portfolio.quantity <= 1e-12:
            quantity = equity * weight / close
            if quantity * close <= equity * 0.01:
                return None
            return TradeOrder(1, quantity)
        if portfolio.quantity > 1e-12 and weight < current_weight - self.rebalance_band:
            target_value = equity * weight
            quantity = (current_value - target_value) / close
            if quantity * close > equity * 0.02:
                return TradeOrder(-1, quantity)
        return None
