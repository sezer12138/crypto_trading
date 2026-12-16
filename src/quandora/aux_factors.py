"""Funding and open-interest crowding factors for the Quandora follow-up."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CrowdingConfig:
    """Rolling window for funding/OI z-scores."""

    window: int = 30
    min_periods: int = 30


def _zscore(frame: pd.DataFrame, config: CrowdingConfig) -> pd.DataFrame:
    mean = frame.rolling(config.window, min_periods=config.min_periods).mean()
    std = frame.rolling(config.window, min_periods=config.min_periods).std()
    return (frame - mean) / std.replace(0.0, np.nan)


def funding_crowding(funding: pd.DataFrame, config: CrowdingConfig | None = None) -> pd.DataFrame:
    """Signed funding crowding: high positive funding means crowded longs.

    The input is a daily funding-rate panel (one column per symbol). The result
    is ``tanh`` of a trailing 30-day z-score, bounded in [-1, 1].
    """
    config = config or CrowdingConfig()
    return np.tanh(_zscore(funding, config))


def oi_crowding(oi: pd.DataFrame, config: CrowdingConfig | None = None) -> pd.DataFrame:
    """Open-interest growth crowding: z-score of daily OI percentage change."""
    config = config or CrowdingConfig()
    change = oi.pct_change(fill_method=None)
    return np.tanh(_zscore(change, config))


def interaction_crowding(funding: pd.DataFrame, oi: pd.DataFrame) -> pd.DataFrame:
    """Funding x OI crowding: positive when both funding and OI are elevated."""
    return funding * oi
