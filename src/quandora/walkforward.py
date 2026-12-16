"""Walk-forward combination of the P baseline with crowding increments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd

from .backtest import rank_ic


@dataclass(frozen=True)
class WalkForwardConfig:
    """Chronological block walk-forward schedule and lambda grid."""

    train_months: int = 12
    test_months: int = 6
    step_months: int = 6
    first_test_start: str = "2022-01-01"
    forward_horizon: int = 7
    lambdas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
    min_names: int = 10


@dataclass(frozen=True)
class WalkForwardFold:
    """One train/test block. Test end is exclusive."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    partial_test: bool = False

    def to_dict(self) -> Dict[str, str | int | bool]:
        return {
            "fold": self.fold,
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "test_start": self.test_start.isoformat(),
            "test_end": self.test_end.isoformat(),
            "partial_test": self.partial_test,
        }


def make_walk_forward_folds(
    index: pd.DatetimeIndex, config: WalkForwardConfig | None = None
) -> list[WalkForwardFold]:
    """Build 12m-train / 6m-test blocks from ``first_test_start``."""
    config = config or WalkForwardConfig()
    if len(index) == 0:
        return []
    index = pd.DatetimeIndex(index)
    data_start = index.min()
    data_end = index.max()
    data_end_exclusive = data_end + pd.Timedelta(days=1)
    cur = pd.Timestamp(config.first_test_start)
    if cur.tzinfo is None:
        cur = cur.tz_localize("UTC")
    else:
        cur = cur.tz_convert("UTC")
    folds: list[WalkForwardFold] = []
    while cur <= data_end:
        test_start = cur
        nominal_end = cur + pd.DateOffset(months=config.test_months)
        test_end = min(nominal_end, data_end_exclusive)
        if test_end <= test_start:
            break
        train_start = cur - pd.DateOffset(months=config.train_months)
        partial = nominal_end > data_end_exclusive
        folds.append(
            WalkForwardFold(
                fold=len(folds),
                train_start=train_start,
                train_end=cur,
                test_start=test_start,
                test_end=test_end,
                partial_test=partial,
            )
        )
        if partial:
            break
        cur = cur + pd.DateOffset(months=config.step_months)
    return folds


def cross_sectional_rank_pct(signal: pd.DataFrame, eligibility: pd.DataFrame) -> pd.DataFrame:
    """Within-day percentile rank among eligible names."""
    masked = signal.where(eligibility & signal.notna())
    return masked.rank(axis=1, method="average", pct=True)


def composite_signal(
    rank_p: pd.DataFrame,
    rank_crowding: pd.DataFrame,
    lam: float,
) -> pd.DataFrame:
    """P rank minus lambda times crowding rank."""
    return rank_p - float(lam) * rank_crowding


def select_lambda(
    rank_p: pd.DataFrame,
    rank_crowding: pd.DataFrame,
    forward: pd.DataFrame,
    eligibility: pd.DataFrame,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    config: WalkForwardConfig,
) -> tuple[float, dict[float, float]]:
    """Choose lambda on the training window only.

    Training IC uses signal dates whose 7-day forward return is realized on
    or before the test start; returns after the boundary are not used.
    """
    cutoff = train_end - pd.Timedelta(days=config.forward_horizon)
    if cutoff < train_start:
        return 0.0, {}
    scores: dict[float, float] = {}
    for lam in config.lambdas:
        signal = composite_signal(rank_p, rank_crowding, lam)
        ic = rank_ic(signal, forward, eligibility, min_names=config.min_names)
        train_ic = ic.loc[train_start:cutoff].dropna()
        scores[float(lam)] = float(train_ic.mean()) if len(train_ic) else float("-inf")
    finite = {lam: score for lam, score in scores.items() if np.isfinite(score)}
    if not finite:
        return 0.0, scores
    best = max(finite, key=finite.get)
    return float(best), scores


def build_walk_forward_signal(
    rank_p: pd.DataFrame,
    rank_crowding: pd.DataFrame,
    forward: pd.DataFrame,
    eligibility: pd.DataFrame,
    folds: Sequence[WalkForwardFold],
    config: WalkForwardConfig,
) -> tuple[pd.DataFrame, list[dict]]:
    """Build a stitched signal using lambdas selected on each training window."""
    signal = pd.DataFrame(np.nan, index=rank_p.index, columns=rank_p.columns)
    selection_log: list[dict] = []
    for fold in folds:
        lam, scores = select_lambda(
            rank_p,
            rank_crowding,
            forward,
            eligibility,
            fold.train_start,
            fold.train_end,
            config,
        )
        test_mask = (rank_p.index >= fold.test_start) & (rank_p.index < fold.test_end)
        test_signal = composite_signal(rank_p, rank_crowding, lam)
        signal.loc[test_mask] = test_signal.loc[test_mask]
        selection_log.append(
            {
                "fold": fold.fold,
                "train_start": fold.train_start.isoformat(),
                "train_end": fold.train_end.isoformat(),
                "test_start": fold.test_start.isoformat(),
                "test_end": fold.test_end.isoformat(),
                "selected_lambda": lam,
                "train_ic_scores": scores,
                "partial_test": fold.partial_test,
            }
        )
    return signal, selection_log
