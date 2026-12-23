"""Next-ranked p_top30 substitutes for symbols missing from OKX demo.

OKX demo publishes a smaller SWAP universe than live (for example APT/FET/
WLD are absent).  For the ``p_top30`` sleeve only, the strategy has a clear
same-side ranking (top/bottom 20 percent of the top-30 ADV universe).  This
module fills missing p_top30 slots from the next-ranked, OKX-tradable names
on the same side, preserving the original sleeve weight and turnover slot.

Other sleeves (for example triple_reversion_flow) do not have a simple slot
ranking and are left to the regular ``unavailable_in_demo`` cash treatment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from factor_live.okx_demo import okx_swap_inst_id
from factor_live.targets import DEFAULT_P_WEIGHTS

P_TOP30_PANEL_DIR = DEFAULT_P_WEIGHTS.parent


def _utc_date(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC").normalize()


def _load_p_top30_weights(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index, utc=True)
    return frame


def p_top30_held_row(
    decision_date: Any, weights_path: Path = DEFAULT_P_WEIGHTS
) -> tuple[pd.Series, pd.Timestamp]:
    """Return the held p_top30 bucket and the date whose ranking formed it.

    ``p_top30_symbol_weights`` applies a three-day hold to the daily p_top30
    target matrix.  The relevant ranking is therefore the entry date of the
    current held bucket, not necessarily ``decision_date`` itself.
    """
    from quandora.backtest import apply_holding_period

    raw = _load_p_top30_weights(weights_path)
    stamp = _utc_date(decision_date)
    if raw.empty:
        raise ValueError("p_top30 weight matrix is empty")
    if stamp not in raw.index:
        raise ValueError(f"p_top30 weight matrix has no row for {stamp.date()}")
    held = apply_holding_period(raw, 3)
    loc = raw.index.get_loc(stamp)
    entry_date = raw.index[(loc // 3) * 3]
    return held.loc[stamp].astype(float), entry_date


def p_top30_ranked_universe(entry_date: Any, panel_dir: Path = P_TOP30_PANEL_DIR) -> pd.Series:
    """Return the p_top30 signal ranking for its top-30 ADV universe.

    The ranking is rebuilt exactly the way ``refresh_p_top30_factor.py``
    builds the p_top30 weights: rolling ADV membership, then the
    participation signal descending.  The result contains only the 30
    universe members valid on ``entry_date``.
    """
    from quandora.backtest import rolling_adv, select_universe

    close = pd.read_csv(panel_dir / "close_139.csv", index_col=0, parse_dates=True)
    participation = pd.read_csv(
        panel_dir / "p_participation_139.csv", index_col=0, parse_dates=True
    )
    quote_volume = pd.read_csv(panel_dir / "quote_volume_139.csv", index_col=0, parse_dates=True)
    adv = rolling_adv(quote_volume, 30, 20)
    membership = select_universe(adv, close, size=30, refresh_days=30, min_names=10)
    stamp = _utc_date(entry_date)
    if stamp not in participation.index:
        raise ValueError(f"p_top30 signal panel has no row for {stamp.date()}")
    signal = participation.loc[stamp]
    valid = membership.loc[stamp] & signal.notna() & close.loc[stamp].notna()
    return signal[valid].dropna().sort_values(ascending=False, kind="mergesort")


def choose_p_top30_substitutions(
    target_weights: Mapping[str, float] | pd.Series,
    *,
    missing_symbols: list[str],
    available_inst_ids: set[str],
    held_p_top30: pd.Series,
    ranked_universe: pd.Series,
    allocation: float,
    ranking_date: str,
) -> tuple[pd.Series, list[dict[str, Any]]]:
    """Move missing p_top30 weights to same-side next-ranked candidates.

    Only the p_top30 contribution of a missing symbol is moved.  If another
    sleeve also contributes to the same symbol, that remaining weight stays
    in the target and continues to show as unavailable on the OKX lane.
    """
    weights = pd.Series(dict(target_weights), dtype=float).fillna(0.0).copy()
    if allocation <= 0 or not missing_symbols:
        return weights, []

    selected = set(held_p_top30.index[held_p_top30.abs() > 1e-12])
    long_count = int((held_p_top30 > 1e-12).sum())
    short_count = int((held_p_top30 < -1e-12).sum())
    expected = set(ranked_universe.index[:long_count]) | set(ranked_universe.index[-short_count:])
    if selected != expected:
        raise ValueError(
            "p_top30 ranking does not reproduce the held bucket; refusing to substitute"
        )

    used = selected | set(missing_symbols)
    substitutions: list[dict[str, Any]] = []
    for symbol in missing_symbols:
        contribution = float(held_p_top30.get(symbol, 0.0)) * float(allocation)
        if abs(contribution) <= 1e-15:
            continue
        if contribution < 0:
            candidates = ranked_universe.index[::-1]
            side = "short"
        else:
            candidates = ranked_universe.index
            side = "long"
        substitute = None
        for candidate in candidates:
            if candidate in used:
                continue
            if okx_swap_inst_id(str(candidate)) not in available_inst_ids:
                continue
            substitute = str(candidate)
            break
        if substitute is None:
            continue
        weights[symbol] = float(weights.get(symbol, 0.0)) - contribution
        if abs(weights[symbol]) < 1e-15:
            weights[symbol] = 0.0
        weights[substitute] = float(weights.get(substitute, 0.0)) + contribution
        substitutions.append(
            {
                "missing_symbol": symbol,
                "missing_inst_id": okx_swap_inst_id(symbol),
                "substitute_symbol": substitute,
                "substitute_inst_id": okx_swap_inst_id(substitute),
                "side": side,
                "weight": contribution,
                "sleeve": "p_top30",
                "ranking_date": str(pd.Timestamp(ranking_date).date()),
                "rank": int(ranked_universe.index.get_loc(substitute)) + 1,
            }
        )
        used.add(substitute)
    return weights, substitutions


def apply_p_top30_substitutions(
    target_weights: Mapping[str, float] | pd.Series,
    *,
    available_inst_ids: set[str],
    decision_date: Any,
    sleeve_weights: Mapping[str, float],
    p_weights_path: Path = DEFAULT_P_WEIGHTS,
    panel_dir: Path = P_TOP30_PANEL_DIR,
) -> tuple[pd.Series, list[dict[str, Any]]]:
    """Apply the default OKX-demo p_top30 next-rank substitutions.

    Returns the adjusted final futures weights and an auditable substitution
    list.  Missing symbols outside p_top30 are intentionally untouched.
    """
    weights = pd.Series(dict(target_weights), dtype=float).fillna(0.0).copy()
    allocation = float(sleeve_weights.get("p_top30", 0.0) or 0.0)
    if allocation <= 0:
        return weights, []
    missing = [
        str(symbol)
        for symbol, weight in weights.items()
        if abs(float(weight)) > 1e-12 and okx_swap_inst_id(str(symbol)) not in available_inst_ids
    ]
    if not missing:
        return weights, []

    held, entry_date = p_top30_held_row(decision_date, p_weights_path)
    ranked = p_top30_ranked_universe(entry_date, panel_dir)
    new_weights, substitutions = choose_p_top30_substitutions(
        weights,
        missing_symbols=missing,
        available_inst_ids=available_inst_ids,
        held_p_top30=held,
        ranked_universe=ranked,
        allocation=allocation,
        ranking_date=str(entry_date.date()),
    )
    return new_weights, substitutions


__all__ = [
    "apply_p_top30_substitutions",
    "choose_p_top30_substitutions",
    "p_top30_held_row",
    "p_top30_ranked_universe",
]
