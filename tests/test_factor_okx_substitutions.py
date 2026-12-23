"""Tests for the default OKX-demo p_top30 next-rank substitutions."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from factor_live.okx_substitutions import choose_p_top30_substitutions  # noqa: E402

NAMES = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "FFFUSDT"]
AVAILABLE = {f"{name[:-4]}-USDT-SWAP" for name in NAMES} - {"EEE-USDT-SWAP"}


def _ranked() -> pd.Series:
    return pd.Series([0.1, 0.09, 0.08, 0.07, 0.06, 0.05], index=NAMES)


def _held() -> pd.Series:
    return pd.Series({"AAAUSDT": 0.25, "BBBUSDT": 0.25, "EEEUSDT": -0.25, "FFFUSDT": -0.25})


def _target() -> pd.Series:
    return pd.Series({"AAAUSDT": 0.05, "BBBUSDT": 0.05, "EEEUSDT": -0.05, "FFFUSDT": -0.05})


def test_short_slot_moves_to_next_lower_ranked_tradable_name() -> None:
    weights, substitutions = choose_p_top30_substitutions(
        _target(),
        missing_symbols=["EEEUSDT"],
        available_inst_ids=AVAILABLE,
        held_p_top30=_held(),
        ranked_universe=_ranked(),
        allocation=0.2,
        ranking_date="2026-12-20",
    )
    assert weights["EEEUSDT"] == 0.0
    assert weights["DDDUSDT"] == pytest.approx(-0.05)
    assert len(substitutions) == 1
    item = substitutions[0]
    assert item["missing_symbol"] == "EEEUSDT"
    assert item["substitute_symbol"] == "DDDUSDT"
    assert item["side"] == "short"
    assert item["weight"] == pytest.approx(-0.05)
    assert item["sleeve"] == "p_top30"
    assert item["rank"] == 4
    assert item["ranking_date"] == "2026-12-20"


def test_long_slot_moves_to_next_higher_ranked_tradable_name() -> None:
    target = pd.Series({"AAAUSDT": 0.05, "BBBUSDT": 0.05, "EEEUSDT": -0.05, "FFFUSDT": -0.05})
    available = AVAILABLE | {"EEE-USDT-SWAP"} | {"AAA-USDT-SWAP"}
    available = available - {"AAA-USDT-SWAP"}
    weights, substitutions = choose_p_top30_substitutions(
        target,
        missing_symbols=["AAAUSDT"],
        available_inst_ids=available,
        held_p_top30=_held(),
        ranked_universe=_ranked(),
        allocation=0.2,
        ranking_date="2026-12-20",
    )
    assert weights["AAAUSDT"] == 0.0
    assert weights["CCCUSDT"] == pytest.approx(0.05)
    assert substitutions[0]["side"] == "long"
    assert substitutions[0]["substitute_symbol"] == "CCCUSDT"


def test_multiple_missing_slots_are_filled_in_order_without_reusing_names() -> None:
    weights, substitutions = choose_p_top30_substitutions(
        pd.Series({"AAAUSDT": 0.05, "BBBUSDT": 0.05, "EEEUSDT": -0.05, "FFFUSDT": -0.05}),
        missing_symbols=["EEEUSDT", "FFFUSDT"],
        available_inst_ids=AVAILABLE - {"FFF-USDT-SWAP"},
        held_p_top30=_held(),
        ranked_universe=_ranked(),
        allocation=0.2,
        ranking_date="2026-12-20",
    )
    by_missing = {item["missing_symbol"]: item for item in substitutions}
    assert by_missing["EEEUSDT"]["substitute_symbol"] == "DDDUSDT"
    assert by_missing["FFFUSDT"]["substitute_symbol"] == "CCCUSDT"
    assert weights["DDDUSDT"] == pytest.approx(-0.05)
    assert weights["CCCUSDT"] == pytest.approx(-0.05)
    assert weights["EEEUSDT"] == 0.0


def test_only_the_p_top30_contribution_is_moved() -> None:
    weights, substitutions = choose_p_top30_substitutions(
        pd.Series({"AAAUSDT": 0.05, "BBBUSDT": 0.05, "EEEUSDT": -0.08, "FFFUSDT": -0.05}),
        missing_symbols=["EEEUSDT"],
        available_inst_ids=AVAILABLE,
        held_p_top30=_held(),
        ranked_universe=_ranked(),
        allocation=0.2,
        ranking_date="2026-12-20",
    )
    # EEE still carries -0.03 from a non-p_top30 sleeve: that part stays unavailable.
    assert weights["EEEUSDT"] == pytest.approx(-0.03)
    assert weights["DDDUSDT"] == pytest.approx(-0.05)
    assert substitutions[0]["weight"] == pytest.approx(-0.05)


def test_ranking_must_reproduce_the_held_bucket() -> None:
    bad = _ranked().iloc[[2, 1, 4, 5, 3, 0]]  # top2/bottom2 no longer match the held bucket
    with pytest.raises(ValueError, match="does not reproduce"):
        choose_p_top30_substitutions(
            _target(),
            missing_symbols=["EEEUSDT"],
            available_inst_ids=AVAILABLE,
            held_p_top30=_held(),
            ranked_universe=bad,
            allocation=0.2,
            ranking_date="2026-12-20",
        )


def test_missing_symbol_without_p_top30_contribution_is_left_untouched() -> None:
    weights, substitutions = choose_p_top30_substitutions(
        _target(),
        missing_symbols=["CCCUSDT"],
        available_inst_ids=AVAILABLE - {"CCC-USDT-SWAP"},
        held_p_top30=_held(),
        ranked_universe=_ranked(),
        allocation=0.2,
        ranking_date="2026-12-20",
    )
    assert substitutions == []
    assert weights.equals(_target())
