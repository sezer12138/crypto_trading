"""OKX demo account parsing and rebalance planning for the 13-factor executor.

These helpers translate OKX v5 demo payloads into the exchange-free planner in
:mod:`factor_live.orders`.  SWAP quantities stay in contracts.  The planner's
per-unit "mark" for a SWAP is therefore its USD notional per contract
(``markPx * ctVal``), which keeps target-weight math in USD.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import pandas as pd

from factor_live.orders import RebalancePlan, plan_rebalance
from live.models import Instrument


def _number(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def okx_swap_inst_id(symbol: str) -> str:
    """Map a Binance-style USDⓈ-M symbol to its OKX USDT SWAP instrument."""
    text = str(symbol).strip().upper()
    if text.endswith("-USDT-SWAP"):
        return text
    if text.endswith("USDT") and len(text) > 4:
        return f"{text[:-4]}-USDT-SWAP"
    raise ValueError(f"cannot map symbol to an OKX USDT SWAP instrument: {symbol!r}")


def okx_spot_inst_id(symbol: str) -> str:
    """Map a Binance-style spot symbol to its OKX spot instrument."""
    text = str(symbol).strip().upper()
    if text.endswith("-USDT"):
        return text
    if text.endswith("USDT") and len(text) > 4:
        return f"{text[:-4]}-USDT"
    raise ValueError(f"cannot map symbol to an OKX spot instrument: {symbol!r}")


def normalize_balance(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return normalized account equity fields and per-currency balances."""
    details: dict[str, dict[str, float]] = {}
    for item in row.get("details") or []:
        if not isinstance(item, Mapping):
            continue
        ccy = str(item.get("ccy") or "")
        if not ccy:
            continue
        cash = _number(item.get("cashBal"))
        details[ccy] = {
            "equity": _number(item.get("eq")),
            "cash_balance": cash,
            "available_balance": _number(item.get("availBal"), cash),
            "available_equity": _number(item.get("availEq")),
            "frozen_balance": _number(item.get("frozenBal")),
        }
    return {
        "total_equity_usd": _number(row.get("totalEq")),
        "adjusted_equity_usd": _number(row.get("adjEq")),
        "initial_margin_usd": _number(row.get("imr")),
        "maintenance_margin_usd": _number(row.get("mmr")),
        "unrealized_pnl": _number(row.get("upl")),
        "details": details,
    }


def available_balance(account: Mapping[str, Any], ccy: str) -> float:
    """Return the available balance for one currency from a normalized account."""
    detail = (account.get("details") or {}).get(ccy.upper()) or {}
    return float(detail.get("available_balance", 0.0))


def net_swap_positions(rows: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Return signed SWAP position sizes in contracts, keyed by ``instId``.

    Only OKX net mode (``posMode=net_mode``) is supported.  In that mode
    ``pos`` is already signed: positive is long, negative is short.
    """
    positions: dict[str, float] = {}
    for row in rows:
        inst_id = str(row.get("instId") or "")
        if not inst_id:
            continue
        pos_side = str(row.get("posSide") or "net").lower()
        if pos_side != "net":
            raise ValueError(
                "OKX demo account is not in net mode: got posSide="
                f"{pos_side!r} for {inst_id}; switch position mode to net (买卖模式) first"
            )
        quantity = _number(row.get("pos"))
        if quantity:
            positions[inst_id] = positions.get(inst_id, 0.0) + quantity
    return positions


def build_swap_instruments(
    raw_instruments: Mapping[str, Mapping[str, Any]], inst_ids: Iterable[str]
) -> dict[str, Instrument]:
    """Build contract-based planner filters for OKX USDT-margined SWAPs."""
    instruments: dict[str, Instrument] = {}
    for inst_id in inst_ids:
        raw = raw_instruments.get(inst_id)
        if raw is None:
            raise ValueError(f"missing OKX SWAP instrument definition for {inst_id}")
        if str(raw.get("state")) != "live":
            raise ValueError(f"OKX SWAP instrument is not live: {inst_id}")
        if str(raw.get("ctType")) != "linear" or str(raw.get("settleCcy")) != "USDT":
            raise ValueError(f"only linear USDT-settled SWAPs are supported: {inst_id}")
        ct_val = _number(raw.get("ctVal"))
        lot_size = _number(raw.get("lotSz"))
        min_size = _number(raw.get("minSz"))
        if ct_val <= 0 or lot_size <= 0 or min_size <= 0:
            raise ValueError(f"invalid OKX SWAP contract filters for {inst_id}")
        instruments[inst_id] = Instrument(
            symbol=inst_id,
            base=str(raw.get("ctValCcy") or ""),
            quote=str(raw.get("settleCcy") or "USDT"),
            step_size=lot_size,
            min_qty=min_size,
            min_notional=0.0,
            price_tick=_number(raw.get("tickSz")),
        )
    return instruments


def build_spot_instruments(
    raw_instruments: Mapping[str, Mapping[str, Any]], inst_ids: Iterable[str]
) -> dict[str, Instrument]:
    """Build base-currency planner filters for OKX spot instruments."""
    instruments: dict[str, Instrument] = {}
    for inst_id in inst_ids:
        raw = raw_instruments.get(inst_id)
        if raw is None:
            raise ValueError(f"missing OKX spot instrument definition for {inst_id}")
        if str(raw.get("state")) != "live":
            raise ValueError(f"OKX spot instrument is not live: {inst_id}")
        lot_size = _number(raw.get("lotSz"))
        min_size = _number(raw.get("minSz"))
        if lot_size <= 0 or min_size <= 0:
            raise ValueError(f"invalid OKX spot filters for {inst_id}")
        instruments[inst_id] = Instrument(
            symbol=inst_id,
            base=str(raw.get("baseCcy") or ""),
            quote=str(raw.get("quoteCcy") or "USDT"),
            step_size=lot_size,
            min_qty=min_size,
            min_notional=0.0,
            price_tick=_number(raw.get("tickSz")),
        )
    return instruments


def plan_swap_rebalance(
    target_weights: Mapping[str, float] | pd.Series,
    *,
    equity: float,
    marks: Mapping[str, float],
    raw_instruments: Mapping[str, Mapping[str, Any]],
    current_positions: Mapping[str, float],
    max_gross_leverage: float | None = None,
) -> tuple[RebalancePlan, dict[str, Instrument]]:
    """Plan contract orders on OKX USDT SWAPs from Binance-style weights.

    Returns the shared :class:`RebalancePlan` plus the contract-based
    instruments used for execution (``step_size`` is ``lotSz`` contracts).
    """
    mapped: dict[str, float] = {}
    weights = pd.Series(dict(target_weights), dtype=float).fillna(0.0)
    for symbol, weight in weights.items():
        if abs(float(weight)) <= 1e-15:
            continue
        inst_id = okx_swap_inst_id(symbol)
        mapped[inst_id] = mapped.get(inst_id, 0.0) + float(weight)
    inst_ids = sorted(set(mapped) | set(current_positions))
    # OKX demo trading publishes a smaller instrument universe than live.
    # Skip unavailable target symbols (leave their weight in cash) instead of
    # failing the whole rebalance, but never ignore an existing position.
    missing = [inst_id for inst_id in inst_ids if inst_id not in raw_instruments]
    held_missing = [
        inst_id for inst_id in missing if abs(float(current_positions.get(inst_id, 0.0))) > 0.0
    ]
    if held_missing:
        raise ValueError(
            "OKX demo has no SWAP definition for held positions: " + ", ".join(held_missing)
        )
    instruments = build_swap_instruments(
        raw_instruments, [inst_id for inst_id in inst_ids if inst_id not in missing]
    )
    contract_notional: dict[str, float] = {}
    min_notional: dict[str, float] = {}
    for inst_id in inst_ids:
        if inst_id not in instruments:
            continue
        contract_value = _number(raw_instruments[inst_id].get("ctVal"))
        per_contract = _number(marks.get(inst_id)) * contract_value
        contract_notional[inst_id] = per_contract
        # The planner compares order notional against this USD threshold, so
        # the exchange's minSz (contracts) is enforced on the delta order too.
        min_notional[inst_id] = instruments[inst_id].min_qty * per_contract
    plan = plan_rebalance(
        pd.Series(mapped, dtype=float),
        equity=equity,
        marks=contract_notional,
        instruments=instruments,
        current_positions=current_positions,
        max_gross_leverage=max_gross_leverage,
        min_notional=min_notional,
    )
    for item in plan.skipped:
        if item.get("symbol") in set(missing):
            item["reason"] = "unavailable_in_demo"
    return plan, instruments


def plan_spot_rebalance(
    target_weights: Mapping[str, float] | pd.Series,
    *,
    equity: float,
    marks: Mapping[str, float],
    raw_instruments: Mapping[str, Mapping[str, Any]],
    current_positions: Mapping[str, float],
) -> tuple[RebalancePlan, dict[str, Instrument]]:
    """Plan base-currency spot orders for the carry leg (no leverage cap)."""
    mapped: dict[str, float] = {}
    weights = pd.Series(dict(target_weights), dtype=float).fillna(0.0)
    for symbol, weight in weights.items():
        if abs(float(weight)) <= 1e-15:
            continue
        inst_id = okx_spot_inst_id(symbol)
        mapped[inst_id] = mapped.get(inst_id, 0.0) + float(weight)
    inst_ids = sorted(set(mapped) | set(current_positions))
    missing = [inst_id for inst_id in inst_ids if inst_id not in raw_instruments]
    held_missing = [
        inst_id for inst_id in missing if abs(float(current_positions.get(inst_id, 0.0))) > 0.0
    ]
    if held_missing:
        raise ValueError(
            "OKX demo has no spot definition for held balances: " + ", ".join(held_missing)
        )
    instruments = build_spot_instruments(
        raw_instruments, [inst_id for inst_id in inst_ids if inst_id not in missing]
    )
    plan = plan_rebalance(
        pd.Series(mapped, dtype=float),
        equity=equity,
        marks={inst_id: _number(marks.get(inst_id)) for inst_id in inst_ids},
        instruments=instruments,
        current_positions=current_positions,
    )
    for item in plan.skipped:
        if item.get("symbol") in set(missing):
            item["reason"] = "unavailable_in_demo"
    return plan, instruments


__all__ = [
    "available_balance",
    "build_spot_instruments",
    "build_swap_instruments",
    "net_swap_positions",
    "normalize_balance",
    "okx_spot_inst_id",
    "okx_swap_inst_id",
    "plan_spot_rebalance",
    "plan_swap_rebalance",
]
