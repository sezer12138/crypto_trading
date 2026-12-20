"""Pure target-weight to USD-M futures order planning.

The planner is intentionally exchange-free: it takes the already-netted symbol
targets from :mod:`factor_live.targets`, the account equity/marks/positions and
exchange quantity filters, then returns market-order intents.  Symbol-level
netting happens before this module; it must never submit per-sleeve orders.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping

import pandas as pd

from live.models import Instrument


@dataclass
class OrderIntent:
    symbol: str
    side: str
    quantity: float
    target_weight: float
    current_qty: float
    target_qty: float
    order_notional: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RebalancePlan:
    equity: float
    target_gross_before_cap: float
    target_gross: float
    target_net: float
    risk_scale: float = 1.0
    orders: list[OrderIntent] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    unallocated_weight_abs: float = 0.0
    estimated_turnover: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "equity": self.equity,
            "target_gross_before_cap": self.target_gross_before_cap,
            "target_gross": self.target_gross,
            "target_net": self.target_net,
            "risk_scale": self.risk_scale,
            "orders": [order.to_dict() for order in self.orders],
            "skipped": self.skipped,
            "unallocated_weight_abs": self.unallocated_weight_abs,
            "estimated_turnover": self.estimated_turnover,
            "n_orders": len(self.orders),
        }


def truncate_quantity(quantity: float, step_size: float) -> float:
    """Round a signed quantity toward zero to the exchange step size."""
    if not math.isfinite(quantity):
        raise ValueError(f"non-finite quantity: {quantity}")
    if step_size <= 0:
        return quantity
    units = math.floor(abs(quantity) / step_size + 1e-12)
    return math.copysign(units * step_size, quantity)


def plan_rebalance(
    target_weights: Mapping[str, float] | pd.Series,
    *,
    equity: float,
    marks: Mapping[str, float],
    instruments: Mapping[str, Instrument],
    current_positions: Mapping[str, float] | None = None,
    max_gross_leverage: float | None = None,
    min_notional: Mapping[str, float] | None = None,
) -> RebalancePlan:
    """Plan net delta market orders to reach symbol target weights.

    Every symbol appears at most once.  At target-formation time a symbol may
    have long exposure from one sleeve and short exposure from another; those
    are already summed in ``target_weights``.  A target that falls below the
    exchange minimum is skipped and left in cash; it is never silently moved
    to another symbol.
    """
    if not math.isfinite(equity) or equity <= 0:
        raise ValueError("equity must be positive")
    weights = pd.Series(dict(target_weights), dtype=float).fillna(0.0)
    gross = float(weights.abs().sum())
    gross_before = gross
    scale = 1.0
    if max_gross_leverage is not None and max_gross_leverage > 0 and gross > max_gross_leverage:
        scale = float(max_gross_leverage) / gross
        weights = weights * scale
        gross = float(weights.abs().sum())
    current = {str(k).upper(): float(v) for k, v in (current_positions or {}).items()}
    marks = {str(k).upper(): float(v) for k, v in marks.items()}
    instruments = {str(k).upper(): v for k, v in instruments.items()}
    min_override = {str(k).upper(): float(v) for k, v in (min_notional or {}).items()}
    union = sorted(set(weights.index).union(current))
    plan = RebalancePlan(
        equity=float(equity),
        target_gross_before_cap=gross_before,
        target_gross=float(gross),
        target_net=float(weights.sum()),
        risk_scale=scale,
    )
    for symbol in union:
        weight = float(weights.get(symbol, 0.0))
        current_qty = float(current.get(symbol, 0.0))
        if abs(weight) < 1e-12 and abs(current_qty) < 1e-12:
            continue
        price = float(marks.get(symbol, 0.0))
        if price <= 0:
            plan.skipped.append(
                {"symbol": symbol, "reason": "missing_mark_price", "target_weight": weight}
            )
            continue
        instrument = instruments.get(symbol)
        if instrument is None:
            plan.skipped.append(
                {"symbol": symbol, "reason": "missing_instrument", "target_weight": weight}
            )
            continue
        raw_qty = weight * equity / price
        target_qty = truncate_quantity(raw_qty, float(instrument.step_size))
        if abs(target_qty) < float(instrument.min_qty):
            target_qty = 0.0
        delta_qty = target_qty - current_qty
        if abs(delta_qty) < 1e-15:
            continue
        delta_qty = truncate_quantity(delta_qty, float(instrument.step_size))
        order_notional = abs(delta_qty) * price
        threshold = float(min_override.get(symbol, instrument.min_notional))
        if threshold > 0 and order_notional + 1e-9 < threshold:
            plan.skipped.append(
                {
                    "symbol": symbol,
                    "reason": "below_min_notional",
                    "order_notional": order_notional,
                    "min_notional": threshold,
                    "target_weight": weight,
                }
            )
            continue
        plan.orders.append(
            OrderIntent(
                symbol=symbol,
                side="BUY" if delta_qty > 0 else "SELL",
                quantity=abs(delta_qty),
                target_weight=weight,
                current_qty=current_qty,
                target_qty=target_qty,
                order_notional=order_notional,
            )
        )
        plan.estimated_turnover += order_notional / equity
    # Target exposure not funded after skipped orders.  This is the part left
    # in USDT rather than renormalised into another symbol.
    executed_target_gross = sum(
        abs(order.target_qty) * float(marks.get(order.symbol, 0.0)) for order in plan.orders
    )
    # Also include already-held target exposure that needs no order this cycle.
    # Simpler and more conservative diagnostic: report absolute skipped target weights.
    plan.unallocated_weight_abs = float(
        sum(abs(item.get("target_weight", 0.0)) for item in plan.skipped)
    )
    return plan
