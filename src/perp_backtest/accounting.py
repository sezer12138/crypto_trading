"""Pure margin and liquidation formulas for isolated linear perpetuals."""

from __future__ import annotations

import math


def isolated_maintenance_margin(
    quantity: float, mark_price: float, maintenance_margin_rate: float
) -> float:
    """Maintenance requirement for a signed position at ``mark_price``."""
    return abs(quantity) * mark_price * maintenance_margin_rate


def isolated_liquidation_price(
    quantity: float,
    entry_price: float,
    isolated_margin: float,
    maintenance_margin_rate: float,
) -> float:
    """Price at which isolated equity equals its maintenance requirement.

    Equity is ``isolated_margin + quantity * (price - entry_price)`` and the
    requirement is ``abs(quantity) * price * maintenance_margin_rate``.  The
    returned price does not include future closing fees or slippage; those are
    charged when the liquidation fill is recorded by the engine.

    A non-positive result for a long means the position cannot be liquidated by
    price alone (there is more margin than entry notional).
    """
    if not math.isfinite(quantity) or quantity == 0.0:
        raise ValueError("quantity must be finite and non-zero")
    if not math.isfinite(entry_price) or entry_price <= 0.0:
        raise ValueError("entry_price must be finite and positive")
    if not math.isfinite(isolated_margin) or isolated_margin < 0.0:
        raise ValueError("isolated_margin must be finite and non-negative")
    if not math.isfinite(maintenance_margin_rate) or not 0.0 <= maintenance_margin_rate < 1.0:
        raise ValueError("maintenance_margin_rate must be in [0, 1)")

    q = abs(quantity)
    if quantity > 0.0:
        return (q * entry_price - isolated_margin) / (q * (1.0 - maintenance_margin_rate))
    return (q * entry_price + isolated_margin) / (q * (1.0 + maintenance_margin_rate))


__all__ = ["isolated_liquidation_price", "isolated_maintenance_margin"]
