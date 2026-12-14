"""Immutable value objects shared by live exchanges, risk, and the engine."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class Balance:
    """One asset balance returned by an exchange."""

    asset: str
    free: float
    locked: float = 0.0

    @property
    def total(self) -> float:
        """Return free plus locked quantity."""
        return self.free + self.locked


@dataclass(frozen=True)
class Instrument:
    """Trading filters for one symbol."""

    symbol: str
    base: str
    quote: str
    step_size: float
    min_qty: float
    min_notional: float
    price_tick: float = 0.0


@dataclass(frozen=True)
class OrderRequest:
    """Market order request. Quantity is expressed in the base asset unless quoted."""

    symbol: str
    side: str
    quantity: float
    client_order_id: str
    quote_quantity: Optional[float] = None
    reduce_only: bool = False


@dataclass(frozen=True)
class OrderResult:
    """Normalized order result."""

    order_id: str
    client_order_id: str
    status: str
    executed_qty: float
    avg_price: float
    raw: Dict[str, Any] = field(default_factory=dict)
