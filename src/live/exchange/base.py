"""Common exchange interface and numeric helpers."""

from abc import ABC, abstractmethod
from decimal import Decimal, ROUND_DOWN
from typing import Dict, Optional

import pandas as pd

from live.models import Balance, Instrument, OrderRequest, OrderResult


def round_step_down(value: float, step: float) -> float:
    """Round a quantity down to the venue step size without float drift."""
    if step <= 0:
        return float(value)
    quantity = Decimal(str(value))
    increment = Decimal(str(step))
    rounded = (quantity / increment).to_integral_value(rounding=ROUND_DOWN) * increment
    return float(rounded)


class ExchangeClient(ABC):
    """Minimal interface required by the live engine."""

    name: str = "base"

    @abstractmethod
    def fetch_closed_candles(self, symbol: str, interval: str, limit: int) -> pd.DataFrame:
        """Return closed OHLCV candles indexed by UTC timestamp."""

    @abstractmethod
    def get_balances(self) -> Dict[str, Balance]:
        """Return asset balances keyed by asset symbol."""

    @abstractmethod
    def get_instrument(self, symbol: str) -> Instrument:
        """Return quantity/price filters for a symbol."""

    @abstractmethod
    def place_market_order(self, request: OrderRequest) -> OrderResult:
        """Place a market order and return a normalized result."""

    @abstractmethod
    def get_order(self, symbol: str, client_order_id: str) -> Optional[OrderResult]:
        """Look up an order by client ID, or return None when absent."""

    def set_mark_price(self, price: float) -> None:
        """Update a reference price for paper venues; live venues ignore it."""
        return None

    def get_open_orders(self, symbol: str) -> list:
        """Return open orders when the venue supports it."""
        return []

    def get_recent_trades(self, symbol: str, limit: int = 20) -> list:
        """Return recent fills when the venue supports it."""
        return []
