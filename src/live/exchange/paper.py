"""Paper exchange: public candles plus simulated market fills."""

from typing import Dict, Optional

import pandas as pd

from live.exchange.base import ExchangeClient, round_step_down
from live.models import Balance, Instrument, OrderRequest, OrderResult


class PaperExchange(ExchangeClient):
    """A long-only spot paper account backed by a public candle feed."""

    name = "paper"

    def __init__(
        self,
        public: ExchangeClient,
        base_currency: str,
        quote_currency: str,
        quote_free: float,
        commission_rate: float = 0.001,
        slippage: float = 0.001,
        instrument: Optional[Instrument] = None,
    ):
        self.public = public
        self.base_currency = base_currency
        self.quote_currency = quote_currency
        self.quote_free = float(quote_free)
        self.base_free = 0.0
        self.cost_basis = 0.0
        self.commission_rate = commission_rate
        self.slippage = slippage
        self.mark_price: Optional[float] = None
        self.orders: Dict[str, OrderResult] = {}
        self._instrument = instrument or public.get_instrument(self._symbol)

    @property
    def _symbol(self) -> str:
        return f"{self.base_currency}{self.quote_currency}"

    def fetch_closed_candles(self, symbol: str, interval: str, limit: int) -> pd.DataFrame:
        """Delegate public candle loading using the Binance-compatible paper symbol."""
        return self.public.fetch_closed_candles(self._symbol, interval, limit)

    def get_instrument(self, symbol: str) -> Instrument:
        """Delegate instrument metadata."""
        return self.public.get_instrument(symbol)

    def set_mark_price(self, price: float) -> None:
        """Set the price used by the next paper fill."""
        self.mark_price = float(price)

    def get_balances(self) -> Dict[str, Balance]:
        """Return paper balances."""
        return {
            self.base_currency: Balance(self.base_currency, self.base_free),
            self.quote_currency: Balance(self.quote_currency, self.quote_free),
        }

    def place_market_order(self, request: OrderRequest) -> OrderResult:
        """Fill immediately at the mark price with commission and slippage."""
        if self.mark_price is None or self.mark_price <= 0:
            raise ValueError("Paper exchange requires a positive mark price before ordering")
        quantity = round_step_down(request.quantity, self._instrument.step_size)
        if quantity <= 0:
            raise ValueError("Rounded paper quantity is zero")

        if request.side.upper() == "BUY":
            execution_price = self.mark_price * (1 + self.slippage)
            notional = quantity * execution_price
            if notional > self.quote_free + 1e-9:
                notional = self.quote_free
                quantity = round_step_down(notional / execution_price, self._instrument.step_size)
                notional = quantity * execution_price
            fee = notional * self.commission_rate
            bought = (notional - fee) / execution_price
            if bought <= 0:
                raise ValueError("Paper buy produced zero base quantity")
            self.quote_free -= notional
            self.base_free += bought
            self.cost_basis += notional
            avg_price = execution_price
            executed = bought
        elif request.side.upper() == "SELL":
            quantity = min(quantity, self.base_free)
            if quantity <= 0:
                raise ValueError("No paper base balance to sell")
            execution_price = self.mark_price * (1 - self.slippage)
            gross = quantity * execution_price
            fee = gross * self.commission_rate
            allocated = self.cost_basis * (quantity / self.base_free) if self.base_free > 0 else 0.0
            self.quote_free += gross - fee
            self.base_free -= quantity
            self.cost_basis = max(0.0, self.cost_basis - allocated)
            avg_price = execution_price
            executed = quantity
        else:
            raise ValueError(f"Unsupported side: {request.side}")

        result = OrderResult(
            order_id=f"paper-{request.client_order_id}",
            client_order_id=request.client_order_id,
            status="FILLED",
            executed_qty=executed,
            avg_price=avg_price,
            raw={"paper": True, "fee": fee},
        )
        self.orders[request.client_order_id] = result
        return result

    def get_order(self, symbol: str, client_order_id: str) -> Optional[OrderResult]:
        """Return a stored paper order."""
        return self.orders.get(client_order_id)

    @property
    def avg_entry(self) -> float:
        """Average entry price implied by the paper cost basis."""
        return self.cost_basis / self.base_free if self.base_free > 0 else 0.0
