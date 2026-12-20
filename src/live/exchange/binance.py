"""Binance Spot REST adapter."""

import hashlib
import hmac
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.parse import urlencode

import pandas as pd
import requests

from live.exchange.base import ExchangeClient
from live.models import Balance, Instrument, OrderRequest, OrderResult

INTERVAL_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}
PUBLIC_BASE = os.environ.get("BINANCE_PUBLIC_BASE", "https://data-api.binance.vision")
PRIVATE_BASE = os.environ.get("BINANCE_API_BASE", "https://api.binance.com")
TESTNET_BASE = "https://testnet.binance.vision"


class BinanceAPIError(Exception):
    """Binance returned a non-success response."""

    def __init__(self, message: str, code: Optional[int] = None):
        super().__init__(message)
        self.code = code


class BinanceClient(ExchangeClient):
    """Minimal Binance Spot client for market orders and account state."""

    name = "binance"

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        testnet: bool = False,
        public_base_url: Optional[str] = None,
        private_base_url: Optional[str] = None,
        timeout: float = 10.0,
        session: Optional[requests.Session] = None,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.testnet = testnet
        self.timeout = timeout
        self.session = session or requests.Session()
        if testnet:
            self.public_base_url = public_base_url or TESTNET_BASE
            self.private_base_url = private_base_url or TESTNET_BASE
        else:
            self.public_base_url = (public_base_url or PUBLIC_BASE).rstrip("/")
            self.private_base_url = (private_base_url or PRIVATE_BASE).rstrip("/")

    def _require_keys(self) -> None:
        if not self.api_key or not self.api_secret:
            raise BinanceAPIError("Binance API key and secret are required for private endpoints")

    def _signature(self, query: str) -> str:
        """Return the hex HMAC-SHA256 signature for a query string."""
        return hmac.new(
            str(self.api_secret).encode("utf-8"), query.encode("utf-8"), hashlib.sha256
        ).hexdigest()

    def _public_get(self, path: str, params: Dict[str, Any]) -> Any:
        response = self.session.get(
            f"{self.public_base_url}{path}", params=params, timeout=self.timeout
        )
        self._raise_for_status(response)
        return response.json()

    def _signed_request(self, method: str, path: str, params: Dict[str, Any]) -> Any:
        self._require_keys()
        payload = dict(params)
        payload["timestamp"] = int(time.time() * 1000)
        payload.setdefault("recvWindow", 5_000)
        query = urlencode(payload)
        signature = self._signature(query)
        url = f"{self.private_base_url}{path}?{query}&signature={signature}"
        response = self.session.request(
            method,
            url,
            headers={"X-MBX-APIKEY": str(self.api_key)},
            timeout=self.timeout,
        )
        self._raise_for_status(response)
        return response.json()

    @staticmethod
    def _raise_for_status(response: requests.Response) -> None:
        if response.ok:
            return
        try:
            payload = response.json()
            raise BinanceAPIError(
                f"Binance error {payload.get('code')}: {payload.get('msg')}",
                code=payload.get("code"),
            )
        except ValueError:
            raise BinanceAPIError(f"Binance HTTP {response.status_code}: {response.text[:200]}")

    def fetch_closed_candles(self, symbol: str, interval: str, limit: int) -> pd.DataFrame:
        """Fetch closed candles, paginating 1,000 bars per request."""
        minutes = INTERVAL_MINUTES.get(interval)
        if minutes is None:
            raise ValueError(f"Unsupported Binance interval: {interval}")
        now_ms = int(time.time() * 1000)
        cursor = now_ms - minutes * 60_000 * limit
        rows = []
        while cursor < now_ms and len(rows) < limit * 2:
            batch = self._public_get(
                "/api/v3/klines",
                {
                    "symbol": symbol.upper(),
                    "interval": interval,
                    "limit": 1000,
                    "startTime": cursor,
                },
            )
            if not batch:
                break
            rows.extend(batch)
            cursor = int(batch[-1][0]) + 1
            if len(batch) < 1000:
                break

        closed = [row for row in rows if int(row[6]) < now_ms]
        if not closed:
            raise RuntimeError(f"No closed Binance candles returned for {symbol}")
        frame = pd.DataFrame(
            {
                "open": [float(row[1]) for row in closed],
                "high": [float(row[2]) for row in closed],
                "low": [float(row[3]) for row in closed],
                "close": [float(row[4]) for row in closed],
                "volume": [float(row[5]) for row in closed],
            },
            index=pd.to_datetime([int(row[0]) for row in closed], unit="ms", utc=True),
        )
        frame.index.name = "timestamp"
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        return frame.tail(limit)

    def get_instrument(self, symbol: str) -> Instrument:
        """Return LOT_SIZE and notional filters."""
        payload = self._public_get("/api/v3/exchangeInfo", {"symbol": symbol.upper()})
        entries = payload.get("symbols") or []
        if not entries:
            raise BinanceAPIError(f"Unknown Binance symbol: {symbol}")
        entry = entries[0]
        filters = {item["filterType"]: item for item in entry.get("filters", [])}
        lot = filters.get("LOT_SIZE", {})
        notional = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL") or {}
        return Instrument(
            symbol=entry["symbol"],
            base=entry["baseAsset"],
            quote=entry["quoteAsset"],
            step_size=float(lot.get("stepSize", "0.00000001")),
            min_qty=float(lot.get("minQty", "0")),
            min_notional=float(notional.get("minNotional", "0") or 0),
            price_tick=float(filters.get("PRICE_FILTER", {}).get("tickSize", "0") or 0),
        )

    def get_balances(self) -> Dict[str, Balance]:
        """Return spot balances keyed by asset."""
        payload = self._signed_request("GET", "/api/v3/account", {})
        return {
            item["asset"]: Balance(
                asset=item["asset"],
                free=float(item["free"]),
                locked=float(item["locked"]),
            )
            for item in payload.get("balances", [])
        }

    def get_all_ticker_prices(self) -> Dict[str, float]:
        """Return all public spot USDT-pair prices keyed by symbol."""
        payload = self._public_get("/api/v3/ticker/price", {})
        result: Dict[str, float] = {}
        if isinstance(payload, list):
            for row in payload:
                if not isinstance(row, dict):
                    continue
                symbol = str(row.get("symbol") or "")
                try:
                    price = float(row.get("price", 0.0))
                except (TypeError, ValueError):
                    continue
                if symbol and price > 0:
                    result[symbol] = price
        return result

    def get_ticker_price(self, symbol: str) -> float:
        """Return the latest public spot price for a symbol."""
        payload = self._public_get("/api/v3/ticker/price", {"symbol": symbol.upper()})
        return float(payload["price"])

    def place_market_order(self, request: OrderRequest) -> OrderResult:
        """Place a market order using base-asset quantity."""
        params = {
            "symbol": request.symbol.upper(),
            "side": request.side.upper(),
            "type": "MARKET",
            "quantity": f"{request.quantity:.8f}".rstrip("0").rstrip("."),
            "newClientOrderId": request.client_order_id,
            "newOrderRespType": "FULL",
        }
        payload = self._signed_request("POST", "/api/v3/order", params)
        executed = float(payload.get("executedQty", 0) or 0)
        quote = float(payload.get("cummulativeQuoteQty", 0) or 0)
        avg_price = quote / executed if executed > 0 else 0.0
        return OrderResult(
            order_id=str(payload.get("orderId", "")),
            client_order_id=str(payload.get("clientOrderId", request.client_order_id)),
            status=str(payload.get("status", "UNKNOWN")),
            executed_qty=executed,
            avg_price=avg_price,
            raw=payload,
        )

    def get_open_orders(self, symbol: str) -> list:
        """Return open spot orders for a symbol."""
        return list(self._signed_request("GET", "/api/v3/openOrders", {"symbol": symbol.upper()}))

    def get_recent_trades(self, symbol: str, limit: int = 20) -> list:
        """Return recent account trades for a symbol."""
        return list(
            self._signed_request(
                "GET",
                "/api/v3/myTrades",
                {"symbol": symbol.upper(), "limit": max(1, min(limit, 1000))},
            )
        )

    def get_order(self, symbol: str, client_order_id: str) -> Optional[OrderResult]:
        """Look up an order by client order ID."""
        try:
            payload = self._signed_request(
                "GET",
                "/api/v3/order",
                {"symbol": symbol.upper(), "origClientOrderId": client_order_id},
            )
        except BinanceAPIError as exc:
            if exc.code == -2013:
                return None
            raise
        executed = float(payload.get("executedQty", 0) or 0)
        quote = float(payload.get("cummulativeQuoteQty", 0) or 0)
        return OrderResult(
            order_id=str(payload.get("orderId", "")),
            client_order_id=str(payload.get("clientOrderId", client_order_id)),
            status=str(payload.get("status", "UNKNOWN")),
            executed_qty=executed,
            avg_price=quote / executed if executed > 0 else 0.0,
            raw=payload,
        )
