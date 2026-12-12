"""OKX Spot v5 REST adapter."""

import base64
import hashlib
import hmac
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.parse import urlencode

import pandas as pd
import requests

from live.exchange.base import ExchangeClient
from live.models import Balance, Instrument, OrderRequest, OrderResult

BASE_URL = os.environ.get("OKX_BASE_URL", "https://www.okx.com")
BAR_MAP = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1H"}


class OKXAPIError(Exception):
    """OKX returned a non-success response."""

    def __init__(self, message: str, code: Optional[str] = None):
        super().__init__(message)
        self.code = code


class OKXClient(ExchangeClient):
    """Minimal OKX Spot client for market orders and account state."""

    name = "okx"

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        passphrase: Optional[str] = None,
        demo: bool = False,
        base_url: Optional[str] = None,
        timeout: float = 10.0,
        session: Optional[requests.Session] = None,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.passphrase = passphrase
        self.demo = demo
        self.base_url = (base_url or BASE_URL).rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def _require_keys(self) -> None:
        if not self.api_key or not self.api_secret or not self.passphrase:
            raise OKXAPIError("OKX API key, secret, and passphrase are required")

    def _signature(self, timestamp: str, method: str, request_path: str, body: str) -> str:
        message = f"{timestamp}{method.upper()}{request_path}{body}"
        digest = hmac.new(
            str(self.api_secret).encode("utf-8"), message.encode("utf-8"), hashlib.sha256
        ).digest()
        return base64.b64encode(digest).decode("utf-8")

    def _request(
        self, method: str, path: str, params: Optional[dict] = None, body: Optional[dict] = None
    ) -> Any:
        url = f"{self.base_url}{path}"
        if params:
            url = f"{url}?{urlencode(params)}"
        request_path = path + (f"?{urlencode(params)}" if params else "")
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        payload_text = ""
        if body is not None:
            payload_text = json.dumps(body, separators=(",", ":"))
            headers["Content-Type"] = "application/json"

        if self.api_key:
            self._require_keys()
            timestamp = self._timestamp()
            headers.update(
                {
                    "OK-ACCESS-KEY": str(self.api_key),
                    "OK-ACCESS-SIGN": self._signature(
                        timestamp, method, request_path, payload_text
                    ),
                    "OK-ACCESS-TIMESTAMP": timestamp,
                    "OK-ACCESS-PASSPHRASE": str(self.passphrase),
                }
            )
            if self.demo:
                headers["x-simulated-trading"] = "1"

        last_error: Optional[Exception] = None
        for attempt in range(3):
            try:
                response = self.session.request(
                    method,
                    url,
                    data=payload_text if body is not None else None,
                    headers=headers,
                    timeout=self.timeout,
                )
                if response.status_code >= 400:
                    raise OKXAPIError(f"OKX HTTP {response.status_code}: {response.text[:200]}")
                data = response.json()
                if data.get("code") != "0":
                    raise OKXAPIError(
                        f"OKX error {data.get('code')}: {data.get('msg')}", code=data.get("code")
                    )
                return data
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(0.5 * (2**attempt))
        raise OKXAPIError(f"OKX request failed: {last_error}")

    def fetch_closed_candles(self, symbol: str, interval: str, limit: int) -> pd.DataFrame:
        """Fetch closed spot candles, paginating backwards."""
        bar = BAR_MAP.get(interval)
        if bar is None:
            raise ValueError(f"Unsupported OKX interval: {interval}")
        rows = []
        after = None
        while len(rows) < limit:
            params = {"instId": symbol.upper(), "bar": bar, "limit": 300}
            if after:
                params["after"] = after
            payload = self._request("GET", "/api/v5/market/candles", params=params)
            batch = payload.get("data") or []
            if not batch:
                break
            rows.extend(batch)
            oldest = str(batch[-1][0])
            if len(batch) < 300 or oldest == after:
                break
            after = oldest

        closed = [row for row in rows if len(row) > 8 and str(row[8]) == "1"]
        if not closed:
            raise RuntimeError(f"No closed OKX candles returned for {symbol}")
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
        """Return lot size and minimum size filters."""
        payload = self._request(
            "GET",
            "/api/v5/public/instruments",
            params={"instType": "SPOT", "instId": symbol.upper()},
        )
        entries = payload.get("data") or []
        if not entries:
            raise OKXAPIError(f"Unknown OKX instrument: {symbol}")
        entry = entries[0]
        return Instrument(
            symbol=entry["instId"],
            base=entry["baseCcy"],
            quote=entry["quoteCcy"],
            step_size=float(entry.get("lotSz", "0.00000001")),
            min_qty=float(entry.get("minSz", "0")),
            min_notional=0.0,
            price_tick=float(entry.get("tickSz", "0") or 0),
        )

    def get_balances(self) -> Dict[str, Balance]:
        """Return trading-account balances."""
        payload = self._request("GET", "/api/v5/account/balance")
        entries = payload.get("data") or []
        if not entries:
            return {}
        balances: Dict[str, Balance] = {}
        for item in entries[0].get("details", []):
            free = float(item.get("availBal") or item.get("cashBal") or 0)
            cash = float(item.get("cashBal") or free)
            balances[item["ccy"]] = Balance(item["ccy"], free=free, locked=max(0.0, cash - free))
        return balances

    def place_market_order(self, request: OrderRequest) -> OrderResult:
        """Place a spot market order with OKX quantity semantics."""
        side = request.side.lower()
        body = {
            "instId": request.symbol.upper(),
            "tdMode": "cash",
            "side": side,
            "ordType": "market",
            "clOrdId": request.client_order_id,
        }
        if side == "buy" and request.quote_quantity is not None:
            body["tgtCcy"] = "quote_ccy"
            body["sz"] = f"{request.quote_quantity:.8f}".rstrip("0").rstrip(".")
        else:
            body["tgtCcy"] = "base_ccy"
            body["sz"] = f"{request.quantity:.8f}".rstrip("0").rstrip(".")
        payload = self._request("POST", "/api/v5/trade/order", body=body)
        entries = payload.get("data") or []
        if not entries or entries[0].get("sCode") not in (None, "0"):
            message = entries[0].get("sMsg") if entries else "empty response"
            raise OKXAPIError(f"OKX order rejected: {message}")
        order_id = str(entries[0].get("ordId", ""))
        result = None
        for _ in range(10):
            result = self.get_order(request.symbol, request.client_order_id)
            if result is not None and result.executed_qty > 0:
                return result
            time.sleep(0.2)
        if result is None:
            return OrderResult(order_id, request.client_order_id, "SUBMITTED", 0.0, 0.0, payload)
        return result

    def get_open_orders(self, symbol: str) -> list:
        """Return pending spot orders for an instrument."""
        payload = self._request(
            "GET", "/api/v5/trade/orders-pending", params={"instId": symbol.upper()}
        )
        return list(payload.get("data") or [])

    def get_recent_trades(self, symbol: str, limit: int = 20) -> list:
        """Return recent fills for an instrument."""
        payload = self._request(
            "GET",
            "/api/v5/trade/fills",
            params={"instId": symbol.upper(), "limit": max(1, min(limit, 100))},
        )
        return list(payload.get("data") or [])

    def get_order(self, symbol: str, client_order_id: str) -> Optional[OrderResult]:
        """Look up an order by client order ID."""
        payload = self._request(
            "GET",
            "/api/v5/trade/order",
            params={"instId": symbol.upper(), "clOrdId": client_order_id},
        )
        entries = payload.get("data") or []
        if not entries:
            return None
        entry = entries[0]
        executed = float(entry.get("accFillSz") or 0)
        avg_price = float(entry.get("avgPx") or 0)
        return OrderResult(
            order_id=str(entry.get("ordId", "")),
            client_order_id=str(entry.get("clOrdId", client_order_id)),
            status=str(entry.get("state", "UNKNOWN")),
            executed_qty=executed,
            avg_price=avg_price,
            raw=entry,
        )
