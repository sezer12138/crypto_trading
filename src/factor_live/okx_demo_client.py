"""OKX v5 demo-trading REST client for the 13-factor executor.

The client is demo-only by construction: every request carries the
``x-simulated-trading: 1`` header and there is no live-trading switch. It is
independent of the Binance testnet client; only the exchange-agnostic order
models from :mod:`live.models` are shared.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Mapping, Optional
from urllib.parse import urlencode

import requests

DEFAULT_OKX_DEMO_BASE_URL = "https://openapi.okx.com"
OKX_DEMO_ENV_KEY = "OKX_DEMO_API_KEY"
OKX_DEMO_ENV_SECRET = "OKX_DEMO_API_SECRET"
OKX_DEMO_ENV_PASSPHRASE = "OKX_DEMO_API_PASSPHRASE"
OKX_DEMO_ENV_BASE_URL = "OKX_DEMO_BASE_URL"
SIMULATED_HEADER = "x-simulated-trading"
SIMULATED_FLAG = "1"
ORDER_NOT_FOUND_CODE = "51603"


class OKXDemoAPIError(Exception):
    """OKX demo trading returned a non-success response."""

    def __init__(
        self,
        message: str,
        code: Optional[str] = None,
        s_code: Optional[str] = None,
    ):
        super().__init__(message)
        self.code = code
        self.s_code = s_code


def _as_float(value: Any, default: float = 0.0) -> float:
    """Convert an OKX numeric string to float without raising."""
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _utc_timestamp() -> str:
    """Return an ISO 8601 UTC timestamp with millisecond precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def format_size(quantity: float, lot_size: float) -> str:
    """Format a positive quantity as an OKX order ``sz`` string.

    The shared planner works in float quantities truncated to the venue step.
    Converting through :class:`~decimal.Decimal` avoids sending values such as
    ``0.30000000000000004`` or scientific notation to OKX.
    """
    if quantity <= 0:
        raise ValueError(f"order quantity must be positive, got {quantity}")
    lot = Decimal(str(lot_size)) if lot_size and lot_size > 0 else Decimal("1")
    units = Decimal(str(quantity)) / lot
    if abs(units - units.to_integral_value()) > Decimal("1e-6"):
        raise ValueError(f"quantity {quantity} is not a multiple of lot size {lot_size}")
    normalized = (units.to_integral_value() * lot).normalize()
    return format(normalized, "f")


class OKXDemoClient:
    """Signed OKX v5 REST client that always targets the demo environment."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        passphrase: str,
        *,
        base_url: Optional[str] = None,
        timeout: float = 15.0,
        session: Optional[requests.Session] = None,
    ):
        if not api_key or not api_secret or not passphrase:
            raise ValueError("OKX demo API key, secret, and passphrase are required")
        self.api_key = str(api_key)
        self.api_secret = str(api_secret)
        self.passphrase = str(passphrase)
        self.base_url = (base_url or DEFAULT_OKX_DEMO_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()

    def _signature(self, timestamp: str, method: str, request_path: str, body: str) -> str:
        """Return the Base64 HMAC-SHA256 signature for one OKX request."""
        message = f"{timestamp}{method.upper()}{request_path}{body}"
        digest = hmac.new(
            self.api_secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256
        ).digest()
        return base64.b64encode(digest).decode("utf-8")

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Mapping[str, Any]] = None,
        body: Optional[Mapping[str, Any]] = None,
    ) -> list[Mapping[str, Any]]:
        """Send one signed request and return the ``data`` list.

        Non-idempotent order requests are never retried here: a timeout can
        mean the exchange accepted the order. Callers must query by
        ``clOrdId`` before retrying.
        """
        method = method.upper()
        filtered = {key: value for key, value in (params or {}).items() if value is not None}
        request_path = path
        if filtered:
            request_path = f"{path}?{urlencode(filtered)}"
        body_text = "" if body is None else json.dumps(body, separators=(",", ":"))
        timestamp = _utc_timestamp()
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "OK-ACCESS-KEY": self.api_key,
            "OK-ACCESS-SIGN": self._signature(timestamp, method, request_path, body_text),
            "OK-ACCESS-TIMESTAMP": timestamp,
            "OK-ACCESS-PASSPHRASE": self.passphrase,
            SIMULATED_HEADER: SIMULATED_FLAG,
        }
        try:
            response = self.session.request(
                method,
                f"{self.base_url}{request_path}",
                headers=headers,
                data=body_text if body is not None else None,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise OKXDemoAPIError(f"OKX demo {method} {path} request failed: {exc}") from exc
        if response.status_code >= 400:
            try:
                error_payload = response.json()
            except ValueError:
                error_payload = {}
            error_code = None
            error_s_code = None
            error_message = getattr(response, "text", "")[:300]
            if isinstance(error_payload, Mapping):
                error_code = str(error_payload.get("code") or "") or None
                rows = error_payload.get("data") or []
                if rows and isinstance(rows[0], Mapping):
                    error_s_code = str(rows[0].get("sCode") or "") or None
                error_message = f"code={error_code} {error_payload.get('msg', '')}".strip()
            raise OKXDemoAPIError(
                f"OKX demo HTTP {response.status_code} on {method} {path}: {error_message}",
                code=error_code,
                s_code=error_s_code,
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise OKXDemoAPIError(f"OKX demo {method} {path} returned non-JSON") from exc
        if not isinstance(payload, Mapping):
            raise OKXDemoAPIError(f"OKX demo {method} {path} returned an unexpected payload")
        data = payload.get("data") or []
        code = str(payload.get("code", ""))
        if code != "0":
            row = data[0] if data and isinstance(data[0], Mapping) else {}
            s_code = str(row.get("sCode") or "") or None
            message = (
                f"OKX demo {method} {path} failed: code={code} " f"{payload.get('msg', '')}".strip()
            )
            if s_code and s_code != "0":
                message += f" (sCode={s_code}: {row.get('sMsg', '')})"
            raise OKXDemoAPIError(message, code=code, s_code=s_code)
        return list(data)

    # ------------------------------------------------------------ account
    def get_account_config(self) -> dict[str, Any]:
        """Return account mode, position mode, and key permissions."""
        rows = self._request("GET", "/api/v5/account/config")
        return dict(rows[0]) if rows else {}

    def get_account_balance(self) -> dict[str, Any]:
        """Return the raw account balance row, including per-currency details."""
        rows = self._request("GET", "/api/v5/account/balance")
        return dict(rows[0]) if rows else {}

    def get_positions(self, inst_type: str = "SWAP") -> list[dict[str, Any]]:
        """Return open positions for one instrument type."""
        rows = self._request("GET", "/api/v5/account/positions", params={"instType": inst_type})
        return [dict(row) for row in rows]

    def get_open_orders(self, inst_type: str = "SWAP") -> list[dict[str, Any]]:
        """Return live and partially filled orders for one instrument type."""
        rows = self._request("GET", "/api/v5/trade/orders-pending", params={"instType": inst_type})
        return [dict(row) for row in rows]

    # ------------------------------------------------------------ market
    def get_instruments(
        self, inst_type: str = "SWAP", inst_id: Optional[str] = None
    ) -> dict[str, dict[str, Any]]:
        """Return raw instruments keyed by ``instId``."""
        params: dict[str, Any] = {"instType": inst_type}
        if inst_id:
            params["instId"] = inst_id
        rows = self._request("GET", "/api/v5/public/instruments", params=params)
        return {
            str(row["instId"]): dict(row)
            for row in rows
            if isinstance(row, Mapping) and row.get("instId")
        }

    def get_mark_prices(self, inst_type: str = "SWAP") -> dict[str, float]:
        """Return mark prices keyed by ``instId``."""
        rows = self._request("GET", "/api/v5/public/mark-price", params={"instType": inst_type})
        return {
            str(row.get("instId")): _as_float(row.get("markPx"))
            for row in rows
            if isinstance(row, Mapping) and row.get("instId")
        }

    def get_ticker_price(self, inst_id: str) -> float:
        """Return the latest traded price for one spot instrument."""
        rows = self._request("GET", "/api/v5/market/ticker", params={"instId": inst_id})
        if not rows:
            return 0.0
        return _as_float(rows[0].get("last"))

    # ------------------------------------------------------------ trading
    def get_order(self, inst_id: str, client_order_id: str) -> Optional[dict[str, Any]]:
        """Return an order by ``clOrdId``, or ``None`` when it does not exist."""
        try:
            rows = self._request(
                "GET",
                "/api/v5/trade/order",
                params={"instId": inst_id, "clOrdId": client_order_id},
            )
        except OKXDemoAPIError as exc:
            if ORDER_NOT_FOUND_CODE in {str(exc.code), str(exc.s_code)}:
                return None
            raise
        return dict(rows[0]) if rows else None

    def set_position_mode(self, pos_mode: str = "net_mode") -> dict[str, Any]:
        """Switch the demo account between net and long/short position modes."""
        if pos_mode not in {"net_mode", "long_short_mode"}:
            raise ValueError(f"unsupported OKX position mode: {pos_mode!r}")
        rows = self._request(
            "POST",
            "/api/v5/account/set-position-mode",
            body={"posMode": pos_mode},
        )
        return dict(rows[0]) if rows else {}

    def set_leverage(
        self, inst_id: str, leverage: int, margin_mode: str = "cross"
    ) -> dict[str, Any]:
        """Set contract-level leverage for a SWAP instrument."""
        level = int(leverage)
        if level <= 0:
            raise ValueError(f"leverage must be positive, got {leverage!r}")
        rows = self._request(
            "POST",
            "/api/v5/account/set-leverage",
            body={"instId": inst_id, "lever": str(level), "mgnMode": margin_mode},
        )
        return dict(rows[0]) if rows else {}

    def place_market_order(
        self,
        inst_id: str,
        side: str,
        size: str,
        client_order_id: str,
        *,
        td_mode: str = "cross",
    ) -> dict[str, Any]:
        """Place a NET-mode SWAP market order; ``size`` is in contracts."""
        side_value = side.lower()
        if side_value not in {"buy", "sell"}:
            raise ValueError(f"unsupported order side: {side!r}")
        body = {
            "instId": inst_id,
            "tdMode": td_mode,
            "side": side_value,
            "ordType": "market",
            "sz": str(size),
            "clOrdId": client_order_id,
        }
        rows = self._request("POST", "/api/v5/trade/order", body=body)
        if not rows:
            raise OKXDemoAPIError("OKX demo order response contained no data")
        row = dict(rows[0])
        s_code = str(row.get("sCode", "0"))
        if s_code not in {"", "0"}:
            raise OKXDemoAPIError(
                f"OKX demo order rejected: sCode={s_code} {row.get('sMsg', '')}".strip(),
                code="0",
                s_code=s_code,
            )
        return row

    def place_spot_market_order(
        self,
        inst_id: str,
        side: str,
        size: str,
        client_order_id: str,
    ) -> dict[str, Any]:
        """Place a SPOT market order with ``size`` expressed in base currency."""
        side_value = side.lower()
        if side_value not in {"buy", "sell"}:
            raise ValueError(f"unsupported order side: {side!r}")
        body = {
            "instId": inst_id,
            "tdMode": "cash",
            "side": side_value,
            "ordType": "market",
            "sz": str(size),
            "tgtCcy": "base_ccy",
            "clOrdId": client_order_id,
        }
        rows = self._request("POST", "/api/v5/trade/order", body=body)
        if not rows:
            raise OKXDemoAPIError("OKX demo order response contained no data")
        row = dict(rows[0])
        s_code = str(row.get("sCode", "0"))
        if s_code not in {"", "0"}:
            raise OKXDemoAPIError(
                f"OKX demo order rejected: sCode={s_code} {row.get('sMsg', '')}".strip(),
                code="0",
                s_code=s_code,
            )
        return row


def auth_error_hint(error: OKXDemoAPIError) -> Optional[str]:
    """Return a short troubleshooting hint for common OKX auth error codes."""
    code = str(error.code or error.s_code or "")
    hints = {
        "50101": (
            "API key and environment do not match: use a key created inside OKX Demo Trading "
            "and send x-simulated-trading: 1 (this client always does)."
        ),
        "50105": (
            "OK-ACCESS-PASSPHRASE is incorrect: OKX_DEMO_API_PASSPHRASE must be the passphrase "
            "you chose when creating the demo API key."
        ),
        "50113": (
            "Signature rejected. The API key is recognised (a missing key would be 50119), so "
            "OKX_DEMO_API_SECRET usually does not match it. Re-copy the 32-char Secret Key, or "
            "delete the demo key and create a new one to get a fresh Secret Key."
        ),
        "50119": (
            "API key does not exist on this domain: check the account's OKX site "
            "(us.okx.com / eea.okx.com / tr.okx.com) and set OKX_DEMO_BASE_URL accordingly."
        ),
    }
    return hints.get(code)


def client_from_env(env: Optional[Mapping[str, str]] = None) -> OKXDemoClient:
    """Build a demo client from ``OKX_DEMO_*`` environment variables."""
    source = os.environ if env is None else env
    missing = [
        name
        for name in (OKX_DEMO_ENV_KEY, OKX_DEMO_ENV_SECRET, OKX_DEMO_ENV_PASSPHRASE)
        if not source.get(name)
    ]
    if missing:
        raise ValueError("missing OKX demo credentials in .env: " + ", ".join(missing))
    return OKXDemoClient(
        api_key=source[OKX_DEMO_ENV_KEY],
        api_secret=source[OKX_DEMO_ENV_SECRET],
        passphrase=source[OKX_DEMO_ENV_PASSPHRASE],
        base_url=source.get(OKX_DEMO_ENV_BASE_URL) or DEFAULT_OKX_DEMO_BASE_URL,
    )


__all__ = [
    "DEFAULT_OKX_DEMO_BASE_URL",
    "OKXDemoAPIError",
    "OKXDemoClient",
    "auth_error_hint",
    "client_from_env",
    "format_size",
]
