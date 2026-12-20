"""Binance USDⓈ-M futures REST adapter for testnet execution.

The client targets USDⓈ-M perpetual futures (``/fapi/*``) in one-way position
mode. It follows the conventions of :mod:`live.exchange.binance` (spot) while
adding futures-specific behavior: 1,500-bar kline pagination, mark/funding
prices, account and position normalization across API versions, and one-way
market orders with ``reduceOnly`` support.

Public market-data calls use a 20-second per-attempt timeout by default and
retry transient timeouts, connection errors, and 5xx responses three times
with short exponential backoff. Signed requests (including order placement)
are never retried automatically, so an order POST cannot be duplicated.
"""

import hashlib
import hmac
import math
import os
import re
import time
from collections.abc import Iterable, Mapping
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

import pandas as pd
import requests

from live.exchange.base import ExchangeClient
from live.models import Balance, Instrument, OrderRequest, OrderResult

__all__ = [
    "BinanceFuturesAPIError",
    "BinanceFuturesClient",
    "LIVE_BASE",
    "TESTNET_BASE",
    "format_quantity",
]

TESTNET_BASE = "https://testnet.binancefuture.com"
LIVE_BASE = "https://fapi.binance.com"
KLINE_LIMIT = 1500
DEFAULT_RECV_WINDOW = 5_000
OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
PUBLIC_TIMEOUT = 20.0
PUBLIC_ATTEMPTS = 3
PUBLIC_RETRY_BACKOFF = 0.5
RETRYABLE_REQUEST_ERRORS = (
    requests.Timeout,
    requests.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
)

_INTERVAL_MS = {
    "m": 60_000,
    "h": 3_600_000,
    "d": 86_400_000,
    "w": 604_800_000,
    "M": 2_592_000_000,
}
_INTERVAL_RE = re.compile(r"^(\d+)([mhdwM])$")


class BinanceFuturesAPIError(Exception):
    """Binance USDⓈ-M futures returned a non-success response."""

    def __init__(
        self,
        message: str,
        code: Optional[int] = None,
        status_code: Optional[int] = None,
    ):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _now_ms() -> int:
    """Return the current UTC timestamp in milliseconds."""
    return int(time.time() * 1000)


def _sleep(seconds: float) -> None:
    """Sleep between retry attempts (indirection keeps tests instant)."""
    if seconds > 0:
        time.sleep(seconds)


def _to_float(value: Any, default: float = 0.0) -> float:
    """Parse a numeric field that may arrive as a string, ``None``, or NaN."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else default
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            number = float(text)
        except ValueError:
            return default
        return number if math.isfinite(number) else default
    return default


def _to_int(value: Any) -> Optional[int]:
    """Parse an integer field (Binance error codes may arrive as strings)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _to_bool(value: Any) -> Optional[bool]:
    """Parse a boolean flag that may arrive as a bool, number, or string."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "yes"):
            return True
        if text in ("false", "0", "no"):
            return False
    return None


def _has_value(payload: Mapping[str, Any], key: str) -> bool:
    """Return True when *key* is present with a non-empty value (zero counts)."""
    if key not in payload:
        return False
    value = payload[key]
    return value is not None and value != ""


def _interval_to_ms(interval: str) -> int:
    """Convert a Binance interval string (e.g. ``1h``) to milliseconds."""
    match = _INTERVAL_RE.match(str(interval))
    if not match:
        raise ValueError(f"Unsupported Binance futures interval: {interval}")
    value = int(match.group(1))
    if value <= 0:
        raise ValueError(f"Unsupported Binance futures interval: {interval}")
    return value * _INTERVAL_MS[match.group(2)]


def format_quantity(quantity: float, step_size: float = 0.0) -> str:
    """Format a quantity down to the venue step without scientific notation.

    Args:
        quantity: Positive order quantity in the base asset.
        step_size: Venue quantity increment; non-positive values skip rounding.

    Returns:
        A plain decimal string such as ``"0.004"`` or ``"100"``.

    Raises:
        ValueError: If the quantity is invalid or rounds down to zero.
    """
    try:
        qty = Decimal(str(quantity))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid order quantity: {quantity!r}") from exc
    if not qty.is_finite() or qty <= 0:
        raise ValueError(f"Order quantity must be positive, got {quantity!r}")
    step_value = _to_float(step_size, default=0.0)
    if step_value > 0:
        step = Decimal(str(step_value))
        qty = (qty / step).to_integral_value(rounding=ROUND_DOWN) * step
    if qty <= 0:
        raise ValueError(f"Order quantity {quantity!r} rounds down to zero at step {step_size!r}")
    return format(qty.normalize(), "f")


def _empty_ohlcv() -> pd.DataFrame:
    """Return an empty OHLCV frame with the canonical UTC index."""
    index = pd.DatetimeIndex([], tz="UTC", name="timestamp")
    return pd.DataFrame(columns=list(OHLCV_COLUMNS), index=index, dtype=float)


def _rows_to_frame(
    rows: List[Any],
    start_ms: int,
    end_ms: int,
    now_ms: int,
) -> pd.DataFrame:
    """Convert raw futures kline rows into a clean, closed OHLCV frame."""
    records: List[Dict[str, Any]] = []
    for row in rows:
        try:
            open_ms = int(row[0])
            close_ms = int(row[6])
            open_price = _to_float(row[1])
            high_price = _to_float(row[2])
            low_price = _to_float(row[3])
            close_price = _to_float(row[4])
            volume = _to_float(row[5])
        except (IndexError, TypeError, ValueError):
            continue
        if open_ms < start_ms or open_ms > end_ms:
            continue
        if close_ms >= now_ms:
            continue
        records.append(
            {
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "close": close_price,
                "volume": volume,
            }
        )
        records[-1]["timestamp"] = open_ms
    if not records:
        return _empty_ohlcv()
    frame = pd.DataFrame(
        [{key: record[key] for key in OHLCV_COLUMNS} for record in records],
        index=pd.to_datetime([record["timestamp"] for record in records], unit="ms", utc=True),
    )
    frame.index.name = "timestamp"
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame


def _normalize_positions(items: Any) -> Dict[str, Dict[str, float]]:
    """Aggregate raw account/positionRisk rows into non-zero positions.

    Rows for the same symbol (e.g. hedge-mode LONG and SHORT legs) are netted,
    with a weighted entry price; one-way mode produces a single row per symbol.
    """
    if isinstance(items, Mapping):
        rows: Iterable[Any] = [items]
    elif isinstance(items, (list, tuple)):
        rows = items
    else:
        rows = []
    aggregated: Dict[str, Dict[str, float]] = {}
    for item in rows:
        if not isinstance(item, Mapping):
            continue
        symbol = str(item.get("symbol") or "").strip().upper()
        if not symbol:
            continue
        amount = _to_float(item.get("positionAmt"))
        entry_price = _to_float(item.get("entryPrice"))
        mark_price = _to_float(item.get("markPrice"))
        pnl_value = item.get("unrealizedProfit")
        if pnl_value is None:
            # positionRisk spells the field with a capital R.
            pnl_value = item.get("unRealizedProfit")
        unrealized_pnl = _to_float(pnl_value)
        leverage = _to_float(item.get("leverage"))
        existing = aggregated.get(symbol)
        if existing is None:
            aggregated[symbol] = {
                "position_amt": amount,
                "entry_price": entry_price,
                "mark_price": mark_price,
                "unrealized_pnl": unrealized_pnl,
                "leverage": leverage,
            }
            continue
        previous_amount = existing["position_amt"]
        total_weight = abs(previous_amount) + abs(amount)
        if total_weight > 0:
            existing["entry_price"] = (
                abs(previous_amount) * existing["entry_price"] + abs(amount) * entry_price
            ) / total_weight
        existing["position_amt"] = previous_amount + amount
        existing["unrealized_pnl"] += unrealized_pnl
        if mark_price > 0:
            existing["mark_price"] = mark_price
        existing["leverage"] = max(existing["leverage"], leverage)
    return {
        symbol: position
        for symbol, position in aggregated.items()
        if position["position_amt"] != 0.0
    }


def _parse_order(payload: Mapping[str, Any], fallback_client_order_id: str = "") -> OrderResult:
    """Normalize a futures order payload into :class:`OrderResult`."""
    executed_qty = _to_float(payload.get("executedQty"))
    avg_price = _to_float(payload.get("avgPrice"))
    if avg_price <= 0:
        cum_quote = payload.get("cumQuote")
        if cum_quote is None:
            cum_quote = payload.get("cummulativeQuoteQty")
        quote_qty = _to_float(cum_quote)
        if executed_qty > 0 and quote_qty > 0:
            avg_price = quote_qty / executed_qty
    order_id = payload.get("orderId")
    return OrderResult(
        order_id="" if order_id is None else str(order_id),
        client_order_id=str(payload.get("clientOrderId") or fallback_client_order_id),
        status=str(payload.get("status") or "UNKNOWN"),
        executed_qty=executed_qty,
        avg_price=avg_price,
        raw=dict(payload),
    )


class BinanceFuturesClient(ExchangeClient):
    """Minimal Binance USDⓈ-M futures client for the HF testnet runner.

    Public GETs use ``public_timeout`` (at least 20s per attempt) and retry
    transient failures up to ``PUBLIC_ATTEMPTS`` times with exponential
    backoff. Signed requests use ``timeout`` and are attempted once.
    """

    name = "binance_futures"

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        testnet: bool = True,
        base_url: Optional[str] = None,
        timeout: float = 10.0,
        session: Optional[requests.Session] = None,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.testnet = testnet
        self.timeout = timeout
        self.public_timeout = max(float(timeout), PUBLIC_TIMEOUT)
        self.session = session or requests.Session()
        if base_url:
            resolved = base_url
        elif testnet:
            resolved = os.environ.get("BINANCE_FUTURES_TESTNET_BASE") or TESTNET_BASE
        else:
            resolved = os.environ.get("BINANCE_FUTURES_BASE") or LIVE_BASE
        self.base_url = str(resolved).rstrip("/")
        self._exchange_info: Optional[Dict[str, Any]] = None
        self._symbols: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------ HTTP
    def _require_keys(self) -> None:
        if not self.api_key or not self.api_secret:
            raise BinanceFuturesAPIError(
                "Binance futures API key and secret are required for private endpoints"
            )

    def _signature(self, query: str) -> str:
        """Return the hex HMAC-SHA256 signature for a query string."""
        return hmac.new(
            str(self.api_secret).encode("utf-8"), query.encode("utf-8"), hashlib.sha256
        ).hexdigest()

    @staticmethod
    def _raise_for_status(response: Any) -> None:
        ok = getattr(response, "ok", None)
        status_code = getattr(response, "status_code", None)
        if ok is None:
            ok = status_code is not None and 200 <= int(status_code) < 300
        if ok:
            return
        payload: Any = None
        try:
            payload = response.json()
        except Exception:
            payload = None
        if isinstance(payload, Mapping):
            code = _to_int(payload.get("code"))
            message = payload.get("msg") or payload.get("message") or "unknown error"
            raise BinanceFuturesAPIError(
                f"Binance futures error {code}: {message}",
                code=code,
                status_code=status_code,
            )
        text = getattr(response, "text", "")
        raise BinanceFuturesAPIError(
            f"Binance futures HTTP {status_code}: {str(text)[:200]}",
            status_code=status_code,
        )

    @staticmethod
    def _raise_if_error_payload(payload: Any, status_code: Optional[int] = None) -> None:
        """Raise when a 2xx response body carries a negative Binance error code."""
        if not isinstance(payload, Mapping) or "code" not in payload or "msg" not in payload:
            return
        code = _to_int(payload.get("code"))
        if code is None or code >= 0:
            return
        raise BinanceFuturesAPIError(
            f"Binance futures error {code}: {payload.get('msg')}",
            code=code,
            status_code=status_code,
        )

    def _request_json(
        self,
        method: str,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        attempts: int = 1,
        retry_backoff: float = 0.0,
    ) -> Any:
        """Send one request through the session and return decoded JSON.

        When ``attempts > 1``, timeouts, connection errors, and 5xx responses
        are retried with exponential backoff before raising
        :class:`BinanceFuturesAPIError`.
        """
        kwargs: Dict[str, Any] = {"timeout": self.timeout if timeout is None else timeout}
        if params is not None:
            kwargs["params"] = params
        if headers is not None:
            kwargs["headers"] = headers
        total_attempts = max(1, int(attempts))
        last_error: Optional[BinanceFuturesAPIError] = None
        for attempt in range(1, total_attempts + 1):
            can_retry = attempt < total_attempts
            try:
                helper = getattr(self.session, method.lower(), None)
                if callable(helper):
                    response = helper(url, **kwargs)
                else:
                    response = self.session.request(method, url, **kwargs)
            except RETRYABLE_REQUEST_ERRORS as exc:
                last_error = BinanceFuturesAPIError(
                    f"Binance futures request failed after {attempt} attempt(s): {exc}"
                )
                if not can_retry:
                    raise last_error from exc
                _sleep(retry_backoff * (2 ** (attempt - 1)))
                continue
            status_code = getattr(response, "status_code", None)
            if can_retry and status_code is not None and int(status_code) >= 500:
                last_error = BinanceFuturesAPIError(
                    f"Binance futures HTTP {status_code} after {attempt} attempt(s)",
                    status_code=int(status_code),
                )
                _sleep(retry_backoff * (2 ** (attempt - 1)))
                continue
            self._raise_for_status(response)
            payload = response.json()
            self._raise_if_error_payload(payload, status_code)
            return payload
        if last_error is not None:
            raise last_error
        raise BinanceFuturesAPIError("Binance futures request failed")

    def _public_get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """Call a public market-data endpoint with bounded retries."""
        return self._request_json(
            "GET",
            f"{self.base_url}{path}",
            params=params or {},
            timeout=self.public_timeout,
            attempts=PUBLIC_ATTEMPTS,
            retry_backoff=PUBLIC_RETRY_BACKOFF,
        )

    def _signed_request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Call a signed endpoint with timestamp, recvWindow, and HMAC signature."""
        self._require_keys()
        payload = dict(params or {})
        payload["timestamp"] = _now_ms()
        payload.setdefault("recvWindow", DEFAULT_RECV_WINDOW)
        query = urlencode(payload)
        signature = self._signature(query)
        url = f"{self.base_url}{path}?{query}&signature={signature}"
        return self._request_json(method, url, headers={"X-MBX-APIKEY": str(self.api_key)})

    # ------------------------------------------------------------ market data
    def fetch_candles_range(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: Optional[int] = None,
    ) -> pd.DataFrame:
        """Fetch closed klines with open time in ``[start_ms, end_ms]``.

        Paginates ``/fapi/v1/klines`` at 1,500 bars per request, drops any bar
        whose close time is at or after the current time, and returns OHLCV
        columns indexed by UTC open time.
        """
        ticker = str(symbol).upper()
        if not ticker:
            raise ValueError("symbol is required")
        start = max(0, int(start_ms))
        now_ms = _now_ms()
        requested_end = int(end_ms) if end_ms is not None else now_ms
        end = min(requested_end, now_ms)
        if end < start:
            return _empty_ohlcv()
        rows: List[Any] = []
        cursor = start
        while cursor <= end:
            batch = self._public_get(
                "/fapi/v1/klines",
                {
                    "symbol": ticker,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": end,
                    "limit": KLINE_LIMIT,
                },
            )
            if not batch:
                break
            rows.extend(batch)
            try:
                last_open = int(batch[-1][0])
            except (IndexError, TypeError, ValueError):
                break
            next_cursor = last_open + 1
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(batch) < KLINE_LIMIT:
                break
        return _rows_to_frame(rows, start_ms=start, end_ms=requested_end, now_ms=now_ms)

    def fetch_closed_candles(self, symbol: str, interval: str, limit: int) -> pd.DataFrame:
        """Return the most recent ``limit`` closed candles for ``symbol``."""
        count = int(limit)
        if count <= 0:
            raise ValueError(f"limit must be positive, got {limit!r}")
        now_ms = _now_ms()
        start_ms = now_ms - _interval_to_ms(interval) * (count + 1)
        frame = self.fetch_candles_range(symbol, interval, start_ms, None)
        if frame.empty:
            raise RuntimeError(
                f"No closed Binance futures candles returned for {symbol} {interval}"
            )
        return frame.tail(count)

    def _load_exchange_info(self) -> Dict[str, Any]:
        """Load and cache ``/fapi/v1/exchangeInfo`` in memory."""
        if self._exchange_info is None:
            payload = self._public_get("/fapi/v1/exchangeInfo")
            if not isinstance(payload, Mapping):
                raise BinanceFuturesAPIError("Unexpected Binance futures exchangeInfo payload")
            symbols: Dict[str, Dict[str, Any]] = {}
            for entry in payload.get("symbols") or []:
                if isinstance(entry, Mapping) and entry.get("symbol"):
                    symbols[str(entry["symbol"]).upper()] = dict(entry)
            if not symbols:
                raise BinanceFuturesAPIError("Binance futures exchangeInfo returned no symbols")
            self._exchange_info = dict(payload)
            self._symbols = symbols
        return self._exchange_info

    def get_instrument(self, symbol: str) -> Instrument:
        """Return quantity, notional, and price filters for a futures symbol.

        Market orders must satisfy both ``LOT_SIZE`` and ``MARKET_LOT_SIZE``
        when both are published, so the stricter (larger) positive step and
        minimum quantity are used.
        """
        ticker = str(symbol).upper()
        self._load_exchange_info()
        entry = self._symbols.get(ticker)
        if entry is None:
            raise BinanceFuturesAPIError(f"Unknown Binance futures symbol: {symbol}")
        filters = {
            str(item.get("filterType")): item
            for item in entry.get("filters") or []
            if isinstance(item, Mapping) and item.get("filterType")
        }
        lot = filters.get("LOT_SIZE") or {}
        market_lot = filters.get("MARKET_LOT_SIZE") or {}
        price_filter = filters.get("PRICE_FILTER") or {}
        notional_filter = filters.get("MIN_NOTIONAL") or filters.get("NOTIONAL") or {}

        steps = [
            value
            for value in (_to_float(lot.get("stepSize")), _to_float(market_lot.get("stepSize")))
            if value > 0
        ]
        if steps:
            step_size = max(steps)
        else:
            precision = _to_int(entry.get("quantityPrecision"))
            step_size = 10.0 ** (-precision) if precision is not None and precision >= 0 else 0.001
        minimums = [
            value
            for value in (_to_float(lot.get("minQty")), _to_float(market_lot.get("minQty")))
            if value > 0
        ]
        min_qty = max(minimums) if minimums else 0.0
        min_notional = _to_float(notional_filter.get("minNotional"))
        if min_notional <= 0:
            min_notional = _to_float(notional_filter.get("notional"))
        return Instrument(
            symbol=str(entry.get("symbol") or ticker),
            base=str(entry.get("baseAsset") or ""),
            quote=str(entry.get("quoteAsset") or ""),
            step_size=step_size,
            min_qty=min_qty,
            min_notional=min_notional,
            price_tick=_to_float(price_filter.get("tickSize")),
        )

    def get_mark_prices(
        self, symbols: Optional[Iterable[str]] = None
    ) -> Dict[str, Dict[str, float]]:
        """Return mark price and funding metadata keyed by symbol.

        Each value has float fields ``markPrice``, ``lastFundingRate``, and
        ``nextFundingTime``. When ``symbols`` is given, only those symbols are
        returned.
        """
        payload = self._public_get("/fapi/v1/premiumIndex")
        if isinstance(payload, Mapping):
            entries: List[Any] = [payload]
        elif isinstance(payload, list):
            entries = payload
        else:
            entries = []
        wanted: Optional[set] = None
        if symbols is not None:
            if isinstance(symbols, str):
                wanted = {symbols.upper()}
            else:
                wanted = {str(item).upper() for item in symbols}
        prices: Dict[str, Dict[str, float]] = {}
        for item in entries:
            if not isinstance(item, Mapping):
                continue
            ticker = str(item.get("symbol") or "").upper()
            if not ticker:
                continue
            if wanted is not None and ticker not in wanted:
                continue
            prices[ticker] = {
                "markPrice": _to_float(item.get("markPrice")),
                "lastFundingRate": _to_float(item.get("lastFundingRate")),
                "nextFundingTime": _to_float(item.get("nextFundingTime")),
            }
        return prices

    # -------------------------------------------------------- account/position
    def _fetch_account_payload(self) -> Dict[str, Any]:
        """Return the raw account payload, preferring v3 with a v2 fallback."""
        last_error: Optional[BinanceFuturesAPIError] = None
        for path in ("/fapi/v3/account", "/fapi/v2/account"):
            try:
                payload = self._signed_request("GET", path)
            except BinanceFuturesAPIError as exc:
                last_error = exc
                continue
            if isinstance(payload, Mapping):
                return dict(payload)
            last_error = BinanceFuturesAPIError(
                f"Unexpected account payload from {path}: {type(payload).__name__}"
            )
        if last_error is not None:
            raise last_error
        raise BinanceFuturesAPIError("Unable to load Binance futures account information")

    def _fetch_position_risk(self) -> List[Dict[str, Any]]:
        """Return raw position rows from positionRisk, trying v2 then v3."""
        last_error: Optional[BinanceFuturesAPIError] = None
        for path in ("/fapi/v2/positionRisk", "/fapi/v3/positionRisk"):
            try:
                payload = self._signed_request("GET", path)
            except BinanceFuturesAPIError as exc:
                last_error = exc
                continue
            if isinstance(payload, list):
                return [dict(item) for item in payload if isinstance(item, Mapping)]
            if isinstance(payload, Mapping) and payload.get("symbol"):
                return [dict(payload)]
        if last_error is not None:
            raise last_error
        raise BinanceFuturesAPIError("Unable to load Binance futures position risk")

    def _fill_missing_mark_prices(
        self, positions: Dict[str, Dict[str, float]]
    ) -> Dict[str, Dict[str, float]]:
        """Fill missing position mark prices from public premiumIndex data."""
        missing = [symbol for symbol, position in positions.items() if position["mark_price"] <= 0]
        if not missing:
            return positions
        try:
            marks = self.get_mark_prices(missing)
        except BinanceFuturesAPIError:
            return positions
        for symbol in missing:
            mark_price = _to_float((marks.get(symbol) or {}).get("markPrice"))
            if mark_price > 0:
                positions[symbol]["mark_price"] = mark_price
        return positions

    def get_account(self) -> Dict[str, Any]:
        """Return normalized futures account balances and non-zero positions.

        Tries ``/fapi/v3/account`` then ``/fapi/v2/account``. When the account
        payload carries no positions, positions are loaded from
        ``/fapi/v2/positionRisk`` (or v3). ``equity`` uses
        ``totalMarginBalance`` when present, else wallet balance plus unrealized
        PnL. Account position rows omit ``markPrice``, so missing mark prices
        are filled best-effort from the public ``/fapi/v1/premiumIndex``
        endpoint; a failure leaves ``mark_price`` at ``0.0``.
        """
        payload = self._fetch_account_payload()
        raw_positions = payload.get("positions")
        if not raw_positions:
            raw_positions = self._fetch_position_risk()
        positions = self._fill_missing_mark_prices(_normalize_positions(raw_positions))
        # Newer v3 account payloads can omit entryPrice/markPrice on position
        # rows. Merge those fields from positionRisk when needed so account
        # views and diagnostics show real entry prices.
        if positions and any(not position.get("entry_price") for position in positions.values()):
            try:
                risk_positions = _normalize_positions(self._fetch_position_risk())
            except BinanceFuturesAPIError:
                risk_positions = {}
            for symbol, risk_row in risk_positions.items():
                position = positions.get(symbol)
                if not position:
                    continue
                for field in ("entry_price", "mark_price", "unrealized_pnl", "leverage"):
                    if not position.get(field) and risk_row.get(field):
                        position[field] = risk_row[field]
        assets = [item for item in payload.get("assets") or [] if isinstance(item, Mapping)]

        if _has_value(payload, "totalWalletBalance"):
            wallet_balance = _to_float(payload.get("totalWalletBalance"))
        else:
            wallet_balance = sum(_to_float(item.get("walletBalance")) for item in assets)
        if _has_value(payload, "availableBalance"):
            available_balance = _to_float(payload.get("availableBalance"))
        else:
            available_balance = sum(_to_float(item.get("availableBalance")) for item in assets)
        if _has_value(payload, "totalUnrealizedProfit"):
            unrealized_pnl = _to_float(payload.get("totalUnrealizedProfit"))
        else:
            unrealized_pnl = sum(position["unrealized_pnl"] for position in positions.values())
        if _has_value(payload, "totalMarginBalance"):
            equity = _to_float(payload.get("totalMarginBalance"))
        else:
            equity = wallet_balance + unrealized_pnl
        initial_margin = _to_float(payload.get("totalInitialMargin"))
        if not _has_value(payload, "totalInitialMargin"):
            initial_margin = sum(
                _to_float(item.get("initialMargin"))
                for item in raw_positions
                if isinstance(item, Mapping)
            )
        maint_margin = _to_float(payload.get("totalMaintMargin"))
        if not _has_value(payload, "totalMaintMargin"):
            maint_margin = sum(
                _to_float(item.get("maintMargin"))
                for item in raw_positions
                if isinstance(item, Mapping)
            )
        return {
            "wallet_balance": wallet_balance,
            "available_balance": available_balance,
            "equity": equity,
            "unrealized_pnl": unrealized_pnl,
            "total_initial_margin": initial_margin,
            "total_maint_margin": maint_margin,
            "positions": positions,
        }

    def get_balances(self) -> Dict[str, Balance]:
        """Return futures asset balances keyed by asset.

        ``free`` maps to the account asset's ``availableBalance`` and ``locked``
        to ``walletBalance - availableBalance`` (floored at zero), so
        ``Balance.total`` is the wallet balance under normal margin usage.
        """
        payload = self._fetch_account_payload()
        balances: Dict[str, Balance] = {}
        for item in payload.get("assets") or []:
            if not isinstance(item, Mapping):
                continue
            asset = str(item.get("asset") or "").strip()
            if not asset:
                continue
            wallet = _to_float(item.get("walletBalance"))
            if _has_value(item, "availableBalance"):
                available = _to_float(item.get("availableBalance"))
            else:
                available = wallet
            balances[asset] = Balance(
                asset=asset,
                free=available,
                locked=max(wallet - available, 0.0),
            )
        return balances

    def get_position_details(
        self, symbols: Optional[Iterable[str]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """Return richer open-position fields from positionRisk (for dashboards)."""
        wanted = None
        if symbols is not None:
            wanted = {str(item).upper() for item in symbols}
        rows = self._fetch_position_risk()
        details: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            symbol = str(row.get("symbol") or "").upper()
            amount = _to_float(row.get("positionAmt"))
            if not symbol or abs(amount) <= 0:
                continue
            if wanted is not None and symbol not in wanted:
                continue
            details[symbol] = {
                "position_amt": amount,
                "entry_price": _to_float(row.get("entryPrice")),
                "mark_price": _to_float(row.get("markPrice")),
                "unrealized_pnl": _to_float(
                    row.get("unRealizedProfit", row.get("unrealizedProfit"))
                ),
                "leverage": _to_float(row.get("leverage")),
                "liquidation_price": _to_float(row.get("liquidationPrice")),
                "notional": _to_float(row.get("notional")),
                "initial_margin": _to_float(
                    row.get("positionInitialMargin", row.get("initialMargin"))
                ),
                "maint_margin": _to_float(row.get("maintenanceMargin", row.get("maintMargin"))),
                "margin_type": row.get("marginType"),
                "isolated": row.get("isolated"),
            }
        return details

    # ---------------------------------------------------------------- trading
    def place_market_order(self, request: OrderRequest) -> OrderResult:
        """Place a one-way USDⓈ-M market order and normalize the response.

        Uses ``newOrderRespType=RESULT``. ``reduceOnly=true`` is added only for
        reduce-only requests; ``positionSide`` is never sent (one-way mode).
        """
        symbol = str(request.symbol).upper()
        side = str(request.side).upper()
        if side not in ("BUY", "SELL"):
            raise ValueError(f"Unsupported order side: {request.side}")
        instrument = self.get_instrument(symbol)
        quantity = format_quantity(request.quantity, instrument.step_size)
        params: Dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "quantity": quantity,
            "newClientOrderId": request.client_order_id,
            "newOrderRespType": "RESULT",
        }
        if request.reduce_only:
            params["reduceOnly"] = "true"
        payload = self._signed_request("POST", "/fapi/v1/order", params)
        if not isinstance(payload, Mapping):
            raise BinanceFuturesAPIError("Unexpected Binance futures order response")
        return _parse_order(payload, request.client_order_id)

    def get_order(self, symbol: str, client_order_id: str) -> Optional[OrderResult]:
        """Look up an order by client order ID; return ``None`` when absent."""
        try:
            payload = self._signed_request(
                "GET",
                "/fapi/v1/order",
                {"symbol": str(symbol).upper(), "origClientOrderId": client_order_id},
            )
        except BinanceFuturesAPIError as exc:
            if _to_int(exc.code) == -2013:
                return None
            raise
        if not isinstance(payload, Mapping):
            raise BinanceFuturesAPIError("Unexpected Binance futures order response")
        return _parse_order(payload, client_order_id)

    def get_open_orders(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return open futures orders, optionally filtered to one symbol."""
        params: Dict[str, Any] = {}
        if symbol:
            params["symbol"] = str(symbol).upper()
        payload = self._signed_request("GET", "/fapi/v1/openOrders", params)
        return list(payload) if isinstance(payload, list) else []

    def get_recent_trades(
        self, symbol: Optional[str] = None, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Return recent futures account trades via ``/fapi/v1/userTrades``."""
        params: Dict[str, Any] = {}
        if symbol:
            params["symbol"] = str(symbol).upper()
        params["limit"] = max(1, min(int(limit), 1000))
        payload = self._signed_request("GET", "/fapi/v1/userTrades", params)
        return list(payload) if isinstance(payload, list) else []

    def get_income(
        self,
        *,
        income_type: Optional[str] = None,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        """Return futures account income rows, e.g. realized FUNDING_FEE payments."""
        params: Dict[str, Any] = {"limit": max(1, min(int(limit), 1000))}
        if income_type:
            params["incomeType"] = str(income_type)
        if start_ms is not None:
            params["startTime"] = int(start_ms)
        if end_ms is not None:
            params["endTime"] = int(end_ms)
        payload = self._signed_request("GET", "/fapi/v1/income", params)
        return list(payload) if isinstance(payload, list) else []

    def get_position_mode(self) -> str:
        """Return ``"one_way"``, ``"hedge"``, or ``"unknown"``.

        Reads ``dualSidePosition`` from ``/fapi/v1/positionSide/dual`` and
        returns ``"unknown"`` on any API error or unexpected payload. Missing
        API credentials raise :class:`BinanceFuturesAPIError` instead.
        """
        self._require_keys()
        try:
            payload = self._signed_request("GET", "/fapi/v1/positionSide/dual")
        except BinanceFuturesAPIError:
            return "unknown"
        if not isinstance(payload, Mapping):
            return "unknown"
        dual = _to_bool(payload.get("dualSidePosition"))
        if dual is None:
            return "unknown"
        return "hedge" if dual else "one_way"

    def set_leverage(self, symbol: str, leverage: int) -> Dict[str, Any]:
        """Set leverage for a symbol and return the raw response."""
        try:
            level = int(leverage)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid leverage: {leverage!r}") from exc
        if level <= 0:
            raise ValueError(f"Leverage must be positive, got {leverage!r}")
        payload = self._signed_request(
            "POST",
            "/fapi/v1/leverage",
            {"symbol": str(symbol).upper(), "leverage": level},
        )
        if not isinstance(payload, Mapping):
            raise BinanceFuturesAPIError("Unexpected Binance futures leverage response")
        return dict(payload)
