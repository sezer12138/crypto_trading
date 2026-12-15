"""Unit tests for the Binance USDⓈ-M futures testnet adapter (no network)."""

import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hf.live import binance_futures as futures
from hf.live.binance_futures import (
    BinanceFuturesAPIError,
    BinanceFuturesClient,
    format_quantity,
)
from live.models import Balance, Instrument, OrderRequest

HOUR_MS = 3_600_000
NOW_MS = 1_700_000_000_000
TESTNET_URL = "https://testnet.binancefuture.com"
LIVE_URL = "https://fapi.binance.com"


class FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, payload=None, status_code: int = 200, text=None):
        self._payload = payload
        self.status_code = status_code
        if text is not None:
            self.text = text
        elif payload is None:
            self.text = ""
        else:
            self.text = json.dumps(payload)
        self.ok = 200 <= status_code < 300

    def json(self):
        if self._payload is None:
            raise ValueError("response has no JSON body")
        return self._payload


class FakeSession:
    """Records HTTP calls and routes them to an in-memory handler."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def _call(self, method, url, params=None, headers=None, timeout=None):
        self.calls.append(
            {
                "method": method,
                "url": url,
                "params": params,
                "headers": headers or {},
                "timeout": timeout,
            }
        )
        return self.handler(method, url, params or {}, headers or {})

    def get(self, url, params=None, headers=None, timeout=None):
        return self._call("GET", url, params=params, headers=headers, timeout=timeout)

    def post(self, url, params=None, headers=None, timeout=None):
        return self._call("POST", url, params=params, headers=headers, timeout=timeout)

    def request(self, method, url, params=None, headers=None, timeout=None):
        return self._call(method, url, params=params, headers=headers, timeout=timeout)


def make_client(handler, **kwargs):
    """Return a client backed by a FakeSession plus the session for assertions."""
    session = FakeSession(handler)
    client = BinanceFuturesClient(api_key="key", api_secret="secret", session=session, **kwargs)
    return client, session


def split_signed(url: str):
    """Split a signed URL into (path, query dict, signature, raw signed query)."""
    parsed = urlparse(url)
    raw = parsed.query
    raw_query, separator, signature = raw.rpartition("&signature=")
    if not separator:
        return parsed.path, parse_qs(raw), "", raw
    query = {key: values[-1] for key, values in parse_qs(raw_query, keep_blank_values=True).items()}
    return parsed.path, query, signature, raw_query


def _kline(open_ms: int, close_ms: int, price: float):
    """Build a raw USDⓈ-M kline row."""
    return [
        open_ms,
        str(price),
        str(price + 1.0),
        str(price - 1.0),
        str(price + 0.5),
        "12.5",
        close_ms,
        "1000.0",
        10,
        "6.0",
        "600.0",
        "0",
    ]


EXCHANGE_INFO = {
    "timezone": "UTC",
    "symbols": [
        {
            "symbol": "BTCUSDT",
            "baseAsset": "BTC",
            "quoteAsset": "USDT",
            "quantityPrecision": 4,
            "pricePrecision": 1,
            "filters": [
                {
                    "filterType": "PRICE_FILTER",
                    "tickSize": "0.10",
                    "minPrice": "261.10",
                    "maxPrice": "809484",
                },
                {
                    "filterType": "LOT_SIZE",
                    "stepSize": "0.0001",
                    "minQty": "0.0001",
                    "maxQty": "1000",
                },
                {
                    "filterType": "MARKET_LOT_SIZE",
                    "stepSize": "0.0001",
                    "minQty": "0.0001",
                    "maxQty": "120",
                },
                {"filterType": "MIN_NOTIONAL", "notional": "50"},
            ],
        },
        {
            "symbol": "ETHUSDT",
            "baseAsset": "ETH",
            "quoteAsset": "USDT",
            "filters": [
                {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.01", "minQty": "0.01"},
                {"filterType": "MIN_NOTIONAL", "minNotional": "20"},
            ],
        },
    ],
}


def _premium_payload(marks):
    """Build a premiumIndex response list from ``{symbol: mark_price}``."""
    return [
        {
            "symbol": symbol,
            "markPrice": str(price),
            "lastFundingRate": "0.0001",
            "nextFundingTime": 1797264000000,
        }
        for symbol, price in marks.items()
    ]


def _account_payload(include_positions: bool = True):
    payload = {
        "totalInitialMargin": "120.5",
        "totalMaintMargin": "24.1",
        "totalWalletBalance": "1000.0",
        "totalUnrealizedProfit": "15.0",
        "totalMarginBalance": "1015.0",
        "availableBalance": "890.0",
        "assets": [
            {
                "asset": "USDT",
                "walletBalance": "1000.0",
                "availableBalance": "890.0",
                "unrealizedProfit": "15.0",
            },
            {
                "asset": "BNB",
                "walletBalance": "0.0",
                "availableBalance": "0.0",
                "unrealizedProfit": "0.0",
            },
        ],
    }
    if include_positions:
        payload["positions"] = [
            {
                "symbol": "BTCUSDT",
                "positionSide": "BOTH",
                "positionAmt": "0.010",
                "entryPrice": "45000.0",
                "leverage": "10",
                "unrealizedProfit": "15.0",
            },
            {
                "symbol": "ETHUSDT",
                "positionSide": "BOTH",
                "positionAmt": "0.000",
                "entryPrice": "0.0",
                "leverage": "5",
                "unrealizedProfit": "0.0",
            },
        ]
    return payload


# --------------------------------------------------------------------- signing


def test_signature_matches_known_vector():
    client = BinanceFuturesClient(api_secret="secret")
    assert (
        client._signature("symbol=BTCUSDT&timestamp=1")
        == "ef9d3d77a34d9a13a21a4c2d7f3e8cb091888a74ca62b5b62f430e78eded95ba"
    )


def test_base_url_defaults_and_env_overrides(monkeypatch):
    monkeypatch.delenv("BINANCE_FUTURES_TESTNET_BASE", raising=False)
    monkeypatch.delenv("BINANCE_FUTURES_BASE", raising=False)
    assert BinanceFuturesClient().base_url == TESTNET_URL
    assert BinanceFuturesClient(testnet=False).base_url == LIVE_URL

    monkeypatch.setenv("BINANCE_FUTURES_TESTNET_BASE", "https://testnet.example/")
    monkeypatch.setenv("BINANCE_FUTURES_BASE", "https://live.example/")
    assert BinanceFuturesClient().base_url == "https://testnet.example"
    assert BinanceFuturesClient(testnet=False).base_url == "https://live.example"

    explicit = BinanceFuturesClient(testnet=False, base_url="https://explicit.example/")
    assert explicit.base_url == "https://explicit.example"


def test_signed_request_adds_key_timestamp_recv_window_and_signature(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)

    def handler(method, url, params, headers):
        return FakeResponse({"dualSidePosition": False})

    client, session = make_client(handler)
    assert client.get_position_mode() == "one_way"
    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["method"] == "GET"
    assert call["url"].startswith(f"{TESTNET_URL}/fapi/v1/positionSide/dual?")
    assert call["headers"] == {"X-MBX-APIKEY": "key"}
    path, query, signature, raw_query = split_signed(call["url"])
    assert path == "/fapi/v1/positionSide/dual"
    assert query["timestamp"] == str(NOW_MS)
    assert query["recvWindow"] == "5000"
    assert signature == client._signature(raw_query)


def test_base_url_used_for_live_and_explicit_overrides(monkeypatch):
    monkeypatch.delenv("BINANCE_FUTURES_BASE", raising=False)
    session = FakeSession(lambda *args: FakeResponse([]))
    client = BinanceFuturesClient(api_key="k", api_secret="s", testnet=False, session=session)
    client.get_mark_prices()
    assert session.calls[0]["url"].startswith(f"{LIVE_URL}/fapi/v1/premiumIndex")


def test_private_endpoints_require_api_keys():
    urls = []

    def handler(method, url, params, headers):
        urls.append(urlparse(url).path)
        if urlparse(url).path == "/fapi/v1/exchangeInfo":
            return FakeResponse(EXCHANGE_INFO)
        return FakeResponse({})

    session = FakeSession(handler)
    client = BinanceFuturesClient(session=session)
    for call in (
        client.get_account,
        client.get_balances,
        client.get_position_mode,
        lambda: client.get_open_orders(),
        lambda: client.get_recent_trades(),
        lambda: client.set_leverage("BTCUSDT", 5),
    ):
        with pytest.raises(BinanceFuturesAPIError, match="API key and secret"):
            call()
    with pytest.raises(BinanceFuturesAPIError, match="API key and secret"):
        client.place_market_order(OrderRequest("BTCUSDT", "BUY", 0.01, "cid"))
    # Only the public exchangeInfo call for the order attempt should reach HTTP.
    assert urls == ["/fapi/v1/exchangeInfo"]


# ----------------------------------------------------------------------- klines


def test_fetch_candles_range_paginates_at_1500_and_drops_unclosed_bars(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    last_open = NOW_MS - 1_800_000  # current bar opened 30 minutes ago
    start_open = last_open - 1504 * HOUR_MS
    bars = [
        _kline(start_open + index * HOUR_MS, start_open + (index + 1) * HOUR_MS - 1, 100.0 + index)
        for index in range(1505)
    ]

    def handler(method, url, params, headers):
        assert method == "GET"
        assert urlparse(url).path == "/fapi/v1/klines"
        start_time = int(params["startTime"])
        end_time = int(params["endTime"])
        limit = int(params["limit"])
        eligible = [row for row in bars if start_time <= row[0] <= end_time]
        return FakeResponse(eligible[:limit])

    client, session = make_client(handler)
    frame = client.fetch_candles_range("btcusdt", "1h", start_open)

    assert len(session.calls) == 2
    first = session.calls[0]["params"]
    second = session.calls[1]["params"]
    assert first["symbol"] == "BTCUSDT"
    assert first["interval"] == "1h"
    assert first["limit"] == 1500
    assert first["startTime"] == start_open
    assert first["endTime"] == NOW_MS
    assert second["startTime"] == bars[1499][0] + 1
    assert second["limit"] == 1500

    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert frame.index.name == "timestamp"
    assert str(frame.index.tz) == "UTC"
    assert frame.index.is_monotonic_increasing
    assert not frame.index.has_duplicates
    assert len(frame) == 1504  # the final bar is still open and must be dropped
    assert frame.index[0] == pd.Timestamp(start_open, unit="ms", tz="UTC")
    assert frame.index[-1] == pd.Timestamp(last_open - HOUR_MS, unit="ms", tz="UTC")
    assert frame["open"].iloc[0] == pytest.approx(100.0)
    assert frame["close"].iloc[0] == pytest.approx(100.5)
    assert frame["high"].iloc[0] == pytest.approx(101.0)
    assert frame["low"].iloc[0] == pytest.approx(99.0)
    assert frame["volume"].iloc[-1] == pytest.approx(12.5)


def test_fetch_candles_range_sorts_dedupes_and_honors_explicit_end(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    end_ms = NOW_MS - 10 * HOUR_MS
    start_ms = end_ms - 2 * HOUR_MS
    rows = [
        _kline(start_ms + 2 * HOUR_MS, start_ms + 3 * HOUR_MS - 1, 102.0),
        _kline(start_ms, start_ms + HOUR_MS - 1, 100.0),
        _kline(start_ms + HOUR_MS, start_ms + 2 * HOUR_MS - 1, 999.0),  # stale duplicate
        _kline(start_ms + HOUR_MS, start_ms + 2 * HOUR_MS - 1, 101.0),
        _kline(end_ms + HOUR_MS, end_ms + 2 * HOUR_MS - 1, 103.0),  # beyond endTime
    ]

    def handler(method, url, params, headers):
        start_time = int(params["startTime"])
        end_time = int(params["endTime"])
        assert end_time == end_ms
        return FakeResponse([row for row in rows if start_time <= row[0] <= end_time])

    client, session = make_client(handler)
    frame = client.fetch_candles_range("BTCUSDT", "1h", start_ms, end_ms)

    expected_index = [
        pd.Timestamp(start_ms + offset * HOUR_MS, unit="ms", tz="UTC") for offset in range(3)
    ]
    assert list(frame.index) == expected_index
    assert list(frame["close"]) == pytest.approx([100.5, 101.5, 102.5])
    assert len(session.calls) == 1


def test_fetch_candles_range_returns_empty_frame_without_data(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    client, session = make_client(lambda *args: FakeResponse([]))
    frame = client.fetch_candles_range("BTCUSDT", "1h", NOW_MS - HOUR_MS)
    assert frame.empty
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert str(frame.index.tz) == "UTC"
    assert len(session.calls) == 1

    future_client, future_session = make_client(lambda *args: FakeResponse([]))
    future_frame = future_client.fetch_candles_range("BTCUSDT", "1h", NOW_MS + HOUR_MS)
    assert future_frame.empty
    assert future_session.calls == []


def test_fetch_candles_range_drops_all_unclosed_bars(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    open_ms = NOW_MS - 60_000
    rows = [_kline(open_ms, open_ms + HOUR_MS - 1, 100.0)]
    client, _ = make_client(lambda *args: FakeResponse(rows))
    frame = client.fetch_candles_range("BTCUSDT", "1h", open_ms)
    assert frame.empty
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]


def test_fetch_closed_candles_returns_tail_and_handles_empty(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    current_open = NOW_MS - 1_800_000
    bars = [
        _kline(
            current_open - offset * HOUR_MS,
            current_open - offset * HOUR_MS + HOUR_MS - 1,
            50.0 + offset,
        )
        for offset in range(4, -1, -1)
    ]

    def handler(method, url, params, headers):
        start_time = int(params["startTime"])
        end_time = int(params["endTime"])
        return FakeResponse([row for row in bars if start_time <= row[0] <= end_time])

    client, session = make_client(handler)
    frame = client.fetch_closed_candles("BTCUSDT", "1h", 2)
    assert len(frame) == 2
    # current_open - offset * 1h => prices 52 and 51 for offsets 2 and 1
    assert list(frame["close"]) == pytest.approx([52.5, 51.5])
    assert len(session.calls) == 1

    empty_client, _ = make_client(lambda *args: FakeResponse([]))
    with pytest.raises(RuntimeError, match="No closed Binance futures candles"):
        empty_client.fetch_closed_candles("BTCUSDT", "1h", 5)
    with pytest.raises(ValueError, match="Unsupported Binance futures interval"):
        empty_client.fetch_closed_candles("BTCUSDT", "2x", 5)


# --------------------------------------------------------------------- retries


def test_public_requests_use_at_least_20s_timeout():
    assert BinanceFuturesClient().public_timeout == pytest.approx(20.0)
    assert BinanceFuturesClient(timeout=30.0).public_timeout == pytest.approx(30.0)
    client, session = make_client(lambda *args: FakeResponse([]))
    client.get_mark_prices()
    assert session.calls[0]["timeout"] == pytest.approx(20.0)
    assert client.timeout == 10.0  # signed requests keep the configured timeout


def test_public_get_retries_timeout_with_exponential_backoff(monkeypatch):
    sleeps = []
    monkeypatch.setattr(futures, "_sleep", sleeps.append)
    payload = [
        {
            "symbol": "BTCUSDT",
            "markPrice": "46916.7",
            "lastFundingRate": "0.0001",
            "nextFundingTime": 1797264000000,
        }
    ]
    attempts = {"count": 0}

    def handler(method, url, params, headers):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise requests.ReadTimeout("read timed out")
        return FakeResponse(payload)

    client, session = make_client(handler)
    prices = client.get_mark_prices()
    assert prices["BTCUSDT"]["markPrice"] == pytest.approx(46916.7)
    assert len(session.calls) == 3
    assert sleeps == [0.5, 1.0]


def test_public_get_retries_connection_error_and_5xx(monkeypatch):
    sleeps = []
    monkeypatch.setattr(futures, "_sleep", sleeps.append)
    attempts = {"count": 0}

    def handler(method, url, params, headers):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise requests.ConnectionError("connection reset by peer")
        if attempts["count"] == 2:
            return FakeResponse(None, status_code=503, text="Service Unavailable")
        return FakeResponse(EXCHANGE_INFO)

    client, session = make_client(handler)
    instrument = client.get_instrument("BTCUSDT")
    assert instrument.min_notional == pytest.approx(50.0)
    assert len(session.calls) == 3
    assert sleeps == [0.5, 1.0]


def test_public_get_raises_after_timeout_retries_exhausted(monkeypatch):
    sleeps = []
    monkeypatch.setattr(futures, "_sleep", sleeps.append)

    def handler(method, url, params, headers):
        raise requests.ReadTimeout("read timed out")

    client, session = make_client(handler)
    with pytest.raises(BinanceFuturesAPIError) as excinfo:
        client.get_mark_prices()
    assert len(session.calls) == 3
    assert sleeps == [0.5, 1.0]
    assert excinfo.value.code is None
    assert excinfo.value.status_code is None
    assert "after 3 attempt" in str(excinfo.value)


def test_public_get_raises_after_5xx_retries_exhausted(monkeypatch):
    sleeps = []
    monkeypatch.setattr(futures, "_sleep", sleeps.append)

    def handler(method, url, params, headers):
        return FakeResponse(None, status_code=502, text="Bad Gateway")

    client, session = make_client(handler)
    with pytest.raises(BinanceFuturesAPIError) as excinfo:
        client.get_mark_prices()
    assert len(session.calls) == 3
    assert sleeps == [0.5, 1.0]
    assert excinfo.value.code is None
    assert excinfo.value.status_code == 502


def test_public_get_does_not_retry_4xx(monkeypatch):
    sleeps = []
    monkeypatch.setattr(futures, "_sleep", sleeps.append)

    def handler(method, url, params, headers):
        return FakeResponse({"code": -1121, "msg": "Invalid symbol."}, status_code=400)

    client, session = make_client(handler)
    with pytest.raises(BinanceFuturesAPIError) as excinfo:
        client.get_mark_prices()
    assert len(session.calls) == 1
    assert sleeps == []
    assert excinfo.value.code == -1121
    assert excinfo.value.status_code == 400


def test_fetch_candles_range_retries_a_timed_out_page(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    sleeps = []
    monkeypatch.setattr(futures, "_sleep", sleeps.append)
    last_open = NOW_MS - 1_800_000
    start_open = last_open - 1504 * HOUR_MS
    bars = [
        _kline(start_open + index * HOUR_MS, start_open + (index + 1) * HOUR_MS - 1, 100.0 + index)
        for index in range(1505)
    ]
    attempts = {"count": 0}

    def handler(method, url, params, headers):
        attempts["count"] += 1
        if attempts["count"] == 2:
            # The second page times out once, as observed during the 20-symbol download.
            raise requests.ReadTimeout("read timed out")
        start_time = int(params["startTime"])
        end_time = int(params["endTime"])
        limit = int(params["limit"])
        eligible = [row for row in bars if start_time <= row[0] <= end_time]
        return FakeResponse(eligible[:limit])

    client, session = make_client(handler)
    frame = client.fetch_candles_range("BTCUSDT", "1h", start_open)
    assert len(session.calls) == 3
    assert sleeps == [0.5]
    assert session.calls[1]["params"]["startTime"] == session.calls[2]["params"]["startTime"]
    assert session.calls[1]["params"]["startTime"] == bars[1499][0] + 1
    assert len(frame) == 1504
    assert frame.index[-1] == pd.Timestamp(last_open - HOUR_MS, unit="ms", tz="UTC")
    assert not frame.index.has_duplicates


def test_order_post_is_not_retried_on_timeout(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    sleeps = []
    monkeypatch.setattr(futures, "_sleep", sleeps.append)
    order_attempts = {"count": 0}

    def handler(method, url, params, headers):
        if urlparse(url).path == "/fapi/v1/exchangeInfo":
            return FakeResponse(EXCHANGE_INFO)
        order_attempts["count"] += 1
        raise requests.ReadTimeout("order response timed out")

    client, _ = make_client(handler)
    with pytest.raises(BinanceFuturesAPIError, match="after 1 attempt"):
        client.place_market_order(OrderRequest("BTCUSDT", "BUY", 0.001, "cid"))
    assert order_attempts["count"] == 1
    assert sleeps == []


# ----------------------------------------------------------------- instrument


def test_get_instrument_parses_filters_and_caches_exchange_info():
    def handler(method, url, params, headers):
        assert urlparse(url).path == "/fapi/v1/exchangeInfo"
        return FakeResponse(EXCHANGE_INFO)

    client, session = make_client(handler)
    btc = client.get_instrument("btcusdt")
    assert isinstance(btc, Instrument)
    assert btc.symbol == "BTCUSDT"
    assert btc.base == "BTC"
    assert btc.quote == "USDT"
    assert btc.step_size == pytest.approx(0.0001)
    assert btc.min_qty == pytest.approx(0.0001)
    assert btc.min_notional == pytest.approx(50.0)
    assert btc.price_tick == pytest.approx(0.1)

    eth = client.get_instrument("ETHUSDT")
    # Adapter keeps the stricter positive step across LOT_SIZE and MARKET_LOT_SIZE.
    assert eth.step_size == pytest.approx(0.01)
    assert eth.min_qty == pytest.approx(0.01)
    assert eth.min_notional == pytest.approx(20.0)  # minNotional key fallback
    assert eth.price_tick == pytest.approx(0.01)

    with pytest.raises(BinanceFuturesAPIError, match="Unknown Binance futures symbol"):
        client.get_instrument("NOPEUSDT")
    assert len(session.calls) == 1  # exchangeInfo cached after first lookup


def test_get_instrument_uses_market_lot_when_lot_size_is_finer():
    # Mirrors testnet ARKUSDT, where MARKET_LOT_SIZE is finer than LOT_SIZE:
    # the stricter intersection keeps orders valid under both filters.
    info = {
        "symbols": [
            {
                "symbol": "ARKUSDT",
                "baseAsset": "ARK",
                "quoteAsset": "USDT",
                "filters": [
                    {"filterType": "LOT_SIZE", "stepSize": "3", "minQty": "3"},
                    {"filterType": "MARKET_LOT_SIZE", "stepSize": "1", "minQty": "1"},
                    {"filterType": "MIN_NOTIONAL", "notional": "5"},
                ],
            }
        ]
    }
    client, _ = make_client(lambda *args: FakeResponse(info))
    instrument = client.get_instrument("ARKUSDT")
    assert instrument.step_size == pytest.approx(3.0)
    assert instrument.min_qty == pytest.approx(3.0)
    assert instrument.price_tick == pytest.approx(0.0)


def test_get_instrument_falls_back_to_quantity_precision():
    info = {
        "symbols": [
            {
                "symbol": "SOLUSDT",
                "baseAsset": "SOL",
                "quoteAsset": "USDT",
                "quantityPrecision": 2,
                "filters": [{"filterType": "MIN_NOTIONAL", "notional": "5"}],
            }
        ]
    }
    client, _ = make_client(lambda *args: FakeResponse(info))
    instrument = client.get_instrument("SOLUSDT")
    assert instrument.step_size == pytest.approx(0.01)
    assert instrument.min_qty == pytest.approx(0.0)
    assert instrument.min_notional == pytest.approx(5.0)


# --------------------------------------------------------------- mark prices


def test_get_mark_prices_parses_fields_and_filters_symbols():
    payload = [
        {
            "symbol": "BTCUSDT",
            "markPrice": "46916.7",
            "lastFundingRate": "0.0001",
            "nextFundingTime": 1797264000000,
            "indexPrice": "46943.1",
        },
        {
            "symbol": "ETHUSDT",
            "markPrice": "2000.5",
            "lastFundingRate": "-0.0002",
            "nextFundingTime": "1797264000000",
        },
        {"symbol": "SOLUSDT", "markPrice": None, "lastFundingRate": "", "nextFundingTime": None},
    ]

    client, session = make_client(lambda *args: FakeResponse(payload))
    prices = client.get_mark_prices(["btcusdt", "ETHUSDT", "SOLUSDT"])
    assert set(prices) == {"BTCUSDT", "ETHUSDT", "SOLUSDT"}
    assert prices["BTCUSDT"] == {
        "markPrice": 46916.7,
        "lastFundingRate": 0.0001,
        "nextFundingTime": 1797264000000.0,
    }
    assert prices["ETHUSDT"]["markPrice"] == pytest.approx(2000.5)
    assert prices["SOLUSDT"] == {
        "markPrice": 0.0,
        "lastFundingRate": 0.0,
        "nextFundingTime": 0.0,
    }
    assert all(isinstance(value, float) for row in prices.values() for value in row.values())

    filtered = client.get_mark_prices(["ETHUSDT"])
    assert set(filtered) == {"ETHUSDT"}
    single = client.get_mark_prices("BTCUSDT")
    assert set(single) == {"BTCUSDT"}
    assert set(client.get_mark_prices()) == {"BTCUSDT", "ETHUSDT", "SOLUSDT"}
    assert urlparse(session.calls[0]["url"]).path == "/fapi/v1/premiumIndex"


def test_get_mark_prices_accepts_single_object_payload():
    payload = {
        "symbol": "BTCUSDT",
        "markPrice": "46916.7",
        "lastFundingRate": "0.0001",
        "nextFundingTime": 1797264000000,
    }
    client, _ = make_client(lambda *args: FakeResponse(payload))
    prices = client.get_mark_prices()
    assert prices == {
        "BTCUSDT": {
            "markPrice": 46916.7,
            "lastFundingRate": 0.0001,
            "nextFundingTime": 1797264000000.0,
        }
    }


# -------------------------------------------------------------------- account


def test_get_account_uses_v3_payload_and_keeps_only_nonzero_positions():
    def handler(method, url, params, headers):
        path = urlparse(url).path
        if path == "/fapi/v1/premiumIndex":
            return FakeResponse(_premium_payload({"BTCUSDT": 46000.0}))
        assert path == "/fapi/v3/account"
        assert method == "GET"
        return FakeResponse(_account_payload())

    client, session = make_client(handler)
    account = client.get_account()
    assert account["wallet_balance"] == pytest.approx(1000.0)
    assert account["available_balance"] == pytest.approx(890.0)
    assert account["equity"] == pytest.approx(1015.0)
    assert account["unrealized_pnl"] == pytest.approx(15.0)
    assert account["total_initial_margin"] == pytest.approx(120.5)
    assert account["total_maint_margin"] == pytest.approx(24.1)
    assert set(account["positions"]) == {"BTCUSDT"}
    assert account["positions"]["BTCUSDT"] == pytest.approx(
        {
            "position_amt": 0.01,
            "entry_price": 45000.0,
            "mark_price": 46000.0,  # filled from public premiumIndex
            "unrealized_pnl": 15.0,
            "leverage": 10.0,
        }
    )
    assert [urlparse(call["url"]).path for call in session.calls] == [
        "/fapi/v3/account",
        "/fapi/v1/premiumIndex",
    ]


def test_get_account_merges_entry_price_from_position_risk_when_v3_omits_it():
    payload = _account_payload()
    payload["positions"][0].pop("entryPrice")
    risk_rows = [
        {
            "symbol": "BTCUSDT",
            "positionSide": "BOTH",
            "positionAmt": "0.010",
            "entryPrice": "45000",
            "markPrice": "46000",
            "unRealizedProfit": "15.0",
            "leverage": "10",
        }
    ]

    def handler(method, url, params, headers):
        path = urlparse(url).path
        if path == "/fapi/v3/account":
            return FakeResponse(payload)
        if path == "/fapi/v1/premiumIndex":
            return FakeResponse(_premium_payload({"BTCUSDT": 46000.0}))
        if path == "/fapi/v2/positionRisk":
            return FakeResponse(risk_rows)
        raise AssertionError(f"unexpected call: {path}")

    client, session = make_client(handler)
    account = client.get_account()
    position = account["positions"]["BTCUSDT"]
    assert position["entry_price"] == pytest.approx(45000.0)
    assert position["mark_price"] == pytest.approx(46000.0)
    assert position["leverage"] == pytest.approx(10.0)
    assert [urlparse(call["url"]).path for call in session.calls] == [
        "/fapi/v3/account",
        "/fapi/v1/premiumIndex",
        "/fapi/v2/positionRisk",
    ]


def test_get_account_falls_back_to_v2_when_v3_fails():
    def handler(method, url, params, headers):
        path = urlparse(url).path
        if path == "/fapi/v2/account":
            return FakeResponse(_account_payload())
        if path == "/fapi/v1/premiumIndex":
            return FakeResponse(_premium_payload({"BTCUSDT": 46000.0}))
        return FakeResponse({"code": -1121, "msg": "Invalid symbol."}, status_code=400)

    client, session = make_client(handler)
    account = client.get_account()
    assert account["equity"] == pytest.approx(1015.0)
    assert set(account["positions"]) == {"BTCUSDT"}
    assert [urlparse(call["url"]).path for call in session.calls] == [
        "/fapi/v3/account",
        "/fapi/v2/account",
        "/fapi/v1/premiumIndex",
    ]


def test_get_account_raises_when_v3_and_v2_both_fail():
    def handler(method, url, params, headers):
        return FakeResponse(
            {"code": -2015, "msg": "Invalid API-key, IP, or permissions for action."},
            status_code=401,
        )

    client, session = make_client(handler)
    with pytest.raises(BinanceFuturesAPIError) as excinfo:
        client.get_account()
    assert excinfo.value.code == -2015
    assert excinfo.value.status_code == 401
    assert [urlparse(call["url"]).path for call in session.calls] == [
        "/fapi/v3/account",
        "/fapi/v2/account",
    ]


def test_get_account_uses_position_risk_when_account_has_no_positions():
    account_payload = _account_payload(include_positions=False)
    del account_payload["totalMarginBalance"]  # exercise equity fallback
    position_rows = [
        {
            "symbol": "BTCUSDT",
            "positionSide": "BOTH",
            "positionAmt": "0.01",
            "entryPrice": "45000",
            "markPrice": "46000",
            "unRealizedProfit": "10.0",  # positionRisk capital-R field
            "leverage": "10",
        },
        {
            "symbol": "ETHUSDT",
            "positionSide": "BOTH",
            "positionAmt": "0",
            "entryPrice": "0",
            "markPrice": "2000",
            "unRealizedProfit": "0",
            "leverage": "5",
        },
    ]

    def handler(method, url, params, headers):
        path = urlparse(url).path
        if path == "/fapi/v3/account":
            return FakeResponse(account_payload)
        if path == "/fapi/v2/positionRisk":
            return FakeResponse(position_rows)
        raise AssertionError(f"unexpected call: {path}")

    client, session = make_client(handler)
    account = client.get_account()
    assert [urlparse(call["url"]).path for call in session.calls] == [
        "/fapi/v3/account",
        "/fapi/v2/positionRisk",
    ]
    # totalMarginBalance is absent -> totalWalletBalance + totalUnrealizedProfit.
    assert account["equity"] == pytest.approx(1015.0)
    assert set(account["positions"]) == {"BTCUSDT"}
    assert account["positions"]["BTCUSDT"] == pytest.approx(
        {
            "position_amt": 0.01,
            "entry_price": 45000.0,
            "mark_price": 46000.0,
            "unrealized_pnl": 10.0,
            "leverage": 10.0,
        }
    )


def test_get_account_retries_position_risk_v3_when_v2_fails():
    account_payload = _account_payload(include_positions=False)
    position_rows = [
        {
            "symbol": "SOLUSDT",
            "positionSide": "BOTH",
            "positionAmt": "-2.5",
            "entryPrice": "100",
            "markPrice": "95",
            "unRealizedProfit": "12.5",
            "leverage": "3",
        }
    ]

    def handler(method, url, params, headers):
        path = urlparse(url).path
        if path == "/fapi/v3/account":
            return FakeResponse(account_payload)
        if path == "/fapi/v2/positionRisk":
            return FakeResponse({"code": -4046, "msg": "No need to change position side."}, 400)
        if path == "/fapi/v3/positionRisk":
            return FakeResponse(position_rows)
        raise AssertionError(f"unexpected call: {path}")

    client, session = make_client(handler)
    account = client.get_account()
    assert [urlparse(call["url"]).path for call in session.calls] == [
        "/fapi/v3/account",
        "/fapi/v2/positionRisk",
        "/fapi/v3/positionRisk",
    ]
    assert account["positions"]["SOLUSDT"]["position_amt"] == pytest.approx(-2.5)
    assert account["positions"]["SOLUSDT"]["unrealized_pnl"] == pytest.approx(12.5)


def test_get_account_uses_account_positions_when_present():
    payload = _account_payload()
    payload["positions"] = [
        {
            "symbol": "BTCUSDT",
            "positionSide": "BOTH",
            "positionAmt": "-0.25",
            "entryPrice": "45000",
            "leverage": "20",
            "unrealizedProfit": "-5.0",
        }
    ]

    def handler(method, url, params, headers):
        path = urlparse(url).path
        if path == "/fapi/v1/premiumIndex":
            return FakeResponse(_premium_payload({"BTCUSDT": 45100.0}))
        assert path == "/fapi/v3/account"
        return FakeResponse(payload)

    client, session = make_client(handler)
    account = client.get_account()
    # positionRisk must not be called; account position markPrice is filled from premiumIndex.
    assert [urlparse(call["url"]).path for call in session.calls] == [
        "/fapi/v3/account",
        "/fapi/v1/premiumIndex",
    ]
    assert account["positions"]["BTCUSDT"] == pytest.approx(
        {
            "position_amt": -0.25,
            "entry_price": 45000.0,
            "mark_price": 45100.0,
            "unrealized_pnl": -5.0,
            "leverage": 20.0,
        }
    )


def test_get_account_tolerates_mark_price_failure(monkeypatch):
    sleeps = []
    monkeypatch.setattr(futures, "_sleep", sleeps.append)

    def handler(method, url, params, headers):
        path = urlparse(url).path
        if path == "/fapi/v3/account":
            return FakeResponse(_account_payload())
        if path == "/fapi/v1/premiumIndex":
            return FakeResponse({"code": -1121, "msg": "Invalid symbol."}, status_code=400)
        raise AssertionError(f"unexpected call: {path}")

    client, _ = make_client(handler)
    account = client.get_account()
    assert account["positions"]["BTCUSDT"]["mark_price"] == 0.0
    assert account["equity"] == pytest.approx(1015.0)
    assert sleeps == []


def test_get_balances_maps_assets_to_available_and_locked():
    payload = _account_payload()
    payload["assets"] = [
        {"asset": "USDT", "walletBalance": "1000.0", "availableBalance": "850.0"},
        {"asset": "BNB", "walletBalance": "2.0", "availableBalance": "1.5"},
        {"asset": "BTC", "walletBalance": "0.1"},
        {"asset": "USDC", "walletBalance": "100.0", "availableBalance": "120.0"},
    ]
    client, session = make_client(lambda *args: FakeResponse(payload))
    balances = client.get_balances()
    assert balances["USDT"] == Balance(asset="USDT", free=850.0, locked=150.0)
    assert balances["USDT"].total == pytest.approx(1000.0)
    assert balances["BNB"] == Balance(asset="BNB", free=1.5, locked=0.5)
    assert balances["BTC"] == Balance(asset="BTC", free=0.1, locked=0.0)
    # availableBalance can exceed walletBalance when unrealized PnL is positive.
    assert balances["USDC"] == Balance(asset="USDC", free=120.0, locked=0.0)
    assert urlparse(session.calls[0]["url"]).path == "/fapi/v3/account"


# --------------------------------------------------------------------- orders


def _order_handler(order_payload, exchange_info=EXCHANGE_INFO, status_code: int = 200):
    def handler(method, url, params, headers):
        path = urlparse(url).path
        if path == "/fapi/v1/exchangeInfo":
            return FakeResponse(exchange_info)
        assert path == "/fapi/v1/order"
        return FakeResponse(order_payload, status_code=status_code)

    return handler


def test_place_market_order_formats_quantity_and_parses_fill(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    order_payload = {
        "orderId": 123456,
        "clientOrderId": "hf-btc-buy-1",
        "status": "FILLED",
        "executedQty": "0.0045",
        "avgPrice": "0.00000",
        "cumQuote": "202.5",
    }
    client, session = make_client(_order_handler(order_payload))
    result = client.place_market_order(OrderRequest("btcusdt", "BUY", 0.00456, "hf-btc-buy-1"))

    assert result.order_id == "123456"
    assert result.client_order_id == "hf-btc-buy-1"
    assert result.status == "FILLED"
    assert result.executed_qty == pytest.approx(0.0045)
    assert result.avg_price == pytest.approx(45000.0)  # cumQuote / executedQty fallback
    assert result.raw["orderId"] == 123456

    order_call = session.calls[-1]
    assert order_call["method"] == "POST"
    assert order_call["headers"] == {"X-MBX-APIKEY": "key"}
    path, query, signature, raw_query = split_signed(order_call["url"])
    assert path == "/fapi/v1/order"
    assert query["symbol"] == "BTCUSDT"
    assert query["side"] == "BUY"
    assert query["type"] == "MARKET"
    assert query["quantity"] == "0.0045"  # floored to the 0.0001 step
    assert query["newClientOrderId"] == "hf-btc-buy-1"
    assert query["newOrderRespType"] == "RESULT"
    assert query["timestamp"] == str(NOW_MS)
    assert query["recvWindow"] == "5000"
    assert "positionSide" not in query
    assert "reduceOnly" not in query
    assert signature == client._signature(raw_query)


def test_place_market_order_reduce_only_sets_flag_and_parses_avg_price(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    order_payload = {
        "orderId": 987,
        "clientOrderId": "hf-eth-sell-1",
        "status": "FILLED",
        "executedQty": "0.5",
        "avgPrice": "2000.25",
        "cumQuote": "1000.125",
    }
    client, session = make_client(_order_handler(order_payload))
    request = OrderRequest("ETHUSDT", "SELL", 0.5, "hf-eth-sell-1", reduce_only=True)
    result = client.place_market_order(request)

    assert result.order_id == "987"
    assert result.client_order_id == "hf-eth-sell-1"
    assert result.executed_qty == pytest.approx(0.5)
    assert result.avg_price == pytest.approx(2000.25)

    order_call = session.calls[-1]
    path, query, signature, raw_query = split_signed(order_call["url"])
    assert path == "/fapi/v1/order"
    assert query["symbol"] == "ETHUSDT"
    assert query["side"] == "SELL"
    assert query["type"] == "MARKET"
    assert query["quantity"] == "0.5"
    assert query["reduceOnly"] == "true"
    assert "positionSide" not in query
    assert signature == client._signature(raw_query)


def test_place_market_order_raises_api_error_on_rejection(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    rejection = {"code": -2019, "msg": "Margin is insufficient."}
    client, _ = make_client(_order_handler(rejection, status_code=400))
    with pytest.raises(BinanceFuturesAPIError) as excinfo:
        client.place_market_order(OrderRequest("BTCUSDT", "BUY", 0.01, "cid"))
    assert excinfo.value.code == -2019
    assert excinfo.value.status_code == 400
    assert "Margin is insufficient" in str(excinfo.value)


def test_order_error_payload_with_http_200_still_raises(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    error = {"code": -2010, "msg": "Account has insufficient balance for requested action."}
    client, _ = make_client(_order_handler(error))  # HTTP 200 with an error body
    with pytest.raises(BinanceFuturesAPIError) as excinfo:
        client.place_market_order(OrderRequest("BTCUSDT", "BUY", 0.01, "cid"))
    assert excinfo.value.code == -2010
    assert excinfo.value.status_code == 200
    assert "insufficient balance" in str(excinfo.value)


def test_place_market_order_uses_compute_fill_from_cum_quote_when_avg_missing(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    order_payload = {
        "orderId": 5,
        "clientOrderId": "cid",
        "status": "FILLED",
        "executedQty": "2",
        "cumQuote": "100",
    }
    client, _ = make_client(_order_handler(order_payload))
    result = client.place_market_order(OrderRequest("BTCUSDT", "BUY", 2.0, "cid"))
    assert result.avg_price == pytest.approx(50.0)


def test_get_order_parses_fill_and_returns_none_for_unknown(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)
    filled = {
        "orderId": 555,
        "clientOrderId": "hf-btc-buy-1",
        "status": "FILLED",
        "executedQty": "0.0020",
        "avgPrice": "45000.5",
        "cumQuote": "90.001",
    }

    def handler(method, url, params, headers):
        path, query, _, _ = split_signed(url)
        assert method == "GET"
        assert path == "/fapi/v1/order"
        if query["origClientOrderId"] == "known":
            return FakeResponse(filled)
        return FakeResponse({"code": -2013, "msg": "Order does not exist."}, status_code=400)

    client, session = make_client(handler)
    result = client.get_order("btcusdt", "known")
    assert result is not None
    assert result.order_id == "555"
    assert result.client_order_id == "hf-btc-buy-1"
    assert result.status == "FILLED"
    assert result.executed_qty == pytest.approx(0.002)
    assert result.avg_price == pytest.approx(45000.5)

    assert client.get_order("BTCUSDT", "missing") is None
    first = split_signed(session.calls[0]["url"])
    second = split_signed(session.calls[1]["url"])
    assert first[0] == "/fapi/v1/order"
    assert first[1]["symbol"] == "BTCUSDT"
    assert first[1]["origClientOrderId"] == "known"
    assert second[1]["origClientOrderId"] == "missing"
    assert first[2] == client._signature(first[3])


def test_get_order_propagates_errors_other_than_2013():
    def handler(method, url, params, headers):
        return FakeResponse(
            {"code": -2015, "msg": "Invalid API-key, IP, or permissions for action."},
            status_code=401,
        )

    client, _ = make_client(handler)
    with pytest.raises(BinanceFuturesAPIError) as excinfo:
        client.get_order("BTCUSDT", "any")
    assert excinfo.value.code == -2015
    assert excinfo.value.status_code == 401


def test_get_open_orders_and_recent_trades_use_signed_endpoints(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)

    def handler(method, url, params, headers):
        path, query, _, _ = split_signed(url)
        if path == "/fapi/v1/openOrders":
            return FakeResponse([{"orderId": 1, "symbol": "BTCUSDT"}])
        if path == "/fapi/v1/userTrades":
            return FakeResponse([{"id": 2, "symbol": "BTCUSDT"}])
        raise AssertionError(f"unexpected call: {path}")

    client, session = make_client(handler)
    assert client.get_open_orders() == [{"orderId": 1, "symbol": "BTCUSDT"}]
    assert client.get_open_orders("btcusdt") == [{"orderId": 1, "symbol": "BTCUSDT"}]
    assert client.get_recent_trades() == [{"id": 2, "symbol": "BTCUSDT"}]
    assert client.get_recent_trades("BTCUSDT", limit=5) == [{"id": 2, "symbol": "BTCUSDT"}]
    assert client.get_recent_trades(limit=5000) == [{"id": 2, "symbol": "BTCUSDT"}]

    parsed = [split_signed(call["url"]) for call in session.calls]
    assert parsed[0][0] == "/fapi/v1/openOrders"
    assert "symbol" not in parsed[0][1]
    assert parsed[1][1]["symbol"] == "BTCUSDT"
    assert parsed[2][0] == "/fapi/v1/userTrades"
    assert parsed[2][1]["limit"] == "50"
    assert "symbol" not in parsed[2][1]
    assert parsed[3][1]["symbol"] == "BTCUSDT"
    assert parsed[3][1]["limit"] == "5"
    assert parsed[4][1]["limit"] == "1000"
    for path, query, signature, raw_query in parsed:
        assert signature == client._signature(raw_query)


def test_set_leverage_posts_signed_params(monkeypatch):
    monkeypatch.setattr(futures, "_now_ms", lambda: NOW_MS)

    def handler(method, url, params, headers):
        path, query, signature, raw_query = split_signed(url)
        assert method == "POST"
        assert path == "/fapi/v1/leverage"
        assert signature == client._signature(raw_query)
        return FakeResponse({"leverage": 5, "maxNotionalValue": "1000000", "symbol": "BTCUSDT"})

    client, session = make_client(handler)
    result = client.set_leverage("btcusdt", 5)
    assert result == {"leverage": 5, "maxNotionalValue": "1000000", "symbol": "BTCUSDT"}
    call = session.calls[0]
    assert call["headers"] == {"X-MBX-APIKEY": "key"}
    _, query, _, _ = split_signed(call["url"])
    assert query["symbol"] == "BTCUSDT"
    assert query["leverage"] == "5"
    with pytest.raises(ValueError):
        client.set_leverage("BTCUSDT", 0)


# ------------------------------------------------------------- position mode


def test_get_position_mode_returns_one_way_hedge_or_unknown():
    cases = [
        ({"dualSidePosition": False}, "one_way"),
        ({"dualSidePosition": True}, "hedge"),
        ({"dualSidePosition": "true"}, "hedge"),
        ({"dualSidePosition": "false"}, "one_way"),
        ({"dualSidePosition": None}, "unknown"),
        ({}, "unknown"),
    ]
    for payload, expected in cases:
        client, _ = make_client(lambda *args, payload=payload: FakeResponse(payload))
        assert client.get_position_mode() == expected

    error_client, _ = make_client(
        lambda *args: FakeResponse({"code": -2015, "msg": "bad key"}, status_code=401)
    )
    assert error_client.get_position_mode() == "unknown"


# ------------------------------------------------------------- errors/helpers


def test_public_http_error_exposes_code_and_status():
    def handler(method, url, params, headers):
        return FakeResponse({"code": -1121, "msg": "Invalid symbol."}, status_code=400)

    client, _ = make_client(handler)
    with pytest.raises(BinanceFuturesAPIError) as excinfo:
        client.get_mark_prices()
    assert excinfo.value.code == -1121
    assert excinfo.value.status_code == 400
    assert "Invalid symbol" in str(excinfo.value)


def test_non_json_error_response_keeps_status_code(monkeypatch):
    sleeps = []
    monkeypatch.setattr(futures, "_sleep", sleeps.append)

    def handler(method, url, params, headers):
        return FakeResponse(None, status_code=502, text="Bad Gateway")

    client, session = make_client(handler)
    with pytest.raises(BinanceFuturesAPIError) as excinfo:
        client.get_mark_prices()
    assert len(session.calls) == 3
    assert sleeps == [0.5, 1.0]
    assert excinfo.value.code is None
    assert excinfo.value.status_code == 502
    assert "502" in str(excinfo.value)


def test_format_quantity_avoids_scientific_notation_and_rounds_down():
    assert format_quantity(0.123456, 0.001) == "0.123"
    assert format_quantity(0.00001, 0.00001) == "0.00001"
    assert format_quantity(1e-8, 1e-8) == "0.00000001"
    assert format_quantity(100.0, 1.0) == "100"
    assert format_quantity(0.7, 0.25) == "0.5"
    assert format_quantity(1.0, 0.0) == "1"
    with pytest.raises(ValueError):
        format_quantity(0.00009, 0.0001)
    with pytest.raises(ValueError):
        format_quantity(0.0, 0.001)
    with pytest.raises(ValueError):
        format_quantity(-1.0, 0.001)
