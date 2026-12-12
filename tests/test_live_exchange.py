"""Unit tests for exchange signatures, parsing, and paper fills."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from live.exchange.base import round_step_down
from live.exchange.binance import BinanceClient
from live.exchange.okx import OKXClient
from live.exchange.paper import PaperExchange
from live.models import Instrument, OrderRequest


def test_binance_signature_matches_known_vector():
    client = BinanceClient(api_secret="secret")
    assert (
        client._signature("symbol=BTCUSDT&timestamp=1")
        == "ef9d3d77a34d9a13a21a4c2d7f3e8cb091888a74ca62b5b62f430e78eded95ba"
    )


def test_okx_signature_matches_known_vector():
    client = OKXClient(api_secret="secret")
    assert (
        client._signature(
            "2020-12-08T09:08:57.715Z",
            "GET",
            "/api/v5/account/balance?ccy=BTC",
            "",
        )
        == "wpDvCwYCprcMQsQkxWJiWy+YADoQE4ep+OEKKLimMoY="
    )


def test_round_step_down_is_decimal_safe():
    assert round_step_down(0.123456, 0.001) == pytest.approx(0.123)
    assert round_step_down(1.999, 0.5) == pytest.approx(1.5)


def test_okx_candles_are_closed_sorted_and_deduplicated():
    client = OKXClient(api_secret="secret")

    def fake_request(method, path, params=None, body=None):
        return {
            "code": "0",
            "data": [
                ["1700003600000", "101", "102", "100", "101.5", "10", "10", "10", "1"],
                ["1700000000000", "100", "101", "99", "100.5", "10", "10", "10", "1"],
                ["1700007200000", "102", "103", "101", "102.5", "10", "10", "10", "0"],
            ],
        }

    client._request = fake_request  # type: ignore[method-assign]
    frame = client.fetch_closed_candles("BTC-USDT", "1h", 10)

    assert list(frame["close"]) == [100.5, 101.5]
    assert frame.index.is_monotonic_increasing


class _Public:
    name = "public"

    def __init__(self):
        self.instrument = Instrument("BTCUSDT", "BTC", "USDT", 0.001, 0.001, 5.0)

    def get_instrument(self, symbol):
        return self.instrument

    def fetch_closed_candles(self, symbol, interval, limit):
        return pd.DataFrame()


def test_paper_buy_and_sell_updates_balances():
    paper = PaperExchange(
        public=_Public(),
        base_currency="BTC",
        quote_currency="USDT",
        quote_free=1000.0,
        commission_rate=0.001,
        slippage=0.0,
        instrument=Instrument("BTCUSDT", "BTC", "USDT", 0.001, 0.001, 5.0),
    )
    paper.set_mark_price(100.0)

    buy = paper.place_market_order(OrderRequest("BTCUSDT", "BUY", 1.0, "buy-1"))
    assert buy.executed_qty == pytest.approx(0.999)
    assert paper.quote_free == pytest.approx(900.0)
    assert paper.base_free == pytest.approx(0.999)
    assert paper.avg_entry == pytest.approx(100.1001001)

    paper.set_mark_price(110.0)
    sell = paper.place_market_order(OrderRequest("BTCUSDT", "SELL", 0.999, "sell-1"))
    assert sell.executed_qty == pytest.approx(0.999)
    assert paper.base_free == pytest.approx(0.0)
    assert paper.quote_free > 1000.0


def test_binance_read_only_order_views_use_signed_endpoints(monkeypatch):
    client = BinanceClient(api_key="key", api_secret="secret")
    calls = []

    def fake_signed(method, path, params):
        calls.append((method, path, params))
        if path == "/api/v3/openOrders":
            return [{"orderId": 1}]
        return [{"id": 2}]

    monkeypatch.setattr(client, "_signed_request", fake_signed)

    assert client.get_open_orders("BTCUSDT") == [{"orderId": 1}]
    assert client.get_recent_trades("BTCUSDT", limit=5) == [{"id": 2}]
    assert calls[0][:2] == ("GET", "/api/v3/openOrders")
    assert calls[1][2]["limit"] == 5
