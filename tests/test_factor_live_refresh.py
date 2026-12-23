"""Tests for incremental live data refresh edge cases (no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_refresh():
    path = PROJECT_ROOT / "scripts" / "refresh_factor_live_data.py"
    spec = importlib.util.spec_from_file_location("refresh_factor_live_data", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self.payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def test_funding_refresh_reads_mixed_precision_and_writes_uniform_format(tmp_path, monkeypatch):
    mod = _load_refresh()
    path = tmp_path / "funding_ETHUSDT_3650d.csv"
    path.write_text(
        "timestamp,funding_rate\n"
        "2020-01-01 00:00:00+00:00,0.0001\n"
        "2026-12-20 08:00:00.004000+00:00,0.0002\n"
    )
    funding_ms = int(pd.Timestamp("2026-12-21 00:00:00.001", tz="UTC").value // 10**6)
    response = FakeResponse([{"fundingTime": funding_ms, "fundingRate": "0.0003"}])
    monkeypatch.setattr(mod.requests, "get", lambda *args, **kwargs: response)
    now_ms = int(pd.Timestamp("2026-12-22 00:00:00", tz="UTC").value // 10**6)

    message = mod._update_funding_raw(path, "ETHUSDT", now_ms)
    assert "funding" in message

    # The rewritten cache must be readable by the consumers' plain parse_dates call.
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    assert len(frame) == 3
    assert str(frame.index[-1]) == "2026-12-21 00:00:00.001000+00:00"

    monkeypatch.setattr(mod.requests, "get", lambda *args, **kwargs: FakeResponse([]))
    message = mod._update_funding_raw(path, "ETHUSDT", now_ms)
    assert "up-to-date" in message


def test_kline_refresh_skips_delisted_symbol_without_failing(tmp_path):
    mod = _load_refresh()
    path = tmp_path / "SXPUSDT.csv"
    pd.DataFrame(
        [
            {
                "timestamp": "2026-05-31 23:00:00+00:00",
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "volume": 0.0,
                "quote_volume": 0.0,
                "trades": 0,
                "taker_buy_base": 0.0,
                "taker_buy_quote": 0.0,
            }
        ]
    ).to_csv(path, index=False)
    before = path.read_text()

    class Session:
        def get(self, *args, **kwargs):
            return FakeResponse({"code": -1121, "msg": "Invalid symbol."}, status_code=400)

    now_ms = int(pd.Timestamp("2026-12-23 00:00:00", tz="UTC").value // 10**6)
    message = mod._update_kline(path, "perp", "SXPUSDT", now_ms, Session())
    assert "skipped" in message
    assert path.read_text() == before


def test_non_symbol_http_error_is_not_swallowed(tmp_path):
    mod = _load_refresh()
    path = tmp_path / "BTCUSDT.csv"
    pd.DataFrame(
        [
            {
                "timestamp": "2026-05-31 23:00:00+00:00",
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "volume": 0.0,
                "quote_volume": 0.0,
                "trades": 0,
                "taker_buy_base": 0.0,
                "taker_buy_quote": 0.0,
            }
        ]
    ).to_csv(path, index=False)

    class Session:
        def get(self, *args, **kwargs):
            return FakeResponse({"code": -1100, "msg": "Illegal characters"}, status_code=400)

    now_ms = int(pd.Timestamp("2026-12-23 00:00:00", tz="UTC").value // 10**6)
    with pytest.raises(requests.HTTPError):
        mod._update_kline(path, "perp", "BTCUSDT", now_ms, Session())
