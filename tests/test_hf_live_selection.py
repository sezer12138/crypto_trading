"""Tests for the HF testnet kline store and live event selection/entry logic.

No network access: the store tests use a deterministic fake fetcher and the
selection tests use synthetic hourly panels.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.backtest import CostConfig, run_portfolio  # noqa: E402
from hf.event_carry import (  # noqa: E402
    EVENT_GRID,
    _sharpe,
    build_event_weights,
    trend_mask,
    vwap_deviation,
)
from hf.live.data_store import FuturesKlineStore, interval_ms  # noqa: E402
from hf.live.selection import (  # noqa: E402
    BARS_PER_YEAR,
    config_key,
    parse_config,
    parse_config_key,
    select_event_configs,
    update_event_entries,
)

HOUR_MS = 3_600_000


# --------------------------------------------------------------------- helpers
def ms_of(value: str | pd.Timestamp) -> int:
    return int(pd.Timestamp(value, tz="UTC").value // 1_000_000)


def iso(value: str | pd.Timestamp) -> str:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC").isoformat()


class FakeKlineFetcher:
    """Deterministic synthetic fetcher with call logging and optional failures."""

    def __init__(
        self,
        grid_start: str = "2024-01-01",
        include_unclosed: bool = True,
        start_offsets: dict[str, int] | None = None,
        fail_symbols: tuple[str, ...] = (),
    ) -> None:
        self.grid_start_ms = ms_of(grid_start)
        self.include_unclosed = include_unclosed
        self.start_offsets = dict(start_offsets or {})
        self.fail_symbols = set(fail_symbols)
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def calls_for(self, symbol: str) -> list[dict]:
        return [call for call in self.calls if call["symbol"] == symbol]

    def fetch_candles_range(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int | None = None,
    ) -> pd.DataFrame:
        with self._lock:
            self.calls.append(
                {
                    "symbol": symbol,
                    "interval": interval,
                    "start_ms": int(start_ms),
                    "end_ms": None if end_ms is None else int(end_ms),
                }
            )
        if symbol in self.fail_symbols:
            raise RuntimeError(f"simulated fetch failure for {symbol}")
        end_ms = int(end_ms if end_ms is not None else time.time() * 1000)
        first_open = self.grid_start_ms + self.start_offsets.get(symbol, 0) * HOUR_MS
        start = max(int(start_ms), first_open)
        start = -(-start // HOUR_MS) * HOUR_MS  # ceil to the hour
        last_open = (end_ms // HOUR_MS) * HOUR_MS
        if not self.include_unclosed:
            last_open = ((end_ms // HOUR_MS) - 1) * HOUR_MS
        if last_open < start:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"], dtype=float)
        opens = np.arange(start, last_open + 1, HOUR_MS, dtype=np.int64)
        k = (opens - self.grid_start_ms) // HOUR_MS
        base = {"BTCUSDT": 30000.0, "ETHUSDT": 2000.0, "SOLUSDT": 50.0}.get(symbol, 100.0)
        symbol_offset = sum(ord(char) for char in symbol) % 11
        closes = base + 0.5 * k + 3.0 * np.sin(k / 5.0) + symbol_offset
        opens_px = closes - 0.25
        frame = pd.DataFrame(
            {
                "open": opens_px,
                "high": np.maximum(opens_px, closes) + 1.0,
                "low": np.minimum(opens_px, closes) - 1.0,
                "close": closes,
                "volume": 1000.0 + (k % 17) * 10.0,
            },
            index=pd.to_datetime(opens, unit="ms", utc=True),
        )
        frame.index.name = "timestamp"
        return frame


def freeze_time(monkeypatch, now_ms: int) -> None:
    """Make ``time.time()`` return a fixed instant inside data_store."""
    import hf.live.data_store as data_store_module

    monkeypatch.setattr(data_store_module.time, "time", lambda: now_ms / 1000.0)


# ------------------------------------------------------------- data_store tests
def test_store_initial_fetch_filters_unclosed_and_caches(tmp_path, monkeypatch):
    now = ms_of("2024-01-10 12:34:56")
    freeze_time(monkeypatch, now)
    fetcher = FakeKlineFetcher(include_unclosed=True)
    cache_dir = tmp_path / "cache"
    store = FuturesKlineStore(
        fetcher, ["BTCUSDT", "ETHUSDT"], cache_dir, interval="1h", history_days=2, workers=2
    )

    closes, volumes = store.update()

    # The fake fetcher includes the unclosed 12:00 bar; the store must drop it.
    assert closes.index.max() == pd.Timestamp("2024-01-10 11:00", tz="UTC")
    assert closes.index.min() == pd.Timestamp("2024-01-08 13:00", tz="UTC")
    assert len(closes) == 47
    assert closes.index.is_monotonic_increasing
    assert closes.index.tz is not None
    assert list(closes.columns) == ["BTCUSDT", "ETHUSDT"]
    assert list(volumes.columns) == ["BTCUSDT", "ETHUSDT"]
    assert not closes.isna().any().any()
    assert (volumes > 0).all().all()

    # Full-history fetch for both missing caches; parallel workers complete both.
    for symbol in ("BTCUSDT", "ETHUSDT"):
        calls = fetcher.calls_for(symbol)
        assert len(calls) == 1
        assert calls[0]["interval"] == "1h"
        assert calls[0]["start_ms"] == now - 2 * 86_400_000
        assert calls[0]["end_ms"] == now

    # Cache files exist, are atomically written, and contain only closed bars.
    for symbol in ("BTCUSDT", "ETHUSDT"):
        path = cache_dir / f"futures_{symbol}_1h.csv"
        assert path.exists()
        cached = pd.read_csv(path, index_col=0, parse_dates=True)
        cached.index = pd.to_datetime(cached.index, utc=True)
        assert cached.index.max() == pd.Timestamp("2024-01-10 11:00", tz="UTC")
        assert len(cached) == 47
        assert list(cached.columns) == ["open", "high", "low", "close", "volume"]
    assert list(cache_dir.glob("*.tmp")) == []

    # load_panel reproduces the update result from disk; a fresh store sees the cache.
    loaded_closes, loaded_volumes = store.load_panel()
    pd.testing.assert_frame_equal(loaded_closes, closes)
    pd.testing.assert_frame_equal(loaded_volumes, volumes)
    fresh = FuturesKlineStore(fetcher, ["BTCUSDT", "ETHUSDT"], cache_dir, history_days=2)
    fresh_closes, _ = fresh.load_panel()
    pd.testing.assert_frame_equal(fresh_closes, closes)

    # latest_closed_ts uses BTCUSDT and equals floor(now to hour) - 1h.
    expected = pd.Timestamp("2024-01-10 11:00", tz="UTC")
    assert store.latest_closed_ts() == expected
    assert store.latest_closed_ts(now) == expected
    assert store.expected_closed_ts(now) == expected
    assert fresh.latest_closed_ts(now) == expected


def test_store_latest_closed_ts_handles_boundary_and_stale_cache(tmp_path, monkeypatch):
    now = ms_of("2024-01-10 12:34:56")
    freeze_time(monkeypatch, now)
    fetcher = FakeKlineFetcher(include_unclosed=True)
    store = FuturesKlineStore(fetcher, ["BTCUSDT"], tmp_path / "cache", history_days=2)
    store.update()

    # Exactly on the hour: the 11:00 bar has closed, the 12:00 bar has not.
    assert store.latest_closed_ts(ms_of("2024-01-10 12:00:00")) == pd.Timestamp(
        "2024-01-10 11:00", tz="UTC"
    )
    # Stale cache: wall-clock expectation is 12:00, actual latest closed bar is 11:00.
    assert store.expected_closed_ts(ms_of("2024-01-10 13:10:00")) == pd.Timestamp(
        "2024-01-10 12:00", tz="UTC"
    )
    assert store.latest_closed_ts(ms_of("2024-01-10 13:10:00")) == pd.Timestamp(
        "2024-01-10 11:00", tz="UTC"
    )
    # No cache yet: fall back to the wall-clock expectation.
    empty = FuturesKlineStore(fetcher, ["BTCUSDT"], tmp_path / "empty", history_days=2)
    assert empty.latest_closed_ts(ms_of("2024-01-10 13:10:00")) == pd.Timestamp(
        "2024-01-10 12:00", tz="UTC"
    )


def test_store_incremental_fetch_and_no_duplicates(tmp_path, monkeypatch):
    t1 = ms_of("2024-01-10 12:34:56")
    freeze_time(monkeypatch, t1)
    fetcher = FakeKlineFetcher(include_unclosed=True)
    store = FuturesKlineStore(
        fetcher, ["BTCUSDT", "ETHUSDT"], tmp_path / "cache", history_days=2, workers=2
    )
    closes_1, _ = store.update(t1)
    assert len(closes_1) == 47

    t2 = ms_of("2024-01-10 15:10:00")
    freeze_time(monkeypatch, t2)
    closes_2, volumes_2 = store.update(t2)

    # Incremental fetch starts at the last cached open (11:00), not at 0 / history start.
    for symbol in ("BTCUSDT", "ETHUSDT"):
        calls = fetcher.calls_for(symbol)
        assert len(calls) == 2
        assert calls[1]["start_ms"] == ms_of("2024-01-10 11:00:00")
        assert calls[1]["end_ms"] == t2
    assert closes_2.index.max() == pd.Timestamp("2024-01-10 14:00", tz="UTC")
    assert len(closes_2) == 50
    assert closes_2.index.is_unique
    assert closes_2.index.is_monotonic_increasing
    assert not closes_2.isna().any().any()
    assert len(volumes_2) == 50
    # The previously cached bars are unchanged after merging.
    pd.testing.assert_frame_equal(closes_2.loc[closes_1.index], closes_1)

    # No new closed bar yet: fetch still happens from the last cached open; index unchanged.
    t3 = ms_of("2024-01-10 15:20:00")
    freeze_time(monkeypatch, t3)
    closes_3, _ = store.update(t3)
    assert len(closes_3) == 50
    assert closes_3.index.max() == pd.Timestamp("2024-01-10 14:00", tz="UTC")
    for symbol in ("BTCUSDT", "ETHUSDT"):
        calls = fetcher.calls_for(symbol)
        assert len(calls) == 3
        assert calls[2]["start_ms"] == ms_of("2024-01-10 14:00:00")
    assert list((tmp_path / "cache").glob("*.tmp")) == []


def test_store_force_refetches_full_history(tmp_path, monkeypatch):
    t1 = ms_of("2024-01-10 12:34:56")
    freeze_time(monkeypatch, t1)
    fetcher = FakeKlineFetcher(include_unclosed=True)
    store = FuturesKlineStore(fetcher, ["BTCUSDT"], tmp_path / "cache", history_days=2)
    store.update(t1)

    t2 = ms_of("2024-01-10 15:10:00")
    freeze_time(monkeypatch, t2)
    closes, _ = store.update(t2, force=True)

    calls = fetcher.calls_for("BTCUSDT")
    assert len(calls) == 2
    assert calls[1]["start_ms"] == t2 - 2 * 86_400_000
    assert calls[1]["end_ms"] == t2
    assert closes.index.max() == pd.Timestamp("2024-01-10 14:00", tz="UTC")
    # force=True replaces the cache with the fresh full-history payload.
    cached = pd.read_csv(tmp_path / "cache" / "futures_BTCUSDT_1h.csv", index_col=0)
    assert len(cached) == len(closes)


def test_store_aligns_union_index_when_symbols_start_later(tmp_path, monkeypatch):
    now = ms_of("2024-01-10 12:34:56")
    freeze_time(monkeypatch, now)
    fetcher = FakeKlineFetcher(
        grid_start="2024-01-09", include_unclosed=True, start_offsets={"ETHUSDT": 2}
    )
    store = FuturesKlineStore(
        fetcher, ["BTCUSDT", "ETHUSDT"], tmp_path / "cache", history_days=2, workers=2
    )
    closes, volumes = store.update(now)

    # BTCUSDT starts at 2024-01-09 00:00, ETHUSDT two hours later; the union index
    # keeps the two leading BTC-only bars as NaN for ETHUSDT.
    assert len(closes) == 36
    assert list(closes.columns) == ["BTCUSDT", "ETHUSDT"]
    assert closes["ETHUSDT"].isna().iloc[:2].all()
    assert closes["ETHUSDT"].notna().iloc[2:].all()
    assert volumes["ETHUSDT"].isna().iloc[:2].all()
    assert closes.index.is_monotonic_increasing
    assert closes.index.is_unique
    assert closes.index.max() == pd.Timestamp("2024-01-10 11:00", tz="UTC")
    assert store.latest_closed_ts(now) == pd.Timestamp("2024-01-10 11:00", tz="UTC")

    # Without BTCUSDT, latest_closed_ts falls back to the max common index.
    eth_only = FuturesKlineStore(
        FakeKlineFetcher(include_unclosed=True),
        ["ETHUSDT", "SOLUSDT"],
        tmp_path / "cache2",
        history_days=1,
    )
    eth_only.update(now)
    assert eth_only.latest_closed_ts(now) == pd.Timestamp("2024-01-10 11:00", tz="UTC")


def test_store_failed_fetch_keeps_existing_cache_intact(tmp_path, monkeypatch):
    t1 = ms_of("2024-01-10 12:34:56")
    freeze_time(monkeypatch, t1)
    fetcher = FakeKlineFetcher(include_unclosed=True)
    cache_dir = tmp_path / "cache"
    store = FuturesKlineStore(fetcher, ["BTCUSDT", "ETHUSDT"], cache_dir, history_days=2, workers=2)
    store.update(t1)
    eth_path = cache_dir / "futures_ETHUSDT_1h.csv"
    before = eth_path.read_bytes()

    fetcher.fail_symbols.add("ETHUSDT")
    t2 = ms_of("2024-01-10 15:10:00")
    freeze_time(monkeypatch, t2)
    with pytest.raises(RuntimeError, match="simulated fetch failure"):
        store.update(t2)
    # The atomic write path never touched the existing ETH cache file.
    assert eth_path.read_bytes() == before
    assert list(cache_dir.glob("*.tmp")) == []

    # Initial fetch failure for a new symbol leaves no cache file behind.
    empty_store = FuturesKlineStore(fetcher, ["ETHUSDT"], tmp_path / "empty_cache", history_days=1)
    with pytest.raises(RuntimeError, match="simulated fetch failure"):
        empty_store.update(t2)
    assert not (tmp_path / "empty_cache" / "futures_ETHUSDT_1h.csv").exists()


def test_store_load_panel_missing_and_partial_cache(tmp_path, monkeypatch):
    now = ms_of("2024-01-10 12:34:56")
    freeze_time(monkeypatch, now)
    fetcher = FakeKlineFetcher(include_unclosed=True)
    empty = FuturesKlineStore(fetcher, ["BTCUSDT"], tmp_path / "cache", history_days=1)
    with pytest.raises(FileNotFoundError):
        empty.load_panel()

    # Cache only BTCUSDT; a store that also expects ETHUSDT returns an all-NaN ETH column.
    btc_only = FuturesKlineStore(fetcher, ["BTCUSDT"], tmp_path / "cache", history_days=1)
    btc_closes, _ = btc_only.update(now)
    partial = FuturesKlineStore(fetcher, ["BTCUSDT", "ETHUSDT"], tmp_path / "cache", history_days=1)
    closes, volumes = partial.load_panel()
    assert list(closes.columns) == ["BTCUSDT", "ETHUSDT"]
    assert closes["ETHUSDT"].isna().all()
    assert volumes["ETHUSDT"].isna().all()
    pd.testing.assert_series_equal(closes["BTCUSDT"], btc_closes["BTCUSDT"])


def test_store_validates_constructor_arguments(tmp_path):
    fetcher = FakeKlineFetcher()
    with pytest.raises(ValueError):
        FuturesKlineStore(fetcher, [], tmp_path)
    with pytest.raises(ValueError):
        FuturesKlineStore(fetcher, ["BTCUSDT"], tmp_path, interval="2m")
    with pytest.raises(ValueError):
        FuturesKlineStore(fetcher, ["BTCUSDT"], tmp_path, history_days=0)
    with pytest.raises(ValueError):
        FuturesKlineStore(fetcher, ["BTCUSDT"], tmp_path, workers=0)
    assert interval_ms("1h") == HOUR_MS
    assert interval_ms("4h") == 4 * HOUR_MS


# ------------------------------------------------------------- selection helpers
def make_market(n_bars: int = 9000, seed: int = 11) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic hourly market with a BTC uptrend and periodic alt crash-rebounds."""
    index = pd.date_range("2024-01-01", periods=n_bars, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    t = np.arange(n_bars, dtype=float)
    closes: dict[str, np.ndarray] = {
        # Monotonic BTC uptrend so the ema2400 regime filter is true after warmup.
        "BTCUSDT": 100.0
        * np.exp(0.0001 * t + 0.0005 * np.sin(t / 37.0)),
    }
    specs = {
        "SOLUSDT": (50.0, 0, 13),
        "DOGEUSDT": (0.2, 5, 17),
        "AVAXUSDT": (30.0, 9, 11),
    }
    for symbol, (base, offset, period) in specs.items():
        rets = 0.0001 + 0.003 * rng.standard_normal(n_bars)
        phase = (np.arange(n_bars) + offset) % period
        rets = np.where(phase == 0, rets - 0.075, rets)
        rets = np.where(phase == 1, rets + 0.045, rets)
        rets = np.where(phase == 2, rets + 0.030, rets)
        closes[symbol] = base * np.exp(np.cumsum(rets))
    closes_df = pd.DataFrame(closes, index=index)
    volumes_df = pd.DataFrame(
        {
            symbol: 1000.0 + 200.0 * np.sin(t / 7.0 + position)
            for position, symbol in enumerate(closes_df.columns)
        },
        index=index,
    )
    return closes_df, volumes_df


SMALL_GRID = ((2, 0.02, 4, 0.25), (4, 0.03, 12, 0.5), (2, 0.04, 12, 0.25))


# ------------------------------------------------------------- config key tests
def test_config_key_and_parser_round_trip():
    assert config_key(2, 0.02, 12, 0.25) == "vwap2_th0.020_h12_cap0.25"
    assert config_key(4, 0.025, 4, 0.5) == "vwap4_th0.025_h4_cap0.5"
    assert parse_config is parse_config_key

    parsed = parse_config_key("vwap2_th0.020_h12_cap0.25")
    assert parsed == {
        "key": "vwap2_th0.020_h12_cap0.25",
        "window": 2,
        "threshold": 0.02,
        "hold": 12,
        "cap": 0.25,
    }
    keys = set()
    for window, threshold, hold, cap in EVENT_GRID:
        key = config_key(window, threshold, hold, cap)
        keys.add(key)
        round_tripped = parse_config_key(key)
        assert round_tripped["window"] == window
        assert round_tripped["threshold"] == pytest.approx(threshold)
        assert round_tripped["hold"] == hold
        assert round_tripped["cap"] == pytest.approx(cap)
        assert (
            config_key(**{k: round_tripped[k] for k in ("window", "threshold", "hold", "cap")})
            == key
        )
    assert len(keys) == len(EVENT_GRID)

    with pytest.raises(ValueError):
        parse_config_key("not-a-config")


# ---------------------------------------------------------- select_event_configs
def test_select_event_configs_ranks_by_validation_sharpe_and_matches_research():
    closes, volumes = make_market(n_bars=9000)
    as_of = closes.index[-1]

    result = select_event_configs(
        closes,
        volumes,
        as_of,
        top_k=2,
        train_months=12,
        val_months=6,
        trend_filter="ema2400",
        grid=SMALL_GRID,
    )

    assert set(result) >= {
        "configs",
        "val_start",
        "val_end",
        "as_of",
        "top_k",
        "history_start",
        "history_end",
    }
    assert result["top_k"] == 2
    assert result["grid_size"] == len(SMALL_GRID)
    assert len(result["configs"]) == 2
    assert result["as_of"] == as_of.isoformat()
    assert result["val_end"] == as_of.isoformat()
    assert pd.Timestamp(result["val_start"]) == as_of - pd.DateOffset(months=6)
    assert pd.Timestamp(result["history_start"]) == closes.index[0]
    assert pd.Timestamp(result["history_end"]) == as_of
    assert result["history_bars"] == len(closes)
    assert result["val_bars"] > 4000

    sharpes = [config["val_sharpe"] for config in result["configs"]]
    assert sharpes == sorted(sharpes, reverse=True)
    for config in result["configs"]:
        assert set(config) == {"key", "window", "threshold", "hold", "cap", "val_sharpe"}
        assert config["key"] == config_key(
            config["window"], config["threshold"], config["hold"], config["cap"]
        )
        assert np.isfinite(config["val_sharpe"])

    # Cross-check the winner against a direct research backtest (costs, no funding).
    best = result["configs"][0]
    closes_slice = closes.loc[:as_of]
    volumes_slice = volumes.loc[:as_of]
    dev = vwap_deviation(closes_slice, volumes_slice, best["window"])
    mask = trend_mask(closes_slice["BTCUSDT"], "ema2400")
    weights, _ = build_event_weights(dev, best["threshold"], best["hold"], best["cap"], mask=mask)
    direct = run_portfolio(
        closes_slice,
        weights,
        funding=None,
        cost=CostConfig(fee_rate=0.0005, slippage=0.0002),
    )
    expected_sharpe = _sharpe(
        direct.returns.loc[pd.Timestamp(result["val_start"]) : as_of], BARS_PER_YEAR
    )
    assert best["val_sharpe"] == pytest.approx(expected_sharpe, abs=1e-12)
    assert BARS_PER_YEAR == 8760.0


def test_select_event_configs_is_causal_and_deterministic():
    closes, volumes = make_market(n_bars=9000)
    as_of = closes.index[8000]
    kwargs = dict(
        as_of=as_of,
        top_k=2,
        val_months=6,
        trend_filter="ema2400",
        grid=SMALL_GRID,
    )
    first = select_event_configs(closes, volumes, **kwargs)
    second = select_event_configs(closes, volumes, **kwargs)
    assert first == second
    assert first["history_end"] == as_of.isoformat()
    assert pd.Timestamp(first["val_end"]) == as_of

    # Wildly changing bars after as_of must not affect selection.
    mutated_closes = closes.copy()
    mutated_volumes = volumes.copy()
    mutated_closes.iloc[8001:] = mutated_closes.iloc[8001:] * 7.0 + 123.0
    mutated_volumes.iloc[8001:] = 5.0
    after = select_event_configs(mutated_closes, mutated_volumes, **kwargs)
    assert after == first


def test_select_event_configs_cost_multiplier_reduces_sharpe():
    closes, volumes = make_market(n_bars=9000)
    as_of = closes.index[-1]
    grid = ((2, 0.02, 4, 0.25),)
    base = select_event_configs(
        closes, volumes, as_of, top_k=1, val_months=6, grid=grid, cost_multiplier=1.0
    )
    doubled = select_event_configs(
        closes, volumes, as_of, top_k=1, val_months=6, grid=grid, cost_multiplier=2.0
    )
    assert base["configs"][0]["val_sharpe"] > doubled["configs"][0]["val_sharpe"]


def test_select_event_configs_default_grid_and_tie_break():
    closes, volumes = make_market(n_bars=3200, seed=3)
    as_of = closes.index[-1]
    result = select_event_configs(
        closes, volumes, as_of, top_k=8, val_months=2, trend_filter="none"
    )
    assert result["grid_size"] == len(EVENT_GRID)
    assert len(result["configs"]) == 8
    assert len({config["key"] for config in result["configs"]}) == 8
    assert [c["val_sharpe"] for c in result["configs"]] == sorted(
        [c["val_sharpe"] for c in result["configs"]], reverse=True
    )

    # Configs that can never trigger all tie at the event_carry no-trade Sharpe (-9);
    # ties are broken deterministically by config key.
    inert = ((2, 0.99, 4, 0.25), (4, 0.99, 12, 0.5), (2, 0.98, 12, 0.25))
    tied = select_event_configs(
        closes, volumes, as_of, top_k=2, val_months=2, trend_filter="none", grid=inert
    )
    keys = [config["key"] for config in tied["configs"]]
    assert keys == sorted(keys)
    assert all(config["val_sharpe"] == pytest.approx(-9.0) for config in tied["configs"])


def test_select_event_configs_insufficient_history_errors():
    closes, volumes = make_market(n_bars=9000)
    with pytest.raises(ValueError, match="Insufficient history"):
        select_event_configs(
            closes.iloc[:1000],
            volumes.iloc[:1000],
            closes.index[999],
            top_k=2,
            val_months=6,
            grid=SMALL_GRID,
        )
    # Covers less than the requested validation window even without a trend filter.
    small_closes = closes.iloc[:2000]
    small_volumes = volumes.iloc[:2000]
    with pytest.raises(ValueError, match="Insufficient history"):
        select_event_configs(
            small_closes,
            small_volumes,
            small_closes.index[-1],
            top_k=2,
            val_months=6,
            trend_filter="none",
            grid=SMALL_GRID,
        )
    with pytest.raises(ValueError, match="Insufficient history"):
        select_event_configs(
            closes,
            volumes,
            closes.index[0] - pd.Timedelta(days=1),
            top_k=2,
            grid=SMALL_GRID,
        )
    # BTCUSDT is required for the trend filter.
    alt_only = closes.drop(columns=["BTCUSDT"])
    with pytest.raises(ValueError, match="BTCUSDT"):
        select_event_configs(
            alt_only, volumes.drop(columns=["BTCUSDT"]), closes.index[-1], grid=SMALL_GRID
        )
    with pytest.raises(ValueError):
        select_event_configs(closes, volumes, closes.index[-1], top_k=0, grid=SMALL_GRID)
    with pytest.raises(ValueError):
        select_event_configs(closes, volumes, closes.index[-1], val_months=0, grid=SMALL_GRID)
    with pytest.raises(ValueError):
        select_event_configs(
            closes, volumes, closes.index[-1], trend_filter="bogus", grid=SMALL_GRID
        )
    with pytest.raises(ValueError):
        select_event_configs(closes, volumes, closes.index[-1], grid=())


# ----------------------------------------------------------- update_event_entries
def make_trigger_panel(n_bars: int = 25, start: str = "2024-01-01"):
    """Flat panel where specific bars drop 10% and recover the next bar.

    With window=2 and unit volumes, a 10% drop from flat 100 gives
    dev = 90 / 95 - 1 = -5.26% (< -2%), crossing below the threshold, and the
    next bar (back to 100) restores dev > 0.
    """
    index = pd.date_range(start, periods=n_bars, freq="1h", tz="UTC")
    closes = pd.DataFrame(
        {"BTCUSDT": 100.0, "A": 100.0, "B": 100.0, "C": 100.0}, index=index, dtype=float
    )
    volumes = pd.DataFrame(1.0, index=index, columns=closes.columns)
    return index, closes, volumes


def apply_dips(closes: pd.DataFrame, dips: dict[str, list[int]]) -> None:
    for symbol, bars in dips.items():
        for bar in bars:
            closes.iloc[bar, closes.columns.get_loc(symbol)] = 90.0
            closes.iloc[bar + 1, closes.columns.get_loc(symbol)] = 100.0


def config_dict(window: int, threshold: float, hold: int, cap: float) -> dict:
    return {
        "key": config_key(window, threshold, hold, cap),
        "window": window,
        "threshold": threshold,
        "hold": hold,
        "cap": cap,
    }


def test_update_event_entries_trigger_hold_and_prune():
    index, closes, volumes = make_trigger_panel()
    apply_dips(closes, {"A": [5, 10]})
    cfg = config_dict(2, 0.02, 4, 0.25)
    key = cfg["key"]

    # Bar 5: A crosses below -2% for the first time -> entry + capped weight.
    entries, weights, diag = update_event_entries(
        closes, volumes, {}, [cfg], index[5], trend_filter="none"
    )
    assert entries == {key: {"A": [iso(index[5])]}}
    assert weights == {"A": 0.25}
    assert diag["new_entries"] == [{"config_key": key, "symbol": "A", "ts": iso(index[5])}]
    assert diag["active_counts"] == {key: 1}
    assert diag["weights"] == {"A": 0.25}
    assert diag["trend_ok"] is True
    assert diag["latest_ts"] == iso(index[5])

    # Bars 6..8: no new crossing; the bar-5 entry stays active while diff < hold.
    entries6, weights6, diag6 = update_event_entries(
        closes, volumes, entries, [cfg], index[6], trend_filter="none"
    )
    assert diag6["new_entries"] == []
    assert entries6 == entries
    assert weights6 == {"A": 0.25}
    entries8, weights8, diag8 = update_event_entries(
        closes, volumes, entries, [cfg], index[8], trend_filter="none"
    )
    assert weights8 == {"A": 0.25}
    assert diag8["active_counts"] == {key: 1}

    # Bar 9: latest_idx - entry_idx == 4 == hold -> pruned.
    entries9, weights9, diag9 = update_event_entries(
        closes, volumes, entries, [cfg], index[9], trend_filter="none"
    )
    assert entries9 == {}
    assert weights9 == {}
    assert diag9["active_counts"] == {key: 0}
    assert diag9["new_entries"] == []

    # Bar 10: A dips again -> fresh crossing entry.
    entries10, weights10, diag10 = update_event_entries(
        closes, volumes, entries9, [cfg], index[10], trend_filter="none"
    )
    assert entries10 == {key: {"A": [iso(index[10])]}}
    assert weights10 == {"A": 0.25}
    assert len(diag10["new_entries"]) == 1


def test_update_event_entries_hold_boundary_is_position_based():
    index, closes, volumes = make_trigger_panel()
    apply_dips(closes, {"A": [5]})
    cfg = config_dict(2, 0.02, 2, 0.5)
    entries, weights, _ = update_event_entries(
        closes, volumes, {}, [cfg], index[5], trend_filter="none"
    )
    assert weights == {"A": 0.5}
    # diff=1 < hold=2 -> still active.
    entries, weights, _ = update_event_entries(
        closes, volumes, entries, [cfg], index[6], trend_filter="none"
    )
    assert weights == {"A": 0.5}
    # diff=2 == hold -> pruned.
    entries, weights, _ = update_event_entries(
        closes, volumes, entries, [cfg], index[7], trend_filter="none"
    )
    assert weights == {}
    assert entries == {}


def test_update_event_entries_cap_and_equal_share_weighting():
    index, closes, volumes = make_trigger_panel()
    apply_dips(closes, {"A": [10, 12], "B": [10, 12], "C": [12]})
    low_cap = config_dict(2, 0.02, 4, 0.25)
    high_cap = config_dict(2, 0.02, 4, 0.6)

    # Bar 10: two active symbols share 1/2 each; cap=0.25 binds, cap=0.6 does not.
    entries_low, weights_low, diag_low = update_event_entries(
        closes, volumes, {}, [low_cap], index[10], trend_filter="none"
    )
    assert diag_low["active_counts"] == {low_cap["key"]: 2}
    assert weights_low == {"A": 0.25, "B": 0.25}
    entries_high, weights_high, diag_high = update_event_entries(
        closes, volumes, {}, [high_cap], index[10], trend_filter="none"
    )
    assert diag_high["active_counts"] == {high_cap["key"]: 2}
    assert weights_high == pytest.approx({"A": 0.5, "B": 0.5})

    # Bar 12: A, B and C active (A/B re-entered, C new); 3 symbols share 1/3.
    entries_low, weights_low, diag_low = update_event_entries(
        closes, volumes, entries_low, [low_cap], index[12], trend_filter="none"
    )
    assert diag_low["active_counts"] == {low_cap["key"]: 3}
    assert weights_low == pytest.approx({"A": 0.25, "B": 0.25, "C": 0.25})
    # Each re-entry is recorded once at bar 12; entries from bar 10 are still inside hold=4.
    assert entries_low[low_cap["key"]]["A"] == [iso(index[10]), iso(index[12])]
    assert entries_low[low_cap["key"]]["C"] == [iso(index[12])]

    entries_high, weights_high, diag_high = update_event_entries(
        closes, volumes, entries_high, [high_cap], index[12], trend_filter="none"
    )
    assert diag_high["active_counts"] == {high_cap["key"]: 3}
    assert weights_high == pytest.approx({"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})


def test_update_event_entries_aggregates_across_configs():
    index, closes, volumes = make_trigger_panel()
    apply_dips(closes, {"A": [10, 12], "B": [10, 12], "C": [12]})
    low_cap = config_dict(2, 0.02, 4, 0.25)
    high_cap = config_dict(2, 0.02, 4, 0.6)
    configs = [low_cap, high_cap]

    entries, weights, diag = update_event_entries(
        closes, volumes, {}, configs, index[10], trend_filter="none"
    )
    # low_cap: A=B=0.25; high_cap: A=B=0.5 -> average: A=B=0.375.
    assert weights == pytest.approx({"A": 0.375, "B": 0.375})
    assert diag["active_counts"] == {low_cap["key"]: 2, high_cap["key"]: 2}
    assert set(entries) == {low_cap["key"], high_cap["key"]}

    entries, weights, diag = update_event_entries(
        closes, volumes, entries, configs, index[12], trend_filter="none"
    )
    # low_cap: 0.25 each; high_cap: 1/3 each -> average: 0.25/2 + (1/3)/2.
    expected = 0.25 / 2 + (1 / 3) / 2
    assert weights == pytest.approx({"A": expected, "B": expected, "C": expected})
    assert diag["active_counts"] == {low_cap["key"]: 3, high_cap["key"]: 3}


def test_update_event_entries_no_duplicate_and_persistent_below_threshold():
    index = pd.date_range("2024-01-01", periods=12, freq="1h", tz="UTC")
    closes = pd.DataFrame({"BTCUSDT": 100.0, "A": 100.0}, index=index, dtype=float)
    volumes = pd.DataFrame(1.0, index=index, columns=closes.columns)
    # Bar 5: 100 -> 90 (cross below -2%). Bar 6: 90 -> 80 (stays below; no new crossing).
    closes.iloc[5, 1] = 90.0
    closes.iloc[6, 1] = 80.0
    closes.iloc[7, 1] = 100.0
    cfg = config_dict(2, 0.02, 4, 0.5)

    entries, weights, diag = update_event_entries(
        closes, volumes, {}, [cfg], index[5], trend_filter="none"
    )
    assert entries[cfg["key"]]["A"] == [iso(index[5])]
    assert weights == {"A": 0.5}
    assert len(diag["new_entries"]) == 1

    # Same bar again: idempotent, no duplicate entry and no "new" report.
    entries_same, weights_same, diag_same = update_event_entries(
        closes, volumes, entries, [cfg], index[5], trend_filter="none"
    )
    assert entries_same == entries
    assert weights_same == weights
    assert diag_same["new_entries"] == []

    # Next bar still below threshold: no new crossing, prior entry remains active.
    entries6, weights6, diag6 = update_event_entries(
        closes, volumes, entries, [cfg], index[6], trend_filter="none"
    )
    assert entries6[cfg["key"]]["A"] == [iso(index[5])]
    assert weights6 == {"A": 0.5}
    assert diag6["new_entries"] == []

    # Bar 7 recovers above threshold; bar 9 crosses again -> second entry, bar 5 pruned.
    closes.iloc[9, 1] = 90.0
    closes.iloc[10, 1] = 100.0
    entries9, weights9, diag9 = update_event_entries(
        closes, volumes, entries6, [cfg], index[9], trend_filter="none"
    )
    assert entries9[cfg["key"]]["A"] == [iso(index[9])]
    assert weights9 == {"A": 0.5}
    assert diag9["new_entries"] == [{"config_key": cfg["key"], "symbol": "A", "ts": iso(index[9])}]


def test_update_event_entries_causal_and_drops_future_entries():
    index, closes, volumes = make_trigger_panel(n_bars=25)
    apply_dips(closes, {"A": [10], "B": [10]})
    cfg = config_dict(2, 0.02, 4, 0.5)

    entries, weights, diag = update_event_entries(
        closes, volumes, {}, [cfg], index[10], trend_filter="none"
    )
    assert weights == pytest.approx({"A": 0.5, "B": 0.5})

    # Mutating future bars must not change the result at bar 10.
    mutated = closes.copy()
    mutated.iloc[11:] = mutated.iloc[11:] * 0.1
    entries_mut, weights_mut, diag_mut = update_event_entries(
        mutated, volumes, {}, [cfg], index[10], trend_filter="none"
    )
    assert entries_mut == entries
    assert weights_mut == weights
    assert diag_mut == diag

    # Future-dated entries in state are ignored (negative age); an entry already present
    # at the latest bar is not duplicated and not reported as new.
    index2, closes2, volumes2 = make_trigger_panel(n_bars=25)
    apply_dips(closes2, {"B": [10]})
    future_entries = {cfg["key"]: {"A": [iso(index2[15])], "B": [iso(index2[10])]}}
    entries_f, weights_f, diag_f = update_event_entries(
        closes2, volumes2, future_entries, [cfg], index2[10], trend_filter="none"
    )
    assert entries_f == {cfg["key"]: {"B": [iso(index2[10])]}}
    assert weights_f == {"B": 0.5}
    assert diag_f["new_entries"] == []
    assert diag_f["active_counts"] == {cfg["key"]: 1}


def test_update_event_entries_trend_filter_blocks_new_entries_but_not_holds():
    n_bars = 1405
    index = pd.date_range("2024-01-01", periods=n_bars, freq="1h", tz="UTC")
    t = np.arange(n_bars, dtype=float)
    btc = 100.0 + 0.05 * t
    btc[1300:] = 50.0  # sharp crash: BTC drops below its EMA from bar 1300 onward
    closes = pd.DataFrame({"BTCUSDT": btc, "A": 100.0, "B": 100.0}, index=index, dtype=float)
    volumes = pd.DataFrame(1.0, index=index, columns=closes.columns)
    # A dips at 1299 (BTC still above EMA -> entry allowed); B dips at 1301 (trend false -> blocked).
    closes.iloc[1299, closes.columns.get_loc("A")] = 90.0
    closes.iloc[1300, closes.columns.get_loc("A")] = 100.0
    closes.iloc[1301, closes.columns.get_loc("B")] = 90.0
    closes.iloc[1302, closes.columns.get_loc("B")] = 100.0
    cfg = config_dict(2, 0.02, 4, 0.5)

    entries, weights, diag = update_event_entries(
        closes, volumes, {}, [cfg], index[1299], trend_filter="ema2400"
    )
    assert diag["trend_ok"] is True
    assert entries == {cfg["key"]: {"A": [iso(index[1299])]}}
    assert weights == {"A": 0.5}
    assert len(diag["new_entries"]) == 1

    # Bar 1301: trend is now false. New B trigger is blocked, but the A entry from 1299
    # (age 2 < hold 4) stays active and weighted.
    entries_1301, weights_1301, diag_1301 = update_event_entries(
        closes, volumes, entries, [cfg], index[1301], trend_filter="ema2400"
    )
    assert diag_1301["trend_ok"] is False
    assert diag_1301["new_entries"] == []
    assert entries_1301 == {cfg["key"]: {"A": [iso(index[1299])]}}
    assert weights_1301 == {"A": 0.5}
    assert diag_1301["active_counts"] == {cfg["key"]: 1}

    # Bar 1303: A entry age 4 == hold -> pruned; B never entered.
    entries_1303, weights_1303, diag_1303 = update_event_entries(
        closes, volumes, entries_1301, [cfg], index[1303], trend_filter="ema2400"
    )
    assert diag_1303["trend_ok"] is False
    assert entries_1303 == {}
    assert weights_1303 == {}
    assert diag_1303["active_counts"] == {cfg["key"]: 0}

    # Sanity-check the regime filter itself.
    mask = trend_mask(closes["BTCUSDT"], "ema2400")
    assert bool(mask.loc[index[1299]]) is True
    assert bool(mask.loc[index[1301]]) is False


def test_update_event_entries_accepts_selection_output_and_state_shapes():
    closes, volumes = make_market(n_bars=9000)
    as_of = closes.index[-1]
    selection = select_event_configs(closes, volumes, as_of, top_k=2, val_months=6, grid=SMALL_GRID)
    configs = selection["configs"]
    keys = [config["key"] for config in configs]

    # Accept the full selection dict, config-key strings, and pandas Timestamp entries.
    entries_a, weights_a, diag_a = update_event_entries(
        closes, volumes, {}, selection, as_of, trend_filter="ema2400"
    )
    entries_b, weights_b, diag_b = update_event_entries(
        closes, volumes, {}, keys, as_of.isoformat(), trend_filter="ema2400"
    )
    assert entries_a == entries_b
    assert weights_a == weights_b
    assert diag_a == diag_b
    assert diag_a["latest_ts"] == as_of.isoformat()
    assert set(diag_a["active_counts"]) == set(keys)

    timestamps = {key: {} for key in keys}
    for key in keys:
        for ts in entries_a.get(key, {}):
            timestamps[key][ts] = [pd.Timestamp(value) for value in entries_a[key][ts]]
    entries_c, weights_c, diag_c = update_event_entries(
        closes, volumes, timestamps, configs, as_of, trend_filter="ema2400"
    )
    assert entries_c == entries_a
    assert weights_c == weights_a
    assert diag_c == diag_a

    # Empty config list is a valid no-op.
    entries_empty, weights_empty, diag_empty = update_event_entries(
        closes, volumes, {}, [], as_of, trend_filter="none"
    )
    assert entries_empty == {}
    assert weights_empty == {}
    assert diag_empty == {
        "new_entries": [],
        "active_counts": {},
        "weights": {},
        "trend_ok": True,
        "latest_ts": as_of.isoformat(),
    }
    with pytest.raises(ValueError, match="not present"):
        update_event_entries(closes, volumes, {}, configs, as_of + pd.Timedelta(hours=1))


def test_update_event_entries_matches_research_weights_sequentially():
    """Replay the live state machine and compare against event_carry's build_event_weights."""
    closes, volumes = make_market(n_bars=9000)
    as_of = closes.index[-1]
    grid = ((2, 0.02, 4, 0.25), (4, 0.03, 12, 0.5))
    selection = select_event_configs(
        closes, volumes, as_of, top_k=2, val_months=6, grid=grid, trend_filter="ema2400"
    )
    configs = selection["configs"]
    assert len(configs) == 2
    max_hold = max(config["hold"] for config in configs)

    # Expected weights per config at each bar from the research implementation.
    devs = {window: vwap_deviation(closes, volumes, window) for window in (2, 4)}
    mask = trend_mask(closes["BTCUSDT"], "ema2400")
    expected: dict[str, pd.DataFrame] = {}
    for config in configs:
        expected[config["key"]], _ = build_event_weights(
            devs[config["window"]],
            config["threshold"],
            config["hold"],
            config["cap"],
            mask=mask,
        )

    start = len(closes) - 80
    entries: dict = {}
    triggered = 0
    for position in range(start, len(closes)):
        latest = closes.index[position]
        entries, weights, diag = update_event_entries(
            closes, volumes, entries, configs, latest, trend_filter="ema2400"
        )
        triggered += len(diag["new_entries"])
        if position < start + max_hold:
            continue  # allow cold-start entries to expire
        row_weights: dict[str, float] = {}
        active_counts: dict[str, int] = {}
        for config in configs:
            row = expected[config["key"]].iloc[position]
            active = row[row > 0]
            active_counts[config["key"]] = int(len(active))
            for symbol, weight in active.items():
                row_weights[symbol] = row_weights.get(symbol, 0.0) + float(weight) / len(configs)
        assert diag["active_counts"] == active_counts, latest
        assert set(weights) == set(row_weights), latest
        for symbol, weight in row_weights.items():
            assert weights[symbol] == pytest.approx(weight, abs=1e-12), (latest, symbol)
        assert diag["weights"] == weights
        assert diag["trend_ok"] is True
    assert triggered > 0
