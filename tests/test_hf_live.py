"""End-to-end tests for the HF testnet engine using fake spot/futures venues."""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hf.live.config import HFLiveConfig, HFRiskConfig  # noqa: E402
from hf.live.engine import HFLiveEngine  # noqa: E402
from hf.live.state import HFLiveState, load_state, save_state  # noqa: E402
from live.models import Balance, Instrument, OrderRequest, OrderResult  # noqa: E402


@pytest.fixture(autouse=True)
def _disable_dotenv(monkeypatch):
    """Keep CLI tests independent of a developer's local .env file."""
    from hf.live import cli

    monkeypatch.setattr(cli, "load_dotenv", None)


class FakeAPIError(Exception):
    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


class FakeSpot:
    name = "fake_spot"

    def __init__(self, balances: dict[str, float], prices: dict[str, float]):
        self.free = dict(balances)
        self.prices = dict(prices)
        self.orders: dict[str, OrderResult] = {}
        self.public_base_url = "https://fake-spot"
        self.private_base_url = "https://fake-spot"
        self._instruments = {
            "BTCUSDT": Instrument("BTCUSDT", "BTC", "USDT", 0.0001, 0.0001, 10.0),
            "ETHUSDT": Instrument("ETHUSDT", "ETH", "USDT", 0.001, 0.001, 10.0),
        }

    def get_balances(self):
        return {asset: Balance(asset, qty) for asset, qty in self.free.items()}

    def get_instrument(self, symbol):
        return self._instruments[symbol]

    def get_ticker_price(self, symbol):
        return self.prices[symbol]

    def place_market_order(self, request: OrderRequest):
        price = self.prices[request.symbol]
        base = request.symbol[:-4]
        if request.side == "BUY":
            cost = request.quantity * price
            if cost > self.free.get("USDT", 0.0):
                raise FakeAPIError("insufficient spot balance", -2010)
            self.free["USDT"] -= cost
            self.free[base] = self.free.get(base, 0.0) + request.quantity
        else:
            qty = min(request.quantity, self.free.get(base, 0.0))
            self.free[base] -= qty
            self.free["USDT"] = self.free.get("USDT", 0.0) + qty * price
            request = OrderRequest(
                request.symbol,
                request.side,
                qty,
                request.client_order_id,
                request.quote_quantity,
                False,
            )
        result = OrderResult(
            order_id="spot-1",
            client_order_id=request.client_order_id,
            status="FILLED",
            executed_qty=request.quantity,
            avg_price=price,
            raw={},
        )
        self.orders[request.client_order_id] = result
        return result

    def get_order(self, symbol, client_order_id):
        return self.orders.get(client_order_id)

    def get_open_orders(self, symbol=None):
        return []

    def get_recent_trades(self, symbol, limit=20):
        return []


class FakeFutures:
    name = "fake_futures"

    def __init__(self, wallet: float, marks: dict[str, float]):
        self.wallet = wallet
        self.marks = dict(marks)
        self.positions: dict[str, dict[str, float]] = {}
        self.orders: dict[str, OrderResult] = {}
        self.leverage: dict[str, int] = {}
        self.position_mode = "one_way"
        self.base_url = "https://fake-futures"
        self._instruments = {
            "BTCUSDT": Instrument("BTCUSDT", "BTC", "USDT", 0.001, 0.001, 50.0),
            "ETHUSDT": Instrument("ETHUSDT", "ETH", "USDT", 0.001, 0.001, 20.0),
            "SOLUSDT": Instrument("SOLUSDT", "SOL", "USDT", 0.01, 0.01, 5.0),
        }

    def get_instrument(self, symbol):
        return self._instruments[symbol]

    def get_mark_prices(self, symbols=None):
        selected = list(self.marks) if symbols is None else list(symbols)
        return {
            s: {"markPrice": self.marks[s], "lastFundingRate": 0.0001, "nextFundingTime": 0}
            for s in selected
            if s in self.marks
        }

    def _unrealized(self) -> float:
        return sum(
            position["amt"] * (self.marks[symbol] - position["entry"])
            for symbol, position in self.positions.items()
        )

    def _initial_margin(self) -> float:
        return sum(abs(p["amt"]) * self.marks[s] * 0.20 for s, p in self.positions.items())

    def get_account(self):
        unrealized = self._unrealized()
        equity = self.wallet + unrealized
        margin = self._initial_margin()
        positions = {}
        for symbol, position in self.positions.items():
            if abs(position["amt"]) <= 0:
                continue
            positions[symbol] = {
                "position_amt": position["amt"],
                "entry_price": position["entry"],
                "mark_price": self.marks[symbol],
                "unrealized_pnl": position["amt"] * (self.marks[symbol] - position["entry"]),
                "leverage": self.leverage.get(symbol, 5),
            }
        return {
            "wallet_balance": self.wallet,
            "available_balance": equity - margin,
            "equity": equity,
            "unrealized_pnl": unrealized,
            "total_initial_margin": margin,
            "total_maint_margin": margin * 0.5,
            "positions": positions,
        }

    def get_balances(self):
        return {"USDT": Balance("USDT", self.get_account()["available_balance"])}

    def place_market_order(self, request: OrderRequest):
        price = self.marks[request.symbol]
        signed = request.quantity if request.side == "BUY" else -request.quantity
        current = self.positions.get(request.symbol, {"amt": 0.0, "entry": price})
        old_amt = current["amt"]
        new_amt = old_amt + signed
        if old_amt == 0 or old_amt * signed > 0:
            total = abs(old_amt) + abs(signed)
            entry = (abs(old_amt) * current["entry"] + abs(signed) * price) / total
        elif old_amt * new_amt < 0:
            entry = price
        else:
            entry = current["entry"]
        if new_amt == 0:
            self.positions.pop(request.symbol, None)
        else:
            self.positions[request.symbol] = {"amt": new_amt, "entry": entry}
        result = OrderResult(
            order_id="fut-1",
            client_order_id=request.client_order_id,
            status="FILLED",
            executed_qty=request.quantity,
            avg_price=price,
            raw={"reduce_only": request.reduce_only},
        )
        self.orders[request.client_order_id] = result
        return result

    def get_order(self, symbol, client_order_id):
        return self.orders.get(client_order_id)

    def get_open_orders(self, symbol=None):
        return []

    def get_recent_trades(self, symbol=None, limit=50):
        return []

    def get_position_mode(self):
        return self.position_mode

    def set_leverage(self, symbol, leverage):
        self.leverage[symbol] = leverage
        return {"symbol": symbol, "leverage": leverage}


class FakeDataStore:
    def __init__(self, closes: pd.DataFrame, volumes: pd.DataFrame):
        self.closes = closes
        self.volumes = volumes

    def update(self, now_ms=None, force=False):
        return self.closes.copy(), self.volumes.copy()

    def latest_closed_ts(self, now_ms=None):
        return self.closes.index[-1]


def _make_data():
    index = pd.date_range("2026-12-14 00:00", periods=30, freq="1h", tz="UTC")
    closes = pd.DataFrame({"BTCUSDT": 100.0, "ETHUSDT": 50.0, "SOLUSDT": 10.0}, index=index)
    # Latest 2h VWAP dip on SOL: VWAP=(10+9.5)/2=9.75, dev=-2.56%.
    closes.loc[index[-1], "SOLUSDT"] = 9.5
    volumes = pd.DataFrame({"BTCUSDT": 1000.0, "ETHUSDT": 1000.0, "SOLUSDT": 1000.0}, index=index)
    return index, closes, volumes


def _engine(tmp_path: Path, *, extra_state: bool = False, spot_equity_cap=None):
    index, closes, volumes = _make_data()
    latest_ts = index[-1]
    config = HFLiveConfig(
        mode="testnet",
        carry_symbols=("BTCUSDT", "ETHUSDT"),
        event_symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
        carry_weight=0.70,
        event_weight=0.30,
        carry_gross=1.6667,
        spot_equity_cap=spot_equity_cap,
        trend_filter="none",
        top_k=1,
        selection_refresh_days=30,
        state_path=str(tmp_path / "state.json"),
        journal_path=str(tmp_path / "journal.jsonl"),
        kline_cache_dir=str(tmp_path / "klines"),
        risk=HFRiskConfig(kill_switch_path=str(tmp_path / "KILL")),
    )
    config.validate()
    spot = FakeSpot({"USDT": 6000.0, "BTC": 0.0, "ETH": 0.0}, {"BTCUSDT": 100.0, "ETHUSDT": 50.0})
    futures = FakeFutures(4000.0, {"BTCUSDT": 100.0, "ETHUSDT": 50.0, "SOLUSDT": 10.0})
    store = FakeDataStore(closes, volumes)
    state = HFLiveState(
        selection_ts=latest_ts.isoformat(),
        selection_trend_filter="none",
        selection=[
            {
                "key": "vwap2_th0.020_h4_cap0.5",
                "window": 2,
                "threshold": 0.02,
                "hold": 4,
                "cap": 0.5,
                "val_sharpe": 2.0,
            }
        ],
        selection_val_start=str(index[0]),
        selection_val_end=str(latest_ts),
        day=datetime.now(timezone.utc).date().isoformat(),
    )
    engine = HFLiveEngine(config, spot, futures, state, data_store=store)
    now = (latest_ts + pd.Timedelta(hours=1)).to_pydatetime() + timedelta(seconds=60)
    return engine, spot, futures, store, state, now, closes


def test_config_validation_rejects_bad_weights():
    with pytest.raises(ValueError):
        HFLiveConfig(carry_weight=0.6, event_weight=0.3).validate()
    with pytest.raises(ValueError):
        HFLiveConfig(exchange="okx").validate()
    with pytest.raises(ValueError):
        HFLiveConfig(carry_weight=0.8, event_weight=0.2, carry_gross=0.0).validate()
    with pytest.raises(ValueError):
        HFLiveConfig(leverage=3, margin_fraction=0.20).validate()
    with pytest.raises(ValueError):
        HFLiveConfig(carry_symbols=("BTCUSDT", "BTCUSDT")).validate()
    with pytest.raises(ValueError):
        HFLiveConfig(event_symbols=("SOLUSDT",), trend_filter="ema2400").validate()
    with pytest.raises(ValueError):
        HFLiveConfig(spot_equity_cap=0.0).validate()


def test_engine_first_cycle_opens_carry_and_event(tmp_path):
    engine, spot, futures, _, state, now, _ = _engine(tmp_path)
    status = engine.run_once(now)
    assert "processed" in status
    assert "new_events" not in status  # compact status; check state instead
    assert state.last_processed_ts is not None
    # Carry: 0.7*10000*1.6667/2 = 5833.45 total perp leg, ~2916.67 per symbol.
    assert futures.positions["BTCUSDT"]["amt"] == pytest.approx(-29.1667, rel=1e-3)
    assert futures.positions["ETHUSDT"]["amt"] == pytest.approx(-58.3333, rel=1e-3)
    # Event: 30% budget * 0.5 cap = 1500 USDT; SOL mark 10 -> 150 units.
    assert futures.positions["SOLUSDT"]["amt"] == pytest.approx(150.0, rel=1e-3)
    # Spot carry matches the short perp base quantity.
    assert spot.free["BTC"] == pytest.approx(29.17, rel=1e-3)
    assert spot.free["ETH"] == pytest.approx(58.33, rel=1e-3)
    assert "SOLUSDT" in state.event_entries["vwap2_th0.020_h4_cap0.5"]
    # Same bar twice -> no_new_bar, no new orders.
    order_count = len(futures.orders) + len(spot.orders)
    assert engine.run_once(now) == "no_new_bar"
    assert len(futures.orders) + len(spot.orders) == order_count


def test_event_position_exits_after_hold(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path)
    engine.run_once(now)
    index = closes.index
    base_end = index[-1]
    # Advance 4 bars; the entry at latest_ts expires after hold=4 bars.
    for step in range(1, 5):
        new_ts = base_end + pd.Timedelta(hours=step)
        row_c = closes.iloc[-1].copy()
        row_c["SOLUSDT"] = 10.0
        closes.loc[new_ts] = row_c
        store.closes = closes
        store.volumes.loc[new_ts] = [1000.0, 1000.0, 1000.0]
        step_now = (new_ts + pd.Timedelta(hours=1)).to_pydatetime() + timedelta(seconds=60)
        engine.run_once(step_now)
    assert "SOLUSDT" not in futures.positions or abs(futures.positions["SOLUSDT"]["amt"]) < 1e-6


def test_held_event_quantity_does_not_rebalance_on_price_drift(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path)
    engine.run_once(now)
    assert futures.positions["SOLUSDT"]["amt"] == pytest.approx(150.0)
    order_count = len(futures.orders)
    base_end = closes.index[-1]
    new_ts = base_end + pd.Timedelta(hours=1)
    futures.marks["SOLUSDT"] = 10.5
    closes.loc[new_ts] = closes.iloc[-1].copy()
    closes.loc[new_ts, "SOLUSDT"] = 10.5
    store.closes = closes
    store.volumes.loc[new_ts] = [1000.0, 1000.0, 1000.0]
    next_now = (new_ts + pd.Timedelta(hours=1)).to_pydatetime() + timedelta(seconds=60)
    engine.run_once(next_now)
    # The active-set weights did not change, so the base quantity is held.
    assert state.event_qty["SOLUSDT"] == pytest.approx(150.0)
    assert futures.positions["SOLUSDT"]["amt"] == pytest.approx(150.0)
    assert len(futures.orders) == order_count


def test_missed_bars_are_replayed_for_event_entries(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path)
    base_end = closes.index[-1]
    # Start flat: remove the synthetic dip on the startup bar.
    closes.loc[base_end, "SOLUSDT"] = 10.0
    store.closes = closes
    engine.run_once(now)
    assert not state.event_entries
    # Two bars are missed while the process is down; a SOL dip happens on the first.
    for step, sol in ((1, 9.5), (2, 10.0), (3, 10.0)):
        ts = base_end + pd.Timedelta(hours=step)
        closes.loc[ts] = closes.iloc[-1].copy()
        closes.loc[ts, "SOLUSDT"] = sol
        store.volumes.loc[ts] = [1000.0, 1000.0, 1000.0]
    store.closes = closes
    latest = base_end + pd.Timedelta(hours=3)
    next_now = (latest + pd.Timedelta(hours=1)).to_pydatetime() + timedelta(seconds=60)
    engine.run_once(next_now)
    entry_ts = (base_end + pd.Timedelta(hours=1)).isoformat()
    assert entry_ts in state.event_entries["vwap2_th0.020_h4_cap0.5"]["SOLUSDT"]
    assert futures.positions["SOLUSDT"]["amt"] == pytest.approx(150.0)


def test_event_data_failure_keeps_carry_running_and_preserves_events(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path)
    engine.run_once(now)
    assert futures.positions["SOLUSDT"]["amt"] == pytest.approx(150.0)
    carry_before = futures.positions["BTCUSDT"]["amt"]

    def broken_update(now_ms=None, force=False):
        raise RuntimeError("testnet kline outage")

    store.update = broken_update
    base_end = closes.index[-1]
    new_ts = base_end + pd.Timedelta(hours=1)
    next_now = (new_ts + pd.Timedelta(hours=1)).to_pydatetime() + timedelta(seconds=60)
    status = engine.run_once(next_now)
    assert status.startswith("data_error")
    assert state.halted is False
    assert state.last_processed_ts == base_end.isoformat()
    assert futures.positions["BTCUSDT"]["amt"] == pytest.approx(carry_before)
    assert futures.positions["SOLUSDT"]["amt"] == pytest.approx(150.0)
    assert state.event_qty["SOLUSDT"] == pytest.approx(150.0)


def test_selection_failure_carries_on_without_halting(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path)
    state.selection = []
    state.selection_ts = None
    state.selection_trend_filter = None
    status = engine.run_once(now)
    assert status.startswith("selection_error")
    assert state.halted is False
    # Carry still opens; no event orders because selection failed.
    assert futures.positions["BTCUSDT"]["amt"] < 0
    assert futures.positions["ETHUSDT"]["amt"] < 0
    assert "SOLUSDT" not in futures.positions
    assert state.last_processed_ts is None


def test_order_lookup_failure_fails_closed(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path)

    def broken_lookup(symbol, client_order_id):
        raise FakeAPIError("lookup timeout", -1001)

    futures.get_order = broken_lookup
    status = engine.run_once(now)
    assert status == "order_error"
    assert state.halted is True
    assert futures.orders == {}
    assert spot.orders == {}
    assert not futures.positions


def test_halted_runner_retries_flatten_until_flat(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path)
    engine.run_once(now)
    assert futures.positions
    state.halted = True
    state.halt_reason = "manual_test"
    state.needs_flatten = True
    status = engine.run_once(now + timedelta(minutes=1))
    assert status == "halted:manual_test"
    assert state.needs_flatten is False
    assert futures.positions == {}
    assert abs(spot.free.get("BTC", 0.0)) < 1e-6


def test_margin_priority_keeps_carry_and_scales_event(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path)
    spot.free["USDT"] = 5800.0
    futures.wallet = 1000.0
    engine.run_once(now)
    # Carry is sized first from futures margin: 0.75 * 1000 / 0.20 = 3750 notional.
    assert abs(futures.positions["BTCUSDT"]["amt"] * 100.0) == pytest.approx(1875.0, rel=1e-2)
    assert abs(futures.positions["ETHUSDT"]["amt"] * 50.0) == pytest.approx(1875.0, rel=1e-2)
    # No margin room remains for event risk.
    assert "SOLUSDT" not in futures.positions
    assert state.event_qty == {}


def test_spot_equity_cap_enables_full_target_with_small_futures(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path, spot_equity_cap=16_000.0)
    spot.free["USDT"] = 58_000.0
    futures.wallet = 5_000.0
    snapshot = engine.fetch_snapshot(now)
    assert snapshot.spot_equity == pytest.approx(58_000.0)
    assert snapshot.managed_spot_equity == pytest.approx(16_000.0)
    assert snapshot.idle_spot_equity == pytest.approx(42_000.0)
    assert snapshot.total_equity == pytest.approx(21_000.0)
    assert snapshot.account_equity == pytest.approx(63_000.0)

    engine.run_once(now)
    # Full 70/30 at ~21k: per-leg carry = 0.7*21000*1.6667/2 = 12,250, split BTC/ETH.
    assert abs(futures.positions["BTCUSDT"]["amt"]) * 100.0 == pytest.approx(6_125.0, rel=1e-2)
    assert abs(futures.positions["ETHUSDT"]["amt"]) * 50.0 == pytest.approx(6_125.0, rel=1e-2)
    # Event budget = 0.3*21000 = 6,300; SOL gets 0.5 weight -> 3,150 notional = 315 units.
    assert futures.positions["SOLUSDT"]["amt"] == pytest.approx(315.0, rel=1e-2)
    assert state.last_event_budget == pytest.approx(6_300.0, rel=1e-2)
    # Spot only uses the managed part; the rest of the USDT stays idle.
    assert spot.free["USDT"] > 40_000.0
    assert abs(spot.free["BTC"]) * 100.0 == pytest.approx(6_125.0, rel=1e-2)


def test_managed_spot_pnl_flows_into_strategy_equity(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path, spot_equity_cap=16_000.0)
    spot.free["USDT"] = 58_000.0
    futures.wallet = 5_000.0
    engine.run_once(now)
    assert state.spot_idle_usdt == pytest.approx(42_000.0)
    assert state.spot_managed_capital == pytest.approx(16_000.0)
    snapshot = engine.fetch_snapshot(now)
    assert snapshot.managed_spot_equity == pytest.approx(16_000.0)
    assert snapshot.total_equity == pytest.approx(21_000.0)

    # BTC/ETH +10%: spot long gains 1,225, perp short loses 1,225 (carry net ~0);
    # the SOL event long gains 315, so strategy equity should rise by ~315.
    spot.prices.update({"BTCUSDT": 110.0, "ETHUSDT": 55.0})
    futures.marks.update({"BTCUSDT": 110.0, "ETHUSDT": 55.0, "SOLUSDT": 11.0})
    snapshot = engine.fetch_snapshot(now)
    assert snapshot.managed_spot_equity == pytest.approx(17_225.0, rel=1e-3)
    assert snapshot.idle_spot_equity == pytest.approx(42_000.0)
    assert snapshot.spot_equity == pytest.approx(59_225.0, rel=1e-3)
    assert snapshot.futures_unrealized == pytest.approx(-910.0, rel=1e-2)
    assert snapshot.total_equity == pytest.approx(21_315.0, rel=1e-3)
    assert snapshot.account_equity == pytest.approx(63_315.0, rel=1e-3)


def test_spot_allocation_migrates_existing_state_from_first_cycle(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path, spot_equity_cap=16_000.0)
    spot.free["USDT"] = 58_000.0
    futures.wallet = 5_000.0
    engine.run_once(now)
    # Simulate a state written before the spot-allocation fields existed.
    state.spot_idle_usdt = None
    state.spot_cap_used = None
    state.spot_managed_capital = None
    state.peak_equity = 21_195.52  # inflated by the old futures-only accounting
    save_state(Path(tmp_path / "state.json"), state)
    migrated = load_state(Path(tmp_path / "state.json"))
    spot.prices.update({"BTCUSDT": 110.0, "ETHUSDT": 55.0})
    futures.marks.update({"BTCUSDT": 110.0, "ETHUSDT": 55.0, "SOLUSDT": 11.0})
    fresh = HFLiveEngine(engine.config, spot, futures, migrated, data_store=store)
    snapshot = fresh.fetch_snapshot(now)
    assert migrated.spot_idle_usdt == pytest.approx(42_000.0)
    assert migrated.spot_cap_used == pytest.approx(16_000.0)
    assert migrated.spot_managed_capital == pytest.approx(16_000.0)
    assert migrated.peak_equity == pytest.approx(21_000.0)
    assert snapshot.managed_spot_equity == pytest.approx(17_225.0, rel=1e-3)
    assert snapshot.total_equity == pytest.approx(21_315.0, rel=1e-3)


def test_carry_requires_both_legs_above_minimums(tmp_path):
    engine, spot, futures, store, state, now, closes = _engine(tmp_path)
    spot.free["USDT"] = 60.0
    futures.wallet = 40.0
    plan = engine.plan_carry(engine.fetch_snapshot(now))
    # BTC futures min notional is 50; the tiny BTC leg is omitted entirely.
    assert "BTCUSDT" not in plan["qty"]
    assert "ETHUSDT" in plan["qty"]
    assert any(note.startswith("carry_skipped:BTCUSDT") for note in plan["notes"])


def test_kill_switch_flattens_and_halts(tmp_path):
    engine, spot, futures, _, state, now, _ = _engine(tmp_path)
    engine.run_once(now)
    assert futures.positions
    (tmp_path / "KILL").write_text("stop", encoding="utf-8")
    status = engine.run_once(now + timedelta(minutes=1))
    assert status == "kill_switch"
    assert state.halted is True
    assert state.halt_reason == "kill_switch"
    assert futures.positions == {}
    assert abs(spot.free.get("BTC", 0.0)) < 1e-6
    assert abs(spot.free.get("ETH", 0.0)) < 1e-6


def test_daily_loss_limit_flattens_and_halts(tmp_path):
    engine, spot, futures, _, state, now, _ = _engine(tmp_path)
    state.day = now.date().isoformat()
    state.day_start_equity = 20_000.0
    state.peak_equity = 20_000.0
    status = engine.run_once(now)
    assert status == "daily_loss_limit"
    assert state.halted is True
    assert futures.positions == {}


def test_flatten_method_closes_everything(tmp_path):
    engine, spot, futures, _, state, now, _ = _engine(tmp_path)
    engine.run_once(now)
    result = engine.flatten("manual", now)
    assert result["orders"] >= 5
    assert futures.positions == {}
    assert abs(spot.free.get("BTC", 0.0)) < 1e-6


def test_state_round_trip(tmp_path):
    state = HFLiveState(
        last_processed_ts="2026-12-14T00:00:00+00:00",
        selection=[{"key": "a"}],
        event_entries={"a": {"SOLUSDT": ["2026-12-14T00:00:00+00:00"]}},
        carry_qty={"BTCUSDT": 0.1},
    )
    path = tmp_path / "state.json"
    save_state(path, state)
    loaded = load_state(path)
    assert loaded.event_entries == state.event_entries
    assert loaded.carry_qty == state.carry_qty
    assert loaded.selection_ts is None


def test_spot_ticker_price_uses_public_endpoint(monkeypatch):
    from live.exchange.binance import BinanceClient

    client = BinanceClient()
    calls = []

    def fake_public(path, params):
        calls.append((path, params))
        return {"symbol": "BTCUSDT", "price": "123.45"}

    monkeypatch.setattr(client, "_public_get", fake_public)
    assert client.get_ticker_price("btcusdt") == pytest.approx(123.45)
    assert calls[0] == ("/api/v3/ticker/price", {"symbol": "BTCUSDT"})


def _write_hf_config(tmp_path: Path) -> Path:
    payload = {
        "exchange": "binance",
        "mode": "testnet",
        "carry_symbols": ["BTCUSDT", "ETHUSDT"],
        "event_symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
        "carry_weight": 0.70,
        "event_weight": 0.30,
        "carry_gross": 1.6667,
        "trend_filter": "none",
        "top_k": 1,
        "selection_refresh_days": 30,
        "state_path": str(tmp_path / "state.json"),
        "journal_path": str(tmp_path / "journal.jsonl"),
        "kline_cache_dir": str(tmp_path / "klines"),
        "risk": {"kill_switch_path": str(tmp_path / "KILL")},
    }
    path = tmp_path / "hf_testnet.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_hf_config_yaml_round_trip(tmp_path):
    from hf.live.config import load_config

    path = _write_hf_config(tmp_path)
    config = load_config(path)
    assert config.carry_symbols == ("BTCUSDT", "ETHUSDT")
    assert config.carry_weight == pytest.approx(0.7)
    assert config.all_symbols == ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    assert config.interval_minutes == 60
    overridden = load_config(path, overrides={"trend_filter": "none"})
    assert overridden.trend_filter == "none"


def test_hf_cli_live_mode_requires_gate(tmp_path, monkeypatch):
    from hf.live import cli

    path = _write_hf_config(tmp_path)
    monkeypatch.delenv("LIVE_TRADING_ENABLED", raising=False)
    with pytest.raises(SystemExit):
        cli.main(["--config", str(path), "--mode", "live", "--once"])


def test_hf_cli_missing_keys_fails_cleanly(tmp_path, monkeypatch):
    from hf.live import cli

    path = _write_hf_config(tmp_path)
    for name in (
        "BINANCE_SPOT_API_KEY",
        "BINANCE_SPOT_API_SECRET",
        "BINANCE_API_KEY",
        "BINANCE_API_SECRET",
        "BINANCE_FUTURES_API_KEY",
        "BINANCE_FUTURES_API_SECRET",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--config", str(path), "--check"])
    assert "Missing API credentials" in str(excinfo.value)


def test_hf_cli_check_is_read_only(tmp_path, monkeypatch, capsys):
    from hf.live import cli
    from hf.live.state import save_state

    path = _write_hf_config(tmp_path)
    engine, spot, futures, store, state, now, _ = _engine(tmp_path)
    save_state(Path(state_path := str(tmp_path / "state.json")), state)
    before = Path(state_path).read_text(encoding="utf-8")
    monkeypatch.setattr(cli, "build_clients", lambda config: (spot, futures))
    monkeypatch.setattr(cli, "build_data_store", lambda config, fut: store)
    cli.main(["--config", str(path), "--check"])
    output = capsys.readouterr().out
    assert "Read-Only Check" in output
    assert "selected configs" in output
    assert "No orders were placed" in output
    assert futures.orders == {}
    assert spot.orders == {}
    assert Path(state_path).read_text(encoding="utf-8") == before


def test_hf_cli_account_is_read_only(tmp_path, monkeypatch, capsys):
    from hf.live import cli

    path = _write_hf_config(tmp_path)
    engine, spot, futures, store, state, now, _ = _engine(tmp_path)
    monkeypatch.setattr(cli, "build_clients", lambda config: (spot, futures))
    cli.main(["--config", str(path), "--account"])
    output = capsys.readouterr().out
    assert "spot balances" in output
    assert "futures positions" in output
    assert futures.orders == {}


def test_hf_cli_once_and_flatten_reset(tmp_path, monkeypatch):
    from hf.live import cli

    path = _write_hf_config(tmp_path)
    engine, spot, futures, store, state, now, _ = _engine(tmp_path)
    from hf.live.state import save_state

    save_state(Path(tmp_path / "state.json"), state)
    monkeypatch.setattr(cli, "build_clients", lambda config: (spot, futures))
    monkeypatch.setattr(cli, "build_data_store", lambda config, fut: store)
    # The CLI uses wall-clock time; make the fake data store look current.
    latest = store.closes.index[-1]
    now_ms = int((latest + pd.Timedelta(hours=1, minutes=1)).timestamp() * 1000)
    store.update = lambda now_ms=None, force=False: (store.closes.copy(), store.volumes.copy())
    store.latest_closed_ts = lambda now_ms=None: latest
    # Patch engine time so stale checks pass with the synthetic bars.
    import hf.live.engine as engine_module

    real_now = engine_module.utc_now
    monkeypatch.setattr(
        engine_module,
        "utc_now",
        lambda: (latest + pd.Timedelta(hours=1, minutes=1)).to_pydatetime(),
    )
    cli.main(["--config", str(path), "--once"])
    assert futures.leverage == {"BTCUSDT": 5, "ETHUSDT": 5, "SOLUSDT": 5}
    assert futures.positions
    assert Path(tmp_path / "state.json").exists()
    assert Path(tmp_path / "journal.jsonl").exists()

    cli.main(["--config", str(path), "--flatten-testnet", "--reset-state"])
    assert futures.positions == {}
    assert abs(spot.free.get("BTC", 0.0)) < 1e-6
    assert not Path(tmp_path / "state.json").exists()
    assert Path(tmp_path / "state.json.bak").exists()
    monkeypatch.setattr(engine_module, "utc_now", real_now)


def test_dashboard_snapshot_from_fake_venues(tmp_path):
    from hf.live.dashboard import DashboardService

    engine, spot, futures, store, state, now, closes = _engine(tmp_path)
    engine.run_once(now)
    state.last_cycle_ts = datetime.now(timezone.utc).isoformat()
    save_state(Path(tmp_path / "state.json"), state)
    service = DashboardService(engine.config, spot, futures, cache_seconds=0, fills_cache_seconds=0)
    snapshot = service.build_snapshot(force=True)

    assert snapshot["errors"] == []
    assert snapshot["runner"]["status"] == "running"
    assert snapshot["runner"]["last_processed_ts"] is not None
    assert snapshot["account"]["strategy_equity"] == pytest.approx(10_000.0, rel=2e-3)
    assert snapshot["account"]["spot"]["managed"] == pytest.approx(6_000.0, rel=2e-3)
    assert snapshot["account"]["spot"]["managed_capital"] == pytest.approx(6_000.0, rel=2e-3)
    assert snapshot["account"]["spot"]["unrealized_pnl"] == pytest.approx(0.0, abs=1.0)
    symbols = {row["symbol"] for row in snapshot["positions"]}
    assert {"BTCUSDT", "ETHUSDT", "SOLUSDT"} <= symbols
    btc = next(row for row in snapshot["positions"] if row["symbol"] == "BTCUSDT")
    assert btc["status"] == "carry"
    assert btc["net_delta"] == pytest.approx(0.0, abs=1e-6)
    sol = next(row for row in snapshot["positions"] if row["symbol"] == "SOLUSDT")
    assert sol["status"] == "event"
    assert sol["futures_qty"] == pytest.approx(150.0)
    assert len(snapshot["orders"]["journal"]) >= 5
    assert len(snapshot["equity_history"]) == 1
    assert snapshot["strategy"]["carry_qty"]["BTCUSDT"] == pytest.approx(state.carry_qty["BTCUSDT"])
    assert snapshot["strategy"]["event_budget_desired"] == pytest.approx(3_000.0)
    assert snapshot["runner"]["day_pnl"] == pytest.approx(0.0, abs=50.0)


def test_dashboard_strategy_equity_includes_spot_pnl_with_cap(tmp_path):
    from hf.live.dashboard import DashboardService

    engine, spot, futures, store, state, now, closes = _engine(tmp_path, spot_equity_cap=16_000.0)
    spot.free["USDT"] = 58_000.0
    futures.wallet = 5_000.0
    engine.run_once(now)
    spot.prices.update({"BTCUSDT": 110.0, "ETHUSDT": 55.0})
    futures.marks.update({"BTCUSDT": 110.0, "ETHUSDT": 55.0, "SOLUSDT": 11.0})
    service = DashboardService(engine.config, spot, futures, cache_seconds=0, fills_cache_seconds=0)
    snapshot = service.build_snapshot(force=True)

    assert snapshot["account"]["spot"]["managed"] == pytest.approx(17_225.0, rel=1e-3)
    assert snapshot["account"]["spot"]["unrealized_pnl"] == pytest.approx(1_225.0, rel=1e-3)
    assert snapshot["account"]["futures"]["unrealized_pnl"] == pytest.approx(-910.0, rel=1e-2)
    assert snapshot["account"]["strategy_equity"] == pytest.approx(21_315.0, rel=1e-3)
    assert snapshot["runner"]["day_pnl"] == pytest.approx(315.0, rel=2e-2)


def test_dashboard_reconciles_legacy_cycle_equity():
    from hf.live.dashboard import reconcile_cycle_equity

    cycles = [
        {
            "spot_equity": 59_444.681675,
            "managed_spot_equity": 16_000.0,
            "idle_spot_equity": 43_444.681675,
            "futures_equity": 4_995.52723596,
            "total_equity": 20_995.52723596,
        },
        {
            "spot_equity": 59_366.15879,
            "managed_spot_equity": 16_000.0,
            "idle_spot_equity": 43_366.15879,
            "futures_equity": 5_066.59748301,
            "total_equity": 21_066.59748301,
        },
    ]
    reconcile_cycle_equity(cycles, 43_444.681675)
    assert cycles[0]["total_equity"] == pytest.approx(20_995.52723596)
    assert cycles[1]["managed_spot_equity"] == pytest.approx(15_921.477115)
    assert cycles[1]["idle_spot_equity"] == pytest.approx(43_444.681675)
    assert cycles[1]["total_equity"] == pytest.approx(20_988.07459801)


def test_dashboard_summarizes_journal_orders_cycles_and_events():
    from hf.live.dashboard import summarize_journal

    records = [
        {
            "ts": "2026-12-15T14:00:00+00:00",
            "event": "order",
            "venue": "futures",
            "symbol": "BTCUSDT",
            "side": "SELL",
            "purpose": "n",
            "requested_quantity": 0.1,
            "executed_quantity": 0.1,
            "avg_price": 0.0,
            "status": "FILLED",
            "client_order_id": "cid-1",
        },
        {
            "ts": "2026-12-15T14:01:00+00:00",
            "event": "order_error",
            "venue": "futures",
            "symbol": "ETHUSDT",
            "side": "SELL",
            "error": "margin",
            "code": -2019,
            "client_order_id": "cid-2",
        },
        {
            "ts": "2026-12-15T14:02:00+00:00",
            "event": "carry_plan",
            "desired_total": 100.0,
            "carry_total": 100.0,
            "qty": {"BTCUSDT": 0.1},
        },
        {
            "ts": "2026-12-15T14:03:00+00:00",
            "event": "cycle",
            "bar": "2026-12-15 13:00:00+00:00",
            "total_equity": 21000.0,
            "spot_equity": 59000.0,
            "futures_equity": 5000.0,
            "margin_ratio": 0.49,
            "trend_ok": False,
        },
    ]
    summary = summarize_journal(records)
    assert len(summary["orders"]) == 2
    assert summary["orders"][0]["ts"] == "2026-12-15T14:01:00+00:00"
    assert summary["orders"][0]["event"] == "order_error"
    assert summary["orders"][0]["code"] == -2019
    assert summary["orders"][1]["client_order_id"] == "cid-1"
    assert summary["orders"][1]["avg_price"] == pytest.approx(0.0)
    assert len(summary["cycles"]) == 1
    assert summary["last_cycle"]["trend_ok"] is False
    assert summary["last_cycle"]["total_equity"] == pytest.approx(21000.0)
    event_names = [item["event"] for item in summary["events"]]
    assert "carry_plan" in event_names
    assert "cycle" not in event_names


def test_dashboard_enriches_missing_futures_order_price(tmp_path):
    from hf.live.dashboard import DashboardService

    engine, spot, futures, store, state, now, closes = _engine(tmp_path)
    record = {
        "ts": "2026-12-15T14:00:00+00:00",
        "event": "order",
        "venue": "futures",
        "symbol": "BTCUSDT",
        "side": "SELL",
        "purpose": "n",
        "requested_quantity": 0.1,
        "executed_quantity": 0.1,
        "avg_price": 0.0,
        "status": "FILLED",
        "client_order_id": "cid-enrich",
    }
    Path(tmp_path / "journal.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    futures.orders["cid-enrich"] = OrderResult(
        order_id="o-1",
        client_order_id="cid-enrich",
        status="FILLED",
        executed_qty=0.1,
        avg_price=123.45,
        raw={},
    )
    save_state(Path(tmp_path / "state.json"), state)
    service = DashboardService(engine.config, spot, futures, cache_seconds=0, fills_cache_seconds=0)
    snapshot = service.build_snapshot(force=True)
    order = snapshot["orders"]["journal"][0]
    assert order["avg_price"] == pytest.approx(123.45)
    assert order["executed_quantity"] == pytest.approx(0.1)


def test_dashboard_http_endpoints(tmp_path):
    import threading
    import urllib.request

    from hf.live.dashboard import DashboardService, create_server

    engine, spot, futures, store, state, now, closes = _engine(tmp_path)
    engine.run_once(now)
    state.last_cycle_ts = datetime.now(timezone.utc).isoformat()
    save_state(Path(tmp_path / "state.json"), state)
    service = DashboardService(engine.config, spot, futures, cache_seconds=0, fills_cache_seconds=0)
    server = create_server(service, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
        assert "Carry + Event Monitor" in html
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/snapshot", timeout=10) as resp:
            snapshot = json.loads(resp.read().decode("utf-8"))
        assert snapshot["runner"]["status"] == "running"
        assert snapshot["positions"]
        assert snapshot["orders"]["journal"]
    finally:
        server.shutdown()
        server.server_close()
