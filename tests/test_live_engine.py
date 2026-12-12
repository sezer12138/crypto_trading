"""End-to-end engine tests with a scripted strategy and fake venue."""

import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from live.config import LiveConfig, PaperConfig, RiskConfig
from live.engine import LiveMomentumEngine
from live.exchange.base import ExchangeClient
from live.models import Balance, Instrument, OrderRequest, OrderResult
from live.risk import RiskLimits, RiskManager
from live.state import EngineState, utc_day
from strategies._base import TradeOrder


class FakeExchange(ExchangeClient):
    name = "fake"

    def __init__(self, frame):
        self.frame = frame
        self.quote = 10_000.0
        self.base = 0.0
        self.cost_basis = 0.0
        self.orders = {}
        self.instrument = Instrument("BTCUSDT", "BTC", "USDT", 0.001, 0.001, 5.0)

    def fetch_closed_candles(self, symbol, interval, limit):
        return self.frame.copy()

    def get_balances(self):
        return {
            "BTC": Balance("BTC", self.base),
            "USDT": Balance("USDT", self.quote),
        }

    def get_instrument(self, symbol):
        return self.instrument

    def place_market_order(self, request: OrderRequest):
        price = float(self.frame["close"].iloc[-1])
        if request.side == "BUY":
            quantity = request.quantity
            self.quote -= quantity * price
            self.base += quantity
            self.cost_basis += quantity * price
            avg = price
        else:
            quantity = min(request.quantity, self.base)
            self.quote += quantity * price
            self.base -= quantity
            self.cost_basis = max(0.0, self.cost_basis - quantity * price)
            avg = price
        result = OrderResult(
            order_id="fake-1",
            client_order_id=request.client_order_id,
            status="FILLED",
            executed_qty=quantity,
            avg_price=avg,
            raw={},
        )
        self.orders[request.client_order_id] = result
        return result

    def get_order(self, symbol, client_order_id):
        return self.orders.get(client_order_id)

    @property
    def avg_entry(self):
        return self.cost_basis / self.base if self.base > 0 else 0.0


class ScriptedStrategy:
    def __init__(self, signal):
        self.signal = signal

    def generate_signals(self, df):
        df = df.copy()
        df["signal"] = 0
        df.loc[df.index[-1], "signal"] = self.signal
        return df

    def generate_order(self, bar, previous, portfolio, index):
        return TradeOrder(1, quantity=50.0)


def _frame(close=100.0, periods=4):
    index = pd.date_range("2026-01-01", periods=periods, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": [close] * periods,
            "high": [close] * periods,
            "low": [close] * periods,
            "close": [close] * periods,
            "volume": [1000.0] * periods,
        },
        index=index,
    )


def _build(frame, signal, risk=None):
    config = LiveConfig(
        initial_capital=10_000,
        candle_buffer=2_000,
        risk=risk
        or RiskConfig(
            max_position_pct=0.95,
            stop_loss_pct=0.05,
            daily_loss_pct=0.50,
            max_drawdown_pct=0.50,
        ),
        paper=PaperConfig(),
    )
    exchange = FakeExchange(frame)
    state = EngineState(
        quote_free=10_000,
        peak_equity=10_000,
        day=utc_day(),
        day_start_equity=10_000,
    )
    limits = RiskLimits(
        max_position_pct=config.risk.max_position_pct,
        stop_loss_pct=config.risk.stop_loss_pct,
        daily_loss_pct=config.risk.daily_loss_pct,
        max_drawdown_pct=config.risk.max_drawdown_pct,
        min_notional=config.risk.min_notional,
    )
    engine = LiveMomentumEngine(
        config,
        exchange,
        state,
        risk=RiskManager(limits),
        strategy=ScriptedStrategy(signal),
    )
    return engine, exchange, state


def test_engine_buys_then_sells_on_signal(tmp_path, monkeypatch):
    engine, exchange, state = _build(_frame(), 1)
    config = engine.config
    object.__setattr__(config, "state_path", str(tmp_path / "state.json"))
    object.__setattr__(config, "journal_path", str(tmp_path / "journal.jsonl"))
    now = engine.exchange.frame.index[-1] + timedelta(minutes=5)

    assert engine.run_once(now) == "buy"
    assert exchange.base == 50.0
    assert state.avg_entry == 100.0
    assert state.last_processed_ts is not None

    next_index = pd.date_range("2026-01-01 04:00", periods=1, freq="1h", tz="UTC")
    next_frame = pd.DataFrame(
        {
            "open": [100.0],
            "high": [100.0],
            "low": [100.0],
            "close": [100.0],
            "volume": [1000.0],
        },
        index=next_index,
    )
    exchange.frame = pd.concat([exchange.frame, next_frame])
    engine.strategy.signal = -1

    assert engine.run_once(next_index[-1] + timedelta(minutes=5)) == "sell"
    assert exchange.base == 0.0
    assert state.base_free == 0.0


def test_engine_stop_loss_flattens_without_new_bar(tmp_path):
    engine, exchange, state = _build(_frame(), 1)
    object.__setattr__(engine.config, "state_path", str(tmp_path / "state.json"))
    object.__setattr__(engine.config, "journal_path", str(tmp_path / "journal.jsonl"))
    now = engine.exchange.frame.index[-1] + timedelta(minutes=5)
    assert engine.run_once(now) == "buy"

    lower = engine.exchange.frame.copy()
    lower.loc[lower.index[-1], ["open", "high", "low", "close"]] = 94.0
    exchange.frame = lower

    assert engine.run_once(now + timedelta(minutes=30)) == "stop_loss"
    assert exchange.base == 0.0


def test_engine_ignores_already_processed_bar(tmp_path):
    engine, exchange, state = _build(_frame(), 1)
    object.__setattr__(engine.config, "state_path", str(tmp_path / "state.json"))
    object.__setattr__(engine.config, "journal_path", str(tmp_path / "journal.jsonl"))
    now = engine.exchange.frame.index[-1] + timedelta(minutes=5)
    assert engine.run_once(now) == "buy"
    base_after_buy = exchange.base

    assert engine.run_once(now + timedelta(minutes=10)) == "no_new_bar"
    assert exchange.base == base_after_buy


def test_engine_daily_loss_halts_and_flattens(tmp_path):
    risk = RiskConfig(
        max_position_pct=0.95,
        stop_loss_pct=0.50,
        daily_loss_pct=0.03,
        max_drawdown_pct=0.50,
    )
    engine, exchange, state = _build(_frame(), 1, risk=risk)
    object.__setattr__(engine.config, "state_path", str(tmp_path / "state.json"))
    object.__setattr__(engine.config, "journal_path", str(tmp_path / "journal.jsonl"))
    now = engine.exchange.frame.index[-1] + timedelta(minutes=5)
    assert engine.run_once(now) == "buy"

    lower = engine.exchange.frame.copy()
    lower.loc[lower.index[-1], ["open", "high", "low", "close"]] = 90.0
    exchange.frame = lower

    assert engine.run_once(now + timedelta(minutes=10)) == "daily_loss_limit"
    assert exchange.base == 0.0
    assert state.halted is True


class _PaperPublic:
    name = "paper-public"

    def __init__(self, frame):
        self.frame = frame
        self.instrument = Instrument("BTCUSDT", "BTC", "USDT", 0.001, 0.001, 5.0)

    def fetch_closed_candles(self, symbol, interval, limit):
        return self.frame.copy()

    def get_instrument(self, symbol):
        return self.instrument


def test_engine_can_fill_through_paper_exchange(tmp_path):
    from live.exchange.paper import PaperExchange

    frame = _frame()
    paper = PaperExchange(
        public=_PaperPublic(frame),
        base_currency="BTC",
        quote_currency="USDT",
        quote_free=10_000.0,
        commission_rate=0.001,
        slippage=0.001,
        instrument=Instrument("BTCUSDT", "BTC", "USDT", 0.001, 0.001, 5.0),
    )
    config = LiveConfig(
        initial_capital=10_000,
        candle_buffer=2_000,
        risk=RiskConfig(daily_loss_pct=0.50, max_drawdown_pct=0.50),
    )
    object.__setattr__(config, "state_path", str(tmp_path / "state.json"))
    object.__setattr__(config, "journal_path", str(tmp_path / "journal.jsonl"))
    state = EngineState(
        quote_free=10_000,
        peak_equity=10_000,
        day=utc_day(),
        day_start_equity=10_000,
    )
    engine = LiveMomentumEngine(
        config,
        paper,
        state,
        risk=RiskManager(RiskLimits(daily_loss_pct=0.50, max_drawdown_pct=0.50, min_notional=5.0)),
        strategy=ScriptedStrategy(1),
    )

    assert engine.run_once(frame.index[-1] + timedelta(minutes=5)) == "buy"
    assert paper.base_free > 0
    assert state.avg_entry > 100.0
