"""Configuration and CLI safety-gate tests."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from live.cli import main
from live.config import LiveConfig, load_config


def _write_config(tmp_path, **overrides):
    payload = {
        "exchange": "binance",
        "mode": "paper",
        "coin": "btc",
        "interval": "1h",
        "initial_capital": 10000,
    }
    payload.update(overrides)
    path = tmp_path / "live.yaml"
    lines = [f"{key}: {value}" for key, value in payload.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_config_derives_venue_symbols():
    assert LiveConfig(exchange="binance", coin="btc").symbol == "BTCUSDT"
    assert LiveConfig(exchange="okx", coin="eth").symbol == "ETH-USDT"


def test_load_config_from_yaml(tmp_path):
    path = _write_config(tmp_path, exchange="okx", coin="sol")

    config = load_config(path)

    assert config.exchange == "okx"
    assert config.coin == "sol"
    assert config.symbol == "SOL-USDT"


def test_invalid_mode_is_rejected(tmp_path):
    path = _write_config(tmp_path, mode="production")

    with pytest.raises(ValueError):
        load_config(path)


def test_live_mode_requires_explicit_gate(tmp_path, monkeypatch):
    path = _write_config(tmp_path)
    monkeypatch.delenv("LIVE_TRADING_ENABLED", raising=False)

    with pytest.raises(SystemExit):
        main(["--config", str(path), "--mode", "live"])


def test_check_mode_is_read_only(tmp_path, monkeypatch, capsys):
    import pandas as pd
    from types import SimpleNamespace
    import live.cli as cli

    path = _write_config(tmp_path)

    class FakeExchange:
        def get_balances(self):
            return {
                "USDT": SimpleNamespace(free=1000.0),
                "BTC": SimpleNamespace(free=0.0),
            }

        def get_instrument(self, symbol):
            return SimpleNamespace(step_size=0.001, min_qty=0.001, min_notional=5.0)

        def fetch_closed_candles(self, symbol, interval, limit):
            index = pd.date_range("2026-01-01", periods=2, freq="1h", tz="UTC")
            return pd.DataFrame({"close": [100.0, 101.0]}, index=index)

    monkeypatch.setattr(cli, "build_exchange", lambda config: FakeExchange())

    def fail_engine(*args, **kwargs):
        raise AssertionError("Engine must not be built in check mode")

    monkeypatch.setattr(cli, "LiveMomentumEngine", fail_engine)

    cli.main(["--config", str(path), "--check"])

    output = capsys.readouterr().out
    assert "balances:" in output
    assert "last closed candle:" in output


def test_account_mode_is_read_only(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    import live.cli as cli

    path = _write_config(tmp_path)

    class FakeExchange:
        def get_balances(self):
            return {
                "USDT": SimpleNamespace(free=1000.0),
                "BTC": SimpleNamespace(free=1.0),
            }

        def get_open_orders(self, symbol):
            return [{"orderId": 7}]

        def get_recent_trades(self, symbol, limit=20):
            return [{"id": 8, "qty": "0.1"}]

    monkeypatch.setattr(cli, "build_exchange", lambda config: FakeExchange())
    monkeypatch.setattr(
        cli,
        "LiveMomentumEngine",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no engine")),
    )

    cli.main(["--config", str(path), "--account"])

    output = capsys.readouterr().out
    assert "open_orders: 1" in output
    assert "recent_fills: 1" in output


def test_flatten_testnet_sells_entire_base_balance(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    import live.cli as cli

    path = _write_config(tmp_path, mode="testnet")
    placed = []

    class FakeExchange:
        def get_balances(self):
            return {
                "USDT": SimpleNamespace(free=1000.0),
                "BTC": SimpleNamespace(free=1.0),
            }

        def get_instrument(self, symbol):
            return SimpleNamespace(step_size=0.001, min_qty=0.001, min_notional=5.0)

        def place_market_order(self, request):
            placed.append(request)
            return SimpleNamespace(
                order_id="flatten-1", status="FILLED", executed_qty=1.0, avg_price=48000.0
            )

    monkeypatch.setattr(cli, "build_exchange", lambda config: FakeExchange())

    cli.main(["--config", str(path), "--mode", "testnet", "--flatten-testnet"])

    assert len(placed) == 1
    assert placed[0].side == "SELL"
    assert placed[0].quantity == 1.0
    assert "status=FILLED" in capsys.readouterr().out


def test_flatten_is_rejected_outside_testnet(tmp_path, monkeypatch):
    import live.cli as cli

    path = _write_config(tmp_path, mode="paper")
    monkeypatch.setattr(cli, "build_exchange", lambda config: object())

    with pytest.raises(SystemExit):
        cli.main(["--config", str(path), "--mode", "paper", "--flatten-testnet"])


def test_subhourly_interval_requires_fast_test():
    with pytest.raises(ValueError):
        LiveConfig(interval="1m", mode="testnet").validate()

    LiveConfig(interval="1m", fast_test=True, mode="testnet").validate()

    with pytest.raises(ValueError):
        LiveConfig(interval="1m", fast_test=True, mode="live").validate()


def test_fast_test_builds_short_horizon_strategy():
    from tests.test_live_engine import FakeExchange, _frame
    from live.engine import LiveMomentumEngine
    from live.state import EngineState, utc_day

    config = LiveConfig(interval="1m", fast_test=True, mode="testnet", candle_buffer=2000)
    state = EngineState(quote_free=10000, peak_equity=10000, day=utc_day(), day_start_equity=10000)
    engine = LiveMomentumEngine(config, FakeExchange(_frame()), state)

    assert "TrendFilter120" in engine.strategy.name
    assert "VolTarget30%" in engine.strategy.name
