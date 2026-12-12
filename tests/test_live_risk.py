"""Tests for live risk limits and state anchors."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from live.risk import RiskLimits, RiskManager, RiskViolation
from live.state import EngineState


def _state(equity=10000.0):
    now = datetime.now(timezone.utc)
    return EngineState(
        quote_free=equity,
        peak_equity=equity,
        day=now.date().isoformat(),
        day_start_equity=equity,
    )


def test_stop_loss_trigger():
    manager = RiskManager(RiskLimits(stop_loss_pct=0.05))
    assert manager.stop_triggered(94.99, 100.0)
    assert not manager.stop_triggered(95.01, 100.0)


def test_order_notional_limits():
    manager = RiskManager(RiskLimits(max_position_pct=0.5, min_notional=10))

    with pytest.raises(RiskViolation):
        manager.validate_order(0.01, 100.0, equity=10000, quote_free=10000)
    with pytest.raises(RiskViolation):
        manager.validate_order(60.0, 100.0, equity=10000, quote_free=10000)
    manager.validate_order(40.0, 100.0, equity=10000, quote_free=10000)


def test_daily_loss_and_drawdown_halts():
    manager = RiskManager(RiskLimits(daily_loss_pct=0.03, max_drawdown_pct=0.20))
    state = _state()
    now = datetime.now(timezone.utc)

    assert manager.update_equity(state, 9600.0, now) == "daily_loss_limit"
    drawdown_manager = RiskManager(RiskLimits(daily_loss_pct=0.50, max_drawdown_pct=0.20))
    state = _state()
    assert drawdown_manager.update_equity(state, 7900.0, now) == "max_drawdown_limit"


def test_stale_data_detection():
    manager = RiskManager(RiskLimits(stale_data_multiplier=2), interval_minutes=60)
    now = datetime.now(timezone.utc)
    assert manager.stale_data(now - timedelta(hours=3), now)
    assert not manager.stale_data(now - timedelta(minutes=30), now)
