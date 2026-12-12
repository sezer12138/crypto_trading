"""Portfolio and order risk controls for the live Momentum bot."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from live.state import EngineState, utc_day


class RiskViolation(Exception):
    """Raised when an order or runtime condition violates a hard limit."""


@dataclass(frozen=True)
class RiskLimits:
    """Hard limits enforced before orders and on every poll."""

    max_position_pct: float = 0.95
    stop_loss_pct: float = 0.05
    daily_loss_pct: float = 0.03
    max_drawdown_pct: float = 0.20
    min_notional: float = 5.0
    stale_data_multiplier: float = 2.0


class RiskManager:
    """Stateless checks plus equity anchor updates."""

    def __init__(self, limits: RiskLimits, interval_minutes: int = 60):
        self.limits = limits
        self.interval_minutes = interval_minutes

    def kill_switch_active(self, path: Path) -> bool:
        """Return True when the operator kill-switch file exists."""
        return Path(path).exists()

    def stop_price(self, avg_entry: float) -> float:
        """Return the protective stop price for an average entry."""
        return avg_entry * (1 - self.limits.stop_loss_pct)

    def stop_triggered(self, price: float, avg_entry: float) -> bool:
        """Return True when the latest price is at or below the stop."""
        if avg_entry <= 0 or price <= 0:
            return False
        return price <= self.stop_price(avg_entry)

    def validate_order(
        self,
        quantity: float,
        price: float,
        equity: float,
        quote_free: float,
        venue_min_notional: float = 0.0,
    ) -> None:
        """Reject zero, too-small, or over-sized orders."""
        if quantity <= 0 or price <= 0:
            raise RiskViolation("Order quantity and price must be positive")
        notional = quantity * price
        minimum = max(self.limits.min_notional, venue_min_notional)
        if notional < minimum:
            raise RiskViolation(f"Order notional {notional:.4f} below minimum {minimum:.4f}")
        if equity <= 0:
            raise RiskViolation("Equity must be positive")
        if notional > equity * self.limits.max_position_pct + 1e-9:
            raise RiskViolation(
                f"Order notional {notional:.2f} exceeds max position "
                f"{equity * self.limits.max_position_pct:.2f}"
            )
        if notional > quote_free + 1e-9:
            raise RiskViolation("Order notional exceeds free quote balance")

    def update_equity(
        self, state: EngineState, equity: float, now: Optional[datetime] = None
    ) -> Optional[str]:
        """Update anchors and return a halt reason when a portfolio limit is hit."""
        now = now or datetime.now(timezone.utc)
        today = utc_day(now)
        if state.day != today:
            state.day = today
            state.day_start_equity = equity
        state.peak_equity = max(state.peak_equity, equity)
        if state.day_start_equity <= 0:
            state.day_start_equity = equity
        if equity <= state.day_start_equity * (1 - self.limits.daily_loss_pct):
            return "daily_loss_limit"
        if equity <= state.peak_equity * (1 - self.limits.max_drawdown_pct):
            return "max_drawdown_limit"
        return None

    def stale_data(self, last_candle: datetime, now: Optional[datetime] = None) -> bool:
        """Return True when the newest closed candle is too old."""
        now = now or datetime.now(timezone.utc)
        if last_candle.tzinfo is None:
            last_candle = last_candle.replace(tzinfo=timezone.utc)
        age_seconds = (now - last_candle).total_seconds()
        return age_seconds > self.interval_minutes * 60 * self.limits.stale_data_multiplier
