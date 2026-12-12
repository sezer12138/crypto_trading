"""Live polling engine that maps closed-bar Momentum signals to spot orders."""

from dataclasses import asdict
from datetime import datetime, timezone
import logging
from typing import Any, Dict, Optional

import pandas as pd

from live.config import LiveConfig
from live.exchange.base import ExchangeClient, round_step_down
from live.models import OrderRequest
from live.risk import RiskLimits, RiskManager, RiskViolation
from live.state import EngineState, append_journal, save_state, utc_now
from strategies._base import PortfolioState
from strategies.momentum import MomentumStrategy
from strategies.momentum_profiles import build_momentum_strategy
from strategies.overlays import TrendFilterOverlay, VolatilityTargetOverlay

LOGGER = logging.getLogger("live.engine")


class LiveMomentumEngine:
    """One symbol, long/flat, closed-bar Momentum execution loop."""

    def __init__(
        self,
        config: LiveConfig,
        exchange: ExchangeClient,
        state: EngineState,
        risk: Optional[RiskManager] = None,
        strategy: Optional[Any] = None,
    ):
        self.config = config
        self.exchange = exchange
        self.state = state
        self.risk = risk or RiskManager(
            RiskLimits(
                max_position_pct=config.risk.max_position_pct,
                stop_loss_pct=config.risk.stop_loss_pct,
                daily_loss_pct=config.risk.daily_loss_pct,
                max_drawdown_pct=config.risk.max_drawdown_pct,
                min_notional=config.risk.min_notional,
                stale_data_multiplier=config.risk.stale_data_multiplier,
            ),
            interval_minutes=config.interval_minutes,
        )
        if strategy is not None:
            self.strategy = strategy
        elif config.fast_test:
            self.strategy = self._build_fast_test_strategy()
        else:
            self.strategy = build_momentum_strategy(
                config.coin, config.interval, use_overlays=not config.plain_momentum
            )
        self.instrument = exchange.get_instrument(config.symbol)

    @staticmethod
    def _build_fast_test_strategy():
        """Build a deliberately short-horizon strategy for plumbing tests only."""
        base = MomentumStrategy(
            buy_roc_period=16,
            buy_momentum_period=12,
            buy_threshold=0.003,
            sell_roc_period=16,
            sell_momentum_period=12,
            sell_threshold=0.003,
        )
        filtered = TrendFilterOverlay(base, window=120)
        return VolatilityTargetOverlay(filtered, target_vol=0.30, lookback=120, max_weight=0.95)

    def _journal(self, event: str, **fields: Any) -> None:
        append_journal(
            self.config.journal_path,
            {"event": event, "exchange": self.config.exchange, "mode": self.config.mode, **fields},
        )

    def _balances(self) -> tuple[float, float]:
        balances = self.exchange.get_balances()
        quote = balances.get(self.config.quote_currency)
        base = balances.get(self.config.base_currency)
        return (quote.free if quote else 0.0, base.free if base else 0.0)

    def _client_order_id(self, side: str, bar_ts: pd.Timestamp) -> str:
        stamp = int(pd.Timestamp(bar_ts).timestamp())
        return f"mom-{side[0].lower()}-{stamp}"[:32]

    def _sync_state(self, price: float) -> tuple[float, float, float]:
        quote, base = self._balances()
        self.state.quote_free = quote
        self.state.base_free = base
        paper_entry = getattr(self.exchange, "avg_entry", None)
        if base > 0 and paper_entry and paper_entry > 0:
            self.state.avg_entry = float(paper_entry)
        if base <= 0:
            self.state.avg_entry = 0.0
            self.state.entry_ts = None
        equity = quote + base * price
        return quote, base, equity

    def _execute_buy(
        self, quantity: float, price: float, reason: str, bar_ts: pd.Timestamp
    ) -> None:
        instrument = self.instrument
        quantity = round_step_down(quantity, instrument.step_size)
        if quantity <= 0 or quantity < instrument.min_qty:
            self._journal("order_skipped", reason=reason, detail="quantity below venue minimum")
            return
        client_order_id = self._client_order_id("buy", bar_ts)
        existing = self.exchange.get_order(self.config.symbol, client_order_id)
        if existing is not None:
            self._journal(
                "order_exists",
                client_order_id=client_order_id,
                status=existing.status,
                executed_quantity=existing.executed_qty,
            )
            if existing.executed_qty > 0 and existing.avg_price > 0:
                self.state.avg_entry = existing.avg_price
                self.state.entry_ts = str(bar_ts)
                self._sync_state(price)
            return

        equity = self.state.quote_free + self.state.base_free * price
        try:
            self.risk.validate_order(
                quantity,
                price,
                equity,
                self.state.quote_free,
                venue_min_notional=instrument.min_notional,
            )
        except RiskViolation as exc:
            self._journal("risk_rejection", reason=reason, detail=str(exc))
            return

        request = OrderRequest(
            symbol=self.config.symbol,
            side="BUY",
            quantity=quantity,
            client_order_id=client_order_id,
            quote_quantity=quantity * price if self.config.exchange == "okx" else None,
        )
        result = self.exchange.place_market_order(request)
        self._journal(
            "order",
            side="BUY",
            reason=reason,
            client_order_id=client_order_id,
            requested_quantity=quantity,
            executed_quantity=result.executed_qty,
            avg_price=result.avg_price,
            status=result.status,
        )
        if result.executed_qty > 0 and result.avg_price > 0:
            self.state.avg_entry = result.avg_price
            self.state.entry_ts = str(bar_ts)

    def _execute_sell(self, reason: str, price: float, bar_ts: pd.Timestamp) -> None:
        _, base, _ = self._sync_state(price)
        quantity = round_step_down(base, self.instrument.step_size)
        if quantity <= 0:
            return
        client_order_id = self._client_order_id("sell", bar_ts)
        existing = self.exchange.get_order(self.config.symbol, client_order_id)
        if existing is not None:
            self._journal(
                "order_exists",
                client_order_id=client_order_id,
                status=existing.status,
                executed_quantity=existing.executed_qty,
            )
            if existing.executed_qty > 0:
                _, remaining, _ = self._sync_state(price)
                if remaining <= self.instrument.step_size:
                    self.state.avg_entry = 0.0
                    self.state.entry_ts = None
            return

        request = OrderRequest(
            symbol=self.config.symbol,
            side="SELL",
            quantity=quantity,
            client_order_id=client_order_id,
        )
        result = self.exchange.place_market_order(request)
        self._journal(
            "order",
            side="SELL",
            reason=reason,
            client_order_id=client_order_id,
            requested_quantity=quantity,
            executed_quantity=result.executed_qty,
            avg_price=result.avg_price,
            status=result.status,
        )
        if result.executed_qty > 0:
            _, remaining, _ = self._sync_state(price)
            if remaining <= self.instrument.step_size:
                self.state.avg_entry = 0.0
                self.state.entry_ts = None

    def _halt(self, reason: str) -> None:
        self.state.halted = True
        self.state.halt_reason = reason
        self._journal("halt", reason=reason)
        LOGGER.error("Trading halted: %s", reason)

    def run_once(self, now: Optional[datetime] = None) -> str:
        """Run one polling cycle and return a short status string."""
        now = now or utc_now()
        if self.state.halted:
            return f"halted:{self.state.halt_reason}"

        if self.risk.kill_switch_active(self.config.risk.kill_switch_path):
            quote, base, price = self._last_known()
            if base > 0 and price > 0:
                self._execute_sell("kill_switch", price, pd.Timestamp(now))
            self._halt("kill_switch")
            save_state(self.config.state_path, self.state)
            return "kill_switch"

        frame = self.exchange.fetch_closed_candles(
            self.config.symbol, self.config.interval, self.config.candle_buffer
        )
        if frame.empty:
            return "no_data"
        last_ts = pd.Timestamp(frame.index[-1])
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize("UTC")
        if self.risk.stale_data(last_ts.to_pydatetime(), now):
            self._journal("stale_data", last_candle=str(last_ts))
            return "stale"

        price = float(frame["close"].iloc[-1])
        self.exchange.set_mark_price(price)
        quote, base, equity = self._sync_state(price)
        halt_reason = self.risk.update_equity(self.state, equity, now)
        if halt_reason:
            if base > 0:
                self._execute_sell(halt_reason, price, last_ts)
            self._halt(halt_reason)
            save_state(self.config.state_path, self.state)
            return halt_reason

        if base > 0 and self.state.avg_entry <= 0:
            self._halt("unknown_entry_price")
            save_state(self.config.state_path, self.state)
            return "unknown_entry_price"

        if base > 0 and self.risk.stop_triggered(price, self.state.avg_entry):
            self._execute_sell("stop_loss", price, last_ts)
            self.state.last_processed_ts = last_ts.isoformat()
            save_state(self.config.state_path, self.state)
            return "stop_loss"

        last_processed = (
            pd.Timestamp(self.state.last_processed_ts) if self.state.last_processed_ts else None
        )
        if last_processed is not None and last_ts <= last_processed:
            save_state(self.config.state_path, self.state)
            return "no_new_bar"

        signals = self.strategy.generate_signals(frame.copy())
        signal = int(signals["signal"].iloc[-1])
        bar = signals.iloc[-1]
        previous = signals.iloc[-2] if len(signals) > 1 else None
        portfolio = PortfolioState(
            cash=quote,
            quantity=base,
            cost_basis=self.state.avg_entry * base if base > 0 else 0.0,
            entry_count=1 if base > 0 else 0,
            last_entry_quantity=0.0,
        )

        action = "hold"
        if signal == -1 and base > 0:
            self._execute_sell("signal_exit", price, last_ts)
            action = "sell"
        elif signal == 1 and base <= 0:
            order = None
            if hasattr(self.strategy, "generate_order") and previous is not None:
                order = self.strategy.generate_order(bar, previous, portfolio, len(signals) - 1)
            if order is not None and order.quantity is not None and order.signal == 1:
                quantity = float(order.quantity)
            else:
                quantity = quote * self.config.risk.max_position_pct / price
            self._execute_buy(quantity, price, "signal_entry", last_ts)
            action = "buy"

        self.state.last_processed_ts = last_ts.isoformat()
        _, _, final_equity = self._sync_state(price)
        self.risk.update_equity(self.state, final_equity, now)
        save_state(self.config.state_path, self.state)
        self._journal(
            "cycle",
            signal=signal,
            action=action,
            last_candle=str(last_ts),
            price=price,
            equity=final_equity,
            quote_free=self.state.quote_free,
            base_free=self.state.base_free,
        )
        return action

    def _last_known(self) -> tuple[float, float, float]:
        """Fetch a price for kill-switch flattening, or use the last mark."""
        try:
            frame = self.exchange.fetch_closed_candles(self.config.symbol, self.config.interval, 2)
            price = float(frame["close"].iloc[-1])
        except Exception:
            price = 0.0
        if price > 0:
            self.exchange.set_mark_price(price)
        quote, base = self._balances()
        return quote, base, price

    def run_forever(self) -> None:
        """Poll until interrupted, persisting state after every cycle."""
        LOGGER.info(
            "Starting live engine | exchange=%s mode=%s symbol=%s interval=%s",
            self.config.exchange,
            self.config.mode,
            self.config.symbol,
            self.config.interval,
        )
        while True:
            try:
                status = self.run_once()
                LOGGER.info("Cycle status: %s", status)
            except KeyboardInterrupt:
                LOGGER.info("Interrupted; exiting without flattening")
                return
            except Exception:
                LOGGER.exception("Cycle failed; sleeping before retry")
            time_sleep(self.config.poll_seconds)


def time_sleep(seconds: float) -> None:
    """Indirection used by tests."""
    import time

    time.sleep(seconds)
