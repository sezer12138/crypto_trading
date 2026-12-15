"""Testnet/live execution engine for the carry-anchored event strategy.

The engine runs two sleeves on one combined account view:

* delta-neutral carry: long spot and short USDⓈ-M perpetual on BTC/ETH;
* VWAP-dip event ensemble: long-only perps from the live-selected top-K configs.

Spot and USDⓈ-M futures are separate Binance wallets (and separate API keys on
testnet). The engine sizes positions from the combined equity and reconciles net
futures positions every hour. All weights are decided from closed 1h candles;
orders are market orders with deterministic client order IDs for idempotency.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from hf.live.config import HFLiveConfig
from hf.live.selection import select_event_configs, update_event_entries
from hf.live.state import HFLiveState, journal, load_state, save_state, utc_day, utc_now
from live.exchange.base import round_step_down
from live.models import OrderRequest, OrderResult

LOGGER = logging.getLogger("hf.live.engine")

CRITICAL_ORDER_CODES = {
    -2019,  # margin insufficient
    -2018,  # margin insufficient / reduce only rejection
    -2014,  # API key format invalid
    -2015,  # invalid API key / permissions
    -1022,  # invalid signature
    -1021,  # timestamp outside recvWindow
    -2027,  # exceeds max position
    -2010,  # insufficient spot balance (for spot orders)
}


def infer_spot_allocation_from_journal(path: Path) -> Optional[Dict[str, float]]:
    """Infer the initial idle USDT and managed spot capital from the first cycle."""
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict) or record.get("event") != "cycle":
                    continue
                spot = record.get("spot_equity")
                managed = record.get("managed_spot_equity")
                idle = record.get("idle_spot_equity")
                if spot is None:
                    continue
                spot_value = float(spot)
                if idle is not None:
                    idle_value = max(0.0, float(idle))
                    capital = float(managed) if managed is not None else spot_value - idle_value
                    return {"idle_spot_usdt": idle_value, "managed_capital": max(0.0, capital)}
                if managed is not None:
                    managed_value = max(0.0, float(managed))
                    return {
                        "idle_spot_usdt": max(0.0, spot_value - managed_value),
                        "managed_capital": managed_value,
                    }
    except OSError:
        return None
    return None


def corrected_cycle_totals_from_journal(path: Path, idle_usdt: float) -> List[float]:
    """Reconstruct strategy equity from journal cycles using a fixed idle USDT reserve."""
    totals: List[float] = []
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict) or record.get("event") != "cycle":
                    continue
                spot = record.get("spot_equity")
                futures = record.get("futures_equity")
                if spot is None or futures is None:
                    continue
                spot_value = float(spot)
                idle = min(spot_value, max(0.0, float(idle_usdt)))
                totals.append(max(0.0, spot_value - idle) + float(futures))
    except OSError:
        return []
    return totals


@dataclass
class AccountSnapshot:
    """Read-only combined account view at one cycle."""

    now: datetime
    spot_free: Dict[str, float]
    spot_total: Dict[str, float]
    spot_prices: Dict[str, float]
    spot_equity: float
    managed_spot_equity: float
    idle_spot_equity: float
    other_spot_assets: Dict[str, float]
    futures_wallet: float
    futures_equity: float
    futures_available: float
    futures_unrealized: float
    futures_initial_margin: float
    futures_maint_margin: float
    positions: Dict[str, Dict[str, float]]
    mark_prices: Dict[str, Dict[str, float]]
    total_equity: float
    account_equity: float

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["now"] = self.now.isoformat()
        return payload


@dataclass
class TargetPlan:
    """Target positions and diagnostics for one bar."""

    target_signed_qty: Dict[str, float] = field(default_factory=dict)
    target_spot_qty: Dict[str, float] = field(default_factory=dict)
    event_weights: Dict[str, float] = field(default_factory=dict)
    event_budget: float = 0.0
    event_budget_desired: float = 0.0
    event_target_notional: float = 0.0
    carry_qty: Dict[str, float] = field(default_factory=dict)
    carry_short_notional: float = 0.0
    carry_total_notional: float = 0.0
    target_gross_notional: float = 0.0
    expected_margin: float = 0.0
    futures_margin_capacity: float = 0.0
    notes: List[str] = field(default_factory=list)


@dataclass
class ReconcileReport:
    """Orders, skips and errors from one reconciliation pass."""

    orders: List[Dict[str, Any]] = field(default_factory=list)
    skipped: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[Dict[str, Any]] = field(default_factory=list)
    critical: bool = False
    critical_reason: str = ""


def _to_utc(now: Optional[datetime] = None) -> datetime:
    now = now or utc_now()
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _ts(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _latest_closed_bar(now: datetime) -> pd.Timestamp:
    """Open time of the latest fully closed 1h bar."""
    ts = _ts(now)
    return ts.floor("h") - pd.Timedelta(hours=1)


def _base_asset(symbol: str) -> str:
    """Return the spot base asset for a USDⓈ-M symbol."""
    if symbol.endswith("USDT"):
        return symbol[:-4]
    return symbol


def _format_qty(value: float, step: float) -> str:
    """Format a quantity to the venue step precision."""
    if step <= 0:
        return f"{value:.8f}".rstrip("0").rstrip(".")
    decimals = max(0, int(round(-math.log10(step))))
    return f"{value:.{decimals}f}"


def _error_code(exc: Exception) -> Optional[int]:
    code = getattr(exc, "code", None)
    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


class HFLiveEngine:
    """Combined carry + VWAP-dip event execution engine."""

    def __init__(
        self,
        config: HFLiveConfig,
        spot: Any,
        futures: Any,
        state: HFLiveState,
        data_store: Any = None,
        force_refresh_selection: bool = False,
    ):
        self.config = config
        self.spot = spot
        self.futures = futures
        self.state = state
        self.data_store = data_store
        self.force_refresh_selection = force_refresh_selection
        self._force_refresh_pending = force_refresh_selection
        self._fut_instruments: Dict[str, Any] = {}
        self._spot_instruments: Dict[str, Any] = {}
        self._selection_checked_this_run = False

    # ------------------------------------------------------------------ utils
    def _journal(self, event: str, **fields: Any) -> None:
        journal(
            Path(self.config.journal_path),
            event,
            exchange=self.config.exchange,
            mode=self.config.mode,
            **fields,
        )

    def _fut_inst(self, symbol: str):
        if symbol not in self._fut_instruments:
            self._fut_instruments[symbol] = self.futures.get_instrument(symbol)
        return self._fut_instruments[symbol]

    def _spot_inst(self, symbol: str):
        if symbol not in self._spot_instruments:
            self._spot_instruments[symbol] = self.spot.get_instrument(symbol)
        return self._spot_instruments[symbol]

    def _mark_price(self, snapshot: AccountSnapshot, symbol: str) -> float:
        info = snapshot.mark_prices.get(symbol) or {}
        price = float(info.get("markPrice", 0.0) or 0.0)
        if price > 0:
            return price
        pos = snapshot.positions.get(symbol) or {}
        price = float(pos.get("mark_price", 0.0) or 0.0)
        if price > 0:
            return price
        return float(snapshot.spot_prices.get(symbol, 0.0) or 0.0)

    def _spot_price(self, snapshot: AccountSnapshot, symbol: str) -> float:
        price = float(snapshot.spot_prices.get(symbol, 0.0) or 0.0)
        if price > 0:
            return price
        return self._mark_price(snapshot, symbol)

    def _position_qty(self, snapshot: AccountSnapshot, symbol: str) -> float:
        return float((snapshot.positions.get(symbol) or {}).get("position_amt", 0.0) or 0.0)

    def _epoch(self, latest_ts: pd.Timestamp) -> int:
        return int(_ts(latest_ts).timestamp())

    def _orders_path(self, latest_ts: pd.Timestamp, purpose: str, symbol: str, side: str) -> str:
        prefix = "f" if purpose == "f" else "n"
        return f"hf-{self._epoch(latest_ts)}-{prefix}-{symbol}-{side[0]}"

    def _spot_order_id(self, latest_ts: pd.Timestamp, symbol: str, side: str) -> str:
        return f"hfS-{self._epoch(latest_ts)}-{symbol}-{side[0]}"

    def _sync_spot_allocation(self, spot_equity: float) -> None:
        """Partition spot equity into a fixed idle USDT reserve and a floating managed sleeve.

        Capping current managed spot equity at a fixed number would freeze the spot leg's
        mark-to-market PnL and make a delta-neutral carry look like it only earns/loses on the
        futures leg. Instead, keep idle USDT fixed and let managed spot equity float with the
        account, so spot PnL flows into strategy equity.
        """
        cap = self.config.spot_equity_cap
        cap_changed = self.state.spot_cap_used is not None and self.state.spot_cap_used != cap
        needs_sync = (
            self.state.spot_idle_usdt is None
            or self.state.spot_managed_capital is None
            or cap_changed
        )
        if not needs_sync:
            return
        inferred: Optional[Dict[str, float]] = None
        if self.state.spot_idle_usdt is None and not cap_changed and self.state.carry_qty:
            inferred = infer_spot_allocation_from_journal(Path(self.config.journal_path))
        if inferred is not None:
            idle = inferred["idle_spot_usdt"]
            managed_capital = inferred["managed_capital"]
            source = "journal_migration"
        elif (
            self.state.spot_idle_usdt is not None
            and not cap_changed
            and self.state.spot_managed_capital is None
        ):
            idle = max(0.0, float(self.state.spot_idle_usdt))
            managed_capital = (
                max(0.0, min(spot_equity, float(cap)))
                if cap is not None
                else max(0.0, spot_equity - idle)
            )
            source = "existing_idle"
        else:
            managed_now = max(0.0, min(spot_equity, float(cap))) if cap is not None else spot_equity
            idle = max(0.0, spot_equity - managed_now)
            managed_capital = managed_now
            source = "spot_equity_cap"
        self.state.spot_idle_usdt = idle
        self.state.spot_cap_used = cap
        self.state.spot_managed_capital = managed_capital
        if source == "journal_migration":
            corrected_totals = corrected_cycle_totals_from_journal(
                Path(self.config.journal_path), idle
            )
            anchors = [value for value in corrected_totals if value > 0]
            if self.state.day_start_equity > 0:
                anchors.append(self.state.day_start_equity)
            if anchors:
                # Legacy cycles used a fixed managed spot cap, so the old peak was
                # inflated by futures-only mark-to-market. Reset it from the
                # corrected cycle history before the next risk check.
                self.state.peak_equity = max(anchors)
        self._journal(
            "spot_allocation",
            source=source,
            spot_equity=spot_equity,
            idle_spot_usdt=idle,
            managed_spot_equity=max(0.0, spot_equity - idle),
            managed_capital=managed_capital,
            spot_equity_cap=cap,
        )

    # ------------------------------------------------------------- snapshots
    def fetch_snapshot(self, now: Optional[datetime] = None) -> AccountSnapshot:
        now = _to_utc(now)
        account = self.futures.get_account()
        positions = {
            symbol: dict(position)
            for symbol, position in (account.get("positions") or {}).items()
            if abs(float(position.get("position_amt", 0.0) or 0.0)) > 0
        }
        balances = self.spot.get_balances()
        carry = set(self.config.carry_symbols)
        carry_by_asset = {_base_asset(symbol): symbol for symbol in carry}
        spot_free: Dict[str, float] = {}
        spot_total: Dict[str, float] = {}
        other_assets: Dict[str, float] = {}
        for asset, balance in balances.items():
            total = float(balance.total)
            if asset == "USDT":
                spot_free[asset] = float(balance.free)
                spot_total[asset] = total
            elif asset in carry_by_asset:
                symbol = carry_by_asset[asset]
                spot_free[symbol] = float(balance.free)
                spot_total[symbol] = total
            elif total > 1e-6:
                other_assets[asset] = total

        symbols = set(self.config.all_symbols) | set(positions) | set(self.state.carry_qty)
        mark_prices: Dict[str, Dict[str, float]] = {}
        try:
            mark_prices = self.futures.get_mark_prices(sorted(symbols)) or {}
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Mark price fetch failed: %s", exc)
        for symbol, position in positions.items():
            if symbol not in mark_prices or not mark_prices[symbol].get("markPrice"):
                mark_prices[symbol] = {
                    "markPrice": float(position.get("mark_price", 0.0) or 0.0),
                    "lastFundingRate": 0.0,
                }

        spot_prices: Dict[str, float] = {}
        for symbol in carry:
            try:
                price = float(self.spot.get_ticker_price(symbol))
            except Exception:  # noqa: BLE001
                price = self._mark_price_from_raw(mark_prices, symbol)
            if price > 0:
                spot_prices[symbol] = price

        spot_equity = float(spot_total.get("USDT", 0.0))
        for symbol in carry:
            price = spot_prices.get(symbol, 0.0)
            spot_equity += float(spot_total.get(symbol, 0.0)) * price

        futures_wallet = float(account.get("wallet_balance", 0.0) or 0.0)
        futures_equity = float(account.get("equity", 0.0) or 0.0)
        futures_available = float(account.get("available_balance", 0.0) or 0.0)
        futures_unrealized = float(account.get("unrealized_pnl", 0.0) or 0.0)
        initial_margin = float(account.get("total_initial_margin", 0.0) or 0.0)
        maint_margin = float(account.get("total_maint_margin", 0.0) or 0.0)
        self._sync_spot_allocation(spot_equity)
        raw_idle = max(0.0, float(self.state.spot_idle_usdt or 0.0))
        idle_spot_equity = min(spot_equity, raw_idle)
        managed_spot_equity = max(0.0, spot_equity - idle_spot_equity)
        total_equity = managed_spot_equity + futures_equity
        account_equity = spot_equity + futures_equity
        return AccountSnapshot(
            now=now,
            spot_free=spot_free,
            spot_total=spot_total,
            spot_prices=spot_prices,
            spot_equity=spot_equity,
            managed_spot_equity=managed_spot_equity,
            idle_spot_equity=idle_spot_equity,
            other_spot_assets=other_assets,
            futures_wallet=futures_wallet,
            futures_equity=futures_equity,
            futures_available=futures_available,
            futures_unrealized=futures_unrealized,
            futures_initial_margin=initial_margin,
            futures_maint_margin=maint_margin,
            positions=positions,
            mark_prices=mark_prices,
            total_equity=total_equity,
            account_equity=account_equity,
        )

    @staticmethod
    def _mark_price_from_raw(mark_prices: Dict[str, Dict[str, float]], symbol: str) -> float:
        info = mark_prices.get(symbol) or {}
        return float(info.get("markPrice", 0.0) or 0.0)

    # ------------------------------------------------------------------ risk
    def _check_risk(self, snapshot: AccountSnapshot, now: datetime) -> Optional[str]:
        today = utc_day(now)
        if self.state.day != today:
            self.state.day = today
            self.state.day_start_equity = snapshot.total_equity
        if self.state.day_start_equity <= 0:
            self.state.day_start_equity = snapshot.total_equity
        self.state.peak_equity = max(self.state.peak_equity, snapshot.total_equity)
        if snapshot.total_equity <= 0:
            return "non_positive_equity"
        if snapshot.total_equity <= self.state.day_start_equity * (
            1.0 - self.config.risk.daily_loss_pct
        ):
            return "daily_loss_limit"
        if snapshot.total_equity <= self.state.peak_equity * (
            1.0 - self.config.risk.max_drawdown_pct
        ):
            return "max_drawdown_limit"
        if snapshot.futures_equity <= 0 and snapshot.positions:
            return "futures_equity_non_positive"
        if snapshot.futures_equity > 0:
            margin_ratio = snapshot.futures_initial_margin / snapshot.futures_equity
            if margin_ratio > self.config.risk.halt_margin_ratio:
                return f"margin_ratio_{margin_ratio:.3f}"
        return None

    def _halt(self, reason: str, *, flat: bool = True) -> None:
        self.state.halted = True
        self.state.halt_reason = reason
        self.state.needs_flatten = not flat
        self.state.last_cycle_ts = utc_now().isoformat()
        self._journal("halt", reason=reason, flat=flat)
        LOGGER.error("Trading halted: %s", reason)

    def _flatten_and_halt(self, reason: str, now: datetime) -> bool:
        """Flatten before halting; remember whether the book is actually flat."""
        flat = False
        try:
            result = self.flatten(reason, now)
            flat = bool(result.get("flat", False))
            self._journal(
                "halt_flatten",
                reason=reason,
                flat=flat,
                errors=result.get("errors", 0),
                remaining_positions=result.get("remaining_positions", {}),
            )
        except Exception as exc:  # noqa: BLE001
            self._journal("halt_flatten_error", reason=reason, error=str(exc))
            LOGGER.exception("Flatten during halt failed")
        self._halt(reason, flat=flat)
        save_state(Path(self.config.state_path), self.state)
        return flat

    # ------------------------------------------------------------ carry plans
    def plan_carry(self, snapshot: AccountSnapshot) -> Dict[str, Any]:
        """Compute desired carry base quantity per symbol from current equity.

        Carry has priority over the event sleeve for futures margin: the carry
        leg is sized first from ``max_margin_usage``, then the event budget is
        sized from the remaining margin room. Both legs use the same base
        quantity, rounded to the coarser of the spot and futures step sizes,
        and a symbol is only traded when both legs clear their minimum
        quantity/notional filters.
        """
        config = self.config
        if config.carry_weight <= 0:
            return {
                "qty": {},
                "desired_total": 0.0,
                "carry_total": 0.0,
                "spot_cap": 0.0,
                "margin_cap": 0.0,
                "scaled": False,
                "reason": "carry_disabled",
                "notes": [],
            }
        margin = config.margin_fraction
        usage = config.max_margin_usage
        desired_total = config.carry_weight * snapshot.total_equity * config.carry_gross / 2.0
        margin_cap = max(0.0, usage * snapshot.futures_equity) / margin if margin > 0 else 0.0
        spot_cap = snapshot.managed_spot_equity * 0.99
        carry_total = max(0.0, min(desired_total, spot_cap, margin_cap))
        qty: Dict[str, float] = {}
        notes: List[str] = []
        if carry_total > 0:
            k = len(config.carry_symbols)
            per_symbol_notional = carry_total / k
            for symbol in config.carry_symbols:
                price = self._spot_price(snapshot, symbol)
                futures_price = self._mark_price(snapshot, symbol) or price
                if price <= 0 or futures_price <= 0:
                    notes.append(f"carry_skipped:{symbol}:no_price")
                    continue
                try:
                    spot_inst = self._spot_inst(symbol)
                    fut_inst = self._fut_inst(symbol)
                except Exception as exc:  # noqa: BLE001
                    notes.append(f"carry_skipped:{symbol}:instrument_error:{exc}")
                    continue
                step = max(spot_inst.step_size, fut_inst.step_size)
                rounded = round_step_down(per_symbol_notional / price, step)
                min_qty = max(spot_inst.min_qty, fut_inst.min_qty)
                if rounded <= 0 or rounded < min_qty:
                    notes.append(f"carry_skipped:{symbol}:below_min_qty")
                    continue
                spot_notional = rounded * price
                futures_notional = rounded * futures_price
                if spot_notional < max(config.min_order_notional, spot_inst.min_notional):
                    notes.append(f"carry_skipped:{symbol}:spot_below_min_notional")
                    continue
                if futures_notional < max(config.min_order_notional, fut_inst.min_notional):
                    notes.append(f"carry_skipped:{symbol}:futures_below_min_notional")
                    continue
                qty[symbol] = rounded
        used_notional = sum(qty[s] * self._spot_price(snapshot, s) for s in qty)
        reason = ""
        if carry_total <= 0:
            reason = "no_carry_capacity"
        elif not qty:
            reason = "no_carry_capacity"
        elif desired_total > 0 and used_notional < desired_total * 0.95:
            reason = "carry_scaled"
        return {
            "qty": qty,
            "desired_total": desired_total,
            "carry_total": used_notional,
            "spot_cap": spot_cap,
            "margin_cap": margin_cap,
            "scaled": bool(reason == "carry_scaled"),
            "reason": reason,
            "notes": notes,
        }

    def _should_rebalance_carry(self, snapshot: AccountSnapshot, latest_ts: pd.Timestamp) -> bool:
        config = self.config
        if config.carry_weight <= 0:
            return False
        if not self.state.carry_qty:
            return True
        if self.state.carry_ts:
            previous = _ts(self.state.carry_ts)
            if (latest_ts - previous).total_seconds() / 86400.0 >= config.carry_rebalance_days:
                return True
        if self.state.carry_entry_equity > 0:
            change = snapshot.total_equity / self.state.carry_entry_equity - 1.0
            if abs(change) > config.carry_rebalance_band:
                return True
        return False

    def _event_budget(
        self, snapshot: AccountSnapshot, carry_qty: Dict[str, float]
    ) -> tuple[float, Dict[str, float]]:
        config = self.config
        margin = config.margin_fraction
        usage = config.max_margin_usage
        desired = config.event_weight * snapshot.total_equity
        carry_short_notional = 0.0
        for symbol, quantity in carry_qty.items():
            carry_short_notional += quantity * self._mark_price(snapshot, symbol)
        capacity_notional = (
            usage * snapshot.futures_equity / margin - carry_short_notional
            if margin > 0 and snapshot.futures_equity > 0
            else 0.0
        )
        event_budget = max(0.0, min(desired, capacity_notional))
        details = {
            "desired": desired,
            "carry_short_notional": carry_short_notional,
            "futures_margin_capacity": max(0.0, capacity_notional),
            "event_budget": event_budget,
        }
        return event_budget, details

    @staticmethod
    def _same_weights(left: Dict[str, float], right: Dict[str, float]) -> bool:
        keys = set(left) | set(right)
        return all(abs(float(left.get(k, 0.0)) - float(right.get(k, 0.0))) <= 1e-12 for k in keys)

    def resolve_event_qty(
        self,
        snapshot: AccountSnapshot,
        event_weights: Optional[Dict[str, float]],
        carry_qty: Dict[str, float],
    ) -> tuple[Dict[str, float], Dict[str, Any]]:
        """Resolve target event base quantities, holding them while active.

        Event quantities are frozen at entry and only recomputed when the
        active event set (weights) changes, a selection changes, or the
        futures margin capacity forces a trim. Price drift alone does not
        resize a held event position. When ``event_weights`` is ``None``
        (data/selection failure), the previously persisted event quantities
        are preserved and no new event risk is opened.
        """
        event_budget, details = self._event_budget(snapshot, carry_qty)
        notes: List[str] = []
        changed = False
        preserve = event_weights is None
        if preserve:
            qty = {symbol: float(q) for symbol, q in self.state.event_qty.items() if q > 0}
            notes.append("event_positions_preserved")
        else:
            weights = {s: float(w) for s, w in event_weights.items() if w > 0}
            changed = not self._same_weights(weights, self.state.last_event_weights)
            empty_retry = (
                not self.state.event_qty
                and bool(weights)
                and (not self.state.last_event_weights or event_budget > 0)
            )
            if changed or empty_retry:
                qty = {}
                for symbol, weight in weights.items():
                    price = self._mark_price(snapshot, symbol)
                    if price <= 0:
                        notes.append(f"missing_mark_price:{symbol}")
                        continue
                    quantity = event_budget * weight / price
                    if quantity > 0:
                        qty[symbol] = quantity
                self.state.event_qty = dict(qty)
                self.state.last_event_weights = dict(weights)
                notes.append("event_recomputed" if changed else "event_initialized")
            else:
                qty = {symbol: float(q) for symbol, q in self.state.event_qty.items() if q > 0}
                qty = {symbol: q for symbol, q in qty.items() if weights.get(symbol, 0.0) > 0}
                self.state.event_qty = dict(qty)
            gross = sum(q * self._mark_price(snapshot, symbol) for symbol, q in qty.items())
            capacity = details["futures_margin_capacity"]
            if gross > 0 and capacity <= 0:
                qty = {}
                self.state.event_qty = {}
                notes.append("event_trimmed_zero")
            elif gross > capacity > 0:
                factor = capacity / gross
                qty = {symbol: q * factor for symbol, q in qty.items()}
                self.state.event_qty = dict(qty)
                notes.append(f"event_trimmed:{factor:.3f}")
        event_gross = sum(q * self._mark_price(snapshot, symbol) for symbol, q in qty.items())
        info = {
            "event_budget": event_budget,
            "desired": details["desired"],
            "capacity": details["futures_margin_capacity"],
            "event_target_notional": event_gross,
            "changed": changed,
            "preserved": preserve,
            "notes": notes,
        }
        return qty, info

    def plan_targets(
        self,
        snapshot: AccountSnapshot,
        event_weights: Dict[str, float],
        carry_qty: Dict[str, float],
        event_qty: Optional[Dict[str, float]] = None,
    ) -> TargetPlan:
        event_budget, details = self._event_budget(snapshot, carry_qty)
        event_qty = {s: float(q) for s, q in (event_qty or {}).items() if q > 0}
        target_signed: Dict[str, float] = {}
        notes: List[str] = []
        if event_budget < details["desired"] * 0.98 and details["desired"] > 0:
            notes.append(
                f"event_budget_scaled desired={details['desired']:.2f} "
                f"effective={event_budget:.2f}"
            )
        for symbol in (
            set(self.config.all_symbols) | set(event_weights) | set(event_qty) | set(carry_qty)
        ):
            target_signed[symbol] = -carry_qty.get(symbol, 0.0) + event_qty.get(symbol, 0.0)
        for symbol in snapshot.positions:
            target_signed.setdefault(symbol, 0.0)
        target_spot = {symbol: carry_qty.get(symbol, 0.0) for symbol in self.config.carry_symbols}
        target_gross = 0.0
        for symbol, quantity in target_signed.items():
            price = self._mark_price(snapshot, symbol)
            if price > 0:
                target_gross += abs(quantity) * price
        event_target_notional = sum(
            q * self._mark_price(snapshot, symbol) for symbol, q in event_qty.items()
        )
        expected_margin = target_gross * self.config.margin_fraction
        carry_short_notional = sum(
            carry_qty.get(symbol, 0.0) * self._mark_price(snapshot, symbol)
            for symbol in self.config.carry_symbols
        )
        return TargetPlan(
            target_signed_qty=target_signed,
            target_spot_qty=target_spot,
            event_weights=dict(event_weights),
            event_budget=event_budget,
            event_budget_desired=details["desired"],
            event_target_notional=event_target_notional,
            carry_qty=dict(carry_qty),
            carry_short_notional=carry_short_notional,
            carry_total_notional=carry_short_notional,
            target_gross_notional=target_gross,
            expected_margin=expected_margin,
            futures_margin_capacity=details["futures_margin_capacity"],
            notes=notes,
        )

    # ---------------------------------------------------------- selection/events
    def _selection_is_fresh(self, latest_ts: pd.Timestamp) -> bool:
        if not self.state.selection or not self.state.selection_ts:
            return False
        if self.state.selection_trend_filter != self.config.trend_filter:
            return False
        age_days = (_ts(latest_ts) - _ts(self.state.selection_ts)).total_seconds() / 86400.0
        return 0 <= age_days <= self.config.selection_refresh_days

    def ensure_selection(
        self,
        closes: pd.DataFrame,
        volumes: pd.DataFrame,
        latest_ts: pd.Timestamp,
    ) -> tuple[List[Dict[str, Any]], bool]:
        """Return (configs, changed) using only data up to latest_ts."""
        if self.config.event_weight <= 0:
            return [], False
        force_refresh = self._force_refresh_pending
        self._force_refresh_pending = False
        if not force_refresh and self._selection_is_fresh(latest_ts) and self.state.selection:
            return list(self.state.selection), False
        result = select_event_configs(
            closes,
            volumes,
            as_of=latest_ts,
            top_k=self.config.top_k,
            train_months=self.config.train_months,
            val_months=self.config.val_months,
            trend_filter=self.config.trend_filter,
        )
        configs = list(result["configs"])
        old_keys = [config.get("key") for config in self.state.selection]
        new_keys = [config.get("key") for config in configs]
        changed = old_keys != new_keys
        self.state.selection = configs
        self.state.selection_ts = _ts(latest_ts).isoformat()
        self.state.selection_val_start = str(result.get("val_start", ""))
        self.state.selection_val_end = str(result.get("val_end", ""))
        self.state.selection_trend_filter = self.config.trend_filter
        if changed:
            self.state.event_entries = {}
            self.state.event_qty = {}
            self.state.last_event_weights = {}
        self._journal(
            "selection",
            val_start=str(result.get("val_start", "")),
            val_end=str(result.get("val_end", "")),
            configs=[config.get("key") for config in configs],
            changed=changed,
        )
        LOGGER.info("Selected event configs: %s", new_keys)
        return configs, changed

    def _update_events(
        self,
        closes: pd.DataFrame,
        volumes: pd.DataFrame,
        latest_ts: pd.Timestamp,
        replay_start: Optional[pd.Timestamp] = None,
    ) -> tuple[Dict[str, float], Dict[str, Any]]:
        configs = self.state.selection
        if not configs:
            return {}, {"new_entries": [], "active_counts": {}, "trend_ok": False}
        entries, weights, diagnostics = update_event_entries(
            closes,
            volumes,
            self.state.event_entries,
            configs,
            latest_ts,
            trend_filter=self.config.trend_filter,
            replay_start=replay_start,
        )
        self.state.event_entries = entries
        if diagnostics.get("new_entries"):
            self._journal("event_entries", entries=diagnostics["new_entries"])
        return weights, diagnostics

    # ------------------------------------------------------------ order helpers
    def _place_futures(
        self,
        symbol: str,
        side: str,
        quantity: float,
        client_order_id: str,
        latest_ts: pd.Timestamp,
        reduce_only: bool = False,
        purpose: str = "n",
        report: Optional[ReconcileReport] = None,
        check_existing: bool = True,
    ) -> Optional[OrderResult]:
        report = report if report is not None else ReconcileReport()
        existing = None
        if check_existing:
            lookup_error: Optional[Exception] = None
            for attempt in range(2):
                try:
                    existing = self.futures.get_order(symbol, client_order_id)
                    lookup_error = None
                    break
                except Exception as exc:  # noqa: BLE001
                    lookup_error = exc
                    if attempt == 0:
                        time.sleep(0.25)
            if lookup_error is not None:
                # Fail closed: a failed lookup does not prove the order is absent.
                code = _error_code(lookup_error)
                self._journal(
                    "order_lookup_error",
                    venue="futures",
                    symbol=symbol,
                    client_order_id=client_order_id,
                    error=str(lookup_error),
                    code=code,
                )
                report.errors.append(
                    {
                        "venue": "futures",
                        "symbol": symbol,
                        "error": f"order lookup failed: {lookup_error}",
                        "code": code,
                    }
                )
                report.critical = True
                report.critical_reason = "futures_order_lookup_error"
                return None
        if existing is not None:
            self._journal(
                "order_exists",
                venue="futures",
                symbol=symbol,
                client_order_id=client_order_id,
                status=existing.status,
                executed_quantity=existing.executed_qty,
            )
            report.orders.append(
                {
                    "venue": "futures",
                    "symbol": symbol,
                    "side": side,
                    "quantity": quantity,
                    "client_order_id": client_order_id,
                    "status": existing.status,
                    "existing": True,
                }
            )
            return existing
        try:
            instrument = self._fut_inst(symbol)
            quantity = round_step_down(quantity, instrument.step_size)
            if quantity <= 0 or quantity < instrument.min_qty:
                report.skipped.append(
                    {"venue": "futures", "symbol": symbol, "reason": "below_min_qty"}
                )
                return None
            request = OrderRequest(
                symbol=symbol,
                side=side,
                quantity=quantity,
                client_order_id=client_order_id,
                reduce_only=reduce_only,
            )
            result = self.futures.place_market_order(request)
            if result.avg_price <= 0 and result.executed_qty > 0:
                # Some testnet MARKET responses return avgPrice=0 immediately;
                # the order lookup endpoint usually has the real average.
                for attempt in range(2):
                    try:
                        detail = self.futures.get_order(symbol, client_order_id)
                    except Exception:  # noqa: BLE001
                        detail = None
                    if detail is not None and detail.avg_price > 0:
                        result = detail
                        break
                    if attempt == 0:
                        time.sleep(0.2)
            self._journal(
                "order",
                venue="futures",
                symbol=symbol,
                side=side,
                purpose=purpose,
                reduce_only=reduce_only,
                client_order_id=client_order_id,
                requested_quantity=quantity,
                executed_quantity=result.executed_qty,
                avg_price=result.avg_price,
                status=result.status,
            )
            report.orders.append(
                {
                    "venue": "futures",
                    "symbol": symbol,
                    "side": side,
                    "quantity": quantity,
                    "client_order_id": client_order_id,
                    "status": result.status,
                    "avg_price": result.avg_price,
                }
            )
            return result
        except Exception as exc:  # noqa: BLE001
            code = _error_code(exc)
            self._journal(
                "order_error",
                venue="futures",
                symbol=symbol,
                side=side,
                client_order_id=client_order_id,
                error=str(exc),
                code=code,
            )
            report.errors.append(
                {"venue": "futures", "symbol": symbol, "error": str(exc), "code": code}
            )
            if code in CRITICAL_ORDER_CODES:
                report.critical = True
                report.critical_reason = f"futures_order_error_{code}"
            return None

    def _place_spot(
        self,
        symbol: str,
        side: str,
        quantity: float,
        client_order_id: str,
        report: Optional[ReconcileReport] = None,
        check_existing: bool = True,
    ) -> Optional[OrderResult]:
        report = report if report is not None else ReconcileReport()
        existing = None
        if check_existing:
            lookup_error: Optional[Exception] = None
            for attempt in range(2):
                try:
                    existing = self.spot.get_order(symbol, client_order_id)
                    lookup_error = None
                    break
                except Exception as exc:  # noqa: BLE001
                    lookup_error = exc
                    if attempt == 0:
                        time.sleep(0.25)
            if lookup_error is not None:
                code = _error_code(lookup_error)
                self._journal(
                    "order_lookup_error",
                    venue="spot",
                    symbol=symbol,
                    client_order_id=client_order_id,
                    error=str(lookup_error),
                    code=code,
                )
                report.errors.append(
                    {
                        "venue": "spot",
                        "symbol": symbol,
                        "error": f"order lookup failed: {lookup_error}",
                        "code": code,
                    }
                )
                report.critical = True
                report.critical_reason = "spot_order_lookup_error"
                return None
        if existing is not None:
            self._journal(
                "order_exists",
                venue="spot",
                symbol=symbol,
                client_order_id=client_order_id,
                status=existing.status,
                executed_quantity=existing.executed_qty,
            )
            report.orders.append(
                {
                    "venue": "spot",
                    "symbol": symbol,
                    "side": side,
                    "quantity": quantity,
                    "client_order_id": client_order_id,
                    "status": existing.status,
                    "existing": True,
                }
            )
            return existing
        try:
            instrument = self._spot_inst(symbol)
            quantity = round_step_down(quantity, instrument.step_size)
            if quantity <= 0 or quantity < instrument.min_qty:
                report.skipped.append(
                    {"venue": "spot", "symbol": symbol, "reason": "below_min_qty"}
                )
                return None
            request = OrderRequest(
                symbol=symbol,
                side=side,
                quantity=quantity,
                client_order_id=client_order_id,
            )
            result = self.spot.place_market_order(request)
            self._journal(
                "order",
                venue="spot",
                symbol=symbol,
                side=side,
                client_order_id=client_order_id,
                requested_quantity=quantity,
                executed_quantity=result.executed_qty,
                avg_price=result.avg_price,
                status=result.status,
            )
            report.orders.append(
                {
                    "venue": "spot",
                    "symbol": symbol,
                    "side": side,
                    "quantity": quantity,
                    "client_order_id": client_order_id,
                    "status": result.status,
                    "avg_price": result.avg_price,
                }
            )
            return result
        except Exception as exc:  # noqa: BLE001
            code = _error_code(exc)
            self._journal(
                "order_error",
                venue="spot",
                symbol=symbol,
                side=side,
                client_order_id=client_order_id,
                error=str(exc),
                code=code,
            )
            report.errors.append(
                {"venue": "spot", "symbol": symbol, "error": str(exc), "code": code}
            )
            if code in CRITICAL_ORDER_CODES:
                report.critical = True
                report.critical_reason = f"spot_order_error_{code}"
            return None

    def reconcile_futures(
        self,
        snapshot: AccountSnapshot,
        plan: TargetPlan,
        latest_ts: pd.Timestamp,
        purpose: str = "n",
    ) -> ReconcileReport:
        report = ReconcileReport()
        symbols = sorted(
            set(plan.target_signed_qty)
            | set(snapshot.positions)
            | set(self.config.all_symbols)
            | set(self.state.carry_qty)
        )
        for symbol in symbols:
            current = self._position_qty(snapshot, symbol)
            target = float(plan.target_signed_qty.get(symbol, 0.0) or 0.0)
            diff = target - current
            if abs(diff) <= 1e-12:
                continue
            price = self._mark_price(snapshot, symbol)
            if price <= 0:
                report.skipped.append({"venue": "futures", "symbol": symbol, "reason": "no_price"})
                continue
            try:
                instrument = self._fut_inst(symbol)
            except Exception as exc:  # noqa: BLE001
                report.skipped.append(
                    {"venue": "futures", "symbol": symbol, "reason": f"instrument_error:{exc}"}
                )
                continue
            qty = round_step_down(abs(diff), instrument.step_size)
            if qty <= 0 or qty < instrument.min_qty:
                report.skipped.append(
                    {"venue": "futures", "symbol": symbol, "reason": "below_min_qty"}
                )
                continue
            notional = qty * price
            minimum = max(self.config.min_order_notional, instrument.min_notional)
            if notional < minimum:
                report.skipped.append(
                    {
                        "venue": "futures",
                        "symbol": symbol,
                        "reason": "below_min_notional",
                        "notional": notional,
                    }
                )
                continue
            side = "BUY" if diff > 0 else "SELL"
            # Reduce-only is safe when the order cannot flip the position.
            reduces_without_flip = (
                abs(target) < abs(current) - 1e-12 and (target == 0 or target * current >= 0)
            ) or (target == 0 and abs(current) > 0)
            client_order_id = self._orders_path(latest_ts, purpose, symbol, side)
            self._place_futures(
                symbol=symbol,
                side=side,
                quantity=qty,
                client_order_id=client_order_id,
                latest_ts=latest_ts,
                reduce_only=reduces_without_flip or purpose == "f",
                purpose=purpose,
                report=report,
            )
            if report.critical:
                break
        return report

    def reconcile_spot(
        self,
        snapshot: AccountSnapshot,
        plan: TargetPlan,
        latest_ts: pd.Timestamp,
    ) -> ReconcileReport:
        report = ReconcileReport()
        if self.config.carry_weight <= 0:
            return report
        # Sells first so that proceeds can fund buys on the other symbol.
        for symbol in self.config.carry_symbols:
            current = float(snapshot.spot_total.get(symbol, 0.0) or 0.0)
            target = float(plan.target_spot_qty.get(symbol, 0.0) or 0.0)
            if current - target <= 1e-12:
                continue
            price = self._spot_price(snapshot, symbol)
            free = float(snapshot.spot_free.get(symbol, 0.0) or 0.0)
            if price <= 0:
                report.skipped.append({"venue": "spot", "symbol": symbol, "reason": "no_price"})
                continue
            try:
                instrument = self._spot_inst(symbol)
            except Exception as exc:  # noqa: BLE001
                report.skipped.append(
                    {"venue": "spot", "symbol": symbol, "reason": f"instrument_error:{exc}"}
                )
                continue
            qty = round_step_down(min(current - target, free), instrument.step_size)
            notional = qty * price
            minimum = max(self.config.min_order_notional, instrument.min_notional)
            if qty <= 0 or qty < instrument.min_qty or notional < minimum:
                report.skipped.append(
                    {
                        "venue": "spot",
                        "symbol": symbol,
                        "reason": "below_min_notional",
                        "notional": notional,
                    }
                )
                continue
            client_order_id = self._spot_order_id(latest_ts, symbol, "SELL")
            self._place_spot(
                symbol=symbol,
                side="SELL",
                quantity=qty,
                client_order_id=client_order_id,
                report=report,
            )
            if report.critical:
                return report
        if report.orders:
            try:
                snapshot.spot_free["USDT"] = float(
                    self.spot.get_balances().get("USDT").free  # type: ignore[union-attr]
                )
            except Exception:  # noqa: BLE001
                pass
        for symbol in self.config.carry_symbols:
            current = float(snapshot.spot_total.get(symbol, 0.0) or 0.0)
            target = float(plan.target_spot_qty.get(symbol, 0.0) or 0.0)
            if target - current <= 1e-12:
                continue
            price = self._spot_price(snapshot, symbol)
            usdt = float(snapshot.spot_free.get("USDT", 0.0) or 0.0)
            if price <= 0 or usdt <= 0:
                report.skipped.append({"venue": "spot", "symbol": symbol, "reason": "no_usdt"})
                continue
            try:
                instrument = self._spot_inst(symbol)
            except Exception as exc:  # noqa: BLE001
                report.skipped.append(
                    {"venue": "spot", "symbol": symbol, "reason": f"instrument_error:{exc}"}
                )
                continue
            desired_qty = min(target - current, usdt * 0.995 / price)
            qty = round_step_down(desired_qty, instrument.step_size)
            notional = qty * price
            minimum = max(self.config.min_order_notional, instrument.min_notional)
            if qty <= 0 or qty < instrument.min_qty or notional < minimum:
                report.skipped.append(
                    {
                        "venue": "spot",
                        "symbol": symbol,
                        "reason": "below_min_notional",
                        "notional": notional,
                    }
                )
                continue
            client_order_id = self._spot_order_id(latest_ts, symbol, "BUY")
            result = self._place_spot(
                symbol=symbol,
                side="BUY",
                quantity=qty,
                client_order_id=client_order_id,
                report=report,
            )
            if report.critical:
                return report
            spent = (result.executed_qty * result.avg_price) if result else qty * price
            snapshot.spot_free["USDT"] = max(0.0, usdt - spent)
        return report

    # ---------------------------------------------------------------- flatten
    def flatten(self, reason: str, now: Optional[datetime] = None) -> Dict[str, Any]:
        """Market-close all futures positions and sell spot carry assets.

        Orders use attempt-unique client IDs (so a retry can finish a partial
        fill) and bypass the client-order lookup (the position itself is the
        source of truth for an emergency close). The result is verified against
        a fresh account snapshot; ``flat`` is only true when no futures
        position and no material spot carry remain.
        """
        now = _to_utc(now)
        latest_ts = _latest_closed_bar(now)
        snapshot = self.fetch_snapshot(now)
        report = ReconcileReport()
        attempt_ms = int(pd.Timestamp(now).timestamp() * 1000.0)
        for symbol, position in sorted(snapshot.positions.items()):
            qty_raw = float(position.get("position_amt", 0.0) or 0.0)
            if abs(qty_raw) <= 0:
                continue
            try:
                instrument = self._fut_inst(symbol)
            except Exception as exc:  # noqa: BLE001
                report.errors.append({"venue": "futures", "symbol": symbol, "error": str(exc)})
                continue
            qty = round_step_down(abs(qty_raw), instrument.step_size)
            if qty <= 0 or qty < instrument.min_qty:
                report.errors.append(
                    {
                        "venue": "futures",
                        "symbol": symbol,
                        "error": "below_min_qty_unresolved",
                        "position_amt": qty_raw,
                    }
                )
                continue
            side = "SELL" if qty_raw > 0 else "BUY"
            client_order_id = f"hfF-{attempt_ms}-{symbol}-{side[0]}"
            self._place_futures(
                symbol=symbol,
                side=side,
                quantity=qty,
                client_order_id=client_order_id,
                latest_ts=latest_ts,
                reduce_only=True,
                purpose="f",
                report=report,
                check_existing=False,
            )
        for symbol in self.config.carry_symbols:
            current = float(snapshot.spot_total.get(symbol, 0.0) or 0.0)
            free = float(snapshot.spot_free.get(symbol, 0.0) or 0.0)
            if current <= 0:
                continue
            try:
                instrument = self._spot_inst(symbol)
            except Exception as exc:  # noqa: BLE001
                report.errors.append({"venue": "spot", "symbol": symbol, "error": str(exc)})
                continue
            qty = round_step_down(min(current, free), instrument.step_size)
            if qty <= 0 or qty < instrument.min_qty:
                continue
            client_order_id = f"hfSF-{attempt_ms}-{symbol}-S"
            self._place_spot(
                symbol=symbol,
                side="SELL",
                quantity=qty,
                client_order_id=client_order_id,
                report=report,
                check_existing=False,
            )

        remaining_positions: Dict[str, Dict[str, float]] = {}
        remaining_spot: Dict[str, float] = {}
        flat = False
        try:
            after = self.fetch_snapshot(now)
            remaining_positions = {
                symbol: dict(position)
                for symbol, position in after.positions.items()
                if abs(float(position.get("position_amt", 0.0) or 0.0)) > 0
            }
            remaining_spot = {
                symbol: float(after.spot_total.get(symbol, 0.0) or 0.0)
                for symbol in self.config.carry_symbols
            }
            spot_values = {
                symbol: qty * self._spot_price(after, symbol)
                for symbol, qty in remaining_spot.items()
            }
            dust = max(self.config.min_order_notional, 1.0)
            flat = not remaining_positions and all(value <= dust for value in spot_values.values())
            if not flat:
                report.errors.append(
                    {
                        "venue": "verify",
                        "symbol": "",
                        "error": "not_flat",
                        "remaining_positions": remaining_positions,
                        "remaining_spot_values": spot_values,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            report.errors.append({"venue": "verify", "symbol": "", "error": str(exc)})
        self._journal(
            "flatten",
            reason=reason,
            orders=len(report.orders),
            errors=len(report.errors),
            flat=flat,
            remaining_positions=remaining_positions,
        )
        return {
            "orders": len(report.orders),
            "errors": len(report.errors),
            "flat": flat,
            "remaining_positions": remaining_positions,
            "remaining_spot": remaining_spot,
            "critical": report.critical,
            "critical_reason": report.critical_reason,
            "report": report,
        }

    # ------------------------------------------------------------------- cycle
    def run_once(self, now: Optional[datetime] = None) -> str:
        """Run one polling cycle and return a short status string."""
        now = _to_utc(now)
        if self.state.halted:
            if self.state.needs_flatten:
                try:
                    result = self.flatten(f"halted_retry:{self.state.halt_reason}", now)
                    self.state.needs_flatten = not bool(result.get("flat", False))
                    save_state(Path(self.config.state_path), self.state)
                except Exception as exc:  # noqa: BLE001
                    self._journal("halted_flatten_error", error=str(exc))
            return f"halted:{self.state.halt_reason}"
        if Path(self.config.risk.kill_switch_path).exists():
            self._flatten_and_halt("kill_switch", now)
            return "kill_switch"

        snapshot = self.fetch_snapshot(now)
        halt_reason = self._check_risk(snapshot, now)
        if halt_reason:
            self._flatten_and_halt(halt_reason, now)
            return halt_reason

        previous_carry_qty = dict(self.state.carry_qty)
        event_weights: Optional[Dict[str, float]] = None
        event_diag: Dict[str, Any] = {}
        event_failure: Optional[str] = None
        closes = volumes = None
        latest_ts = _latest_closed_bar(now)
        if self.config.event_weight > 0:
            if self.data_store is None:
                self._journal("data_error", detail="event_weight>0 but no data store")
                event_failure = "data_error"
            else:
                now_ms = int(pd.Timestamp(now).timestamp() * 1000)
                try:
                    closes, volumes = self.data_store.update(now_ms=now_ms)
                    latest_ts = self.data_store.latest_closed_ts(now_ms=now_ms)
                    bar_close = latest_ts + pd.Timedelta(hours=1)
                    age_seconds = (pd.Timestamp(now) - bar_close).total_seconds()
                    if (
                        age_seconds
                        > self.config.interval_minutes * 60 * self.config.risk.stale_data_multiplier
                    ):
                        self._journal(
                            "stale_data", latest_bar=str(latest_ts), age_seconds=age_seconds
                        )
                        event_failure = "stale"
                except Exception as exc:  # noqa: BLE001
                    self._journal("data_error", error=str(exc))
                    event_failure = "data_error"

        last_processed = _ts(self.state.last_processed_ts) if self.state.last_processed_ts else None
        new_bar = last_processed is None or latest_ts > last_processed
        if not new_bar:
            self.state.last_cycle_ts = now.isoformat()
            save_state(Path(self.config.state_path), self.state)
            if event_failure is not None:
                suffix = "carry_continued" if self.config.carry_weight > 0 else "event_preserved"
                return f"{event_failure}:{suffix}"
            return "no_new_bar"

        if self.config.event_weight > 0 and event_failure is None:
            try:
                self.ensure_selection(closes, volumes, latest_ts)
                replay_start = None
                if last_processed is not None:
                    replay_start = max(last_processed, latest_ts - pd.Timedelta(hours=48))
                event_weights, event_diag = self._update_events(
                    closes, volumes, latest_ts, replay_start=replay_start
                )
            except Exception as exc:  # noqa: BLE001
                self._journal("selection_error", error=str(exc))
                event_failure = "selection_error"
                event_weights = None
        elif self.config.event_weight <= 0:
            event_weights = {}

        carry_qty = dict(self.state.carry_qty)
        carry_plan: Optional[Dict[str, Any]] = None
        if self.config.carry_weight > 0:
            if event_failure is not None and previous_carry_qty:
                # During a data/selection outage keep the existing carry sizing
                # (and existing event quantities) rather than re-risking margin.
                carry_qty = dict(previous_carry_qty)
            elif self._should_rebalance_carry(snapshot, latest_ts):
                carry_plan = self.plan_carry(snapshot)
                carry_qty = dict(carry_plan["qty"])
                self.state.carry_qty = carry_qty
                self.state.carry_ts = latest_ts.isoformat()
                self.state.carry_entry_equity = snapshot.total_equity
                self._journal(
                    "carry_plan",
                    desired_total=carry_plan["desired_total"],
                    carry_total=carry_plan["carry_total"],
                    qty=carry_qty,
                    scaled=carry_plan["scaled"],
                    reason=carry_plan["reason"],
                    notes=carry_plan.get("notes", []),
                )
        elif self.config.carry_weight <= 0:
            carry_qty = {}
            self.state.carry_qty = {}

        if self.config.event_weight > 0:
            event_qty, event_info = self.resolve_event_qty(snapshot, event_weights, carry_qty)
        else:
            event_qty, event_info = {}, {
                "event_budget": 0.0,
                "desired": 0.0,
                "capacity": 0.0,
                "event_target_notional": 0.0,
                "changed": False,
                "preserved": False,
                "notes": ["event_disabled"],
            }

        # Persist selection, event entries, carry sizing and held event
        # quantities before sending orders. A crash after a fill therefore does
        # not make the next start believe the event position is untracked and
        # sell it; same-bar retries are idempotent via client order IDs.
        self.state.last_cycle_ts = now.isoformat()
        save_state(Path(self.config.state_path), self.state)

        plan = self.plan_targets(snapshot, event_weights or {}, carry_qty, event_qty=event_qty)
        plan.notes.extend(event_info.get("notes", []))
        if carry_plan and carry_plan.get("notes"):
            plan.notes.extend(carry_plan["notes"])
        if event_failure:
            plan.notes.append(f"event_failure:{event_failure}")
        futures_report = self.reconcile_futures(snapshot, plan, latest_ts, purpose="n")
        if futures_report.critical:
            self._journal(
                "critical_order_error",
                venue="futures",
                reason=futures_report.critical_reason,
                errors=futures_report.errors,
            )
            self.state.last_cycle_ts = now.isoformat()
            self._flatten_and_halt(futures_report.critical_reason or "futures_order_error", now)
            return "order_error"

        spot_report = ReconcileReport()
        if self.config.carry_weight > 0:
            spot_report = self.reconcile_spot(snapshot, plan, latest_ts)
            if spot_report.critical:
                self._journal(
                    "critical_order_error",
                    venue="spot",
                    reason=spot_report.critical_reason,
                    errors=spot_report.errors,
                )
                self.state.last_cycle_ts = now.isoformat()
                self._flatten_and_halt(spot_report.critical_reason or "spot_order_error", now)
                return "order_error"

        if event_failure is None:
            self.state.last_processed_ts = _ts(latest_ts).isoformat()
        self.state.last_cycle_ts = now.isoformat()
        self.state.last_event_budget = plan.event_budget
        self.state.last_target_gross = plan.target_gross_notional
        notes = list(plan.notes)
        if carry_plan and carry_plan["reason"]:
            notes.append(f"carry:{carry_plan['reason']}")
        self.state.last_note = ";".join(notes)

        # Refresh account state after orders and re-check risk anchors.
        final_snapshot = (
            self.fetch_snapshot(now) if (futures_report.orders or spot_report.orders) else snapshot
        )
        halt_after = self._check_risk(final_snapshot, now)
        if halt_after:
            self._flatten_and_halt(halt_after, now)
            return halt_after

        save_state(Path(self.config.state_path), self.state)
        margin_ratio = (
            final_snapshot.futures_initial_margin / final_snapshot.futures_equity
            if final_snapshot.futures_equity > 0
            else 0.0
        )
        self._journal(
            "cycle",
            bar=str(latest_ts),
            price_btc=self._mark_price(final_snapshot, "BTCUSDT"),
            total_equity=final_snapshot.total_equity,
            spot_equity=final_snapshot.spot_equity,
            managed_spot_equity=final_snapshot.managed_spot_equity,
            idle_spot_equity=final_snapshot.idle_spot_equity,
            spot_idle_usdt=self.state.spot_idle_usdt,
            spot_managed_capital=self.state.spot_managed_capital,
            account_equity=final_snapshot.account_equity,
            futures_equity=final_snapshot.futures_equity,
            futures_available=final_snapshot.futures_available,
            margin_ratio=margin_ratio,
            event_budget=plan.event_budget,
            event_weights=plan.event_weights,
            event_qty=event_qty,
            event_target_notional=plan.event_target_notional,
            event_failure=event_failure,
            carry_qty=plan.carry_qty,
            target_gross=plan.target_gross_notional,
            futures_orders=len(futures_report.orders),
            spot_orders=len(spot_report.orders),
            futures_skips=len(futures_report.skipped),
            spot_skips=len(spot_report.skipped),
            new_events=len(event_diag.get("new_entries", [])),
            active_counts=event_diag.get("active_counts", {}),
            trend_ok=event_diag.get("trend_ok"),
            notes=notes,
        )
        if event_failure is not None:
            suffix = "carry_continued" if self.config.carry_weight > 0 else "event_preserved"
            return f"{event_failure}:{suffix}"
        return (
            f"processed:events={len(event_diag.get('new_entries', []))},"
            f"futures_orders={len(futures_report.orders)},spot_orders={len(spot_report.orders)}"
        )

    def run_forever(self) -> None:
        LOGGER.info(
            "Starting HF testnet engine | exchange=%s mode=%s carry=%.2f event=%.2f",
            self.config.exchange,
            self.config.mode,
            self.config.carry_weight,
            self.config.event_weight,
        )
        while True:
            try:
                status = self.run_once()
                LOGGER.info("Cycle status: %s", status)
            except KeyboardInterrupt:
                LOGGER.info("Interrupted; exiting without flattening")
                return
            except Exception:  # noqa: BLE001
                LOGGER.exception("Cycle failed; sleeping before retry")
            try:
                import time

                time.sleep(self.config.poll_seconds)
            except KeyboardInterrupt:
                return
