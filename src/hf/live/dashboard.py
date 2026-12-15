"""Read-only local web dashboard for the HF carry + event testnet runner.

The dashboard serves a single-page HTML monitor and a JSON snapshot API. It
never places orders, never takes the runner's state lock, and never writes
state or journal files. API keys stay on the server; only normalized account,
position, order, fill and state data reach the browser.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
from pathlib import Path
import statistics
import threading
import time
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import parse_qs, urlparse

from hf.live.config import HFLiveConfig
from hf.live.engine import HFLiveEngine, _base_asset, _to_utc
from hf.live.state import load_state, utc_now

LOGGER = logging.getLogger("hf.live.dashboard")

HTML_PATH = Path(__file__).with_name("dashboard.html")
STABLE_ASSETS = {
    "USDC",
    "TUSD",
    "FDUSD",
    "USDP",
    "USDE",
    "USD1",
    "USDS",
    "RLUSD",
    "FRAX",
    "BFUSD",
    "XUSD",
    "USDD",
    "GUSD",
    "DAI",
    "BUSD",
}


def _iso(ts: Any) -> Optional[str]:
    if ts is None or ts == "":
        return None
    try:
        value = pd_timestamp(ts)
    except Exception:  # noqa: BLE001
        return str(ts)
    return value.isoformat()


def pd_timestamp(value: Any):
    """Convert a datetime/epoch/ISO value to a UTC pandas timestamp without pandas import."""
    from datetime import datetime as _dt

    if isinstance(value, _dt):
        return (
            _dt.fromtimestamp(value.timestamp(), tz=timezone.utc)
            if value.tzinfo is None
            else value.astimezone(timezone.utc)
        )
    if isinstance(value, (int, float)):
        # Milliseconds if large, seconds otherwise.
        number = float(value)
        if number > 1e11:
            number /= 1000.0
        return _dt.fromtimestamp(number, tz=timezone.utc)
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = _dt.fromisoformat(text.replace(" ", "T"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _epoch_ms_to_iso(value: Any) -> Optional[str]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return datetime.fromtimestamp(number / 1000.0, tz=timezone.utc).isoformat()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _other_assets_summary(assets: Dict[str, float]) -> Dict[str, Any]:
    stable = {asset: qty for asset, qty in assets.items() if asset in STABLE_ASSETS}
    others = {asset: qty for asset, qty in assets.items() if asset not in STABLE_ASSETS}
    top_stable = sorted(stable.items(), key=lambda item: -item[1])[:5]
    top_other = sorted(others.items(), key=lambda item: -item[1])[:6]
    parts = [f"{len(assets)} other spot assets ignored in equity"]
    if top_stable:
        parts.append("stablecoins: " + ", ".join(f"{asset}={qty:g}" for asset, qty in top_stable))
    if top_other:
        parts.append(
            "largest examples: " + ", ".join(f"{asset}={qty:g}" for asset, qty in top_other)
        )
    return {
        "count": len(assets),
        "stablecoins": {asset: qty for asset, qty in top_stable},
        "summary": "; ".join(parts),
    }


def read_journal(path: Path, max_records: int = 3000) -> List[Dict[str, Any]]:
    """Read the most recent JSONL journal records."""
    path = Path(path)
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            tail = deque(handle, maxlen=max_records)
    except OSError:
        return []
    for line in tail:
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def _journal_order(record: Dict[str, Any]) -> Dict[str, Any]:
    event = str(record.get("event", ""))
    executed = record.get("executed_quantity")
    qty = record.get("requested_quantity", record.get("quantity"))
    avg_price = record.get("avg_price")
    return {
        "ts": record.get("ts"),
        "event": event,
        "venue": record.get("venue"),
        "symbol": record.get("symbol"),
        "side": record.get("side"),
        "purpose": record.get("purpose"),
        "qty": _safe_float(qty) if qty is not None else None,
        "executed_quantity": _safe_float(executed) if executed is not None else None,
        "avg_price": _safe_float(avg_price) if avg_price is not None else None,
        "status": record.get("status"),
        "client_order_id": record.get("client_order_id"),
        "error": record.get("error"),
        "code": record.get("code"),
        "existing": bool(record.get("existing", False)) or event == "order_exists",
        "source": "journal",
    }


def _event_summary(record: Dict[str, Any]) -> str:
    event = str(record.get("event", ""))
    if event == "cycle":
        return (
            f"bar {record.get('bar', '')} | equity {_safe_float(record.get('total_equity')):,.2f} "
            f"| margin {_safe_float(record.get('margin_ratio')) * 100:.1f}% "
            f"| orders {record.get('futures_orders', 0)}F/{record.get('spot_orders', 0)}S "
            f"| events {record.get('new_events', 0)}"
        )
    if event == "selection":
        return f"selected {len(record.get('configs') or [])} configs ({record.get('val_start')}..{record.get('val_end')})"
    if event == "event_entries":
        entries = record.get("entries") or []
        return f"{len(entries)} event entry(ies): " + ", ".join(
            f"{item.get('symbol')}@{item.get('config_key')}" for item in entries[:5]
        )
    if event == "carry_plan":
        return (
            f"carry desired {_safe_float(record.get('desired_total')):,.2f} "
            f"actual {_safe_float(record.get('carry_total')):,.2f} "
            f"qty {record.get('qty')}"
        )
    if event == "spot_allocation":
        return (
            f"spot allocation ({record.get('source')}): idle {_safe_float(record.get('idle_spot_usdt')):,.2f} "
            f"| managed {_safe_float(record.get('managed_spot_equity')):,.2f} "
            f"| capital {_safe_float(record.get('managed_capital')):,.2f}"
        )
    if event == "flatten":
        return (
            f"{record.get('reason')} | orders {record.get('orders', 0)} "
            f"| errors {record.get('errors', 0)} | flat {record.get('flat')}"
        )
    if event == "halt":
        return f"halted: {record.get('reason')} (flat={record.get('flat')})"
    if event in {"halt_flatten", "halt_flatten_error"}:
        return (
            f"{record.get('reason')} | flat={record.get('flat')} errors={record.get('errors', 0)}"
        )
    if event in {"data_error", "selection_error", "order_lookup_error", "halted_flatten_error"}:
        return f"{event}: {record.get('error') or record.get('detail') or ''}"
    if event in {"order_error", "critical_order_error"}:
        return f"{event}: {record.get('error') or record.get('reason') or ''}"
    return json.dumps(record, default=str)[:240]


def summarize_journal(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Convert raw journal records to orders, cycles and recent events."""
    orders: List[Dict[str, Any]] = []
    cycles: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    for record in records:
        event = record.get("event")
        if event in {"order", "order_exists", "order_error", "order_lookup_error"}:
            orders.append(_journal_order(record))
        if event == "cycle":
            cycles.append(
                {
                    "ts": record.get("ts"),
                    "bar": record.get("bar"),
                    "total_equity": _safe_float(record.get("total_equity")),
                    "spot_equity": _safe_float(record.get("spot_equity")),
                    "managed_spot_equity": _safe_float(record.get("managed_spot_equity")),
                    "idle_spot_equity": _safe_float(record.get("idle_spot_equity")),
                    "spot_idle_usdt": (
                        _safe_float(record.get("spot_idle_usdt"))
                        if record.get("spot_idle_usdt") is not None
                        else None
                    ),
                    "spot_managed_capital": (
                        _safe_float(record.get("spot_managed_capital"))
                        if record.get("spot_managed_capital") is not None
                        else None
                    ),
                    "futures_equity": _safe_float(record.get("futures_equity")),
                    "margin_ratio": _safe_float(record.get("margin_ratio")),
                    "event_budget": _safe_float(record.get("event_budget")),
                    "target_gross": _safe_float(record.get("target_gross")),
                    "trend_ok": record.get("trend_ok"),
                    "new_events": record.get("new_events"),
                    "futures_orders": record.get("futures_orders"),
                    "spot_orders": record.get("spot_orders"),
                    "active_counts": record.get("active_counts"),
                    "notes": record.get("notes"),
                }
            )
            continue
        if event in {
            "order_error",
            "order_lookup_error",
            "flatten",
            "halt",
            "halt_flatten",
            "halt_flatten_error",
            "data_error",
            "selection_error",
            "critical_order_error",
            "event_entries",
            "carry_plan",
            "selection",
            "spot_allocation",
            "halted_flatten_error",
        }:
            events.append(
                {
                    "ts": record.get("ts"),
                    "event": event,
                    "summary": _event_summary(record),
                }
            )
    orders.sort(key=lambda item: str(item.get("ts") or ""), reverse=True)
    cycles.sort(key=lambda item: str(item.get("ts") or ""))
    events.sort(key=lambda item: str(item.get("ts") or ""), reverse=True)
    return {
        "orders": orders,
        "cycles": cycles,
        "events": events[:200],
        "last_cycle": cycles[-1] if cycles else None,
    }


def reconcile_cycle_equity(
    cycles: List[Dict[str, Any]], fallback_idle_usdt: Optional[float]
) -> None:
    """Rebuild historical strategy equity with a fixed idle USDT reserve.

    Cycles written before spot-allocation tracking existed used a fixed managed spot
    cap, so their managed_spot_equity/total_equity hid the spot leg's PnL. Recompute
    managed spot = spot_equity - fixed idle USDT, which restores the symmetric carry
    mark-to-market for the equity curve. New cycles carry their own spot_idle_usdt.
    """
    for cycle in cycles:
        idle_fixed = cycle.get("spot_idle_usdt")
        if idle_fixed is None:
            idle_fixed = fallback_idle_usdt
        if idle_fixed is None:
            continue
        spot_equity = _safe_float(cycle.get("spot_equity"))
        futures_equity = _safe_float(cycle.get("futures_equity"))
        idle = min(spot_equity, max(0.0, _safe_float(idle_fixed)))
        managed = max(0.0, spot_equity - idle)
        cycle["managed_spot_equity"] = managed
        cycle["idle_spot_equity"] = idle
        cycle["total_equity"] = managed + futures_equity


class DashboardService:
    """Collects read-only dashboard snapshots with a short cache."""

    def __init__(
        self,
        config: HFLiveConfig,
        spot: Any,
        futures: Any,
        *,
        cache_seconds: float = 3.0,
        fills_cache_seconds: float = 15.0,
        journal_limit: int = 3000,
        fills_limit: int = 100,
        fetch_fills: bool = True,
    ):
        self.config = config
        self.spot = spot
        self.futures = futures
        self.cache_seconds = max(0.0, float(cache_seconds))
        self.fills_cache_seconds = max(0.0, float(fills_cache_seconds))
        self.journal_limit = int(journal_limit)
        self.fills_limit = int(fills_limit)
        self.fetch_fills = bool(fetch_fills)
        self._lock = threading.Lock()
        self._cache: Optional[Dict[str, Any]] = None
        self._cache_at = 0.0
        self._fills_cache: Optional[Dict[str, Any]] = None
        self._fills_at = 0.0
        self._order_price_cache: Dict[str, Any] = {}
        self._market_cache: Optional[Dict[str, Any]] = None
        self._market_at = 0.0
        self.market_cache_seconds = 30.0

    # ------------------------------------------------------------------ API
    def build_snapshot(self, force: bool = False) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            if not force and self._cache is not None and now - self._cache_at < self.cache_seconds:
                return self._cache
            try:
                payload = self._collect()
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("Dashboard snapshot failed")
                payload = {
                    "generated_at": utc_now().isoformat(),
                    "mode": self.config.mode,
                    "exchange": self.config.exchange,
                    "errors": [f"snapshot failed: {exc}"],
                    "runner": {},
                    "account": {},
                    "positions": [],
                    "strategy": {},
                    "orders": {"journal": [], "futures_fills": [], "spot_fills": []},
                    "market": {},
                    "equity_history": [],
                    "journal_events": [],
                }
            self._cache = payload
            self._cache_at = time.time()
            return payload

    # -------------------------------------------------------------- collect
    def _collect(self) -> Dict[str, Any]:
        now = _to_utc(utc_now())
        state = load_state(Path(self.config.state_path))
        records = read_journal(Path(self.config.journal_path), self.journal_limit)
        journal = summarize_journal(records)
        errors: List[str] = []

        engine = HFLiveEngine(self.config, self.spot, self.futures, state)
        engine._journal = lambda *args, **kwargs: None  # type: ignore[method-assign]
        snapshot = None
        account_error = None
        try:
            snapshot = engine.fetch_snapshot(now)
        except Exception as exc:  # noqa: BLE001
            account_error = str(exc)
            errors.append(f"account: {exc}")

        details: Dict[str, Any] = {}
        open_orders: List[Dict[str, Any]] = []
        if snapshot is not None:
            try:
                if hasattr(self.futures, "get_position_details"):
                    details = self.futures.get_position_details() or {}
            except Exception as exc:  # noqa: BLE001
                errors.append(f"position details: {exc}")
        try:
            raw_orders = self.futures.get_open_orders() or []
            open_orders = [self._normalize_open_order(order) for order in raw_orders][:50]
        except Exception as exc:  # noqa: BLE001
            errors.append(f"open orders: {exc}")

        fills = self._get_fills(now)
        errors.extend(fills.get("errors", []))
        journal_orders = self._enrich_orders(journal["orders"], errors)
        market = dict(self._get_market_info(now))
        market["observed"] = {
            "futures_fees": sum(
                _safe_float(fill.get("commission")) for fill in fills.get("futures", [])
            ),
            "spot_fees": sum(_safe_float(fill.get("commission")) for fill in fills.get("spot", [])),
            "futures_fills": len(fills.get("futures", [])),
            "spot_fills": len(fills.get("spot", [])),
        }
        reconcile_cycle_equity(journal["cycles"], state.spot_idle_usdt)
        journal["last_cycle"] = journal["cycles"][-1] if journal["cycles"] else None
        peak_candidates = [state.day_start_equity]
        peak_candidates.extend(cycle["total_equity"] for cycle in journal["cycles"])
        if snapshot is not None:
            peak_candidates.append(snapshot.total_equity)
        corrected_peak = max(peak_candidates) if any(peak_candidates) else None

        selection = [dict(item) for item in state.selection]
        active_events = self._active_events(state, now)
        runner = self._runner_info(
            state, journal, now, snapshot, peak_equity_override=corrected_peak
        )
        account = self._account_info(snapshot, account_error, open_orders)
        if snapshot is not None:
            capital = state.spot_managed_capital
            account["spot"]["managed_capital"] = capital
            account["spot"]["unrealized_pnl"] = (
                snapshot.managed_spot_equity - float(capital) if capital is not None else None
            )
        positions = self._positions_info(snapshot, state, details)
        strategy = self._strategy_info(
            snapshot,
            state,
            engine,
            selection,
            active_events,
            journal["last_cycle"],
        )
        return {
            "generated_at": now.isoformat(),
            "mode": self.config.mode,
            "exchange": self.config.exchange,
            "interval": self.config.interval,
            "config": {
                "carry_weight": self.config.carry_weight,
                "event_weight": self.config.event_weight,
                "carry_gross": self.config.carry_gross,
                "spot_equity_cap": self.config.spot_equity_cap,
                "leverage": self.config.leverage,
                "margin_fraction": self.config.margin_fraction,
                "max_margin_usage": self.config.max_margin_usage,
                "trend_filter": self.config.trend_filter,
                "top_k": self.config.top_k,
                "poll_seconds": self.config.poll_seconds,
                "state_path": self.config.state_path,
                "journal_path": self.config.journal_path,
                "kill_switch_path": self.config.risk.kill_switch_path,
                "daily_loss_pct": self.config.risk.daily_loss_pct,
                "max_drawdown_pct": self.config.risk.max_drawdown_pct,
            },
            "runner": runner,
            "account": account,
            "positions": positions,
            "strategy": strategy,
            "orders": {
                "journal": journal_orders,
                "futures_fills": fills.get("futures", []),
                "spot_fills": fills.get("spot", []),
            },
            "market": market,
            "equity_history": journal["cycles"],
            "journal_events": journal["events"],
            "errors": errors,
        }

    # ------------------------------------------------------------------ runner
    def _runner_info(
        self,
        state: Any,
        journal: Dict[str, Any],
        now: datetime,
        snapshot: Any = None,
        peak_equity_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        last_cycle_ts = state.last_cycle_ts
        age: Optional[float] = None
        if last_cycle_ts:
            try:
                age = (now - pd_timestamp(last_cycle_ts)).total_seconds()
            except Exception:  # noqa: BLE001
                age = None
        online = age is not None and 0 <= age <= max(90.0, self.config.poll_seconds * 4.0)
        kill = Path(self.config.risk.kill_switch_path).exists()
        if state.halted:
            status = "halted"
        elif kill:
            status = "kill_switch"
        elif online:
            status = "running"
        else:
            status = "offline"
        last_cycle = journal.get("last_cycle") or {}
        next_bar = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        today = now.date().isoformat()
        strategy_equity = snapshot.total_equity if snapshot is not None else 0.0
        if peak_equity_override is not None:
            peak_equity = peak_equity_override
        else:
            peak_equity = (
                max(state.peak_equity, strategy_equity)
                if snapshot is not None
                else state.peak_equity
            )
        day_pnl = 0.0
        day_pnl_pct = 0.0
        if snapshot is not None and state.day == today and state.day_start_equity > 0:
            day_pnl = strategy_equity - state.day_start_equity
            day_pnl_pct = day_pnl / state.day_start_equity
        drawdown_from_peak_pct = 0.0
        if snapshot is not None and peak_equity > 0:
            drawdown_from_peak_pct = min(0.0, strategy_equity / peak_equity - 1.0)
        return {
            "status": status,
            "online": online,
            "halted": bool(state.halted),
            "halt_reason": state.halt_reason,
            "needs_flatten": bool(state.needs_flatten),
            "kill_switch": kill,
            "last_cycle_ts": last_cycle_ts,
            "last_cycle_age_seconds": age,
            "last_processed_ts": state.last_processed_ts,
            "next_bar_close": next_bar.isoformat(),
            "selection_ts": state.selection_ts,
            "selection_trend_filter": state.selection_trend_filter,
            "trend_ok": (last_cycle.get("trend_ok") if isinstance(last_cycle, dict) else None),
            "last_bar": last_cycle.get("bar") if isinstance(last_cycle, dict) else None,
            "day": state.day,
            "day_start_equity": state.day_start_equity,
            "peak_equity": peak_equity,
            "last_note": state.last_note,
            "today": today,
            "day_pnl": day_pnl,
            "day_pnl_pct": day_pnl_pct,
            "drawdown_from_peak_pct": drawdown_from_peak_pct,
        }

    # ----------------------------------------------------------------- account
    def _account_info(
        self, snapshot: Any, account_error: Optional[str], open_orders: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if snapshot is None:
            other = _other_assets_summary({})
            return {
                "account_error": account_error,
                "spot": {
                    "balances": {},
                    "equity": 0.0,
                    "managed": 0.0,
                    "idle": 0.0,
                    "other_assets": other,
                },
                "futures": {
                    "wallet": 0.0,
                    "equity": 0.0,
                    "available": 0.0,
                    "unrealized_pnl": 0.0,
                    "initial_margin": 0.0,
                    "maint_margin": 0.0,
                    "margin_ratio": 0.0,
                    "open_orders_count": len(open_orders),
                    "open_orders": open_orders,
                    "funding": {},
                },
                "strategy_equity": 0.0,
                "account_equity": 0.0,
            }
        balances = {
            _base_asset(asset) if asset != "USDT" else "USDT": _safe_float(
                snapshot.spot_total.get(asset)
            )
            for asset in ("USDT", *self.config.carry_symbols)
        }
        funding: Dict[str, Any] = {}
        for symbol in self.config.carry_symbols:
            info = snapshot.mark_prices.get(symbol) or {}
            next_ms = info.get("nextFundingTime")
            funding[symbol] = {
                "mark": _safe_float(info.get("markPrice")),
                "last_funding": _safe_float(info.get("lastFundingRate")),
                "next_funding_ms": next_ms,
                "next_funding": _epoch_ms_to_iso(next_ms),
            }
        margin_ratio = (
            snapshot.futures_initial_margin / snapshot.futures_equity
            if snapshot.futures_equity > 0
            else 0.0
        )
        return {
            "account_error": None,
            "spot": {
                "balances": balances,
                "equity": snapshot.spot_equity,
                "managed": snapshot.managed_spot_equity,
                "idle": snapshot.idle_spot_equity,
                "other_assets": _other_assets_summary(snapshot.other_spot_assets),
            },
            "futures": {
                "wallet": snapshot.futures_wallet,
                "equity": snapshot.futures_equity,
                "available": snapshot.futures_available,
                "unrealized_pnl": snapshot.futures_unrealized,
                "initial_margin": snapshot.futures_initial_margin,
                "maint_margin": snapshot.futures_maint_margin,
                "margin_ratio": margin_ratio,
                "open_orders_count": len(open_orders),
                "open_orders": open_orders,
                "funding": funding,
            },
            "strategy_equity": snapshot.total_equity,
            "account_equity": snapshot.account_equity,
        }

    # --------------------------------------------------------------- positions
    def _positions_info(
        self, snapshot: Any, state: Any, details: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        if snapshot is None:
            return []
        symbols = set(self.config.all_symbols) | set(snapshot.positions) | set(state.carry_qty)
        symbols |= set(state.event_qty) | set(self.config.carry_symbols)
        rows: List[Dict[str, Any]] = []
        for symbol in sorted(symbols):
            spot_qty = _safe_float(snapshot.spot_total.get(symbol, 0.0))
            futures_qty = _safe_float(
                (snapshot.positions.get(symbol) or {}).get("position_amt", 0.0)
            )
            carry_qty = _safe_float(state.carry_qty.get(symbol, 0.0))
            event_qty = _safe_float(state.event_qty.get(symbol, 0.0))
            if (
                abs(spot_qty) < 1e-12
                and abs(futures_qty) < 1e-12
                and carry_qty <= 0
                and event_qty <= 0
            ):
                continue
            detail = details.get(symbol) or {}
            position = snapshot.positions.get(symbol) or {}
            spot_price = _safe_float(
                snapshot.spot_prices.get(symbol) or self._mark(snapshot, symbol)
            )
            mark_price = _safe_float(detail.get("mark_price") or position.get("mark_price"))
            entry_price = _safe_float(detail.get("entry_price") or position.get("entry_price"))
            unrealized = _safe_float(
                detail.get("unrealized_pnl", position.get("unrealized_pnl", 0.0))
            )
            if carry_qty > 0 and event_qty > 0:
                status = "carry+event"
            elif carry_qty > 0:
                status = "carry"
            elif event_qty > 0:
                status = "event"
            else:
                status = "unmanaged"
            rows.append(
                {
                    "symbol": symbol,
                    "spot_qty": spot_qty,
                    "spot_value": spot_qty * spot_price,
                    "spot_price": spot_price,
                    "futures_qty": futures_qty,
                    "entry_price": entry_price,
                    "mark_price": mark_price,
                    "unrealized_pnl": unrealized,
                    "leverage": _safe_float(detail.get("leverage") or position.get("leverage")),
                    "liquidation_price": _safe_float(detail.get("liquidation_price")),
                    "futures_notional": abs(futures_qty) * mark_price,
                    "initial_margin": _safe_float(detail.get("initial_margin")),
                    "net_delta": spot_qty + futures_qty,
                    "carry_qty": carry_qty,
                    "event_qty": event_qty,
                    "status": status,
                }
            )
        return rows

    @staticmethod
    def _mark(snapshot: Any, symbol: str) -> float:
        info = snapshot.mark_prices.get(symbol) or {}
        return _safe_float(info.get("markPrice"))

    # ---------------------------------------------------------------- strategy
    def _active_events(self, state: Any, now: datetime) -> List[Dict[str, Any]]:
        hold_by_key = {item.get("key"): item for item in state.selection}
        active: List[Dict[str, Any]] = []
        for config_key, symbols in (state.event_entries or {}).items():
            config = hold_by_key.get(config_key) or {}
            hold = int(config.get("hold", 0) or 0)
            for symbol, timestamps in (symbols or {}).items():
                for raw_ts in timestamps or []:
                    try:
                        entry = pd_timestamp(raw_ts)
                    except Exception:  # noqa: BLE001
                        continue
                    expiry = entry + timedelta(hours=hold) if hold > 0 else None
                    active.append(
                        {
                            "config_key": config_key,
                            "symbol": symbol,
                            "entry_ts": entry.isoformat(),
                            "expiry_ts": expiry.isoformat() if expiry else None,
                            "hold_hours": hold,
                            "active": bool(expiry and expiry > now),
                        }
                    )
        active.sort(key=lambda item: (not item["active"], item["expiry_ts"] or ""))
        return active

    def _strategy_info(
        self,
        snapshot: Any,
        state: Any,
        engine: HFLiveEngine,
        selection: List[Dict[str, Any]],
        active_events: List[Dict[str, Any]],
        last_cycle: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        event_target_notional = 0.0
        carry_short_notional = 0.0
        target_gross = 0.0
        event_budget_desired = self.config.event_weight * (
            snapshot.total_equity if snapshot is not None else 0.0
        )
        event_budget_effective = _safe_float(state.last_event_budget)
        event_margin_capacity = 0.0
        if snapshot is not None:
            event_budget_effective, budget_details = engine._event_budget(snapshot, state.carry_qty)
            event_budget_desired = budget_details["desired"]
            event_margin_capacity = budget_details["futures_margin_capacity"]
            carry_short_notional = budget_details["carry_short_notional"]
            for symbol, qty in (state.event_qty or {}).items():
                mark = self._mark(snapshot, symbol)
                event_target_notional += _safe_float(qty) * mark
            for symbol in (
                set(self.config.all_symbols) | set(state.carry_qty) | set(state.event_qty)
            ):
                qty = -_safe_float(state.carry_qty.get(symbol, 0.0)) + _safe_float(
                    state.event_qty.get(symbol, 0.0)
                )
                target_gross += abs(qty) * self._mark(snapshot, symbol)
        return {
            "carry_qty": {
                key: _safe_float(value) for key, value in (state.carry_qty or {}).items()
            },
            "event_qty": {
                key: _safe_float(value) for key, value in (state.event_qty or {}).items()
            },
            "carry_short_notional": carry_short_notional,
            "event_target_notional": event_target_notional,
            "event_budget_effective": event_budget_effective,
            "event_budget_desired": event_budget_desired,
            "event_margin_capacity": event_margin_capacity,
            "target_gross_notional": target_gross,
            "expected_margin": target_gross * self.config.margin_fraction,
            "selection": selection,
            "event_entries": active_events,
            "active_event_count": sum(1 for item in active_events if item["active"]),
            "last_cycle": last_cycle,
        }

    # ------------------------------------------------------------------ fills
    def _get_fills(self, now: datetime) -> Dict[str, Any]:
        age = time.time() - self._fills_at
        if self._fills_cache is not None and age < self.fills_cache_seconds:
            return self._fills_cache
        result: Dict[str, Any] = {"futures": [], "spot": [], "errors": []}
        if not self.fetch_fills:
            self._fills_cache = result
            self._fills_at = time.time()
            return result
        futures_fills: List[Dict[str, Any]] = []
        spot_fills: List[Dict[str, Any]] = []

        def fetch_futures(symbol: str):
            try:
                return symbol, self.futures.get_recent_trades(symbol=symbol, limit=50), None
            except Exception as exc:  # noqa: BLE001
                return symbol, [], str(exc)

        symbols = list(self.config.all_symbols)
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(symbols)))) as pool:
            futures_results = list(pool.map(fetch_futures, symbols))
        for symbol, raw, error in futures_results:
            if error is not None:
                result["errors"].append(f"futures fills {symbol}: {error}")
                continue
            for item in raw or []:
                futures_fills.append(self._normalize_fill(item, venue="futures"))
        for symbol in self.config.carry_symbols:
            try:
                raw = self.spot.get_recent_trades(symbol, limit=50)
            except Exception as exc:  # noqa: BLE001
                result["errors"].append(f"spot fills {symbol}: {exc}")
                continue
            for item in raw or []:
                spot_fills.append(self._normalize_fill(item, venue="spot"))
        futures_fills.sort(key=lambda item: str(item.get("ts") or ""), reverse=True)
        spot_fills.sort(key=lambda item: str(item.get("ts") or ""), reverse=True)
        result["futures"] = futures_fills[: self.fills_limit]
        result["spot"] = spot_fills[: self.fills_limit]
        self._fills_cache = result
        self._fills_at = time.time()
        return result

    @staticmethod
    def _normalize_fill(item: Dict[str, Any], venue: str) -> Dict[str, Any]:
        if venue == "futures":
            return {
                "ts": _epoch_ms_to_iso(item.get("time")),
                "venue": "futures",
                "symbol": item.get("symbol"),
                "side": item.get("side"),
                "price": _safe_float(item.get("price")),
                "qty": _safe_float(item.get("qty")),
                "quote_qty": _safe_float(item.get("quoteQty")),
                "commission": _safe_float(item.get("commission")),
                "commission_asset": item.get("commissionAsset"),
                "realized_pnl": _safe_float(item.get("realizedPnl")),
                "order_id": item.get("orderId"),
                "source": "exchange",
            }
        return {
            "ts": _epoch_ms_to_iso(item.get("time")),
            "venue": "spot",
            "symbol": item.get("symbol"),
            "side": "BUY" if item.get("isBuyer") else "SELL",
            "price": _safe_float(item.get("price")),
            "qty": _safe_float(item.get("qty")),
            "quote_qty": _safe_float(item.get("quoteQty")),
            "commission": _safe_float(item.get("commission")),
            "commission_asset": item.get("commissionAsset"),
            "realized_pnl": 0.0,
            "order_id": item.get("orderId"),
            "source": "exchange",
        }

    def _enrich_orders(
        self, orders: List[Dict[str, Any]], errors: List[str]
    ) -> List[Dict[str, Any]]:
        """Fill missing futures average prices from order lookup (testnet RESULT quirk)."""
        output: List[Dict[str, Any]] = []
        attempted = 0
        for order in orders:
            item = dict(order)
            if (
                attempted < 25
                and item.get("venue") == "futures"
                and (item.get("avg_price") in (None, 0.0))
                and item.get("client_order_id")
                and item.get("symbol")
            ):
                attempted += 1
                cid = str(item["client_order_id"])
                cached = self._order_price_cache.get(cid)
                if cached is not None:
                    if cached.get("avg_price"):
                        item["avg_price"] = cached["avg_price"]
                        if cached.get("executed_qty"):
                            item["executed_quantity"] = cached["executed_qty"]
                else:
                    try:
                        result = self.futures.get_order(str(item["symbol"]), cid)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"order lookup {cid}: {exc}")
                        result = None
                    if result is not None:
                        self._order_price_cache[cid] = {
                            "avg_price": _safe_float(result.avg_price),
                            "executed_qty": _safe_float(result.executed_qty),
                            "status": result.status,
                        }
                        if result.avg_price > 0:
                            item["avg_price"] = _safe_float(result.avg_price)
                        if result.executed_qty > 0:
                            item["executed_quantity"] = _safe_float(result.executed_qty)
                    else:
                        self._order_price_cache[cid] = {}
            output.append(item)
        return output

    # ----------------------------------------------------------------- market
    def _depth(self, venue: str, symbol: str) -> Dict[str, Any]:
        client = self.futures if venue == "futures" else self.spot
        method = getattr(client, "_public_get", None)
        if not callable(method):
            raise RuntimeError("depth endpoint unavailable")
        path = "/fapi/v1/depth" if venue == "futures" else "/api/v3/depth"
        payload = method(path, {"symbol": symbol, "limit": 5})
        bids = payload.get("bids") or []
        asks = payload.get("asks") or []
        if not bids or not asks:
            raise RuntimeError("empty order book")
        bid = _safe_float(bids[0][0])
        ask = _safe_float(asks[0][0])
        bid_qty = _safe_float(bids[0][1])
        ask_qty = _safe_float(asks[0][1])
        mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else 0.0
        return {
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "spread": ask - bid,
            "spread_bps": ((ask - bid) / mid * 10_000.0) if mid > 0 else None,
            "top_bid_notional": bid * bid_qty,
            "top_ask_notional": ask * ask_qty,
        }

    def _get_market_info(self, now: datetime) -> Dict[str, Any]:
        age = time.time() - self._market_at
        if self._market_cache is not None and age < self.market_cache_seconds:
            return self._market_cache
        errors: List[str] = []
        carry: Dict[str, Any] = {}
        for symbol in self.config.carry_symbols:
            item: Dict[str, Any] = {}
            try:
                item["futures"] = self._depth("futures", symbol)
            except Exception as exc:  # noqa: BLE001
                item["futures"] = {"error": str(exc)}
                errors.append(f"futures depth {symbol}: {exc}")
            try:
                item["spot"] = self._depth("spot", symbol)
            except Exception as exc:  # noqa: BLE001
                item["spot"] = {"error": str(exc)}
                errors.append(f"spot depth {symbol}: {exc}")
            future_mid = _safe_float((item.get("futures") or {}).get("mid"))
            spot_mid = _safe_float((item.get("spot") or {}).get("mid"))
            item["basis_bps"] = (
                (future_mid - spot_mid) / spot_mid * 10_000.0
                if future_mid > 0 and spot_mid > 0
                else None
            )
            carry[symbol] = item

        spreads: List[Dict[str, Any]] = []

        def fetch_event_depth(symbol: str):
            try:
                return symbol, self._depth("futures", symbol), None
            except Exception as exc:  # noqa: BLE001
                return symbol, None, str(exc)

        event_symbols = list(self.config.event_symbols)
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(event_symbols)))) as pool:
            depth_results = list(pool.map(fetch_event_depth, event_symbols))
        for symbol, depth, error in depth_results:
            if error is not None or depth is None:
                errors.append(f"event depth {symbol}: {error}")
                continue
            spreads.append(
                {
                    "symbol": symbol,
                    "spread_bps": depth["spread_bps"],
                    "top_bid_notional": depth["top_bid_notional"],
                    "top_ask_notional": depth["top_ask_notional"],
                }
            )
        values = [item["spread_bps"] for item in spreads if item["spread_bps"] is not None]
        sorted_spreads = sorted(
            (item for item in spreads if item["spread_bps"] is not None),
            key=lambda item: item["spread_bps"],
            reverse=True,
        )
        event_spreads = {
            "count": len(values),
            "median_bps": statistics.median(values) if values else None,
            "max_bps": max(values) if values else None,
            "min_bps": min(values) if values else None,
            "worst": sorted_spreads[:6],
            "all": sorted_spreads,
        }

        fees: Dict[str, Any] = {"spot": None, "futures": {}, "errors": []}
        try:
            account_raw = self.spot._signed_request("GET", "/api/v3/account", {})
            rates = account_raw.get("commissionRates") or {}
            if rates:
                fees["spot"] = {
                    "maker": _safe_float(rates.get("maker")),
                    "taker": _safe_float(rates.get("taker")),
                }
            elif "takerCommission" in account_raw:
                fees["spot"] = {
                    "maker": _safe_float(account_raw.get("makerCommission")) / 10_000.0,
                    "taker": _safe_float(account_raw.get("takerCommission")) / 10_000.0,
                }
        except Exception as exc:  # noqa: BLE001
            fees["errors"].append(f"spot commission: {exc}")
        for symbol in self.config.carry_symbols:
            try:
                payload = self.futures._signed_request(
                    "GET", "/fapi/v1/commissionRate", {"symbol": symbol}
                )
                fees["futures"][symbol] = {
                    "maker": _safe_float(payload.get("makerCommissionRate")),
                    "taker": _safe_float(payload.get("takerCommissionRate")),
                }
            except Exception as exc:  # noqa: BLE001
                fees["errors"].append(f"futures commission {symbol}: {exc}")

        result = {
            "as_of": now.isoformat(),
            "carry": carry,
            "event_spreads": event_spreads,
            "fees": fees,
            "errors": errors,
        }
        self._market_cache = result
        self._market_at = time.time()
        return result

    @staticmethod
    def _normalize_open_order(order: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ts": _epoch_ms_to_iso(order.get("time") or order.get("updateTime")),
            "order_id": order.get("orderId"),
            "symbol": order.get("symbol"),
            "side": order.get("side"),
            "type": order.get("type"),
            "price": _safe_float(order.get("price")),
            "qty": _safe_float(order.get("origQty")),
            "executed_qty": _safe_float(order.get("executedQty")),
            "status": order.get("status"),
            "reduce_only": bool(order.get("reduceOnly")),
            "client_order_id": order.get("clientOrderId"),
        }


def _json_response(handler: BaseHTTPRequestHandler, payload: Any, status: int = 200) -> None:
    body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()
    handler.wfile.write(body)


def _html_response(handler: BaseHTTPRequestHandler) -> None:
    try:
        body = HTML_PATH.read_bytes()
    except OSError as exc:
        _json_response(handler, {"error": f"dashboard.html missing: {exc}"}, status=500)
        return
    handler.send_response(200)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()
    handler.wfile.write(body)


def create_server(service: DashboardService, host: str = "127.0.0.1", port: int = 8765):
    """Return a configured ThreadingHTTPServer bound to host/port."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "HFTestnetDashboard/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            LOGGER.debug("%s - %s", self.address_string(), format % args)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                _html_response(self)
                return
            if parsed.path == "/api/health":
                _json_response(self, {"ok": True, "time": utc_now().isoformat()})
                return
            if parsed.path == "/api/snapshot":
                query = parse_qs(parsed.query)
                force = query.get("force", ["0"])[0] in {"1", "true", "yes"}
                try:
                    payload = service.build_snapshot(force=force)
                except Exception as exc:  # noqa: BLE001
                    _json_response(self, {"error": str(exc)}, status=500)
                    return
                _json_response(self, payload)
                return
            if parsed.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            _json_response(self, {"error": "not found"}, status=404)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def open_positions_summary(positions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate position rows (used by tests and API consumers)."""
    return {
        "count": len(positions),
        "futures_notional": sum(item.get("futures_notional", 0.0) for item in positions),
        "unrealized_pnl": sum(item.get("unrealized_pnl", 0.0) for item in positions),
        "net_delta_abs": sum(abs(item.get("net_delta", 0.0)) for item in positions),
    }
