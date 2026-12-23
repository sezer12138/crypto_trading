"""Read-only local dashboard data for the 13-factor OKX demo executor.

The snapshot merges live OKX demo read endpoints with the local plan, target
and order artifacts.  It never places orders and is independent of the
Binance testnet dashboard.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from factor_live.okx_demo import (
    available_balance,
    normalize_balance,
    okx_spot_inst_id,
    okx_swap_inst_id,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = PROJECT_ROOT / "data" / "live" / "factor13_okx_demo"
SHADOW_DIR = PROJECT_ROOT / "data" / "live" / "factor13_shadow"
EQUITY_HISTORY = STATE_DIR / "equity_history.csv"
EQUITY_BASELINE = STATE_DIR / "equity_baseline.json"

HISTORY_FIELDS = [
    "timestamp",
    "equity_usd",
    "pnl_usd",
    "pnl_pct",
    "unrealized_pnl",
    "initial_margin_usd",
    "swap_gross_weight",
    "swap_net_weight",
    "spot_leg_value",
    "open_orders",
]


def _number(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _read_jsonl(path: Path, limit: int = 20) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(errors="replace").splitlines()[-limit:]:
        try:
            row = json.loads(line)
        except Exception:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _read_targets(state: Mapping[str, Any], shadow_dir: Path) -> pd.DataFrame:
    path = shadow_dir / "symbol_targets" / f"target_{state.get('next_target_date')}.csv"
    if not path.exists():
        return pd.DataFrame(columns=["futures_weight", "spot_weight"])
    frame = pd.read_csv(path, index_col=0)
    return frame.reindex(columns=["futures_weight", "spot_weight"]).fillna(0.0)


def _position_index(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate OKX position rows to a signed contract quantity per instrument.

    Works for both net mode (signed ``pos``) and long/short mode (``pos`` is
    split by ``posSide``).  This is display-only; the executor itself still
    requires net mode.
    """
    positions: dict[str, dict[str, float]] = {}
    for row in rows:
        inst_id = str(row.get("instId") or "")
        if not inst_id:
            continue
        qty = _number(row.get("pos"))
        if str(row.get("posSide") or "net").lower() == "short":
            qty = -qty
        entry = positions.setdefault(
            inst_id,
            {
                "contracts": 0.0,
                "mark_price": 0.0,
                "unrealized_pnl": 0.0,
                "leverage": 0.0,
                "initial_margin": 0.0,
                "maintenance_margin": 0.0,
            },
        )
        entry["contracts"] += qty
        entry["unrealized_pnl"] += _number(row.get("upl"))
        entry["leverage"] = _number(row.get("lever"), entry["leverage"])
        entry["mark_price"] = _number(row.get("markPx"), entry["mark_price"])
        entry["initial_margin"] += _number(row.get("imr"))
        entry["maintenance_margin"] += _number(row.get("mmr"))
    return positions


def _ensure_baseline(
    state_dir: Path,
    *,
    default_equity: float,
    default_time: str,
    launched_at: str,
) -> tuple[dict, bool]:
    """Return the equity baseline, creating it from the last plan if needed."""
    path = state_dir / "equity_baseline.json"
    baseline = _json(path)
    if _number(baseline.get("total_equity_usd")) > 0:
        return baseline, False
    payload = {
        "launched_at": default_time or launched_at,
        "total_equity_usd": float(default_equity),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload, True


def _write_history(snapshot: dict, state_dir: Path, *, write_baseline: bool) -> None:
    path = state_dir / "equity_history.csv"
    if "error" in snapshot:
        return
    pnl = snapshot.get("pnl") or {}
    account = snapshot.get("account") or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        if write_header:
            writer.writeheader()
            if write_baseline and pnl.get("baseline_total_equity") is not None:
                writer.writerow(
                    {
                        "timestamp": pnl.get("baseline_launched_at"),
                        "equity_usd": pnl.get("baseline_total_equity"),
                        "pnl_usd": 0.0,
                        "pnl_pct": 0.0,
                        "unrealized_pnl": "",
                        "initial_margin_usd": "",
                        "swap_gross_weight": "",
                        "swap_net_weight": "",
                        "spot_leg_value": "",
                        "open_orders": "",
                    }
                )
        writer.writerow(
            {
                "timestamp": snapshot.get("generated_at"),
                "equity_usd": account.get("equity"),
                "pnl_usd": pnl.get("since_launch_pnl_usd"),
                "pnl_pct": pnl.get("since_launch_pnl_pct"),
                "unrealized_pnl": account.get("unrealized_pnl"),
                "initial_margin_usd": account.get("initial_margin_usd"),
                "swap_gross_weight": account.get("swap_gross_weight"),
                "swap_net_weight": account.get("swap_net_weight"),
                "spot_leg_value": account.get("spot_leg_value"),
                "open_orders": account.get("open_orders"),
            }
        )


def load_equity_history(state_dir: Path | None = None, limit: int = 5000) -> list[dict]:
    """Return the persisted dashboard equity history, oldest first."""
    path = (state_dir or STATE_DIR) / "equity_history.csv"
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))[-limit:]


def _last_plan_payload(state_dir: Path) -> dict:
    payload = _json(state_dir / "okx_demo_last_plan.json")
    if not payload:
        return {
            "generated_at": None,
            "orders": [],
            "skipped": [],
            "substitutions": [],
            "n_orders": None,
            "n_spot_orders": None,
        }
    plan = payload.get("plan") or {}
    spot_plan = (payload.get("spot_plan") or {}).get("plan") or {}
    orders: list[dict] = []
    for order in plan.get("orders") or []:
        orders.append(
            {
                "venue": "swap",
                "symbol": order.get("symbol"),
                "side": order.get("side"),
                "quantity": order.get("quantity"),
                "unit": "contracts",
                "order_notional": order.get("order_notional"),
            }
        )
    for order in spot_plan.get("orders") or []:
        orders.append(
            {
                "venue": "spot",
                "symbol": order.get("symbol"),
                "side": order.get("side"),
                "quantity": order.get("quantity"),
                "unit": "base",
                "order_notional": order.get("order_notional"),
            }
        )
    return {
        "generated_at": payload.get("generated_at"),
        "shadow_target_date": payload.get("shadow_target_date"),
        "includes_spot_carry": payload.get("includes_spot_carry"),
        "equity": payload.get("equity"),
        "risk_scale": payload.get("risk_scale"),
        "target_gross": payload.get("target_gross"),
        "target_net": plan.get("target_net"),
        "unallocated_weight_abs": plan.get("unallocated_weight_abs"),
        "n_orders": plan.get("n_orders"),
        "n_spot_orders": spot_plan.get("n_orders"),
        "skipped": plan.get("skipped") or [],
        "substitutions": payload.get("substitutions") or [],
        "orders": orders,
    }


def build_snapshot(
    client: Any,
    *,
    state_dir: Path | None = None,
    shadow_dir: Path | None = None,
) -> dict[str, Any]:
    """Fetch OKX demo account state and merge it with local plan artifacts."""
    state_dir = Path(state_dir or STATE_DIR)
    shadow_dir = Path(shadow_dir or SHADOW_DIR)
    generated_at = datetime.now(timezone.utc).isoformat()
    state = _json(shadow_dir / "state.json")
    last_plan = _json(state_dir / "okx_demo_last_plan.json")
    targets = _read_targets(state, shadow_dir)
    effective_series: pd.Series | None = None
    effective_weights = last_plan.get("effective_futures_weights")
    if isinstance(effective_weights, dict) and last_plan.get("shadow_target_date") == state.get(
        "next_target_date"
    ):
        effective_series = pd.Series(effective_weights, dtype=float).fillna(0.0)

    config = client.get_account_config()
    account = normalize_balance(client.get_account_balance())
    equity = float(account.get("total_equity_usd") or 0.0)
    positions = _position_index(client.get_positions("SWAP"))
    raw_swaps = client.get_instruments("SWAP")
    marks = client.get_mark_prices("SWAP")

    futures_weights = targets["futures_weight"].astype(float)
    if effective_series is not None:
        futures_weights = effective_series
    target_by_inst: dict[str, float] = {}
    for symbol, weight in futures_weights.items():
        if abs(float(weight)) <= 1e-12:
            continue
        target_by_inst[okx_swap_inst_id(str(symbol))] = float(weight)

    inst_ids = sorted(set(target_by_inst) | set(positions))
    rows: list[dict[str, Any]] = []
    unavailable: list[str] = []
    for inst_id in inst_ids:
        target_weight = float(target_by_inst.get(inst_id, 0.0))
        raw = raw_swaps.get(inst_id)
        pos = positions.get(inst_id) or {}
        contracts = float(pos.get("contracts", 0.0))
        mark = float(marks.get(inst_id) or pos.get("mark_price") or 0.0)
        ct_val = _number(raw.get("ctVal")) if raw else 0.0
        notional = contracts * mark * ct_val
        actual_weight = notional / equity if equity > 0 else 0.0
        target_qty = (
            target_weight * equity / (mark * ct_val)
            if raw is not None and mark > 0 and ct_val > 0
            else None
        )
        status = "ok" if raw is not None else "unavailable_in_demo"
        if raw is None:
            unavailable.append(inst_id)
        rows.append(
            {
                "symbol": inst_id,
                "contracts": contracts,
                "mark_price": mark,
                "ct_val": ct_val,
                "notional": notional,
                "actual_weight": actual_weight,
                "target_weight": target_weight,
                "target_qty": target_qty,
                "weight_gap": target_weight - actual_weight,
                "unrealized_pnl": float(pos.get("unrealized_pnl", 0.0)),
                "leverage": float(pos.get("leverage", 0.0)),
                "status": status,
            }
        )
    rows.sort(
        key=lambda row: (
            row["status"] == "unavailable_in_demo",
            -abs(row["notional"]),
            row["symbol"],
        )
    )

    spot_rows: list[dict[str, Any]] = []
    spot_weights = targets["spot_weight"].astype(float)
    for symbol, weight in spot_weights.items():
        if abs(float(weight)) <= 1e-12:
            continue
        inst_id = okx_spot_inst_id(str(symbol))
        base = inst_id.split("-")[0]
        detail = account["details"].get(base) or {}
        qty = float(detail.get("equity", 0.0))
        price = float(client.get_ticker_price(inst_id))
        value = qty * price
        target_qty = float(weight) * equity / price if price > 0 else None
        spot_rows.append(
            {
                "symbol": inst_id,
                "base": base,
                "qty": qty,
                "available": float(detail.get("available_balance", 0.0)),
                "price": price,
                "value": value,
                "target_weight": float(weight),
                "target_qty": target_qty,
                "qty_gap": (target_qty - qty) if target_qty is not None else None,
            }
        )

    spot_value = sum(row["value"] for row in spot_rows)
    futures_gross = sum(abs(row["notional"]) for row in rows)
    futures_net = sum(row["notional"] for row in rows)
    initial_margin = _number(account.get("initial_margin_usd"))
    if initial_margin <= 0:
        initial_margin = sum(float(pos.get("initial_margin", 0.0)) for pos in positions.values())
    maintenance_margin = _number(account.get("maintenance_margin_usd"))
    if maintenance_margin <= 0:
        maintenance_margin = sum(
            float(pos.get("maintenance_margin", 0.0)) for pos in positions.values()
        )

    pnl: dict[str, Any] = {"since_launch_pnl_usd": None, "since_launch_pnl_pct": None}
    baseline: dict = {}
    if equity > 0:
        baseline, created = _ensure_baseline(
            state_dir,
            default_equity=_number(last_plan.get("equity"), equity),
            default_time=str(last_plan.get("generated_at") or ""),
            launched_at=generated_at,
        )
        base_equity = float(baseline.get("total_equity_usd") or 0.0)
        if base_equity > 0:
            pnl = {
                "since_launch_pnl_usd": equity - base_equity,
                "since_launch_pnl_pct": (equity - base_equity) / base_equity,
                "baseline_total_equity": base_equity,
                "baseline_launched_at": baseline.get("launched_at"),
            }
        else:
            created = False
    else:
        created = False

    plan_summary = _last_plan_payload(state_dir)
    plan_summary["orders_total"] = len(plan_summary.get("orders") or [])
    plan_summary["orders"] = (plan_summary.get("orders") or [])[:50]

    open_swap = len(client.get_open_orders("SWAP"))
    open_spot = len(client.get_open_orders("SPOT"))
    snapshot = {
        "generated_at": generated_at,
        "mode": "okx_demo",
        "shadow": {
            "last_mark_date": state.get("last_mark_date"),
            "last_decision_date": state.get("last_decision_date"),
            "next_target_date": state.get("next_target_date"),
            "vol_scale": state.get("last_scale"),
            "shadow_equity": state.get("equity"),
            "needs_refit": bool(state.get("needs_refit")),
        },
        "account": {
            "equity": equity,
            "total_equity": equity,
            "unrealized_pnl": _number(account.get("unrealized_pnl")),
            "initial_margin_usd": initial_margin,
            "maintenance_margin_usd": maintenance_margin,
            "margin_utilization": initial_margin / equity if equity > 0 else None,
            "usdt_available": available_balance(account, "USDT"),
            "swap_gross_weight": futures_gross / equity if equity > 0 else 0.0,
            "swap_net_weight": futures_net / equity if equity > 0 else 0.0,
            "spot_leg_value": spot_value,
            "open_orders": open_swap + open_spot,
            "open_swap_orders": open_swap,
            "open_spot_orders": open_spot,
            "account_mode": str(config.get("acctLv") or ""),
            "position_mode": str(config.get("posMode") or ""),
        },
        "targets": {
            "futures_gross_weight": float(futures_weights.abs().sum()),
            "futures_net_weight": float(futures_weights.sum()),
            "spot_gross_weight": float(spot_weights.abs().sum()),
            "n_futures_symbols": int((futures_weights.abs() > 1e-12).sum()),
            "n_unavailable": len(unavailable),
            "unavailable": unavailable,
        },
        "positions": rows,
        "spot": {
            "usdt_free": available_balance(account, "USDT"),
            "rows": spot_rows,
            "gross_value": spot_value,
        },
        "last_plan": plan_summary,
        "recent_orders": _read_jsonl(state_dir / "okx_demo_orders.jsonl", limit=20),
        "pnl": pnl,
    }
    _write_history(snapshot, state_dir, write_baseline=created)
    return snapshot
