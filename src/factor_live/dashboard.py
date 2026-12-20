"""Read-only local dashboard data for the 13-factor Binance testnet runner."""

from __future__ import annotations

from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = PROJECT_ROOT / "data" / "live" / "factor13_shadow"
RESULTS_DIR = PROJECT_ROOT / "results" / "factor13_default_20261220"
EQUITY_HISTORY = STATE_DIR / "equity_history.csv"
EQUITY_BASELINE = STATE_DIR / "equity_baseline.json"
TOTAL_EQUITY_HISTORY = STATE_DIR / "total_equity_history.csv"
TOTAL_EQUITY_BASELINE = STATE_DIR / "total_equity_baseline.json"


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _targets(state: dict) -> pd.DataFrame:
    path = STATE_DIR / "symbol_targets" / f"target_{state.get('next_target_date')}.csv"
    if not path.exists():
        return pd.DataFrame(columns=["futures_weight", "spot_weight"])
    frame = pd.read_csv(path, index_col=0)
    return frame.reindex(columns=["futures_weight", "spot_weight"]).fillna(0.0)


def _scheduler_alive() -> tuple[bool, int | None]:
    path = STATE_DIR / "scheduler.pid"
    try:
        pid = int(path.read_text().strip())
        os.kill(pid, 0)
        return True, pid
    except Exception:
        return False, None


def _tail(path: Path, n: int = 12) -> list[str]:
    try:
        return path.read_text(errors="replace").splitlines()[-n:]
    except Exception:
        return []


def _spot_carry_value(snapshot: dict) -> float:
    return float(sum(float(row.get("value", 0.0)) for row in snapshot.get("spot", {}).get("rows", [])))


def _managed_pnl(snapshot: dict) -> dict:
    """Strategy-managed PnL: futures equity + BTC/ETH spot carry mark-to-market."""
    base = _json(EQUITY_BASELINE)
    combined = float(snapshot.get("account", {}).get("equity", 0.0)) + _spot_carry_value(snapshot)
    if base:
        underlying = float(base.get("combined_equity", 0.0))
        pnl = combined - underlying
        return {
            "since_launch_pnl_usd": pnl,
            "since_launch_pnl_pct": pnl / underlying if underlying else None,
            "combined_equity": combined,
            "baseline_combined_equity": underlying,
            "baseline_launched_at": base.get("launched_at"),
        }
    return {"since_launch_pnl_usd": None, "since_launch_pnl_pct": None, "combined_equity": combined}


def append_managed_equity_history(snapshot: dict) -> None:
    """Persist a managed-strategy NAV point (futures + BTC/ETH carry only)."""
    if "error" in snapshot or not snapshot.get("generated_at"):
        return
    pnl = _managed_pnl(snapshot)
    path = EQUITY_HISTORY
    path.parent.mkdir(parents=True, exist_ok=True)
    base = _json(EQUITY_BASELINE)
    write_header = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "timestamp", "futures_equity", "spot_carry_value", "combined_equity",
            "pnl_usd", "pnl_pct", "unrealized_pnl", "margin_utilization",
        ])
        if write_header:
            writer.writeheader()
            if base:
                writer.writerow({
                    "timestamp": base.get("launched_at"),
                    "futures_equity": base.get("futures_equity"),
                    "spot_carry_value": base.get("spot_carry_value"),
                    "combined_equity": base.get("combined_equity"),
                    "pnl_usd": 0.0, "pnl_pct": 0.0,
                    "unrealized_pnl": "", "margin_utilization": "",
                })
        writer.writerow({
            "timestamp": snapshot["generated_at"],
            "futures_equity": snapshot.get("account", {}).get("equity"),
            "spot_carry_value": _spot_carry_value(snapshot),
            "combined_equity": pnl.get("combined_equity"),
            "pnl_usd": pnl.get("since_launch_pnl_usd"),
            "pnl_pct": pnl.get("since_launch_pnl_pct"),
            "unrealized_pnl": snapshot.get("account", {}).get("unrealized_pnl"),
            "margin_utilization": snapshot.get("account", {}).get("margin_utilization"),
        })


def _total_pnl(snapshot: dict) -> dict:
    """PnL on the sum of the Spot Testnet and USD-M Futures Testnet accounts."""
    base = _json(TOTAL_EQUITY_BASELINE)
    futures_equity = float(snapshot.get("account", {}).get("equity", 0.0))
    spot_equity = float(snapshot.get("spot", {}).get("equity", 0.0))
    total = futures_equity + spot_equity
    if base:
        underlying = float(base.get("total_equity", 0.0))
        pnl = total - underlying
        return {
            "since_launch_pnl_usd": pnl,
            "since_launch_pnl_pct": pnl / underlying if underlying else None,
            "total_equity": total,
            "baseline_total_equity": underlying,
            "baseline_launched_at": base.get("launched_at"),
        }
    return {"since_launch_pnl_usd": None, "since_launch_pnl_pct": None, "total_equity": total}


def append_equity_history(snapshot: dict) -> None:
    """Persist one total-equity point: all Spot Testnet + USD-M Futures equity."""
    if "error" in snapshot or not snapshot.get("generated_at"):
        return
    pnl = _total_pnl(snapshot)
    path = TOTAL_EQUITY_HISTORY
    path.parent.mkdir(parents=True, exist_ok=True)
    base = _json(TOTAL_EQUITY_BASELINE)
    write_header = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "timestamp", "futures_equity", "spot_equity", "total_equity",
                "pnl_usd", "pnl_pct", "unrealized_pnl", "margin_utilization",
            ],
        )
        if write_header:
            writer.writeheader()
            if base:
                writer.writerow(
                    {
                        "timestamp": base.get("launched_at"),
                        "futures_equity": base.get("futures_equity"),
                        "spot_equity": base.get("spot_equity"),
                        "total_equity": base.get("total_equity"),
                        "pnl_usd": 0.0,
                        "pnl_pct": 0.0,
                        "unrealized_pnl": "",
                        "margin_utilization": "",
                    }
                )
        writer.writerow(
            {
                "timestamp": snapshot["generated_at"],
                "futures_equity": snapshot.get("account", {}).get("equity"),
                "spot_equity": snapshot.get("spot", {}).get("equity"),
                "total_equity": pnl.get("total_equity"),
                "pnl_usd": pnl.get("since_launch_pnl_usd"),
                "pnl_pct": pnl.get("since_launch_pnl_pct"),
                "unrealized_pnl": snapshot.get("account", {}).get("unrealized_pnl"),
                "margin_utilization": snapshot.get("account", {}).get("margin_utilization"),
            }
        )


def _load_history(path: Path, limit: int = 5000) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    return rows[-limit:]


def load_equity_history(limit: int = 5000) -> list[dict]:
    """Return total-account equity rows (Spot Testnet + USD-M Futures)."""
    return _load_history(TOTAL_EQUITY_HISTORY, limit)


def load_managed_equity_history(limit: int = 5000) -> list[dict]:
    """Return managed-strategy equity rows (futures + BTC/ETH carry only)."""
    return _load_history(EQUITY_HISTORY, limit)


def build_snapshot(futures, spot) -> dict[str, Any]:
    """Fetch read-only account state and merge it with local shadow artifacts."""
    state = _json(STATE_DIR / "state.json")
    scheduler = _json(STATE_DIR / "scheduler_state.json")
    last_plan = _json(STATE_DIR / "testnet_last_plan.json")
    targets = _targets(state)
    account = futures.get_account()
    equity = float(account.get("equity") or 0.0)

    symbols = set(targets.index) | set(account.get("positions", {}))
    marks = futures.get_mark_prices(symbols)
    mark_prices = {s: float(v.get("markPrice", 0.0)) for s, v in marks.items()}

    rows = []
    futures_gross = 0.0
    futures_net = 0.0
    for symbol in sorted(symbols):
        pos = account.get("positions", {}).get(symbol, {})
        qty = float(pos.get("position_amt", 0.0))
        mark = float(pos.get("mark_price") or mark_prices.get(symbol, 0.0))
        notional = qty * mark
        actual_weight = notional / equity if equity > 0 else 0.0
        target_weight = float(targets["futures_weight"].get(symbol, 0.0))
        futures_gross += abs(notional)
        futures_net += notional
        rows.append(
            {
                "symbol": symbol,
                "qty": qty,
                "mark_price": mark,
                "notional": notional,
                "actual_weight": actual_weight,
                "target_weight": target_weight,
                "weight_gap": target_weight - actual_weight,
                "unrealized_pnl": float(pos.get("unrealized_pnl", 0.0)),
                "lev": float(pos.get("leverage", 0.0)),
            }
        )
    rows.sort(key=lambda r: abs(r["notional"]), reverse=True)

    spot_account = spot.get_balances()
    all_prices = spot.get_all_ticker_prices()
    spot_equity = 0.0
    spot_unvalued: list[str] = []
    for asset, balance in spot_account.items():
        qty = float(getattr(balance, "total", 0.0) or 0.0)
        if qty <= 0:
            continue
        if asset == "USDT":
            spot_equity += qty
            continue
        price = all_prices.get(f"{asset}USDT")
        inverse = all_prices.get(f"USDT{asset}")
        if price is not None:
            spot_equity += qty * price
        elif inverse is not None and inverse > 0:
            spot_equity += qty / inverse
        else:
            spot_unvalued.append(asset)
    spot_prices = {
        s: float(all_prices.get(s, spot.get_ticker_price(s))) for s in ("BTCUSDT", "ETHUSDT")
    }
    spot_rows = []
    for symbol in ("BTCUSDT", "ETHUSDT"):
        base = symbol[:-4]
        balance = spot_account.get(base)
        qty = float(getattr(balance, "free", 0.0) or 0.0)
        price = float(spot_prices.get(symbol, 0.0))
        target_weight = float(targets["spot_weight"].get(symbol, 0.0))
        target_qty = target_weight * equity / price if price > 0 else 0.0
        spot_rows.append(
            {
                "symbol": symbol,
                "base": base,
                "qty": qty,
                "price": price,
                "value": qty * price,
                "target_weight": target_weight,
                "target_qty": target_qty,
                "qty_gap": target_qty - qty,
            }
        )
    usdt = spot_account.get("USDT")
    usdt_free = float(getattr(usdt, "free", 0.0) or 0.0)

    try:
        income = futures.get_income(
            income_type="FUNDING_FEE",
            start_ms=int(datetime.now(timezone.utc).timestamp() * 1000) - 86_400_000,
        )
        funding_24h = sum(float(row.get("income", 0.0)) for row in income)
    except Exception:
        funding_24h = last_plan.get("funding_income_24h_usdt")

    try:
        open_orders = futures.get_open_orders()
    except Exception:
        open_orders = []

    orders = []
    order_path = STATE_DIR / "testnet_orders.jsonl"
    if order_path.exists():
        for line in order_path.read_text().splitlines()[-20:]:
            try:
                orders.append(json.loads(line))
            except Exception:
                continue

    alive, pid = _scheduler_alive()
    snapshot = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "shadow": {
            "last_mark_date": state.get("last_mark_date"),
            "last_decision_date": state.get("last_decision_date"),
            "next_target_date": state.get("next_target_date"),
            "vol_scale": state.get("last_scale"),
            "shadow_equity": state.get("equity"),
            "needs_refit": bool(state.get("needs_refit")),
            "fold_start": state.get("fold_start"),
            "fold_end_exclusive": state.get("fold_end_exclusive"),
        },
        "scheduler": {
            **scheduler,
            "alive": alive,
            "pid": pid,
            "recent_log": _tail(PROJECT_ROOT / "logs" / "factor13_scheduler.log"),
        },
        "account": {
            "equity": equity,
            "wallet_balance": float(account.get("wallet_balance") or 0.0),
            "available_balance": float(account.get("available_balance") or 0.0),
            "unrealized_pnl": float(account.get("unrealized_pnl") or 0.0),
            "spot_equity": spot_equity,
            "total_equity": equity + spot_equity,
            "total_initial_margin": float(account.get("total_initial_margin") or 0.0),
            "margin_utilization": (
                float(account.get("total_initial_margin") or 0.0) / equity if equity > 0 else 0.0
            ),
            "futures_gross": futures_gross,
            "futures_net": futures_net,
            "futures_gross_weight": futures_gross / equity if equity > 0 else 0.0,
            "futures_net_weight": futures_net / equity if equity > 0 else 0.0,
            "open_orders": len(open_orders),
            "funding_24h": funding_24h,
        },
        "targets": {
            "futures_gross_weight": float(targets["futures_weight"].abs().sum()),
            "futures_net_weight": float(targets["futures_weight"].sum()),
            "spot_gross_weight": float(targets["spot_weight"].abs().sum()),
            "n_futures_symbols": int((targets["futures_weight"].abs() > 1e-12).sum()),
        },
        "spot": {
            "usdt_free": usdt_free,
            "rows": spot_rows,
            "gross_value": sum(row["value"] for row in spot_rows),
        },
        "positions": rows,
        "recent_orders": orders,
        "last_plan": {
            "generated_at": last_plan.get("generated_at"),
            "shadow_target_date": last_plan.get("shadow_target_date"),
            "risk_scale": last_plan.get("risk_scale"),
            "n_orders": last_plan.get("plan", {}).get("n_orders"),
            "skipped": last_plan.get("plan", {}).get("skipped", []),
        },
    }
    snapshot["spot"]["equity"] = spot_equity
    snapshot["spot"]["unvalued_asset_count"] = len(spot_unvalued)
    snapshot["spot"]["unvalued_assets"] = spot_unvalued[:30]
    snapshot["pnl"] = _total_pnl(snapshot)
    snapshot["managed_pnl"] = _managed_pnl(snapshot)
    append_equity_history(snapshot)
    append_managed_equity_history(snapshot)
    return snapshot
