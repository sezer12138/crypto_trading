#!/usr/bin/env python3
"""OKX demo executor for the default 13-factor strategy.

This lane is independent of the Binance testnet executor: it reads separate
``OKX_DEMO_*`` credentials from ``.env``, uses an OKX demo-only client, and
writes its plans/orders to its own directory.  Only the exchange-free strategy
targets and the netted order planner are shared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env", override=False)

from factor_live.okx_demo import (  # noqa: E402
    available_balance,
    net_swap_positions,
    normalize_balance,
    okx_spot_inst_id,
    plan_spot_rebalance,
    plan_swap_rebalance,
)
from factor_live.okx_demo_client import (  # noqa: E402
    OKXDemoAPIError,
    auth_error_hint,
    client_from_env,
    format_size,
)
from factor_live.okx_substitutions import apply_p_top30_substitutions  # noqa: E402
from factor_live.shadow import (  # noqa: E402
    DEFAULT_RESULTS_DIR,
    DEFAULT_STATE_DIR,
    FactorShadowState,
    load_shadow_state,
)
from factor_live.targets import expand_symbol_targets  # noqa: E402

DEFAULT_OKX_STATE_DIR = PROJECT_ROOT / "data" / "live" / "factor13_okx_demo"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="read-only OKX account + plan")
    parser.add_argument("--once", action="store_true", help="run one rebalance cycle")
    parser.add_argument(
        "--execute", action="store_true", help="submit orders (otherwise plan only)"
    )
    parser.add_argument(
        "--shadow-dir",
        type=Path,
        default=DEFAULT_STATE_DIR,
        help="shared shadow state and target CSV (read only)",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=DEFAULT_OKX_STATE_DIR,
        help="OKX demo output directory (independent of the Binance testnet files)",
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--leverage", type=int, default=5)
    parser.add_argument("--max-gross", type=float, default=4.0)
    parser.add_argument("--include-momentum", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-event", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--include-spot-carry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also trade the spot carry leg on the same OKX demo account",
    )
    parser.add_argument(
        "--fill-missing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fill missing p_top30 slots from next-ranked OKX-tradable candidates",
    )
    parser.add_argument(
        "--skip-target-expansion", action="store_true", help="use an existing symbol target CSV"
    )
    parser.add_argument("--target-csv", type=Path, help="override target_<date>.csv")
    return parser.parse_args()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def _load_targets(
    args: argparse.Namespace, state: FactorShadowState
) -> tuple[pd.Series, pd.Series]:
    """Load the shared symbol targets, rebuilding them when absent."""
    target_path = (
        args.target_csv
        or args.shadow_dir / "symbol_targets" / f"target_{state.next_target_date}.csv"
    )
    weights: pd.Series | None = None
    spot_weights = pd.Series(dtype=float)
    if args.skip_target_expansion or target_path.exists():
        if not target_path.exists():
            raise SystemExit(f"target CSV not found: {target_path}")
        frame = pd.read_csv(target_path, index_col=0)
        weights = frame.get("futures_weight", pd.Series(dtype=float)).fillna(0.0)
        spot_weights = frame.get("spot_weight", pd.Series(dtype=float)).fillna(0.0)
        spot_weights = spot_weights[spot_weights.abs() > 1e-12]
        if (
            args.include_spot_carry
            and float(spot_weights.abs().sum()) == 0.0
            and not args.skip_target_expansion
        ):
            print("saved target has no spot carry; rebuilding symbol targets with carry")
            target_path = None
    if weights is None or (target_path is None and not args.skip_target_expansion):
        target_path = (
            args.target_csv
            or args.shadow_dir / "symbol_targets" / f"target_{state.next_target_date}.csv"
        )
        plan = expand_symbol_targets(
            state.target_weights,
            state.last_decision_date,
            results_dir=args.results_dir,
            include_spot_carry=args.include_spot_carry,
            include_momentum=args.include_momentum,
            include_event=args.include_event,
        )
        weights = plan["futures_weights"]
        spot_weights = plan["spot_weights"]
        combined = pd.DataFrame({"futures_weight": weights, "spot_weight": spot_weights}).fillna(
            0.0
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(target_path)
    if not args.include_spot_carry:
        spot_weights = pd.Series(dtype=float)
    return weights, spot_weights


def _validate_account_config(config: dict) -> None:
    acct_lv = str(config.get("acctLv") or "")
    if acct_lv == "1":
        raise SystemExit(
            "OKX demo account is in Spot mode (acctLv=1); switch to Futures mode or "
            "Multi-currency margin mode in the OKX web/app before running this executor"
        )
    if acct_lv not in {"2", "3", "4"}:
        raise SystemExit(f"unsupported OKX account mode (acctLv={acct_lv!r})")
    if str(config.get("posMode") or "") != "net_mode":
        raise SystemExit(
            "OKX demo account must be in net position mode (posMode=net_mode, 买卖模式); "
            "switch position mode in the OKX web/app first"
        )
    permissions = {
        item.strip() for item in str(config.get("perm") or "").split(",") if item.strip()
    }
    if "trade" not in permissions:
        raise SystemExit("OKX demo API key does not have trade permission")


def _spot_ids(spot_weights: pd.Series) -> list[str]:
    return [okx_spot_inst_id(symbol) for symbol in spot_weights.index]


def main() -> int:
    args = parse_args()
    if not (args.check or args.once):
        raise SystemExit("choose --check or --once")
    state = load_shadow_state(args.shadow_dir / "state.json")
    if not state.target_weights or not state.last_decision_date:
        raise SystemExit("no pending shadow target; run run_factor_shadow.py --once first")
    weights, spot_weights = _load_targets(args, state)

    try:
        client = client_from_env()
    except ValueError as exc:
        raise SystemExit(f"{exc}; put them in the project .env") from exc

    config = client.get_account_config()
    _validate_account_config(config)
    account = normalize_balance(client.get_account_balance())
    equity = float(account["total_equity_usd"])
    if equity <= 0:
        raise SystemExit(f"OKX demo account has no positive totalEq (USD): {equity}")

    raw_swaps = client.get_instruments("SWAP")
    substitutions: list[dict] = []
    if args.fill_missing:
        weights, substitutions = apply_p_top30_substitutions(
            weights,
            available_inst_ids=set(raw_swaps),
            decision_date=state.last_decision_date,
            sleeve_weights=state.target_weights,
        )
    mark_prices = client.get_mark_prices("SWAP")
    current_positions = net_swap_positions(client.get_positions("SWAP"))
    plan, swap_instruments = plan_swap_rebalance(
        weights,
        equity=equity,
        marks=mark_prices,
        raw_instruments=raw_swaps,
        current_positions=current_positions,
        max_gross_leverage=args.max_gross,
    )

    spot_plan = None
    spot_instruments: dict = {}
    spot_payload = None
    spot_current: dict[str, float] = {}
    if args.include_spot_carry and not spot_weights.empty:
        spot_ids = _spot_ids(spot_weights)
        raw_spot: dict[str, dict] = {}
        for inst_id in spot_ids:
            raw_spot.update(client.get_instruments("SPOT", inst_id))
        spot_marks = {inst_id: client.get_ticker_price(inst_id) for inst_id in spot_ids}
        spot_current = {
            inst_id: available_balance(account, inst_id.split("-")[0]) for inst_id in spot_ids
        }
        spot_plan, spot_instruments = plan_spot_rebalance(
            spot_weights,
            equity=equity,
            marks=spot_marks,
            raw_instruments=raw_spot,
            current_positions=spot_current,
        )
        spot_payload = {
            "usdt_free": available_balance(account, "USDT"),
            "equity_base": equity,
            "current": spot_current,
            "plan": spot_plan.to_dict(),
        }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "okx_demo",
        "shadow_target_date": state.next_target_date,
        "includes_spot_carry": bool(args.include_spot_carry),
        "equity": equity,
        "equity_detail": {key: value for key, value in account.items() if key != "details"},
        "balances": account["details"],
        "account": {
            "acct_lv": str(config.get("acctLv") or ""),
            "pos_mode": str(config.get("posMode") or ""),
            "perm": str(config.get("perm") or ""),
        },
        "positions_swap_contracts": current_positions,
        "leverage": args.leverage,
        "max_gross": args.max_gross,
        "fill_missing": bool(args.fill_missing),
        "substitutions": substitutions,
        "effective_futures_weights": {
            str(symbol): float(weight)
            for symbol, weight in weights.items()
            if abs(float(weight)) > 1e-15
        },
        "spot_plan": spot_payload,
        "target_gross_before_cap": plan.target_gross_before_cap,
        "target_gross": plan.target_gross,
        "risk_scale": plan.risk_scale,
        "funding_income_24h_usdt": None,
        "plan": plan.to_dict(),
    }
    print(json.dumps(payload, indent=2, default=str))
    _write_json(args.state_dir / "okx_demo_last_plan.json", payload)

    if not args.once:
        return 0
    if not args.execute:
        print("Dry run only. Add --execute to submit these OKX demo market orders.")
        return 0

    if client.get_open_orders("SWAP"):
        raise SystemExit(
            "refusing execution: open OKX SWAP orders exist; reconcile or cancel them first"
        )
    if spot_plan is not None:
        spot_ids = set(spot_instruments)
        for row in client.get_open_orders("SPOT"):
            if str(row.get("instId")) in spot_ids:
                raise SystemExit(
                    f"refusing execution: open OKX spot orders exist for {row.get('instId')}"
                )
        usdt_free = available_balance(account, "USDT")
        needed_usdt = sum(order.order_notional for order in spot_plan.orders if order.side == "BUY")
        if needed_usdt > usdt_free + 1e-9:
            raise SystemExit(
                f"refusing execution: spot BUY orders need {needed_usdt:.2f} USDT but "
                f"only {usdt_free:.2f} USDT is available"
            )
        for order in spot_plan.orders:
            if order.side == "SELL":
                base = order.symbol.split("-")[0]
                free = available_balance(account, base)
                if order.quantity > free + 1e-12:
                    raise SystemExit(
                        f"refusing execution: spot SELL {order.quantity} {base}, "
                        f"only {free} is available"
                    )

    stamps = datetime.now(timezone.utc).strftime("%Y%m%d")
    orders_path = args.state_dir / "okx_demo_orders.jsonl"
    orders_path.parent.mkdir(parents=True, exist_ok=True)
    for order in plan.orders:
        digest = hashlib.sha1(
            f"{stamps}:swap:{order.symbol}:{order.side}:{order.quantity:.12g}".encode()
        ).hexdigest()[:8]
        client_order_id = f"f13okx{stamps}{digest}"
        existing = client.get_order(order.symbol, client_order_id)
        if existing is not None:
            print(f"existing swap order skipped: {order.symbol} {client_order_id}")
            continue
        client.set_leverage(order.symbol, args.leverage)
        size = format_size(order.quantity, swap_instruments[order.symbol].step_size)
        response = client.place_market_order(
            order.symbol, order.side.lower(), size, client_order_id
        )
        state_row = client.get_order(order.symbol, client_order_id) or {}
        status = str(state_row.get("state") or "submitted")
        print(
            f"submitted swap: {order.symbol} {order.side} {size} contracts -> "
            f"{response.get('ordId', '')} ({status})"
        )
        with orders_path.open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "venue": "okx_demo_swap",
                        "symbol": order.symbol,
                        "side": order.side,
                        "quantity": float(order.quantity),
                        "unit": "contracts",
                        "client_order_id": client_order_id,
                        "order_id": response.get("ordId", ""),
                        "status": status,
                    }
                )
                + "\n"
            )

    if spot_plan is not None:
        for order in spot_plan.orders:
            digest = hashlib.sha1(
                f"{stamps}:spot:{order.symbol}:{order.side}:{order.quantity:.12g}".encode()
            ).hexdigest()[:8]
            client_order_id = f"f13okxs{stamps}{digest}"
            existing = client.get_order(order.symbol, client_order_id)
            if existing is not None:
                print(f"existing spot order skipped: {order.symbol} {client_order_id}")
                continue
            size = format_size(order.quantity, spot_instruments[order.symbol].step_size)
            response = client.place_spot_market_order(
                order.symbol, order.side.lower(), size, client_order_id
            )
            state_row = client.get_order(order.symbol, client_order_id) or {}
            status = str(state_row.get("state") or "submitted")
            print(
                f"submitted spot: {order.symbol} {order.side} {size} base -> "
                f"{response.get('ordId', '')} ({status})"
            )
            with orders_path.open("a") as handle:
                handle.write(
                    json.dumps(
                        {
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "venue": "okx_demo_spot",
                            "symbol": order.symbol,
                            "side": order.side,
                            "quantity": float(order.quantity),
                            "unit": "base",
                            "client_order_id": client_order_id,
                            "order_id": response.get("ordId", ""),
                            "status": status,
                        }
                    )
                    + "\n"
                )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OKXDemoAPIError as exc:
        hint = auth_error_hint(exc)
        message = f"OKX demo API error: {exc}"
        if hint:
            message += f"\nHint: {hint}"
        raise SystemExit(message) from exc
