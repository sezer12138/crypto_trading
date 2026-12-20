#!/usr/bin/env python3
"""Binance Spot + USD-M testnet executor for the default 13-factor strategy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env", override=False)

from factor_live.orders import plan_rebalance  # noqa: E402
from factor_live.shadow import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_RESULTS_DIR,
    DEFAULT_STATE_DIR,
    load_shadow_state,
)  # noqa: E402
from factor_live.targets import expand_symbol_targets  # noqa: E402
from hf.live.binance_futures import BinanceFuturesClient  # noqa: E402
from live.exchange.binance import BinanceClient  # noqa: E402
from live.models import OrderRequest  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="read-only account + plan")
    parser.add_argument("--once", action="store_true", help="run one rebalance cycle")
    parser.add_argument(
        "--execute", action="store_true", help="submit orders (otherwise plan only)"
    )
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--leverage", type=int, default=5)
    parser.add_argument("--max-gross", type=float, default=4.0)
    parser.add_argument("--include-momentum", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-event", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--include-spot-carry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="execute the spot-perp carry legs when Spot Testnet keys are configured",
    )
    parser.add_argument(
        "--skip-target-expansion", action="store_true", help="use an existing symbol target CSV"
    )
    parser.add_argument("--target-csv", type=Path, help="override target_<date>.csv")
    return parser.parse_args()


def _client() -> BinanceFuturesClient:
    key = os.environ.get("BINANCE_FUTURES_API_KEY")
    secret = os.environ.get("BINANCE_FUTURES_API_SECRET")
    if not key or not secret:
        raise SystemExit(
            "set BINANCE_FUTURES_API_KEY and BINANCE_FUTURES_API_SECRET for Binance USD-M testnet"
        )
    return BinanceFuturesClient(api_key=key, api_secret=secret, testnet=True)


def _spot_client() -> BinanceClient:
    key = os.environ.get("BINANCE_SPOT_API_KEY")
    secret = os.environ.get("BINANCE_SPOT_API_SECRET")
    if not key or not secret:
        raise SystemExit(
            "set BINANCE_SPOT_API_KEY and BINANCE_SPOT_API_SECRET for Binance Spot Testnet "
            "(or run with --no-spot-carry)"
        )
    return BinanceClient(api_key=key, api_secret=secret, testnet=True)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def main() -> int:
    args = parse_args()
    if not (args.check or args.once):
        raise SystemExit("choose --check or --once")
    state = load_shadow_state(args.state_dir / "state.json")
    if not state.target_weights or not state.last_decision_date:
        raise SystemExit("no pending shadow target; run run_factor_shadow.py --once first")
    target_path = (
        args.target_csv
        or args.state_dir / "symbol_targets" / f"target_{state.next_target_date}.csv"
    )
    spot_weights = pd.Series(dtype=float)
    if args.skip_target_expansion or target_path.exists():
        frame = pd.read_csv(target_path, index_col=0)
        weights = frame.get("futures_weight", pd.Series(dtype=float))
        spot_weights = frame.get("spot_weight", pd.Series(dtype=float)).fillna(0.0)
        # The CSV is a union index (futures symbols have spot_weight=0).
        # Only spot symbols with a non-zero carry target may be sent to the spot planner.
        spot_weights = spot_weights[spot_weights.abs() > 1e-12]
        if args.include_spot_carry and float(spot_weights.abs().sum()) == 0.0:
            print("saved target has no spot carry; rebuilding symbol targets with carry")
            target_path = None
    if not args.skip_target_expansion and (
        not target_path.exists() if target_path is not None else True
    ):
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
        target_path.parent.mkdir(parents=True, exist_ok=True)
        combined = pd.DataFrame(
            {
                "futures_weight": weights,
                "spot_weight": spot_weights,
            }
        ).fillna(0.0)
        combined.to_csv(target_path)
    client = _client()
    spot_client = _spot_client() if args.include_spot_carry else None
    account = client.get_account()
    marks_raw = client.get_mark_prices(list(weights.index))
    marks = {symbol: float(info.get("markPrice", 0.0)) for symbol, info in marks_raw.items()}
    # Funding is already reflected in totalMarginBalance (equity) on the exchange.
    # Keep a read-only audit trail; do not subtract the same funding a second time.
    try:
        funding_rows = client.get_income(
            income_type="FUNDING_FEE",
            start_ms=int(time.time() * 1000) - 24 * 60 * 60 * 1000,
        )
        funding_24h = sum(float(row.get("income", 0.0)) for row in funding_rows)
    except Exception:
        funding_rows, funding_24h = [], None
    instruments = {symbol: client.get_instrument(symbol) for symbol in weights.index}
    current = {
        symbol: float(row.get("position_amt", 0.0)) for symbol, row in account["positions"].items()
    }
    plan = plan_rebalance(
        weights,
        equity=float(account["equity"]),
        marks=marks,
        instruments=instruments,
        current_positions=current,
        max_gross_leverage=args.max_gross,
    )
    spot_plan = None
    spot_payload = None
    if spot_client is not None and float(spot_weights.abs().sum()) > 0:
        balances = spot_client.get_balances()
        spot_instruments = {
            symbol: spot_client.get_instrument(symbol) for symbol in spot_weights.index
        }
        spot_marks = {symbol: spot_client.get_ticker_price(symbol) for symbol in spot_weights.index}
        spot_current = {
            symbol: float(getattr(balances.get(instrument.base), "free", 0.0))
            for symbol, instrument in spot_instruments.items()
        }
        spot_plan = plan_rebalance(
            spot_weights,
            equity=float(account["equity"]),
            marks=spot_marks,
            instruments=spot_instruments,
            current_positions=spot_current,
        )
        usdt = balances.get("USDT")
        spot_payload = {
            "usdt_free": float(getattr(usdt, "free", 0.0)),
            "equity_base": float(account["equity"]),
            "plan": spot_plan.to_dict(),
        }
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "binance_usdm_testnet",
        "shadow_target_date": state.next_target_date,
        "includes_spot_carry": bool(args.include_spot_carry),
        "equity": account["equity"],
        "spot_plan": spot_payload,
        "target_gross_before_cap": plan.target_gross_before_cap,
        "target_gross": plan.target_gross,
        "risk_scale": plan.risk_scale,
        "funding_income_24h_usdt": funding_24h,
        "plan": plan.to_dict(),
    }
    print(json.dumps(payload, indent=2))
    _write_json(args.state_dir / "testnet_last_plan.json", payload)
    if not args.once:
        return 0
    if not args.execute:
        print("Dry run only. Add --execute to submit these testnet market orders.")
        return 0
    if (
        os.environ.get("BINANCE_FUTURES_TESTNET_BASE")
        and "testnet" not in os.environ["BINANCE_FUTURES_TESTNET_BASE"]
    ):
        raise SystemExit(
            "refusing execution: BINANCE_FUTURES_TESTNET_BASE does not look like testnet"
        )
    if client.get_position_mode() != "one_way":
        raise SystemExit("refusing execution: account is not in one-way position mode")
    if client.get_open_orders():
        raise SystemExit(
            "refusing execution: open futures orders exist; reconcile/flatten manually"
        )
    if spot_client is not None and spot_plan is not None:
        for symbol in spot_weights.index:
            if spot_client.get_open_orders(symbol):
                raise SystemExit(f"refusing execution: open spot orders exist for {symbol}")
        # Use the account snapshot fetched for planning; do not refetch.
        of = spot_payload or {}
        usdt_free = float(of.get("usdt_free", 0.0))
        needed_usdt = sum(order.order_notional for order in spot_plan.orders if order.side == "BUY")
        if needed_usdt > usdt_free + 1e-9:
            raise SystemExit(
                f"refusing execution: spot BUY orders need {needed_usdt:.2f} USDT but "
                f"only {usdt_free:.2f} USDT is free"
            )
    stamps = datetime.now(timezone.utc).strftime("%Y%m%d")
    for order in plan.orders:
        digest = hashlib.sha1(
            f"{stamps}:{order.symbol}:{order.side}:{order.quantity:.12g}".encode()
        ).hexdigest()[:8]
        client_order_id = f"f13_{stamps}_{digest}"
        existing = client.get_order(order.symbol, client_order_id)
        if existing is not None:
            print(f"existing order skipped: {order.symbol} {client_order_id}")
            continue
        client.set_leverage(order.symbol, args.leverage)
        response = client.place_market_order(
            OrderRequest(
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                client_order_id=client_order_id,
            )
        )
        print(
            f"submitted: {order.symbol} {order.side} {order.quantity} -> {response.status}/{response.order_id}"
        )
        with (args.state_dir / "testnet_orders.jsonl").open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "symbol": order.symbol,
                        "side": order.side,
                        "quantity": order.quantity,
                        "client_order_id": client_order_id,
                        "order_id": response.order_id,
                        "status": response.status,
                    }
                )
                + "\n"
            )
    if spot_client is not None and spot_plan is not None:
        for order in spot_plan.orders:
            instrument = spot_client.get_instrument(order.symbol)
            base = instrument.base
            digest = hashlib.sha1(
                f"{stamps}:spot:{order.symbol}:{order.side}:{order.quantity:.12g}".encode()
            ).hexdigest()[:8]
            client_order_id = f"f13s_{stamps}_{digest}"
            existing = spot_client.get_order(order.symbol, client_order_id)
            if existing is not None:
                print(f"existing spot order skipped: {order.symbol} {client_order_id}")
                continue
            if order.side == "SELL":
                balances = spot_client.get_balances()
                free = float(getattr(balances.get(base), "free", 0.0))
                if order.quantity > free + 1e-12:
                    raise SystemExit(
                        f"refusing execution: spot SELL {order.quantity} {base}, only {free} free"
                    )
            response = spot_client.place_market_order(
                OrderRequest(
                    symbol=order.symbol,
                    side=order.side,
                    quantity=order.quantity,
                    client_order_id=client_order_id,
                )
            )
            print(
                f"submitted spot: {order.symbol} {order.side} {order.quantity} -> "
                f"{response.status}/{response.order_id}"
            )
            with (args.state_dir / "testnet_orders.jsonl").open("a") as handle:
                handle.write(
                    json.dumps(
                        {
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "venue": "spot",
                            "symbol": order.symbol,
                            "side": order.side,
                            "quantity": order.quantity,
                            "client_order_id": client_order_id,
                            "order_id": response.order_id,
                            "status": response.status,
                        }
                    )
                    + "\n"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
