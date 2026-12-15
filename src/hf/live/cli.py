"""CLI for the carry-anchored event strategy testnet/live runner.

Examples:
    python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --check
    python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --once
    python scripts/run_hf_testnet.py --config config/hf_testnet.yaml
    python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --flatten-testnet --reset-state
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - python-dotenv is in requirements.txt
    load_dotenv = None  # type: ignore[assignment]

from hf.live.binance_futures import BinanceFuturesClient
from hf.live.config import HFLiveConfig, load_config
from hf.live.data_store import FuturesKlineStore
from hf.live.engine import (
    HFLiveEngine,
    _base_asset,
    _latest_closed_bar,
    _to_utc,
)
from hf.live.state import HFLiveState, load_state, utc_now
from live.exchange.binance import BinanceClient
from live.exchange.base import round_step_down

LOGGER = logging.getLogger("hf.live.cli")


def _display_asset(asset: str) -> str:
    return "USDT" if asset == "USDT" else _base_asset(asset)


_STABLE_ASSETS = {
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


def _summarize_other_assets(assets: Dict[str, float], limit: int = 6) -> str:
    """Summarize non-managed spot assets instead of dumping hundreds of testnet faucet tokens."""
    if not assets:
        return ""
    stable = {asset: qty for asset, qty in assets.items() if asset in _STABLE_ASSETS}
    others = {asset: qty for asset, qty in assets.items() if asset not in _STABLE_ASSETS}
    parts = [f"{len(assets)} other spot assets ignored in equity"]
    if stable:
        top = sorted(stable.items(), key=lambda item: -item[1])[:5]
        parts.append("stablecoins: " + ", ".join(f"{asset}={qty:g}" for asset, qty in top))
    if others:
        top = sorted(others.items(), key=lambda item: -item[1])[:limit]
        parts.append("largest examples: " + ", ".join(f"{asset}={qty:g}" for asset, qty in top))
    return "; ".join(parts)


def _suggested_spot_cap(config: HFLiveConfig, snapshot) -> Optional[float]:
    """Approximate spot cap that lets the full target fit the current futures margin."""
    risk_margin = config.margin_fraction * (
        config.carry_weight * config.carry_gross / 2.0 + config.event_weight
    )
    if risk_margin <= 0 or snapshot.futures_equity <= 0:
        return None
    managed_total = config.max_margin_usage * snapshot.futures_equity / risk_margin
    return max(0.0, managed_total - snapshot.futures_equity)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/hf_testnet.yaml")
    parser.add_argument("--mode", choices=["testnet", "live"], default=None)
    parser.add_argument("--exchange", choices=["binance"], default=None)
    parser.add_argument("--check", action="store_true", help="Read-only readiness and plan check")
    parser.add_argument(
        "--account", action="store_true", help="Read-only account/positions/fills view"
    )
    parser.add_argument("--once", action="store_true", help="Run one engine cycle")
    parser.add_argument(
        "--flatten-testnet",
        action="store_true",
        help="Close all futures positions and sell spot BTC/ETH (testnet only)",
    )
    parser.add_argument(
        "--reset-state",
        action="store_true",
        help="With --flatten-testnet, archive the state file after a clean flatten",
    )
    parser.add_argument(
        "--refresh-selection",
        action="store_true",
        help="Recompute the event top-K configs from the latest history",
    )
    parser.add_argument(
        "--trend-filter",
        choices=["none", "sma1680", "sma2400", "ema1680", "ema2400"],
        default=None,
        help="Override event trend filter (use 'none' only for event-leg plumbing tests)",
    )
    parser.add_argument("--confirm-live", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _env_keys(mode: str) -> tuple[str, str, str, str]:
    spot_key = os.environ.get("BINANCE_SPOT_API_KEY") or os.environ.get("BINANCE_API_KEY")
    spot_secret = os.environ.get("BINANCE_SPOT_API_SECRET") or os.environ.get("BINANCE_API_SECRET")
    futures_key = os.environ.get("BINANCE_FUTURES_API_KEY")
    futures_secret = os.environ.get("BINANCE_FUTURES_API_SECRET")
    missing = []
    if not spot_key or not spot_secret:
        missing.append("spot: BINANCE_SPOT_API_KEY/SECRET (or BINANCE_API_KEY/SECRET)")
    if not futures_key or not futures_secret:
        missing.append("futures: BINANCE_FUTURES_API_KEY/SECRET")
    if missing:
        raise SystemExit(
            "Missing API credentials for "
            f"{mode} mode:\n  - "
            + "\n  - ".join(missing)
            + "\nSee HF_TESTNET_RUNBOOK.md. Never paste keys into chat/logs."
        )
    return spot_key, spot_secret, futures_key or "", futures_secret or ""


def build_clients(config: HFLiveConfig):
    spot_key, spot_secret, futures_key, futures_secret = _env_keys(config.mode)
    is_testnet = config.mode == "testnet"
    spot = BinanceClient(
        api_key=spot_key,
        api_secret=spot_secret,
        testnet=is_testnet,
    )
    futures = BinanceFuturesClient(
        api_key=futures_key,
        api_secret=futures_secret,
        testnet=is_testnet,
    )
    return spot, futures


def build_data_store(config: HFLiveConfig, futures: BinanceFuturesClient):
    if config.event_weight <= 0:
        return None
    return FuturesKlineStore(
        fetcher=futures,
        symbols=list(config.event_symbols),
        cache_dir=Path(config.kline_cache_dir),
        interval=config.interval,
        history_days=config.selection_history_days,
    )


def _check_live_gate(config: HFLiveConfig, args: argparse.Namespace) -> None:
    if config.mode != "live":
        return
    if not args.confirm_live or os.environ.get("LIVE_TRADING_ENABLED") != "1":
        raise SystemExit(
            "Live mode is gated. Set LIVE_TRADING_ENABLED=1 and pass --confirm-live. "
            "Default to --mode testnet."
        )


def _acquire_instance_lock(config: HFLiveConfig):
    """Prevent two runners from trading the same state file concurrently."""
    try:
        import fcntl
    except ImportError:  # pragma: no cover - macOS/Linux only in practice
        return None
    state_path = Path(config.state_path)
    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise SystemExit(
            f"Another HF runner holds {lock_path}; stop it before starting a second instance."
        ) from exc
    handle.seek(0)
    handle.truncate()
    handle.write(f"pid={os.getpid()}\n")
    handle.flush()
    return handle


def _release_instance_lock(handle) -> None:
    if handle is None:
        return
    try:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def prepare_futures_account(config: HFLiveConfig, futures: BinanceFuturesClient) -> None:
    """Verify one-way mode and set conservative leverage before trading."""
    mode = futures.get_position_mode()
    if mode == "hedge":
        raise SystemExit(
            "Futures account is in hedge mode. This runner uses one-way mode (positionSide=BOTH). "
            "Switch the testnet account to One-way Mode in the Binance Futures UI or API, then retry."
        )
    if mode == "unknown":
        LOGGER.warning("Could not determine futures position mode; assuming one-way mode")
    for symbol in config.all_symbols:
        try:
            futures.set_leverage(symbol, config.leverage)
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", None)
            text = str(exc)
            if code == -4046 or "No need to change leverage" in text:
                continue
            raise SystemExit(
                f"Could not set leverage {config.leverage}x for {symbol}: {exc}. "
                "The sizing model assumes initial margin = 1/leverage; fix the futures account "
                "or set leverage manually before trading."
            ) from exc
    LOGGER.info(
        "Futures account prepared | position_mode=%s target_leverage=%sx",
        mode,
        config.leverage,
    )


def _position_rows(engine: HFLiveEngine, snapshot, plan) -> list[list[str]]:
    rows = []
    symbols = sorted(
        set(snapshot.positions)
        | set(plan.target_signed_qty)
        | set(engine.config.all_symbols)
        | set(plan.target_spot_qty)
    )
    for symbol in symbols:
        current_fut = engine._position_qty(snapshot, symbol)
        target_fut = float(plan.target_signed_qty.get(symbol, 0.0) or 0.0)
        current_spot = float(snapshot.spot_total.get(symbol, 0.0) or 0.0)
        target_spot = float(plan.target_spot_qty.get(symbol, 0.0) or 0.0)
        mark = engine._mark_price(snapshot, symbol)
        spot_price = engine._spot_price(snapshot, symbol)
        rows.append(
            [
                symbol,
                f"{current_fut:+.6f}",
                f"{target_fut:+.6f}",
                f"{current_spot:.6f}",
                f"{target_spot:.6f}",
                f"{spot_price:.4f}" if spot_price else "-",
                f"{mark:.4f}" if mark else "-",
            ]
        )
    return rows


def run_check(config: HFLiveConfig, args: argparse.Namespace) -> None:
    spot, futures = build_clients(config)
    data_store = build_data_store(config, futures)
    state = copy.deepcopy(load_state(Path(config.state_path)))
    engine = HFLiveEngine(
        config,
        spot,
        futures,
        state,
        data_store=data_store,
        force_refresh_selection=args.refresh_selection,
    )
    # Check must not write journal or state.
    engine._journal = lambda *a, **k: None  # type: ignore[method-assign]
    now = _to_utc(utc_now())
    LOGGER.info("Fetching account snapshot...")
    snapshot = engine.fetch_snapshot(now)
    position_mode = "unknown"
    try:
        position_mode = futures.get_position_mode()
    except Exception:  # noqa: BLE001
        pass

    print("=== HF Combined Strategy — Read-Only Check ===")
    print(f"exchange={config.exchange} mode={config.mode} interval={config.interval}")
    print(f"spot endpoints: public={spot.public_base_url} private={spot.private_base_url}")
    print(f"futures endpoint: {futures.base_url} position_mode={position_mode}")
    print(
        f"weights: carry={config.carry_weight:.2f} (gross {config.carry_gross:.3f}) "
        f"event={config.event_weight:.2f} | leverage={config.leverage}x "
        f"margin_fraction={config.margin_fraction:.2f} max_usage={config.max_margin_usage:.2f}"
    )
    print(
        f"state: {config.state_path} | journal: {config.journal_path} | "
        f"halted={state.halted}{' (' + state.halt_reason + ')' if state.halted else ''}"
    )
    print("\n--- Accounts ---")
    print(
        f"spot equity: {snapshot.spot_equity:,.2f} USDT | "
        f"managed={snapshot.managed_spot_equity:,.2f} idle={snapshot.idle_spot_equity:,.2f}"
    )
    print(
        "  balances: "
        + " ".join(
            f"{_display_asset(asset)}={snapshot.spot_total.get(asset, 0.0):.6f}"
            for asset in ("USDT", *config.carry_symbols)
        )
    )
    if snapshot.other_spot_assets:
        print(f"  WARNING: {_summarize_other_assets(snapshot.other_spot_assets)}")
    print(
        f"futures equity: {snapshot.futures_equity:,.2f} USDT | wallet={snapshot.futures_wallet:,.2f} "
        f"available={snapshot.futures_available:,.2f} unrealized={snapshot.futures_unrealized:,.2f}"
    )
    margin_ratio = (
        snapshot.futures_initial_margin / snapshot.futures_equity
        if snapshot.futures_equity > 0
        else 0.0
    )
    print(
        f"  initial_margin={snapshot.futures_initial_margin:,.2f} "
        f"maint_margin={snapshot.futures_maint_margin:,.2f} margin_ratio={margin_ratio:.2%}"
    )
    print(
        f"strategy equity: {snapshot.total_equity:,.2f} USDT "
        f"(spot {snapshot.managed_spot_equity:,.2f} + futures {snapshot.futures_equity:,.2f}) | "
        f"account total: {snapshot.account_equity:,.2f} USDT"
    )
    print("positions:", json.dumps(snapshot.positions, default=str))
    print(
        "BTC/ETH funding:",
        {
            symbol: {
                "mark": (snapshot.mark_prices.get(symbol) or {}).get("markPrice"),
                "last_funding": (snapshot.mark_prices.get(symbol) or {}).get("lastFundingRate"),
                "next_funding": (snapshot.mark_prices.get(symbol) or {}).get("nextFundingTime"),
            }
            for symbol in config.carry_symbols
        },
    )

    event_weights: Optional[Dict[str, float]] = {}
    event_diag: Dict[str, Any] = {}
    event_failure: Optional[str] = None
    latest_ts = _latest_closed_bar(now)
    if config.event_weight > 0 and data_store is not None:
        try:
            now_ms = int(pd.Timestamp(now).timestamp() * 1000)
            LOGGER.info("Loading testnet futures klines (cached after first run)...")
            closes, volumes = data_store.update(now_ms=now_ms)
            latest_ts = data_store.latest_closed_ts(now_ms=now_ms)
            configs, changed = engine.ensure_selection(closes, volumes, latest_ts)
            last_processed = (
                pd.Timestamp(state.last_processed_ts) if state.last_processed_ts else None
            )
            replay_start = (
                max(last_processed, latest_ts - pd.Timedelta(hours=48))
                if last_processed is not None
                else None
            )
            event_weights, event_diag = engine._update_events(
                closes, volumes, latest_ts, replay_start=replay_start
            )
            print("\n--- Event selection and signals ---")
            print(
                f"latest closed bar: {latest_ts} | val={state.selection_val_start}..{state.selection_val_end} | "
                f"selection_changed_if_saved={changed}"
            )
            print("selected configs (top-K by validation Sharpe):")
            for item in configs:
                print(f"  {item['key']:30s} val_sharpe={item['val_sharpe']:+.2f}")
            print(
                f"BTC trend filter ({config.trend_filter}) ok={event_diag.get('trend_ok')} | "
                f"new events at latest bar={len(event_diag.get('new_entries', []))}"
            )
            for entry in event_diag.get("new_entries", []):
                print("  new event:", entry)
            print("active entries:", event_diag.get("active_counts", {}))
            print(
                "aggregated event weights (fraction of event budget):",
                {k: round(v, 4) for k, v in sorted(event_weights.items())},
            )
        except Exception as exc:  # noqa: BLE001
            event_failure = str(exc)
            event_weights = None
            event_diag = {}
            print("\n--- Event selection and signals ---")
            print(f"event data/selection unavailable: {exc}")
            print("carry plan below; existing event positions would be preserved by the engine")
    else:
        print(f"\nEvent sleeve disabled; latest closed bar={latest_ts}")

    carry_qty: Dict[str, float] = {}
    carry_plan: Optional[Dict[str, Any]] = None
    carry_held = False
    if config.carry_weight > 0:
        if state.carry_qty and not engine._should_rebalance_carry(snapshot, latest_ts):
            carry_qty = dict(state.carry_qty)
            carry_held = True
        else:
            carry_plan = engine.plan_carry(snapshot)
            carry_qty = carry_plan["qty"]
    if config.event_weight > 0:
        event_qty, event_info = engine.resolve_event_qty(snapshot, event_weights, carry_qty)
    else:
        event_qty, event_info = {}, {
            "event_target_notional": 0.0,
            "notes": ["event_disabled"],
        }
    if event_failure:
        plan = engine.plan_targets(snapshot, {}, carry_qty, event_qty=event_qty)
        plan.notes.append(f"event_failure:{event_failure}")
    else:
        plan = engine.plan_targets(snapshot, event_weights or {}, carry_qty, event_qty=event_qty)
    plan.notes.extend(event_info.get("notes", []))
    print("\n--- Plan ---")
    if carry_plan is not None:
        print(
            f"carry: desired_leg={carry_plan['desired_total']:,.2f} actual_leg={carry_plan['carry_total']:,.2f} "
            f"spot_cap={carry_plan['spot_cap']:,.2f} margin_cap={carry_plan['margin_cap']:,.2f} "
            f"scaled={carry_plan['scaled']} reason={carry_plan['reason']}"
        )
        if carry_plan.get("notes"):
            print("  carry notes:", carry_plan["notes"])
        print(f"  carry target qty: {carry_qty}")
    elif carry_held:
        print("carry: holding existing target (rebalance not due); " f"qty={carry_qty}")
    print(
        f"event: desired_budget={plan.event_budget_desired:,.2f} effective_budget={plan.event_budget:,.2f} "
        f"margin_capacity={plan.futures_margin_capacity:,.2f} "
        f"target_notional={plan.event_target_notional:,.2f}"
    )
    if event_qty:
        print("  event target qty:", {k: round(v, 6) for k, v in event_qty.items()})
    print(
        f"target gross notional={plan.target_gross_notional:,.2f} "
        f"expected initial margin={plan.expected_margin:,.2f} "
        f"futures available={snapshot.futures_available:,.2f}"
    )
    if plan.notes:
        print("notes:", plan.notes)
    rows = _position_rows(engine, snapshot, plan)
    print("\nSymbol       fut_cur     fut_tgt    spot_cur   spot_tgt   spot_px     mark_px")
    for row in rows:
        if (
            abs(float(row[1])) > 1e-9
            or abs(float(row[2])) > 1e-9
            or abs(float(row[3])) > 1e-9
            or abs(float(row[4])) > 1e-9
        ):
            print(
                f"{row[0]:12s} {row[1]:>10s} {row[2]:>10s} {row[3]:>10s} "
                f"{row[4]:>10s} {row[5]:>9s} {row[6]:>9s}"
            )

    warnings = []
    if snapshot.total_equity <= 0:
        warnings.append("total equity is non-positive")
    if config.carry_weight > 0 and carry_plan and carry_plan["scaled"]:
        warnings.append(
            "carry will be scaled: the spot/futures funding split is below the desired 70/30 "
            "target with 20% margin; add futures USDT margin (and spot USDT) or lower "
            "carry_gross / max_margin_usage — see HF_TESTNET_RUNBOOK.md"
        )
    if config.event_weight > 0 and plan.event_budget < plan.event_budget_desired * 0.98:
        warnings.append(
            f"event budget scaled from {plan.event_budget_desired:,.2f} to {plan.event_budget:,.2f} "
            "(futures margin room); fund the futures account or lower event_weight"
        )
    if (
        config.carry_weight > 0
        and carry_plan is not None
        and snapshot.spot_total.get("USDT", 0.0) < carry_plan["desired_total"] * 0.98
    ):
        warnings.append(
            f"spot USDT ({snapshot.spot_total.get('USDT', 0.0):,.2f}) is below the desired carry spot leg "
            f"({carry_plan['desired_total']:,.2f}); carry will be scaled"
        )
    if snapshot.futures_available < max(0.0, plan.expected_margin) * 1.05:
        warnings.append(
            f"futures available ({snapshot.futures_available:,.2f}) is tight vs expected margin "
            f"({plan.expected_margin:,.2f}); keep a buffer"
        )
    suggested_cap = _suggested_spot_cap(config, snapshot)
    if suggested_cap is not None and (
        (carry_plan and carry_plan["scaled"])
        or plan.event_budget < plan.event_budget_desired * 0.98
    ):
        if config.spot_equity_cap is None or abs(config.spot_equity_cap - suggested_cap) > max(
            50.0, 0.02 * suggested_cap
        ):
            warnings.append(
                f"with futures equity {snapshot.futures_equity:,.2f}, the full target fits with "
                f"spot_equity_cap ≈ {suggested_cap:,.0f} (currently "
                f"{config.spot_equity_cap if config.spot_equity_cap is not None else 'unset'})"
            )
    if snapshot.other_spot_assets:
        warnings.append(
            _summarize_other_assets(snapshot.other_spot_assets)
            + " (not counted in equity or managed; convert to USDT manually if needed)"
        )
    if snapshot.idle_spot_equity > 0:
        warnings.append(
            f"spot_equity_cap={config.spot_equity_cap:,.2f} leaves "
            f"{snapshot.idle_spot_equity:,.2f} spot equity idle (not counted in strategy equity "
            "or managed by the bot)"
        )
    if config.event_weight > 0 and event_diag and not event_diag.get("trend_ok", False):
        warnings.append(
            "event regime filter is OFF (BTC below its "
            f"{config.trend_filter} filter): no new event entries until the trend flips; "
            "carry will still run"
        )
    if event_failure:
        warnings.append(
            f"event sleeve unavailable ({event_failure}); carry plan shown and existing event "
            "positions would be preserved"
        )
    if state.halted:
        warnings.append(f"state is halted ({state.halt_reason}); flatten/reset before trading")
    if warnings:
        print("\n--- Warnings ---")
        for warning in warnings:
            print("  WARNING:", warning)
    print("\nRead-only check complete. No orders were placed and no state was written.")


def print_account(config: HFLiveConfig, args: argparse.Namespace) -> None:
    spot, futures = build_clients(config)
    state = load_state(Path(config.state_path))
    engine = HFLiveEngine(config, spot, futures, state)
    engine._journal = lambda *a, **k: None  # type: ignore[method-assign]
    snapshot = engine.fetch_snapshot(_to_utc(utc_now()))
    print(f"exchange={config.exchange} mode={config.mode}")
    print(f"spot endpoint: {spot.private_base_url} | futures endpoint: {futures.base_url}")
    print(
        f"spot balances: "
        + " ".join(
            f"{_display_asset(asset)}={snapshot.spot_total.get(asset, 0.0):.8f}"
            for asset in ("USDT", *config.carry_symbols)
        )
    )
    print(
        f"spot equity: {snapshot.spot_equity:,.2f} | managed={snapshot.managed_spot_equity:,.2f} "
        f"idle={snapshot.idle_spot_equity:,.2f}"
    )
    if snapshot.other_spot_assets:
        print(f"other spot assets: {_summarize_other_assets(snapshot.other_spot_assets)}")
    print(
        f"futures: wallet={snapshot.futures_wallet:,.2f} equity={snapshot.futures_equity:,.2f} "
        f"available={snapshot.futures_available:,.2f} unrealized={snapshot.futures_unrealized:,.2f}"
    )
    print(
        f"margin: initial={snapshot.futures_initial_margin:,.2f} "
        f"maint={snapshot.futures_maint_margin:,.2f}"
    )
    print(
        f"strategy equity: {snapshot.total_equity:,.2f} (spot {snapshot.managed_spot_equity:,.2f} "
        f"+ futures {snapshot.futures_equity:,.2f}) | account total: {snapshot.account_equity:,.2f}"
    )
    print("futures positions:")
    if not snapshot.positions:
        print("  (none)")
    for symbol, position in sorted(snapshot.positions.items()):
        print(
            f"  {symbol}: amt={position.get('position_amt', 0.0):+.6f} "
            f"entry={position.get('entry_price', 0.0):.4f} "
            f"mark={position.get('mark_price', 0.0):.4f} "
            f"upnl={position.get('unrealized_pnl', 0.0):+.2f}"
        )
    print("funding:")
    for symbol in config.carry_symbols:
        info = snapshot.mark_prices.get(symbol) or {}
        print(
            f"  {symbol}: mark={info.get('markPrice')} last_funding={info.get('lastFundingRate')} "
            f"next_funding={info.get('nextFundingTime')}"
        )
    print("open futures orders:")
    try:
        orders = futures.get_open_orders()
        print(f"  count={len(orders)}")
        for order in orders[:20]:
            print("  ", json.dumps(order, default=str))
    except Exception as exc:  # noqa: BLE001
        print(f"  unavailable: {exc}")
    print("recent futures fills:")
    # Binance's /fapi/v1/userTrades requires a symbol; query each traded symbol.
    any_fills = False
    for symbol in config.all_symbols:
        try:
            fills = futures.get_recent_trades(symbol=symbol, limit=10)
        except Exception as exc:  # noqa: BLE001
            print(f"  {symbol}: unavailable: {exc}")
            continue
        if not fills:
            continue
        any_fills = True
        print(f"  {symbol}: count={len(fills)}")
        for fill in fills[:10]:
            print("    ", json.dumps(fill, default=str))
    if not any_fills:
        print("  (none or unavailable)")
    print("recent spot fills:")
    for symbol in config.carry_symbols:
        try:
            fills = spot.get_recent_trades(symbol, limit=10)
            print(f"  {symbol}: count={len(fills)}")
            for fill in fills[:10]:
                print("    ", json.dumps(fill, default=str))
        except Exception as exc:  # noqa: BLE001
            print(f"  {symbol}: unavailable: {exc}")
    print(
        f"state: last_processed_ts={state.last_processed_ts} carry_ts={state.carry_ts} "
        f"halted={state.halted} reason={state.halt_reason}"
    )
    print(f"selection configs={[c.get('key') for c in state.selection]}")
    print(f"carry_qty={state.carry_qty}")
    print(f"active event entries={sum(len(v) for v in state.event_entries.values())}")


def run_flatten(config: HFLiveConfig, args: argparse.Namespace) -> Dict[str, Any]:
    if config.mode != "testnet":
        raise SystemExit("--flatten-testnet is only allowed in testnet mode")
    spot, futures = build_clients(config)
    state = load_state(Path(config.state_path))
    engine = HFLiveEngine(config, spot, futures, state)
    print(f"Flattening testnet account | spot={spot.private_base_url} futures={futures.base_url}")
    result = engine.flatten("manual_flatten_testnet", _to_utc(utc_now()))
    print(
        f"flatten complete: orders={result['orders']} errors={result['errors']} "
        f"flat={result.get('flat')} critical={result['critical']} ({result['critical_reason']})"
    )
    try:
        snapshot = engine.fetch_snapshot(_to_utc(utc_now()))
        print(f"remaining futures positions: {snapshot.positions}")
        print(
            "remaining spot: "
            + " ".join(
                f"{_display_asset(asset)}={snapshot.spot_total.get(asset, 0.0):.8f}"
                for asset in ("USDT", *config.carry_symbols)
            )
        )
    except Exception as exc:  # noqa: BLE001
        print(f"could not refresh account after flatten: {exc}")
    if args.reset_state and result.get("flat"):
        state_path = Path(config.state_path)
        if state_path.exists():
            backup = state_path.with_suffix(state_path.suffix + ".bak")
            if backup.exists():
                backup.unlink()
            state_path.rename(backup)
            print(f"state archived to {backup}")
        else:
            print("no state file to archive")
    elif args.reset_state:
        print(
            "state not archived because the account is not verified flat; inspect the output above"
        )
    elif Path(config.state_path).exists():
        print(
            f"State file kept at {config.state_path}; if the account is flat, remove/archive it "
            "before restarting (or use --flatten-testnet --reset-state)."
        )
    return result


def main(argv: Optional[list[str]] = None) -> int:
    if load_dotenv is not None:
        load_dotenv()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    overrides = {}
    if args.trend_filter is not None:
        overrides["trend_filter"] = args.trend_filter
    config = load_config(
        Path(args.config),
        mode=args.mode,
        exchange=args.exchange,
        overrides=overrides or None,
    )
    if args.trend_filter == "none":
        LOGGER.warning(
            "trend_filter=none is a plumbing-test override, not the research default; "
            "event PnL in bear regimes is much worse without the BTC EMA filter"
        )
    Path("logs").mkdir(parents=True, exist_ok=True)
    Path("data/live").mkdir(parents=True, exist_ok=True)
    trading_action = not (args.check or args.account)
    if trading_action:
        _check_live_gate(config, args)
    if args.check:
        run_check(config, args)
        return 0
    if args.account:
        print_account(config, args)
        return 0
    if args.reset_state and not args.flatten_testnet:
        raise SystemExit("--reset-state requires --flatten-testnet")

    lock = _acquire_instance_lock(config)
    try:
        if args.flatten_testnet:
            result = run_flatten(config, args)
            return 0 if result.get("flat") else 1
        spot, futures = build_clients(config)
        prepare_futures_account(config, futures)
        data_store = build_data_store(config, futures)
        state = load_state(Path(config.state_path))
        engine = HFLiveEngine(
            config,
            spot,
            futures,
            state,
            data_store=data_store,
            force_refresh_selection=args.refresh_selection,
        )
        LOGGER.info(
            "Configured HF combined strategy | exchange=%s mode=%s carry=%.2f/event=%.2f "
            "state=%s journal=%s",
            config.exchange,
            config.mode,
            config.carry_weight,
            config.event_weight,
            config.state_path,
            config.journal_path,
        )
        if args.once:
            status = engine.run_once()
            LOGGER.info("One-cycle status: %s", status)
            return 0 if status.startswith(("processed", "no_new_bar")) else 1
        engine.run_forever()
        return 0
    finally:
        _release_instance_lock(lock)


if __name__ == "__main__":
    raise SystemExit(main())
