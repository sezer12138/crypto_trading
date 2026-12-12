"""Command-line entry point for the live Momentum bot."""

import argparse
import json
import logging
import os
from pathlib import Path
import sys

from live.config import LiveConfig, load_config
from live.engine import LiveMomentumEngine
from live.exchange.base import round_step_down
from live.exchange.binance import BinanceClient
from live.exchange.okx import OKXClient
from live.exchange.paper import PaperExchange
from live.models import OrderRequest
from live.state import EngineState, load_state, save_state

LOGGER = logging.getLogger("live.cli")


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Missing required environment variable: {name}")
    return value


def build_exchange(config: LiveConfig):
    """Create the exchange adapter for the selected mode."""
    if config.mode == "paper":
        public = BinanceClient()
        paper_symbol = f"{config.base_currency}{config.quote_currency}"
        instrument = public.get_instrument(paper_symbol)
        return PaperExchange(
            public=public,
            base_currency=config.base_currency,
            quote_currency=config.quote_currency,
            quote_free=config.initial_capital,
            commission_rate=config.paper.commission_rate,
            slippage=config.paper.slippage,
            instrument=instrument,
        )

    if config.exchange == "binance":
        return BinanceClient(
            api_key=_require_env("BINANCE_API_KEY"),
            api_secret=_require_env("BINANCE_API_SECRET"),
            testnet=config.mode == "testnet",
        )
    if config.exchange == "okx":
        return OKXClient(
            api_key=_require_env("OKX_API_KEY"),
            api_secret=_require_env("OKX_API_SECRET"),
            passphrase=_require_env("OKX_API_PASSPHRASE"),
            demo=config.mode == "testnet",
        )
    raise SystemExit(f"Unsupported exchange: {config.exchange}")


def run_check(config: LiveConfig, exchange) -> None:
    """Print a read-only readiness report without touching state or orders."""
    balances = exchange.get_balances()
    instrument = exchange.get_instrument(config.symbol)
    candles = exchange.fetch_closed_candles(config.symbol, config.interval, 5)
    if candles.empty:
        raise RuntimeError("No closed candles returned")
    last = candles.index[-1]
    close = float(candles["close"].iloc[-1])
    quote = balances.get(config.quote_currency)
    base = balances.get(config.base_currency)
    print(f"exchange={config.exchange} mode={config.mode} symbol={config.symbol}")
    print(
        f"balances: {config.quote_currency}="
        f"{quote.free if quote else 0.0:.8f} "
        f"{config.base_currency}={base.free if base else 0.0:.8f}"
    )
    print(
        f"filters: step={instrument.step_size} min_qty={instrument.min_qty} "
        f"min_notional={instrument.min_notional}"
    )
    print(f"last closed candle: {last} close={close}")


def flatten_testnet(config: LiveConfig, exchange) -> None:
    """Market-sell the entire base balance on testnet only."""
    if config.mode != "testnet":
        raise SystemExit("--flatten-testnet is only allowed in testnet mode")
    balances = exchange.get_balances()
    base = balances.get(config.base_currency)
    instrument = exchange.get_instrument(config.symbol)
    quantity = round_step_down(base.free if base else 0.0, instrument.step_size)
    print(
        f"testnet flatten: {config.symbol} base="
        f"{base.free if base else 0.0:.8f} sellable={quantity:.8f}"
    )
    if quantity <= 0:
        print("No base balance to sell.")
        return
    result = exchange.place_market_order(
        OrderRequest(
            symbol=config.symbol,
            side="SELL",
            quantity=quantity,
            client_order_id="manual-flatten",
        )
    )
    print(
        f"order={result.order_id} status={result.status} "
        f"executed={result.executed_qty:.8f} avg_price={result.avg_price:.8f}"
    )


def run_account(config: LiveConfig, exchange) -> None:
    """Print balances, open orders, and recent fills without trading."""
    balances = exchange.get_balances()
    quote = balances.get(config.quote_currency)
    base = balances.get(config.base_currency)
    print(f"exchange={config.exchange} mode={config.mode} symbol={config.symbol}")
    print(
        f"balances: {config.quote_currency}="
        f"{quote.free if quote else 0.0:.8f} "
        f"{config.base_currency}={base.free if base else 0.0:.8f}"
    )
    open_orders = exchange.get_open_orders(config.symbol)
    print(f"open_orders: {len(open_orders)}")
    for order in open_orders:
        print(json.dumps(order, default=str, ensure_ascii=False))
    trades = exchange.get_recent_trades(config.symbol, limit=20)
    print(f"recent_fills: {len(trades)}")
    for trade in trades:
        print(json.dumps(trade, default=str, ensure_ascii=False))


def prepare_state(config: LiveConfig, exchange) -> EngineState:
    """Load state and reconcile the first live balances."""
    fresh = not Path(config.state_path).exists()
    state = load_state(Path(config.state_path), config.initial_capital)
    balances = exchange.get_balances()
    quote = balances.get(config.quote_currency)
    base = balances.get(config.base_currency)
    state.quote_free = quote.free if quote else 0.0
    state.base_free = base.free if base else 0.0
    if state.base_free > 0 and state.avg_entry <= 0 and config.mode != "paper":
        state.halted = True
        state.halt_reason = "unknown_entry_price"
    if fresh:
        state.peak_equity = state.quote_free
        state.day_start_equity = state.quote_free
    if state.peak_equity <= 0:
        state.peak_equity = state.quote_free + state.base_free
    if state.day_start_equity <= 0:
        state.day_start_equity = state.peak_equity
    if state.halted:
        save_state(Path(config.state_path), state)
    return state


def parse_arguments(argv=None):
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/live.yaml"))
    parser.add_argument("--exchange", choices=["binance", "okx"])
    parser.add_argument("--mode", choices=["paper", "testnet", "live"])
    parser.add_argument("--once", action="store_true", help="Run one cycle and exit")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only connectivity check: balances, instrument filters, latest candle",
    )
    parser.add_argument(
        "--account",
        action="store_true",
        help="Read-only account view: balances, open orders, recent fills",
    )
    parser.add_argument(
        "--flatten-testnet",
        action="store_true",
        help="Testnet only: market-sell the entire base balance (does not touch state)",
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required together with LIVE_TRADING_ENABLED=1 to place real orders",
    )
    parser.add_argument(
        "--fast-test",
        action="store_true",
        help="Plumbing test only: short lookbacks and relaxed thresholds; testnet/paper only",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    """Validate configuration, build clients, and run the engine."""
    args = parse_arguments(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    try:
        config = load_config(
            args.config, exchange=args.exchange, mode=args.mode, fast_test=args.fast_test
        )
    except ValueError as exc:
        raise SystemExit(f"Invalid configuration: {exc}")
    if config.mode == "live" and not (args.check or args.account):
        if not args.confirm_live or os.environ.get("LIVE_TRADING_ENABLED") != "1":
            raise SystemExit(
                "Live trading is gated. Set LIVE_TRADING_ENABLED=1 and pass --confirm-live."
            )
    Path("logs").mkdir(parents=True, exist_ok=True)
    Path("data/live").mkdir(parents=True, exist_ok=True)

    exchange = build_exchange(config)
    if args.flatten_testnet:
        flatten_testnet(config, exchange)
        return
    if args.check:
        run_check(config, exchange)
        return
    if args.account:
        run_account(config, exchange)
        return
    state = prepare_state(config, exchange)
    engine = LiveMomentumEngine(config, exchange, state)
    LOGGER.info(
        "Configured %s %s | coin=%s symbol=%s | state=%s",
        config.exchange,
        config.mode,
        config.coin,
        config.symbol,
        config.state_path,
    )
    if args.once:
        status = engine.run_once()
        LOGGER.info("One-cycle status: %s", status)
        return
    engine.run_forever()


if __name__ == "__main__":
    main()
