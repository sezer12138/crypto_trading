#!/usr/bin/env python3
"""
Main Backtest Runner - Runs full historical backtests and strategy comparisons

Usage:
    # Default: backtest BTC with multi-factor strategy
    python run_backtest.py

    # Backtest ETH with MA cross strategy
    python run_backtest.py --coin eth --strategy ma_cross

    # Backtest all coins
    python run_backtest.py --coin all

    # Compare all strategy performance for one coin or all coins
    python run_backtest.py --coin btc --compare
    python run_backtest.py --coin all --compare

    # Backtest 2 years with 1h interval
    python run_backtest.py --interval 1h --days 730 --capital 50000

Options:
    --coin          Coin symbol (btc, eth, sol, all) [default: btc]
    --strategy      Trading strategy [default: multi_factor]
    --days          Number of days to backtest [default: 730 (2 years)]
    --interval      K-line interval [default: 1h]
    --capital       Initial capital [default: 10000]
    --compare       Compare all strategies
    --no-viz        Skip visualization charts
    --enable-drawdown-breaker
                    Enable forced liquidation at the maximum drawdown threshold
    --enable-loss-cooldown
                    Enable pausing new entries after consecutive losing trades
    --plain-momentum
                    Disable the default Momentum trend-filter and volatility-target overlays
    --no-benchmarks
                    Skip the QQQ/SPY/Dow Jones benchmark table in HTML reports
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from historical_data import HistoricalDataFetcher
from strategies import TradingStrategy, get_strategy
from strategies.momentum_profiles import build_momentum_strategy
from strategies.parameter_profiles import get_strategy_profile
from backtest import BacktestEngine, BacktestResult
from benchmarks import load_benchmark_references
from visualization import Visualizer
from visualization.html_report import HTMLReportGenerator

# Ensure log directory exists
Path("logs").mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/backtest.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def create_strategy(
    strategy_name: str,
    coin: str,
    interval: str,
    df: pd.DataFrame,
    parameters: Optional[dict] = None,
    capital: float = 10000.0,
    momentum_overlays: bool = True,
) -> TradingStrategy:
    """Create a strategy with runtime parameters derived from its backtest context."""
    resolved_parameters = {
        **get_strategy_profile(strategy_name, coin, interval),
        **(parameters or {}),
    }
    if resolved_parameters and strategy_name != "momentum":
        if strategy_name in {"grid", "martingale"}:
            from optimization.strategy_search import build_strategy

            return build_strategy(strategy_name, resolved_parameters, df, capital)
        return get_strategy(strategy_name, **resolved_parameters)
    if strategy_name == "grid":
        lookback_bars = min(100, len(df))
        lower_price = df["low"].iloc[:lookback_bars].min()
        upper_price = df["high"].iloc[:lookback_bars].max()
        margin = (upper_price - lower_price) * 0.1
        return get_strategy(
            strategy_name,
            lower_price=lower_price - margin,
            upper_price=upper_price + margin,
            warmup_bars=lookback_bars,
        )
    if strategy_name == "martingale":
        return get_strategy(strategy_name, base_amount=0.001, multiplier=2.0, max_steps=5)
    if strategy_name == "momentum":
        return build_momentum_strategy(
            coin,
            interval,
            use_overlays=momentum_overlays,
        )
    return get_strategy(strategy_name)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Crypto Trading Strategy Backtest",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Backtest BTC with multi-factor strategy (default)
    python run_backtest.py

    # Backtest ETH with MA cross strategy
    python run_backtest.py --coin eth --strategy ma_cross

    # Backtest all coins
    python run_backtest.py --coin all

    # Compare all strategies
    python run_backtest.py --coin btc --compare

    # Backtest 2 years with 1h interval
    python run_backtest.py --interval 1h --days 730
        """,
    )

    parser.add_argument(
        "--coin",
        type=str,
        default="btc",
        help="Coin symbol (btc, eth, sol, all) - default: btc",
    )

    parser.add_argument(
        "--strategy",
        type=str,
        default="multi_factor",
        choices=[
            "ma_cross",
            "rsi",
            "bollinger",
            "multi_factor",
            "mean_reversion",
            "macd",
            "breakout",
            "vwap",
            "momentum",
            "atr_stop",
            "stochastic",
            "grid",
            "martingale",
        ],
        help="Trading strategy - default: multi_factor",
    )

    parser.add_argument(
        "--days",
        type=int,
        default=730,
        help="Number of days to backtest - default: 730 (2 years)",
    )

    parser.add_argument(
        "--interval",
        type=str,
        default="1h",
        choices=["1m", "5m", "15m", "1h", "4h", "1d"],
        help="K-line interval - default: 1h",
    )

    parser.add_argument(
        "--capital",
        type=float,
        default=10000.0,
        help="Initial capital - default: $10,000",
    )

    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare all strategies for one coin, or for BTC/ETH/SOL when --coin all",
    )

    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Skip visualization charts",
    )

    parser.add_argument(
        "--enable-drawdown-breaker",
        action="store_true",
        help="Enable forced liquidation and trading halt at the maximum drawdown threshold "
        "(disabled by default)",
    )

    parser.add_argument(
        "--enable-loss-cooldown",
        action="store_true",
        help="Enable pausing new entries after consecutive losing trades (disabled by default)",
    )

    # Accepted for backward compatibility; risk controls are already disabled by default.
    parser.add_argument("--disable-drawdown-breaker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--disable-loss-cooldown", action="store_true", help=argparse.SUPPRESS)

    parser.add_argument(
        "--source",
        type=str,
        default=None,
        choices=["binance", "okx"],
        help="Data source for historical data (default: binance, use okx if Binance is blocked in your region)",
    )

    parser.add_argument(
        "--strategy-profiles",
        help="Opt-in validated strategy profiles JSON; requires matching coin, interval, capital and risk settings",
    )

    parser.add_argument(
        "--plain-momentum",
        action="store_true",
        help="Disable the default Momentum trend-filter and volatility-target overlays",
    )

    parser.add_argument(
        "--no-benchmarks",
        action="store_true",
        help="Skip the QQQ/SPY/Dow Jones benchmark table in HTML reports",
    )

    parser.add_argument(
        "--stop-loss-pct",
        type=float,
        default=0.05,
        help="Per-trade stop-loss fraction (default: 0.05)",
    )
    parser.add_argument(
        "--min-holding-bars",
        type=int,
        default=5,
        help="Minimum bars before a normal exit (default: 5)",
    )
    parser.add_argument(
        "--max-trades-per-day",
        type=int,
        default=6,
        help="Daily trade cap (default: 6); raise it for 1m plumbing tests",
    )

    return parser.parse_args()


def run_single_backtest(
    coin: str,
    strategy_name: str,
    days: int,
    interval: str,
    capital: float,
    fetcher: HistoricalDataFetcher,
    generate_html: bool = True,
    drawdown_breaker_enabled: bool = False,
    loss_cooldown_enabled: bool = False,
    strategy_profiles: Optional[str] = None,
    momentum_overlays: bool = True,
    include_benchmarks: bool = True,
    stop_loss_pct: float = 0.05,
    min_holding_bars: int = 5,
    max_trades_per_day: int = 6,
) -> Tuple[Optional[BacktestResult], Optional[pd.DataFrame]]:
    """
    Run a single backtest

    Args:
        coin: Coin symbol
        strategy_name: Strategy name
        days: Number of days
        interval: K-line interval
        capital: Initial capital
        fetcher: Data fetcher instance
        generate_html: Whether to generate HTML report
        drawdown_breaker_enabled: Whether to force liquidation and halt trading at max drawdown
        loss_cooldown_enabled: Whether to pause entries after consecutive losing trades

    Returns:
        (BacktestResult, DataFrame) tuple, or (None, None) on failure
    """
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Starting backtest | Coin: {coin.upper()} | Strategy: {strategy_name}")
    logger.info(f"{'=' * 60}")

    # 1. Fetch historical data
    data_file = f"data/historical/{coin}_{interval}_{days}d.csv"

    try:
        df = pd.read_csv(data_file, index_col="timestamp", parse_dates=True)
        logger.info(f"Loaded data from file: {len(df)} records")
    except FileNotFoundError:
        logger.info("Downloading historical data...")
        df = fetcher.fetch_historical_data(coin, interval, days, data_file)

    if df.empty:
        logger.error(f"Failed to fetch {coin} data")
        return None, None

    # 1.1 Validate data completeness
    interval_minutes = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}
    minutes = interval_minutes.get(interval, 60)
    expected_records = int((days * 24 * 60) / minutes)
    actual_records = len(df)
    data_ratio = actual_records / expected_records

    logger.info(f"Data completeness: {actual_records}/{expected_records} ({data_ratio*100:.1f}%)")

    if data_ratio < 0.5:
        logger.error(f"Data severely incomplete (only {data_ratio*100:.1f}%), stopping backtest")
        logger.error("   Suggestion: check network connection or try again later")
        return None, None
    elif data_ratio < 0.8:
        logger.warning(
            f"Data incomplete ({data_ratio*100:.1f}%), backtest results may be inaccurate"
        )
        logger.warning("   Suggestion: re-run to fetch complete data")

    # 1.2 Warn about sub-hourly intervals
    if interval_minutes.get(interval, 60) < 60:
        logger.warning(
            f"Warning: Sub-hourly interval '{interval}' may produce excessive trades "
            f"and high transaction costs. Consider using 1h or longer intervals for "
            f"more reliable results."
        )

    # 2. Create strategy
    parameters = {}
    if strategy_profiles is not None:
        from optimization.strategy_profiles import read_profile
        from optimization.strategy_search import SearchConfig

        parameters = read_profile(
            Path(strategy_profiles),
            strategy_name,
            SearchConfig(
                initial_capital=capital,
                coin=coin.lower(),
                interval=interval,
                drawdown_breaker_enabled=drawdown_breaker_enabled,
                loss_cooldown_enabled=loss_cooldown_enabled,
            ),
        )
    strategy = create_strategy(
        strategy_name,
        coin,
        interval,
        df,
        parameters=parameters,
        capital=capital,
        momentum_overlays=momentum_overlays,
    )

    # 3. Run backtest
    engine = BacktestEngine(
        initial_capital=capital,
        stop_loss_pct=stop_loss_pct,
        min_holding_bars=min_holding_bars,
        max_trades_per_day=max_trades_per_day,
        drawdown_breaker_enabled=drawdown_breaker_enabled,
        loss_cooldown_enabled=loss_cooldown_enabled,
    )
    result = engine.run_backtest(df, strategy, coin=coin.upper())

    # 4. Save logs
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"logs/backtest_{coin}_{strategy_name}_{days}d_{interval}_{timestamp}.json"
    result.save_logs(log_file)

    # 5. Print results
    logger.info(f"\nBacktest results:")
    logger.info(f"   Strategy: {strategy_name}")
    logger.info(f"   Total return: {result.metrics.get('total_return_pct', 0):.2f}%")
    logger.info(f"   Annual return: {result.metrics.get('annual_return_pct', 0):.2f}%")
    logger.info(f"   Sharpe ratio: {result.metrics.get('sharpe_ratio', 0):.2f}")
    logger.info(f"   Max drawdown: {result.metrics.get('max_drawdown_pct', 0):.2f}%")
    logger.info(f"   Win rate: {result.metrics.get('win_rate_pct', 0):.2f}%")
    logger.info(f"   Total trades: {result.metrics.get('total_trades', 0)}")

    # 6. Generate HTML report
    if generate_html:
        try:
            html_generator = HTMLReportGenerator()
            html_file = f"results/{strategy_name}_{coin}_{days}d_{interval}_{timestamp}.html"
            benchmarks = (
                load_benchmark_references(df.index[0], df.index[-1]) if include_benchmarks else []
            )
            html_generator.generate_single_report(
                result=result,
                df=df,
                strategy_name=strategy_name,
                coin=coin,
                days=days,
                interval=interval,
                capital=capital,
                output_path=html_file,
                benchmarks=benchmarks,
            )
        except Exception as e:
            logger.warning(f"HTML report generation failed: {e}")

    return result, df


def compare_strategies(
    coin: str,
    days: int,
    interval: str,
    capital: float,
    save_report: bool = True,
    data_source: str = None,
    drawdown_breaker_enabled: bool = False,
    loss_cooldown_enabled: bool = False,
    strategy_profiles: Optional[str] = None,
    momentum_overlays: bool = True,
    include_benchmarks: bool = True,
    stop_loss_pct: float = 0.05,
    min_holding_bars: int = 5,
    max_trades_per_day: int = 6,
) -> Dict[str, BacktestResult]:
    """
    Compare performance of multiple strategies

    Runs backtests for all strategies and generates a comparison report.

    Args:
        coin: Coin symbol
        days: Number of days
        interval: K-line interval
        capital: Initial capital
        save_report: Whether to save visualization report
        data_source: Data source ("binance" or "okx")
        drawdown_breaker_enabled: Whether to force liquidation and halt trading at max drawdown
        loss_cooldown_enabled: Whether to pause entries after consecutive losing trades

    Returns:
        Dict mapping strategy name to BacktestResult
    """
    strategies = [
        "ma_cross",
        "rsi",
        "bollinger",
        "multi_factor",
        "mean_reversion",
        "macd",
        "breakout",
        "vwap",
        "momentum",
        "atr_stop",
        "stochastic",
        "grid",
        "martingale",
    ]

    results: Dict[str, BacktestResult] = {}
    data_frames: Dict[str, pd.DataFrame] = {}

    fetcher = HistoricalDataFetcher(data_source=data_source)

    logger.info(f"\n{'=' * 60}")
    logger.info(
        f"Strategy comparison | Coin: {coin.upper()} | Days: {days}d | Interval: {interval}"
    )
    logger.info(f"{'=' * 60}")

    interval_minutes = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}
    if interval_minutes.get(interval, 60) < 60:
        logger.warning(
            f"Warning: Using sub-hourly interval '{interval}'. This may produce excessive "
            f"trades and high transaction costs. Consider using 1h or longer intervals."
        )

    # Run backtest for each strategy
    for strategy_name in strategies:
        result, df = run_single_backtest(
            coin,
            strategy_name,
            days,
            interval,
            capital,
            fetcher,
            drawdown_breaker_enabled=drawdown_breaker_enabled,
            loss_cooldown_enabled=loss_cooldown_enabled,
            strategy_profiles=strategy_profiles,
            momentum_overlays=momentum_overlays,
            include_benchmarks=include_benchmarks,
            stop_loss_pct=stop_loss_pct,
            min_holding_bars=min_holding_bars,
            max_trades_per_day=max_trades_per_day,
        )

        if result:
            results[strategy_name] = result
            data_frames[strategy_name] = df

    if not results:
        logger.error("No successful strategy runs")
        return {}

    # Print comparison table
    print_comparison_table(results)

    # Generate visualization report
    if save_report and results:
        viz = Visualizer()
        chart_paths = viz.create_comparison_report(results, coin, "results", days, interval)

        # Generate HTML comparison report
        try:
            html_generator = HTMLReportGenerator()
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            html_file = f"results/comparison_{coin}_{days}d_{interval}_{timestamp}.html"

            # Map chart paths to format needed by HTML generator
            charts_base64 = {}
            if chart_paths:
                for path in chart_paths:
                    if "metrics" in path:
                        charts_base64["metrics"] = path
                    elif "ranking" in path:
                        charts_base64["ranking"] = path
                    elif "equity" in path:
                        charts_base64["equity"] = path
                    elif "trade_details" in path:
                        charts_base64["trade_details"] = path

            benchmarks = []
            if include_benchmarks and data_frames:
                first_df = next(iter(data_frames.values()))
                benchmarks = load_benchmark_references(first_df.index[0], first_df.index[-1])
            html_generator.generate_comparison_report(
                results=results,
                coin=coin,
                days=days,
                interval=interval,
                capital=capital,
                output_path=html_file,
                chart_paths=charts_base64 if chart_paths else None,
                benchmarks=benchmarks,
            )
        except Exception as e:
            logger.warning(f"HTML comparison report generation failed: {e}")

    return results


def print_comparison_table(results: Dict[str, BacktestResult]) -> None:
    """
    Print strategy comparison table

    Args:
        results: Strategy results dictionary
    """
    logger.info(f"\n{'=' * 60}")
    logger.info("Strategy comparison results")
    logger.info(f"{'=' * 60}")

    # Table header
    header = (
        f"{'Strategy':<15} {'Return%':<12} {'CAGR%':<12} "
        f"{'Sharpe':<10} {'MaxDD%':<10} {'Win%':<10} {'Trades':<10}"
    )
    print(f"\n{header}")
    print("-" * 85)

    # Sort by Sharpe ratio
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1].metrics.get("sharpe_ratio", 0),
        reverse=True,
    )

    for name, result in sorted_results:
        m = result.metrics
        print(
            f"{name:<15} "
            f"{m.get('total_return_pct', 0):>10.2f}% "
            f"{m.get('annual_return_pct', 0):>10.2f}% "
            f"{m.get('sharpe_ratio', 0):>8.2f}  "
            f"{m.get('max_drawdown_pct', 0):>8.2f}% "
            f"{m.get('win_rate_pct', 0):>8.2f}% "
            f"{m.get('total_trades', 0):>8}"
        )

    # Highlight best strategy
    if sorted_results:
        best_strategy, best_result = sorted_results[0]
        logger.info(f"\nBest strategy: {best_strategy}")
        logger.info(f"   Sharpe ratio: {best_result.metrics.get('sharpe_ratio', 0):.2f}")
        logger.info(f"   Total return: {best_result.metrics.get('total_return_pct', 0):.2f}%")


def main() -> None:
    """Main entry point"""
    args = parse_arguments()
    drawdown_breaker_enabled = args.enable_drawdown_breaker
    loss_cooldown_enabled = args.enable_loss_cooldown
    momentum_overlays = not args.plain_momentum
    include_benchmarks = not args.no_benchmarks

    # Ensure directories exist
    Path("data/historical").mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(parents=True, exist_ok=True)

    if args.compare:
        # Strategy comparison mode: one coin by default, or all three with --coin all.
        coins = ["btc", "eth", "sol"] if args.coin == "all" else [args.coin]
        for coin in coins:
            logger.info(f"Comparing strategies for {coin.upper()}")
            compare_strategies(
                coin,
                args.days,
                args.interval,
                args.capital,
                data_source=args.source,
                drawdown_breaker_enabled=drawdown_breaker_enabled,
                loss_cooldown_enabled=loss_cooldown_enabled,
                strategy_profiles=args.strategy_profiles,
                momentum_overlays=momentum_overlays,
                include_benchmarks=include_benchmarks,
            )

    elif args.coin == "all":
        # Backtest all coins
        coins = ["btc", "eth", "sol"]
        fetcher = HistoricalDataFetcher(data_source=args.source)

        for coin in coins:
            result, df = run_single_backtest(
                coin,
                args.strategy,
                args.days,
                args.interval,
                args.capital,
                fetcher,
                drawdown_breaker_enabled=drawdown_breaker_enabled,
                loss_cooldown_enabled=loss_cooldown_enabled,
                strategy_profiles=args.strategy_profiles,
                momentum_overlays=momentum_overlays,
                include_benchmarks=include_benchmarks,
                stop_loss_pct=args.stop_loss_pct,
                min_holding_bars=args.min_holding_bars,
                max_trades_per_day=args.max_trades_per_day,
            )

            if result and not args.no_viz:
                viz = Visualizer()
                viz.create_full_report(
                    result, df, args.strategy, coin, "results", args.days, args.interval
                )
    else:
        # Single backtest mode
        fetcher = HistoricalDataFetcher(data_source=args.source)
        result, df = run_single_backtest(
            args.coin,
            args.strategy,
            args.days,
            args.interval,
            args.capital,
            fetcher,
            drawdown_breaker_enabled=drawdown_breaker_enabled,
            loss_cooldown_enabled=loss_cooldown_enabled,
            strategy_profiles=args.strategy_profiles,
            momentum_overlays=momentum_overlays,
            include_benchmarks=include_benchmarks,
            stop_loss_pct=args.stop_loss_pct,
            min_holding_bars=args.min_holding_bars,
            max_trades_per_day=args.max_trades_per_day,
        )

        if result and not args.no_viz:
            viz = Visualizer()
            viz.create_full_report(
                result, df, args.strategy, args.coin, "results", args.days, args.interval
            )

    logger.info("\nBacktest complete!")
    logger.info("Results saved in: results/")
    logger.info("Logs saved in: logs/")


if __name__ == "__main__":
    main()
