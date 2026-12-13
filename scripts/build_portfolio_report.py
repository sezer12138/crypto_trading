#!/usr/bin/env python3
"""Build a core+satellite portfolio report with trades and per-coin price curves."""

import argparse
import base64
import io
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backtest import BacktestEngine
from perp.attribution import extract_trades
from perp.data import fetch_universe
from perp.momentum import PerpBacktestConfig, run_perp_momentum_backtest
from perp.universe import build_dynamic_universe, expand_universe_mask
from strategies.momentum_profiles import build_momentum_strategy

LOGGER = logging.getLogger("portfolio.report")
CANDIDATES = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "DOTUSDT",
    "LTCUSDT",
    "TRXUSDT",
    "BCHUSDT",
    "ETCUSDT",
    "XLMUSDT",
    "ATOMUSDT",
    "FILUSDT",
    "NEARUSDT",
    "UNIUSDT",
    "AAVEUSDT",
]
SYMBOLS = CANDIDATES
THRESHOLDS = [0.02, 0.035, 0.055]
N_VALUES = [1, 2, 3]
CORE_WEIGHT = 0.40
SATELLITE_WEIGHT = 0.60


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-data", default="data/historical/btc_1h_3650d.csv")
    parser.add_argument("--interval", default="4h")
    parser.add_argument("--days", type=int, default=3650)
    parser.add_argument("--output-prefix", default="results/portfolio_dynamic")
    parser.add_argument("--years", type=float, default=0.0, help="Optional trailing window")
    parser.add_argument("--start", default="")
    parser.add_argument("--end", default="")
    parser.add_argument("--fixed-universe", action="store_true")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--entry-rank", type=int, default=8)
    parser.add_argument("--exit-rank", type=int, default=12)
    parser.add_argument("--min-hold-months", type=int, default=2)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def perf(returns: pd.Series, initial_capital: float = 10_000.0) -> dict:
    returns = returns.dropna()
    equity = (1.0 + returns).cumprod()
    years = len(returns) / 365.0
    total = float(equity.iloc[-1] - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    vol = float(returns.std() * math.sqrt(365.0))
    sharpe = float(returns.mean() / returns.std() * math.sqrt(365.0)) if returns.std() > 0 else 0.0
    drawdown = float((equity / equity.cummax() - 1.0).min())
    return {
        "total_return_pct": total * 100.0,
        "annual_return_pct": cagr * 100.0,
        "annual_vol_pct": vol * 100.0,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": drawdown * 100.0,
        "calmar_ratio": cagr / abs(drawdown) if drawdown < 0 else 0.0,
        "final_equity": initial_capital * (1.0 + total),
        "days": len(returns),
    }


def core_backtest(path: str):
    frame = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")
    engine = BacktestEngine(
        initial_capital=10_000.0,
        drawdown_breaker_enabled=False,
        loss_cooldown_enabled=False,
    )
    result = engine.run_backtest(frame, build_momentum_strategy("btc", "1h"), coin="BTC")
    daily_equity = result.equity_curve.resample("1D").last()
    daily_returns = daily_equity.pct_change().dropna()
    return result, daily_equity, daily_returns


def daily_from_result(result):
    returns = (1.0 + result.returns.fillna(0.0)).resample("1D").prod() - 1.0
    weights = result.weights.resample("1D").last().fillna(0.0)
    pnl = result.pnl_by_asset.resample("1D").sum().fillna(0.0)
    return returns, weights, pnl


def ensemble(results):
    returns = pd.concat([daily_from_result(r)[0] for r in results], axis=1).mean(axis=1)
    weights = pd.concat([daily_from_result(r)[1] for r in results], axis=1)
    weights = weights.T.groupby(level=0).mean().T
    pnl = pd.concat([daily_from_result(r)[2] for r in results], axis=1)
    pnl = pnl.T.groupby(level=0).mean().T
    return returns, weights, pnl


def run_satellite(interval: str, prices, funding, universe_mask=None):
    if len(prices) < len(SYMBOLS):
        LOGGER.warning("Only %d/%d symbols loaded for %s", len(prices), len(SYMBOLS), interval)
    params = {
        "4h": dict(roc_period=4, momentum_period=3, trend_window=375, vol_lookback=180),
        "1h": dict(roc_period=16, momentum_period=12, trend_window=1500, vol_lookback=720),
    }[interval]
    results = []
    for threshold in THRESHOLDS:
        for n_side in N_VALUES:
            config = PerpBacktestConfig(
                fee_rate=0.0005,
                slippage=0.0002,
                gross_leverage=1.0,
                portfolio_target_vol=0.20,
                threshold=threshold,
                mode="xs",
                n_long=n_side,
                n_short=n_side,
                rebalance_every=6,
                **params,
            )
            results.append(
                run_perp_momentum_backtest(prices, funding, config, universe_mask=universe_mask)
            )
    ens_returns, ens_weights, ens_pnl = ensemble(results)
    return ens_returns, ens_weights, ens_pnl, prices


def core_round_trips(trades) -> pd.DataFrame:
    records = []
    open_trade = None
    for trade in trades:
        if trade.action == "buy":
            open_trade = trade
        elif trade.action == "sell" and open_trade is not None:
            pnl = (trade.price - open_trade.price) * open_trade.quantity
            pnl -= open_trade.commission + trade.commission
            records.append(
                {
                    "sleeve": "core",
                    "symbol": "BTC",
                    "direction": "long",
                    "entry": open_trade.timestamp,
                    "exit": trade.timestamp,
                    "bars": int((trade.timestamp - open_trade.timestamp).total_seconds() / 3600),
                    "holding_hours": (trade.timestamp - open_trade.timestamp).total_seconds()
                    / 3600,
                    "entry_price": open_trade.price,
                    "exit_price": trade.price,
                    "pnl_usdt": pnl,
                    "return_pct": pnl / (open_trade.price * open_trade.quantity) * 100.0,
                }
            )
            open_trade = None
    return pd.DataFrame(records)


def build_price_charts(
    prefix: Path,
    trades: pd.DataFrame,
    daily_close: pd.DataFrame,
    sat_weights: pd.DataFrame,
    end: pd.Timestamp,
    window_days: int = 90,
) -> list[tuple[str, Path]]:
    """Render one clear price chart per coin with position shading and recent arrows."""
    paths = []
    window_start = end - pd.Timedelta(days=window_days)
    for symbol in daily_close.columns:
        close = daily_close[symbol].dropna()
        if close.empty:
            continue
        fig, ax = plt.subplots(figsize=(13, 4.6))
        ax.plot(close.index, close.values, color="#222222", linewidth=0.9, label="Close")

        position = sat_weights[symbol].reindex(close.index).ffill().fillna(0.0)
        ymin, ymax = float(close.min()), float(close.max())
        padding = (ymax - ymin) * 0.04 or ymax * 0.01
        ax.fill_between(
            close.index,
            ymin - padding,
            ymax + padding,
            where=position > 0,
            color="#2ca02c",
            alpha=0.08,
            label="Satellite long",
        )
        ax.fill_between(
            close.index,
            ymin - padding,
            ymax + padding,
            where=position < 0,
            color="#d62728",
            alpha=0.08,
            label="Satellite short",
        )

        recent = trades[
            (trades["symbol"] == symbol)
            & (pd.to_datetime(trades["entry"], utc=True) >= window_start)
        ]
        for _, trade in recent.iterrows():
            entry_ts = pd.Timestamp(trade["entry"])
            exit_ts = pd.Timestamp(trade["exit"])
            entry_price = trade["entry_price"]
            exit_price = trade["exit_price"]
            if pd.isna(entry_price) or pd.isna(exit_price):
                continue
            if trade["sleeve"] == "core":
                entry_color, exit_color = "#08306b", "#ff7f0e"
            elif trade["direction"] == "long":
                entry_color, exit_color = "#2ca02c", "#d62728"
            else:
                entry_color, exit_color = "#9467bd", "#1f77b4"
            # Entry arrow points up to the entry price; exit arrow points down.
            ax.annotate(
                "",
                xy=(entry_ts, entry_price),
                xytext=(entry_ts, entry_price - padding),
                arrowprops=dict(arrowstyle="->", color=entry_color, lw=1.1, alpha=0.9),
            )
            ax.annotate(
                "",
                xy=(exit_ts, exit_price),
                xytext=(exit_ts, exit_price + padding),
                arrowprops=dict(arrowstyle="->", color=exit_color, lw=1.1, alpha=0.9),
            )

        from matplotlib.lines import Line2D

        legend = [
            Line2D(
                [0],
                [0],
                marker="^",
                color="w",
                markerfacecolor="#2ca02c",
                markersize=7,
                label="Long entry ↑",
            ),
            Line2D(
                [0],
                [0],
                marker="v",
                color="w",
                markerfacecolor="#d62728",
                markersize=7,
                label="Long exit ↓",
            ),
            Line2D(
                [0],
                [0],
                marker="v",
                color="w",
                markerfacecolor="#9467bd",
                markersize=7,
                label="Short entry ↓",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color="w",
                markerfacecolor="#1f77b4",
                markersize=7,
                label="Short exit ↑",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="w",
                markerfacecolor="#08306b",
                markersize=6,
                label="Core entry",
            ),
            Line2D(
                [0],
                [0],
                marker="X",
                color="w",
                markerfacecolor="#ff7f0e",
                markersize=7,
                label="Core exit",
            ),
        ]
        ax.legend(handles=legend, loc="upper left", fontsize=7, ncol=3, framealpha=0.85)
        ax.set_title(
            f"{symbol}: green/red background = satellite long/short; arrows = last {window_days} days"
        )
        ax.set_ylabel("Price")
        ax.grid(alpha=0.15)
        fig.tight_layout()
        path = prefix.with_name(f"{prefix.name}_prices_{symbol}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append((symbol, path))
    return paths


def activity_stats(trades: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Compute trade frequency, win rate, holding time, and per-sleeve/symbol stats."""
    if trades.empty:
        return {
            "summary": pd.DataFrame(),
            "by_sleeve": pd.DataFrame(),
            "by_symbol": pd.DataFrame(),
            "monthly": pd.Series(dtype=int),
        }
    frame = trades.copy()
    frame["entry"] = pd.to_datetime(frame["entry"], utc=True)
    frame = frame[(frame["entry"] >= start) & (frame["entry"] <= end)].copy()
    months = max((end - start).days / 30.44, 1.0)
    wins = frame[frame["pnl_usdt"] > 0]
    losses = frame[frame["pnl_usdt"] < 0]
    gross_win = float(wins["pnl_usdt"].sum())
    gross_loss = float(losses["pnl_usdt"].sum())
    sequence = np.sign(frame.sort_values("entry")["pnl_usdt"].to_numpy())
    max_win_streak = max_loss_streak = current_win = current_loss = 0
    for value in sequence:
        if value > 0:
            current_win += 1
            current_loss = 0
        elif value < 0:
            current_loss += 1
            current_win = 0
        else:
            current_win = current_loss = 0
        max_win_streak = max(max_win_streak, current_win)
        max_loss_streak = max(max_loss_streak, current_loss)

    def summarize(group):
        return {
            "trades": len(group),
            "trades_per_month": len(group) / months,
            "win_rate_pct": (group["pnl_usdt"] > 0).mean() * 100 if len(group) else 0.0,
            "avg_win_pct": (
                group.loc[group["pnl_usdt"] > 0, "return_pct"].mean() if len(group) else 0.0
            ),
            "avg_loss_pct": (
                group.loc[group["pnl_usdt"] < 0, "return_pct"].mean() if len(group) else 0.0
            ),
            "avg_hold_hours": group["holding_hours"].mean() if len(group) else 0.0,
            "median_hold_hours": group["holding_hours"].median() if len(group) else 0.0,
            "pnl_usdt": group["pnl_usdt"].sum(),
        }

    overall = summarize(frame)
    overall.update(
        {
            "profit_factor": gross_win / abs(gross_loss) if gross_loss < 0 else float("inf"),
            "trades_per_year": len(frame) / max(months / 12.0, 1e-9),
            "max_win_streak": max_win_streak,
            "max_loss_streak": max_loss_streak,
            "months": months,
        }
    )
    by_sleeve = pd.DataFrame(
        [{"sleeve": name, **summarize(group)} for name, group in frame.groupby("sleeve")]
    )
    by_symbol = pd.DataFrame(
        [{"symbol": name, **summarize(group)} for name, group in frame.groupby("symbol")]
    ).sort_values("trades", ascending=False)
    monthly = frame.set_index("entry").resample("ME").size()
    return {
        "summary": pd.DataFrame([overall]),
        "by_sleeve": by_sleeve,
        "by_symbol": by_symbol,
        "monthly": monthly,
    }


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    core_result, core_daily_equity, core_daily_returns = core_backtest(args.core_data)
    symbols = CANDIDATES[:10] if args.fixed_universe else CANDIDATES
    prices_4h, funding_4h = fetch_universe(symbols, "4h", args.days)
    prices_1h, funding_1h = fetch_universe(symbols, "1h", args.days)
    mask_4h = None
    mask_1h = None
    if not args.fixed_universe:
        monthly_mask = build_dynamic_universe(
            prices_4h,
            top_n=args.top_n,
            lookback_days=30,
            min_history_days=30,
            entry_rank=args.entry_rank,
            exit_rank=args.exit_rank,
            min_hold_months=args.min_hold_months,
        )
        mask_4h = expand_universe_mask(
            monthly_mask, pd.concat([frame["close"] for frame in prices_4h.values()], axis=1).index
        )
        mask_1h = expand_universe_mask(
            monthly_mask, pd.concat([frame["close"] for frame in prices_1h.values()], axis=1).index
        )
    (
        sat_4h_returns,
        sat_4h_weights,
        sat_4h_pnl,
        sat_4h_prices,
    ) = run_satellite("4h", prices_4h, funding_4h, mask_4h)
    (
        sat_1h_returns,
        sat_1h_weights,
        sat_1h_pnl,
        sat_1h_prices,
    ) = run_satellite("1h", prices_1h, funding_1h, mask_1h)

    sat_returns = 0.5 * sat_4h_returns + 0.5 * sat_1h_returns
    sat_weights = 0.5 * sat_4h_weights.reindex(sat_returns.index).fillna(
        0.0
    ) + 0.5 * sat_1h_weights.reindex(sat_returns.index).fillna(0.0)
    sat_pnl = 0.5 * sat_4h_pnl.reindex(sat_returns.index).fillna(0.0) + 0.5 * sat_1h_pnl.reindex(
        sat_returns.index
    ).fillna(0.0)

    universe_start = max(frame.index.min() for frame in sat_1h_prices.values())
    common_start = max(universe_start, sat_returns.dropna().index.min()).normalize()
    common_end = min(core_daily_returns.index.max(), sat_returns.index.max()).normalize()
    if args.years and args.years > 0:
        common_start = max(common_start, common_end - pd.DateOffset(years=int(args.years)))
    if args.start:
        common_start = max(common_start, pd.Timestamp(args.start, tz="UTC").normalize())
    if args.end:
        common_end = min(common_end, pd.Timestamp(args.end, tz="UTC").normalize())
    index = pd.date_range(common_start, common_end, freq="1D", tz="UTC")
    core = core_daily_returns.reindex(index).fillna(0.0)
    satellite = sat_returns.reindex(index).fillna(0.0)
    combined = CORE_WEIGHT * core + SATELLITE_WEIGHT * satellite

    core_full = perf(core_daily_returns)
    core_period = perf(core)
    satellite_period = perf(satellite)
    combined_period = perf(combined)

    core_trades = core_round_trips(core_result.trades)
    core_trades["entry_price"] = core_trades["entry_price"].astype(float)
    core_trades["exit_price"] = core_trades["exit_price"].astype(float)
    # Convert core trade PnL to its 40% portfolio contribution.
    core_trades["pnl_usdt"] *= CORE_WEIGHT

    dummy = SimpleNamespace(
        weights=sat_weights,
        pnl_by_asset=sat_pnl * SATELLITE_WEIGHT,
        config=SimpleNamespace(initial_capital=10_000.0),
    )
    sat_trades = extract_trades(dummy)
    if not sat_trades.empty:
        sat_trades["entry"] = pd.to_datetime(sat_trades["entry"], utc=True)
        sat_trades = sat_trades[sat_trades["entry"] >= index.min()].copy()
        sat_trades["sleeve"] = "satellite"
        sat_trades["holding_hours"] = sat_trades["bars"].astype(float) * 24.0
        sat_trades["entry_price"] = np.nan
        sat_trades["exit_price"] = np.nan
        sat_trades["entry"] = pd.to_datetime(sat_trades["entry"], utc=True)
        sat_trades["exit"] = pd.to_datetime(sat_trades["exit"], utc=True)
    trades = pd.concat(
        [
            core_trades[
                [
                    "sleeve",
                    "symbol",
                    "direction",
                    "entry",
                    "exit",
                    "bars",
                    "holding_hours",
                    "entry_price",
                    "exit_price",
                    "pnl_usdt",
                    "return_pct",
                ]
            ],
            (
                sat_trades[
                    [
                        "sleeve",
                        "symbol",
                        "direction",
                        "entry",
                        "exit",
                        "bars",
                        "holding_hours",
                        "entry_price",
                        "exit_price",
                        "pnl_usdt",
                        "return_pct",
                    ]
                ]
                if not sat_trades.empty
                else pd.DataFrame()
            ),
        ],
        ignore_index=True,
    ).sort_values("entry")
    trades = trades[
        (pd.to_datetime(trades["entry"], utc=True) >= index.min())
        & (pd.to_datetime(trades["entry"], utc=True) <= index.max())
    ].copy()

    daily_close = pd.concat(
        {symbol: frame["close"].resample("1D").last() for symbol, frame in sat_1h_prices.items()},
        axis=1,
    ).sort_index()
    daily_close = daily_close.reindex(index).ffill()
    if not sat_trades.empty:
        for i, row in sat_trades.iterrows():
            if row["entry"] in daily_close.index:
                sat_trades.at[i, "entry_price"] = daily_close.at[row["entry"], row["symbol"]]
            if row["exit"] in daily_close.index:
                sat_trades.at[i, "exit_price"] = daily_close.at[row["exit"], row["symbol"]]
    trades = pd.concat(
        [
            core_trades,
            (
                sat_trades[
                    [
                        "sleeve",
                        "symbol",
                        "direction",
                        "entry",
                        "exit",
                        "bars",
                        "holding_hours",
                        "entry_price",
                        "exit_price",
                        "pnl_usdt",
                        "return_pct",
                    ]
                ]
                if not sat_trades.empty
                else pd.DataFrame()
            ),
        ],
        ignore_index=True,
    ).sort_values("entry")
    trades = trades[
        (pd.to_datetime(trades["entry"], utc=True) >= index.min())
        & (pd.to_datetime(trades["entry"], utc=True) <= index.max())
    ].copy()
    activity = activity_stats(trades, index.min(), index.max())

    monthly_equity = (1.0 + combined).cumprod() * 10_000.0
    monthly = monthly_equity.resample("ME").last().pct_change()
    monthly.iloc[0] = monthly_equity.resample("ME").last().iloc[0] / 10_000.0 - 1.0
    monthly_pnl = monthly_equity.resample("ME").last().diff()
    monthly_pnl.iloc[0] = monthly_equity.resample("ME").last().iloc[0] - 10_000.0

    equity = (1.0 + combined).cumprod() * 10_000.0
    drawdown = equity / equity.cummax() - 1.0

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(equity.index, equity.values, color="#1f77b4", label="Combined")
    axes[0].set_title("Core + satellite portfolio equity")
    axes[0].set_ylabel("Equity (USDT)")
    axes[0].grid(alpha=0.2)
    axes[1].fill_between(drawdown.index, drawdown.values * 100, 0, color="#d62728", alpha=0.4)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    equity_png = prefix.with_name(prefix.name + "_equity.png")
    fig.savefig(equity_png, dpi=150)
    plt.close(fig)

    price_paths = build_price_charts(prefix, trades, daily_close, sat_weights, index.max())

    activity_monthly = activity["monthly"]
    if not activity_monthly.empty:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.bar(activity_monthly.index, activity_monthly.values, width=20, color="#1f77b4")
        ax.set_title("Trades per month")
        ax.set_ylabel("Trades")
        ax.grid(alpha=0.2, axis="y")
        fig.tight_layout()
        activity_png = prefix.with_name(prefix.name + "_activity.png")
        fig.savefig(activity_png, dpi=150)
        plt.close(fig)
    else:
        activity_png = None

    trades.to_csv(prefix.with_name(prefix.name + "_trades.csv"), index=False)
    monthly.to_frame("return").to_csv(prefix.with_name(prefix.name + "_monthly.csv"))
    equity.to_frame("equity").to_csv(prefix.with_name(prefix.name + "_equity.csv"))
    metrics = {
        "core_full": core_full,
        "core_combined_period": core_period,
        "satellite_combined_period": satellite_period,
        "combined": combined_period,
        "period": [str(index.min()), str(index.max())],
        "universe_start": str(universe_start),
        "core_data_period": [
            str(core_daily_returns.index.min()),
            str(core_daily_returns.index.max()),
        ],
        "core_weight": CORE_WEIGHT,
        "satellite_weight": SATELLITE_WEIGHT,
        "trades": int(len(trades)),
        "activity": activity["summary"].iloc[0].to_dict() if not activity["summary"].empty else {},
        "activity_by_sleeve": activity["by_sleeve"].to_dict(orient="records"),
        "activity_by_symbol": activity["by_symbol"].to_dict(orient="records"),
    }
    metrics_path = prefix.with_name(prefix.name + "_metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = build_html(prefix, metrics, trades, monthly, activity, price_paths)
    print(json.dumps(metrics, indent=2))
    print(f"Report:  {report}")
    print(f"Trades:  {prefix.with_name(prefix.name + '_trades.csv')}")
    print(f"Charts:  {prefix.name}_prices_<SYMBOL>.png")


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_html(
    prefix: Path,
    metrics: dict,
    trades: pd.DataFrame,
    monthly: pd.Series,
    activity: dict,
    price_paths: list[tuple[str, Path]],
) -> Path:
    equity_img = _b64(prefix.with_name(prefix.name + "_equity.png"))
    price_images = [(symbol, _b64(path)) for symbol, path in price_paths]
    activity_path = prefix.with_name(prefix.name + "_activity.png")
    activity_img = _b64(activity_path) if activity_path.exists() else ""
    metrics_rows = []
    for name in ("core_full", "core_combined_period", "satellite_combined_period", "combined"):
        m = metrics[name]
        metrics_rows.append(
            [
                name,
                f"{m['annual_return_pct']:.2f}%",
                f"{m['annual_vol_pct']:.2f}%",
                f"{m['sharpe_ratio']:.2f}",
                f"{m['max_drawdown_pct']:.2f}%",
                f"{m['calmar_ratio']:.2f}",
                f"{m['final_equity']:,.0f}",
            ]
        )
    metrics_html = pd.DataFrame(
        metrics_rows,
        columns=["Period", "CAGR", "Vol", "Sharpe", "Max DD", "Calmar", "Final Equity"],
    ).to_html(index=False, classes="table", border=0)

    trade_view = trades.copy()
    trade_view["entry"] = pd.to_datetime(trade_view["entry"], utc=True).dt.strftime(
        "%Y-%m-%d %H:%M"
    )
    trade_view["exit"] = pd.to_datetime(trade_view["exit"], utc=True).dt.strftime("%Y-%m-%d %H:%M")
    trade_view["pnl_usdt"] = trade_view["pnl_usdt"].map(lambda x: f"{x:,.2f}")
    trade_view["return_pct"] = trade_view["return_pct"].map(lambda x: f"{x:.2f}%")
    trade_view["entry_price"] = trade_view["entry_price"].map(
        lambda x: f"{x:,.2f}" if pd.notna(x) else ""
    )
    trade_view["exit_price"] = trade_view["exit_price"].map(
        lambda x: f"{x:,.2f}" if pd.notna(x) else ""
    )
    if "bars" in trade_view.columns:
        trade_view = trade_view.drop(columns=["bars"])
    trades_html = trade_view.to_html(index=False, classes="table", border=0)

    activity_summary = activity["summary"].copy()
    if not activity_summary.empty:
        activity_summary["profit_factor"] = activity_summary["profit_factor"].map(
            lambda x: "inf" if np.isinf(x) else f"{x:.2f}"
        )
        for column in (
            "trades_per_month",
            "trades_per_year",
            "avg_hold_hours",
            "median_hold_hours",
        ):
            if column in activity_summary:
                activity_summary[column] = activity_summary[column].map(lambda x: f"{x:.1f}")
        for column in ("win_rate_pct", "avg_win_pct", "avg_loss_pct"):
            if column in activity_summary:
                activity_summary[column] = activity_summary[column].map(lambda x: f"{x:.2f}%")
        activity_summary["pnl_usdt"] = activity_summary["pnl_usdt"].map(lambda x: f"{x:,.2f}")
        activity_summary = activity_summary[
            [
                "trades",
                "trades_per_month",
                "trades_per_year",
                "win_rate_pct",
                "profit_factor",
                "avg_win_pct",
                "avg_loss_pct",
                "avg_hold_hours",
                "median_hold_hours",
                "pnl_usdt",
                "max_win_streak",
                "max_loss_streak",
            ]
        ]
    activity_html = activity_summary.to_html(index=False, classes="table", border=0)

    def activity_table(frame):
        if frame.empty:
            return ""
        view = frame.copy()
        view["trades_per_month"] = view["trades_per_month"].map(lambda x: f"{x:.1f}")
        view["win_rate_pct"] = view["win_rate_pct"].map(lambda x: f"{x:.2f}%")
        view["avg_win_pct"] = view["avg_win_pct"].map(lambda x: f"{x:.2f}%")
        view["avg_loss_pct"] = view["avg_loss_pct"].map(lambda x: f"{x:.2f}%")
        view["median_hold_hours"] = view["median_hold_hours"].map(lambda x: f"{x:.1f}")
        view["pnl_usdt"] = view["pnl_usdt"].map(lambda x: f"{x:,.2f}")
        return view.to_html(index=False, classes="table", border=0)

    sleeve_html = activity_table(activity["by_sleeve"])
    symbol_html = activity_table(activity["by_symbol"])

    monthly_view = monthly.copy()
    monthly_view.index = monthly_view.index.strftime("%Y-%m")
    monthly_view = (monthly_view * 100).map(lambda x: f"{x:.2f}%")
    monthly_html = monthly_view.to_frame("Return").to_html(classes="table", border=0)

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Core + Satellite Portfolio Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #222; }}
h1 {{ margin-bottom: 4px; }}
.note {{ background: #fff8e1; padding: 12px; border-left: 4px solid #f0ad4e; margin: 16px 0; }}
.cards {{ display: flex; gap: 16px; flex-wrap: wrap; }}
.card {{ border: 1px solid #ddd; border-radius: 8px; padding: 12px 16px; min-width: 160px; }}
.card b {{ display: block; font-size: 22px; }}
.table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 12px; }}
.table th, .table td {{ border-bottom: 1px solid #eee; padding: 5px 7px; text-align: right; }}
.table th {{ background: #f5f5f5; }}
img {{ max-width: 100%; }}
.price-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }}
.price-grid h4 {{ margin: 0 0 4px 0; }}
@media (max-width: 1100px) {{ .price-grid {{ grid-template-columns: 1fr; }} }}
</style></head><body>
<h1>Core + Satellite Portfolio Report (Dynamic Universe)</h1>
<p>1h BTC long-only core (40%) + 4h/1h XS perp ensemble satellite (60%).</p>
<div class="note">
<b>Data availability:</b> Binance BTC spot 1h starts 2017-08; BTC/ETH and most perps start
2019–2020, SOL/AVAX start 2020-09. A true 10-year combined perp backtest is not possible with
exchange data. The core is shown over its full available history; the combined portfolio starts
at the common perp availability. This report is research-only and does not model live margin,
liquidation, or maker fills. The satellite universe is selected monthly from 20 liquid perps by
trailing 30-day dollar volume, with an 8/12 entry/exit buffer and a 2-month minimum hold.
Core trades cover the full BTC spot history (2017-08 onward); satellite trades cover the
all-20-perp period (2020-09 onward) and are aggregate portfolio position episodes across the
18 XS sleeves, not individual exchange orders.
</div>
<div class="cards">
<div class="card">Combined CAGR<b>{metrics['combined']['annual_return_pct']:.2f}%</b></div>
<div class="card">Combined Sharpe<b>{metrics['combined']['sharpe_ratio']:.2f}</b></div>
<div class="card">Combined Max DD<b>{metrics['combined']['max_drawdown_pct']:.2f}%</b></div>
<div class="card">Trades<b>{metrics['trades']:,}</b></div>
<div class="card">Trades / Month<b>{metrics['activity'].get('trades_per_month', 0):.1f}</b></div>
<div class="card">Win Rate<b>{metrics['activity'].get('win_rate_pct', 0):.1f}%</b></div>
<div class="card">Profit Factor<b>{metrics['activity'].get('profit_factor', 0):.2f}</b></div>
<div class="card">Median Hold<b>{metrics['activity'].get('median_hold_hours', 0):.1f}h</b></div>
</div>
<h2>Performance</h2>
{metrics_html}
<h2>Equity and Drawdown</h2>
<img src="data:image/png;base64,{equity_img}" alt="equity">
<h2>Per-coin Prices and Trades</h2>
<div class="note">
<b>Chart legend:</b> background shading = satellite aggregate position (green long, red short).
Arrows show the last 90 days: green up = long entry, red down = long exit; purple down = short
entry, blue up = short exit. BTC also shows core spot entries/exits. All trades are in the table
below; the chart zooms recent arrows so they remain readable.
</div>
<div class="price-grid">
{''.join(f'<div><h4>{symbol}</h4><img src="data:image/png;base64,{image}" alt="{symbol}"></div>' for symbol, image in price_images)}
</div>
<h2>Trading Activity</h2>
{activity_html}
<h3>By sleeve</h3>
{sleeve_html}
<h3>By symbol</h3>
{symbol_html}
{f'<img src="data:image/png;base64,{activity_img}" alt="activity">' if activity_img else ''}
<h2>Monthly Returns</h2>
{monthly_html}
<h2>All Trades ({metrics['trades']:,})</h2>
{trades_html}
<p>Files: <a href="{prefix.name}_trades.csv">trades CSV</a> ·
<a href="{prefix.name}_metrics.json">metrics JSON</a> ·
<a href="{prefix.name}_monthly.csv">monthly CSV</a></p>
</body></html>"""
    path = prefix.with_name(prefix.name + "_report.html")
    path.write_text(html, encoding="utf-8")
    return path


if __name__ == "__main__":
    main()
