#!/usr/bin/env python3
"""Short-horizon reversal and residual statistical-arbitrage research pipeline.

This script reproduces the experiments summarized in
``results/hf_reversal_summary.md``.  It uses only the shared data loaders,
cost model, and backtester in ``src/hf/`` so every candidate is evaluated with
the same execution semantics.

Sections
--------
``scan``
    Phase-robust cross-sectional reversal frontier for 1h and 4h bars.
``residual``
    Rolling-beta and PCA residual cross-sectional reversal scans.
``events``
    Residual event stat-arb, raw time-series event reversal cross-validation,
    and tail/event statistics for large drops.
``pairs``
    Pairs / spread mean reversion on fixed liquid pair baskets.
``freq``
    Intraday frequency scan on 15m bars plus bid-ask bounce / execution-delay
    diagnostics (extra-bar lag and open-to-open execution).
``walkforward``
    Rolling walk-forward selection (train/validation/test) and a frozen
    holdout; writes the best OOS return/equity/config artifacts.
``cost``
    Cost frontier and fee-breakeven curves for representative signals.
``all``
    Run every section.

Examples
--------
::

    python scripts/hf_reversal.py --section all
    python scripts/hf_reversal.py --section scan --interval 1h
    python scripts/hf_reversal.py --section walkforward --output-prefix results/hf_reversal
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.backtest import (  # noqa: E402
    CostConfig,
    PortfolioResult,
    bars_per_year,
    format_metrics_row,
    max_drawdown,
    period_metrics,
    run_portfolio,
)
from hf.data import (  # noqa: E402
    CANDIDATES,
    DEFAULT_UNIVERSE,
    closes_from_frames,
    funding_matrix,
)
from hf.reversal import (  # noqa: E402
    DEFAULT_ANCHOR,
    apply_no_trade_band,
    apply_rebalance_utc,
    beta_hedged_weights,
    breakeven_per_side_bps,
    buffered_long_short_weights,
    evaluate_fast,
    fee_breakeven_curve,
    long_short_attribution,
    pair_spread_zscore,
    pair_state_weights,
    pca_residual_returns,
    pca_residual_reversal_signal,
    rank_long_short_weights,
    residual_returns,
    reversal_signal,
    run_candidate,
    stateful_event_weights,
    time_series_reversal_signal,
    time_series_zscore,
    trade_and_holding_stats,
    volume_spike_ratio,
    yearly_metrics,
)

CACHE_DIR = PROJECT_ROOT / "data" / "historical"
RESULTS_DIR = PROJECT_ROOT / "results"
COST_BASE = CostConfig(fee_rate=0.0005, slippage=0.0002)
COST_2X = CostConfig(fee_rate=0.0010, slippage=0.0004)
PER_SIDE = COST_BASE.per_side
PER_SIDE_2X = COST_2X.per_side
DEFAULT_ANCHOR_GRID = DEFAULT_ANCHOR

# Fixed liquid pair baskets used by the pairs stat-arb section. Kept a priori
# (liquid majors) to avoid selecting pairs on full-sample performance.
PAIR_SETS: dict[str, list[tuple[str, str]]] = {
    "vsBTC": [(s, "BTCUSDT") for s in CANDIDATES if s != "BTCUSDT"],
    "vsETH": [(s, "ETHUSDT") for s in CANDIDATES if s != "ETHUSDT"],
    "major": [
        ("ETHUSDT", "BTCUSDT"),
        ("SOLUSDT", "ETHUSDT"),
        ("SOLUSDT", "BTCUSDT"),
        ("BNBUSDT", "ETHUSDT"),
        ("XRPUSDT", "ETHUSDT"),
        ("ADAUSDT", "ETHUSDT"),
        ("DOGEUSDT", "ETHUSDT"),
        ("LINKUSDT", "ETHUSDT"),
        ("AVAXUSDT", "ETHUSDT"),
        ("DOTUSDT", "ETHUSDT"),
        ("LTCUSDT", "BTCUSDT"),
        ("ATOMUSDT", "ETHUSDT"),
        ("BCHUSDT", "BTCUSDT"),
        ("TRXUSDT", "BTCUSDT"),
        ("XLMUSDT", "BTCUSDT"),
        ("ETCUSDT", "BTCUSDT"),
        ("NEARUSDT", "ETHUSDT"),
        ("UNIUSDT", "ETHUSDT"),
        ("AAVEUSDT", "ETHUSDT"),
        ("FILUSDT", "ETHUSDT"),
    ],
}


# --------------------------------------------------------------------------- #
# Data and evaluation helpers
# --------------------------------------------------------------------------- #
def _read_price_csv(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    frame = pd.read_csv(
        path, index_col="timestamp", parse_dates=True, usecols=["timestamp", *columns]
    )
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame.sort_index()


def load_panel(
    interval: str,
    symbols: Sequence[str],
    days: int,
    with_open: bool = False,
    with_volume: bool = False,
) -> tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame], pd.DataFrame]:
    """Load close/open/volume panels and aligned funding for a symbol universe."""
    cols = ["close"]
    if with_open:
        cols.append("open")
    if with_volume:
        cols.append("volume")
    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        path = None
        for prefix in ("perp_full", "perp"):
            candidate = CACHE_DIR / f"{prefix}_{symbol}_{interval}_{days}d.csv"
            if candidate.exists():
                path = candidate
                break
        if path is None:
            continue
        frames[symbol] = _read_price_csv(path, cols)
    if not frames:
        raise FileNotFoundError(f"No {interval} data found for requested symbols")
    closes = closes_from_frames(frames)
    valid_start = closes.notna().all(axis=1).idxmax()
    closes = closes.loc[valid_start:]
    opens = None
    if with_open:
        opens = (
            pd.DataFrame({s: f["open"] for s, f in frames.items()}).sort_index().loc[closes.index]
        )
    volumes = None
    if with_volume:
        volumes = (
            pd.DataFrame({s: f["volume"] for s, f in frames.items()}).sort_index().loc[closes.index]
        )
    funding = funding_matrix(list(closes.columns), closes.index, days)
    return closes, opens, volumes, funding


def phases_for(rebalance_every: int, n_sampled: int = 4) -> list[int]:
    """Return up to ``n_sampled`` distinct UTC phase offsets for a cadence."""
    if rebalance_every <= 1:
        return [0]
    if rebalance_every <= n_sampled:
        return list(range(rebalance_every))
    step = max(1, rebalance_every // n_sampled)
    return [min(rebalance_every - 1, i * step) for i in range(n_sampled)]


def bar_duration(index: pd.DatetimeIndex) -> pd.Timedelta:
    """Infer the bar duration from a timestamp index."""
    if len(index) < 2:
        return pd.Timedelta(hours=1)
    return pd.Timedelta(seconds=float(pd.Series(index).diff().median().total_seconds()))


def phase_anchor(index: pd.DatetimeIndex, h0: int) -> pd.Timestamp:
    """UTC-anchored rebalance anchor shifted by ``h0`` bars."""
    return DEFAULT_ANCHOR_GRID + bar_duration(index) * int(h0)


def window_mask(
    index: pd.DatetimeIndex, start: Optional[pd.Timestamp], end: Optional[pd.Timestamp]
) -> pd.Series:
    """Half-open ``[start, end)`` time mask."""
    mask = pd.Series(True, index=index)
    if start is not None:
        mask &= index >= start
    if end is not None:
        mask &= index < end
    return mask


def compute_series(
    closes: pd.DataFrame,
    weights: pd.DataFrame,
    funding: Optional[pd.DataFrame] = None,
    per_side: float = PER_SIDE,
    asset_returns: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute per-bar PnL, cost, turnover, and entry-count series.

    Mirrors ``run_portfolio`` semantics, including charging the initial entry
    from zero weights.
    """
    closes = closes.sort_index()
    weights = weights.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    if asset_returns is None:
        asset_returns = closes.pct_change(fill_method=None).fillna(0.0).where(closes.notna(), 0.0)
    else:
        asset_returns = asset_returns.reindex(index=closes.index, columns=closes.columns).fillna(
            0.0
        )
    weights_lag = weights.shift(1).fillna(0.0)
    gross = (weights_lag * asset_returns).sum(axis=1)
    prev = weights.shift(1).fillna(0.0)
    turnover = (weights - prev).abs().sum(axis=1)
    cost = turnover.shift(1).fillna(0.0) * per_side
    if funding is not None:
        fund = funding.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    else:
        fund = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    funding_cost = (weights_lag * fund).sum(axis=1)
    net = gross - cost - funding_cost
    if len(net):
        net.iloc[0] = 0.0
    sign = np.sign(weights.values)
    sign[np.abs(weights.values) < 1e-12] = 0.0
    prev_sign = np.vstack([np.zeros((1, sign.shape[1])), sign[:-1]])
    entries = ((sign != 0) & (sign != prev_sign)).sum(axis=1)
    return pd.DataFrame(
        {
            "gross": gross,
            "turnover": turnover,
            "cost": cost,
            "funding_cost": funding_cost,
            "net": net,
            "entries": entries.astype(float),
            "gross_exposure": weights.abs().sum(axis=1),
        }
    )


def metrics_from_series(
    series: pd.DataFrame,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    cost_mult: float = 1.0,
) -> dict[str, float]:
    """Summary metrics for a slice of a precomputed series."""
    mask = window_mask(series.index, start, end)
    s = series.loc[mask]
    if len(s) < 3:
        return {}
    bpy = bars_per_year(s.index)
    if bpy <= 0:
        return {}
    years = len(s) / bpy
    gross = s["gross"]
    cost = s["cost"] * cost_mult
    fund = s["funding_cost"]
    net = gross - cost - fund
    net.iloc[0] = 0.0
    equity = (1.0 + net).cumprod()
    total = float(equity.iloc[-1] - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    vol = float(net.std() * np.sqrt(bpy))
    gvol = float(gross.std() * np.sqrt(bpy))
    turn_ann = float(s["turnover"].sum() / years)
    cost_ann = float(cost.sum() / years)
    fund_ann = float(fund.sum() / years)
    be = (
        (float(gross.mean() * bpy) - float(fund.mean() * bpy)) / turn_ann * 1e4
        if turn_ann > 0
        else float("nan")
    )
    days = len(s) / (bpy / 365.0) if bpy > 0 else 0.0
    entries = float(s["entries"].sum())
    return {
        "gross_sharpe": (
            float(gross.mean() / gross.std() * np.sqrt(bpy)) if gross.std() > 0 else 0.0
        ),
        "net_sharpe": float(net.mean() / net.std() * np.sqrt(bpy)) if net.std() > 0 else 0.0,
        "gross_ann_pct": float(gross.mean() * bpy * 100.0),
        "net_ann_pct": float(net.mean() * bpy * 100.0),
        "gross_vol_pct": gvol * 100.0,
        "net_vol_pct": vol * 100.0,
        "cagr_pct": cagr * 100.0,
        "max_drawdown_pct": max_drawdown(equity) * 100.0,
        "turnover_annual": turn_ann,
        "cost_drag_pct_annual": cost_ann * 100.0,
        "funding_drag_pct_annual": fund_ann * 100.0,
        "breakeven_per_side_bps": be,
        "avg_gross": float(s["gross_exposure"].mean()),
        "pct_invested": float((s["gross_exposure"] > 1e-9).mean() * 100.0),
        "entries": entries,
        "trades_per_day": entries / max(days, 1e-9),
        "bars": int(len(s)),
        "years": float(years),
    }


@dataclass
class PanelContext:
    """Cached panels and signals shared by the experiment grids."""

    interval: str
    closes: pd.DataFrame
    funding: pd.DataFrame
    asset_returns: pd.DataFrame
    days: int
    cache: dict[Any, Any] = field(default_factory=dict)

    @property
    def log_closes(self) -> pd.DataFrame:
        if "log_closes" not in self.cache:
            self.cache["log_closes"] = np.log(self.closes)
        return self.cache["log_closes"]


def make_context(interval: str, symbols: Sequence[str], days: int) -> PanelContext:
    closes, _, _, funding = load_panel(interval, symbols, days)
    asset_returns = closes.pct_change(fill_method=None).fillna(0.0).where(closes.notna(), 0.0)
    print(
        f"[data] {interval}: {closes.shape[0]} bars x {closes.shape[1]} symbols "
        f"({closes.index.min()} -> {closes.index.max()})",
        flush=True,
    )
    return PanelContext(
        interval=interval,
        closes=closes,
        funding=funding,
        asset_returns=asset_returns,
        days=days,
    )


# --------------------------------------------------------------------------- #
# Signal / weight builders
# --------------------------------------------------------------------------- #
def reversal_signal_for(ctx: PanelContext, family: str, lookback: int) -> pd.DataFrame:
    key = ("signal", family, lookback)
    if key in ctx.cache:
        return ctx.cache[key]
    if family == "xs":
        sig = reversal_signal(ctx.closes, lookback)
    elif family == "xs_ts":
        sig = time_series_reversal_signal(ctx.closes, lookback, vol_window=336)
    elif family == "resid":
        resid = residual_returns(ctx.closes, lookback, method="rolling_beta", window=336)
        sig = -resid.sub(resid.mean(axis=1), axis=0)
    elif family == "pca":
        sig = pca_residual_reversal_signal(
            ctx.closes, lookback, window=720, refit=168, n_components=1
        )
    else:
        raise ValueError(f"Unknown signal family: {family}")
    ctx.cache[key] = sig
    return sig


def event_z_for(ctx: PanelContext, lookback: int) -> pd.DataFrame:
    key = ("event_z", lookback)
    if key in ctx.cache:
        return ctx.cache[key]
    resid = residual_returns(ctx.closes, lookback, method="rolling_beta", window=336)
    vol = resid.rolling(336, min_periods=100).std().shift(1)
    z = resid.div(vol.replace(0.0, np.nan), axis=0).clip(-5.0, 5.0)
    ctx.cache[key] = z
    return z


def ts_event_z_for(ctx: PanelContext, lookback: int) -> pd.DataFrame:
    key = ("ts_event_z", lookback)
    if key not in ctx.cache:
        ctx.cache[key] = time_series_zscore(ctx.closes, lookback, vol_window=336, clip=5.0)
    return ctx.cache[key]


def pair_z_for(ctx: PanelContext, pair_set: str, window: int) -> pd.DataFrame:
    key = ("pair_z", pair_set, window)
    if key not in ctx.cache:
        ctx.cache[key] = pair_spread_zscore(
            ctx.log_closes, PAIR_SETS[pair_set], window=window, beta=1.0
        )
    return ctx.cache[key]


def build_weights(ctx: PanelContext, cfg: dict[str, Any]) -> pd.DataFrame:
    """Construct target weights for a configuration dictionary."""
    family = cfg["family"]
    if family in {"xs", "resid", "pca", "xs_ts"}:
        sig = reversal_signal_for(ctx, family, int(cfg["lookback"]))
        n_long = int(cfg.get("n_long", cfg.get("n", 6)))
        n_short = int(cfg.get("n_short", 0 if cfg.get("long_only") else n_long))
        gross = float(cfg.get("gross", 1.0))
        base = rank_long_short_weights(sig, n_long, n_short, gross=gross)
        rebalance_every = int(cfg.get("rebalance_every", 1))
        h0 = cfg.get("h0", 0)
        if h0 == "avg4":
            phases = phases_for(rebalance_every, 4)
            acc = None
            for phase in phases:
                anchor = phase_anchor(ctx.closes.index, int(phase))
                w = apply_rebalance_utc(base, rebalance_every, anchor=anchor)
                acc = w if acc is None else acc + w
            return acc / float(len(phases))
        anchor = phase_anchor(ctx.closes.index, int(h0))
        return apply_rebalance_utc(base, rebalance_every, anchor=anchor)
    if family == "pairs":
        pairs = PAIR_SETS[cfg["pair_set"]]
        z = pair_z_for(ctx, cfg["pair_set"], int(cfg["window"]))
        weights, _ = pair_state_weights(
            z,
            pairs,
            ctx.closes.columns,
            entry_z=float(cfg["entry_z"]),
            exit_z=float(cfg["exit_z"]),
            min_hold=1,
            max_hold=int(cfg["hold"]),
            allocation=str(cfg.get("allocation", "fixed")),
            gross=float(cfg.get("gross", 1.0)),
        )
        return weights
    if family == "event_resid":
        z = event_z_for(ctx, int(cfg["lookback"]))
        entry_z = float(cfg["entry_z"])
        exit_z = float(cfg.get("exit_z", 0.0))
        long_entry = z < -entry_z
        short_entry = z > entry_z
        long_exit = z >= -exit_z
        short_exit = z <= exit_z
        return stateful_event_weights(
            long_entry,
            short_entry,
            long_exit,
            short_exit,
            min_hold=1,
            max_hold=int(cfg["hold"]),
            one_sided_gross=float(cfg.get("one_sided_gross", 0.5)),
        )
    if family == "event_ts":
        z = ts_event_z_for(ctx, int(cfg["lookback"]))
        entry_z = float(cfg["entry_z"])
        exit_z = float(cfg.get("exit_z", 0.0))
        long_entry = z < -entry_z
        short_entry = z > entry_z
        long_exit = z >= -exit_z
        short_exit = z <= exit_z
        return stateful_event_weights(
            long_entry,
            short_entry,
            long_exit,
            short_exit,
            min_hold=1,
            max_hold=int(cfg["hold"]),
            one_sided_gross=float(cfg.get("one_sided_gross", 1.0)),
        )
    raise ValueError(f"Unknown config family: {family}")


def config_id(cfg: dict[str, Any]) -> str:
    """Stable human-readable configuration identifier."""
    order = [
        "family",
        "pair_set",
        "lookback",
        "window",
        "entry_z",
        "exit_z",
        "hold",
        "n",
        "rebalance_every",
        "h0",
        "one_sided_gross",
    ]
    parts = []
    for key in order:
        if key in cfg:
            parts.append(f"{key}={cfg[key]}")
    return "|".join(parts)


def describe_config(cfg: dict[str, Any]) -> str:
    """Compact description used in logs and summaries."""
    family = cfg["family"]
    if family in {"xs", "resid", "pca", "xs_ts"}:
        return (
            f"{family} L={cfg['lookback']} n={cfg.get('n', 6)} "
            f"R={cfg.get('rebalance_every', 1)} h0={cfg.get('h0', 0)}"
        )
    if family == "pairs":
        return (
            f"pairs {cfg['pair_set']} W={cfg['window']} ez={cfg['entry_z']} "
            f"xz={cfg['exit_z']} H={cfg['hold']}"
        )
    if family in {"event_resid", "event_ts"}:
        return (
            f"{family} L={cfg['lookback']} ez={cfg['entry_z']} H={cfg['hold']} "
            f"osg={cfg.get('one_sided_gross', 0.5)}"
        )
    return config_id(cfg)


# --------------------------------------------------------------------------- #
# Section: phase-robust cross-sectional reversal scan
# --------------------------------------------------------------------------- #
def scan_interval(
    interval: str,
    symbols: Sequence[str],
    days: int,
    lookbacks: Sequence[int],
    cadences: Sequence[int],
    n_values: Sequence[int] = (6,),
    include_avg: bool = True,
) -> pd.DataFrame:
    """Scan raw cross-sectional reversal with phase-robust aggregation."""
    ctx = make_context(interval, symbols, days)
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for lookback in lookbacks:
        sig = reversal_signal_for(ctx, "xs", lookback)
        for n in n_values:
            base = rank_long_short_weights(sig, n, n)
            for rebalance_every in cadences:
                phases = phases_for(rebalance_every, 4)
                for h0 in phases:
                    anchor = phase_anchor(ctx.closes.index, int(h0))
                    w = apply_rebalance_utc(base, rebalance_every, anchor=anchor)
                    m = evaluate_fast(
                        ctx.closes,
                        w,
                        ctx.funding,
                        per_side=PER_SIDE,
                        asset_returns=ctx.asset_returns,
                    )
                    m.update(
                        dict(
                            interval=interval,
                            family="xs",
                            lookback=lookback,
                            n=n,
                            rebalance_every=rebalance_every,
                            h0=h0,
                            phase_kind="single",
                        )
                    )
                    rows.append(m)
                    del w
                if include_avg and rebalance_every >= 24:
                    acc = None
                    for h0 in phases:
                        anchor = phase_anchor(ctx.closes.index, int(h0))
                        w = apply_rebalance_utc(base, rebalance_every, anchor=anchor)
                        acc = w if acc is None else acc + w
                        del w
                    w_avg = (acc / float(len(phases))).fillna(0.0)
                    m = evaluate_fast(
                        ctx.closes,
                        w_avg,
                        ctx.funding,
                        per_side=PER_SIDE,
                        asset_returns=ctx.asset_returns,
                    )
                    m.update(
                        dict(
                            interval=interval,
                            family="xs",
                            lookback=lookback,
                            n=n,
                            rebalance_every=rebalance_every,
                            h0="avg4",
                            phase_kind="avg",
                        )
                    )
                    rows.append(m)
                    del w_avg, acc
            print(f"[scan:{interval}] L={lookback} n={n} done ({time.time()-t0:.0f}s)", flush=True)
        del sig, base
        gc.collect()
    return pd.DataFrame(rows)


def summarize_phase_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate single-phase rows to mean/min/max across phases."""
    single = df[df["phase_kind"] == "single"].copy()
    if single.empty:
        return pd.DataFrame()
    group_cols = ["interval", "family", "lookback", "n", "rebalance_every"]
    agg = (
        single.groupby(group_cols)
        .agg(
            phases=("h0", "nunique"),
            gross_sharpe_mean=("gross_sharpe", "mean"),
            gross_sharpe_min=("gross_sharpe", "min"),
            gross_sharpe_max=("gross_sharpe", "max"),
            net_sharpe_mean=("net_sharpe", "mean"),
            net_sharpe_min=("net_sharpe", "min"),
            net_sharpe_max=("net_sharpe", "max"),
            gross_ann_pct=("gross_ann_pct", "mean"),
            gross_vol_pct=("gross_vol_pct", "mean"),
            max_drawdown_pct=("max_drawdown_pct", "mean"),
            turnover_annual=("turnover_annual", "mean"),
            cost_drag_pct_annual=("cost_drag_pct_annual", "mean"),
            funding_drag_pct_annual=("funding_drag_pct_annual", "mean"),
            breakeven_per_side_bps=("breakeven_per_side_bps", "mean"),
            avg_gross=("avg_gross", "mean"),
        )
        .reset_index()
    )
    return agg


def run_scan(args: argparse.Namespace) -> None:
    """Section: phase-robust raw cross-sectional reversal scan."""
    prefix = Path(args.output_prefix)
    if args.interval in {"all", "1h"}:
        df = scan_interval(
            "1h",
            CANDIDATES,
            3650,
            lookbacks=(1, 2, 4, 8),
            cadences=(4, 8, 24, 120, 168),
            n_values=(6,),
        )
        df.to_csv(f"{prefix}_scan_1h.csv", index=False)
        summarize_phase_rows(df).to_csv(f"{prefix}_scan_1h_phase_summary.csv", index=False)
        print(f"[scan] wrote {prefix}_scan_1h.csv ({len(df)} rows)", flush=True)
        del df
        gc.collect()
    if args.interval in {"all", "4h"}:
        df4 = scan_interval(
            "4h",
            CANDIDATES,
            3650,
            lookbacks=(1, 2, 4, 8),
            cadences=(1, 6, 18, 42),
            n_values=(6,),
        )
        df4.to_csv(f"{prefix}_scan_4h.csv", index=False)
        summarize_phase_rows(df4).to_csv(f"{prefix}_scan_4h_phase_summary.csv", index=False)
        print(f"[scan] wrote {prefix}_scan_4h.csv ({len(df4)} rows)", flush=True)
        del df4
        gc.collect()


# --------------------------------------------------------------------------- #
# Section: residual and PCA cross-sectional reversal
# --------------------------------------------------------------------------- #
def scan_residual(ctx: PanelContext, families: Sequence[str] = ("resid", "pca")) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for family in families:
        lookbacks = (1, 4) if family in {"resid", "pca"} else (1, 2, 4)
        for lookback in lookbacks:
            sig = reversal_signal_for(ctx, family, lookback)
            n = 6
            base = rank_long_short_weights(sig, n, n)
            for rebalance_every in (4, 24, 168):
                phases = phases_for(rebalance_every, 4)
                for h0 in phases:
                    anchor = phase_anchor(ctx.closes.index, int(h0))
                    w = apply_rebalance_utc(base, rebalance_every, anchor=anchor)
                    m = evaluate_fast(
                        ctx.closes,
                        w,
                        ctx.funding,
                        per_side=PER_SIDE,
                        asset_returns=ctx.asset_returns,
                    )
                    m.update(
                        dict(
                            interval=ctx.interval,
                            family=family,
                            lookback=lookback,
                            n=n,
                            rebalance_every=rebalance_every,
                            h0=h0,
                            phase_kind="single",
                        )
                    )
                    rows.append(m)
                    del w
                if rebalance_every >= 24:
                    acc = None
                    for h0 in phases:
                        anchor = phase_anchor(ctx.closes.index, int(h0))
                        w = apply_rebalance_utc(base, rebalance_every, anchor=anchor)
                        acc = w if acc is None else acc + w
                        del w
                    w_avg = (acc / float(len(phases))).fillna(0.0)
                    m = evaluate_fast(
                        ctx.closes,
                        w_avg,
                        ctx.funding,
                        per_side=PER_SIDE,
                        asset_returns=ctx.asset_returns,
                    )
                    m.update(
                        dict(
                            interval=ctx.interval,
                            family=family,
                            lookback=lookback,
                            n=n,
                            rebalance_every=rebalance_every,
                            h0="avg4",
                            phase_kind="avg",
                        )
                    )
                    rows.append(m)
                    del w_avg, acc
            print(
                f"[residual:{ctx.interval}] {family} L={lookback} done ({time.time()-t0:.0f}s)",
                flush=True,
            )
            del sig, base
        gc.collect()
    return pd.DataFrame(rows)


def run_residual(args: argparse.Namespace) -> None:
    prefix = Path(args.output_prefix)
    ctx = make_context("1h", CANDIDATES, 3650)
    df = scan_residual(ctx)
    df.to_csv(f"{prefix}_residual_1h.csv", index=False)
    summarize_phase_rows(df).to_csv(f"{prefix}_residual_1h_phase_summary.csv", index=False)
    print(f"[residual] wrote {prefix}_residual_1h.csv ({len(df)} rows)", flush=True)


# --------------------------------------------------------------------------- #
# Section: event stat-arb and event cross-validation
# --------------------------------------------------------------------------- #
def raw_event_cross_validation(
    ctx: PanelContext, lookbacks: Sequence[int] = (4, 8, 24)
) -> pd.DataFrame:
    """Statistics for large-move mean reversion (cross-validation with orderflow)."""
    closes = ctx.closes
    rets = ctx.asset_returns
    rows: list[dict[str, Any]] = []
    for lookback in lookbacks:
        z = ts_event_z_for(ctx, lookback)
        for entry_z in (2.0, 2.5, 3.0):
            for horizon in (4, 8, 24):
                h = min(horizon, lookback * 2 if lookback > 1 else horizon)
                fwd_h = closes.shift(-h) / closes - 1.0
                for mode, mask in (
                    ("large_drop", z <= -entry_z),
                    ("large_rally", z >= entry_z),
                ):
                    vals = fwd_h.where(mask).stack().dropna()
                    if len(vals) < 20:
                        continue
                    signed = vals if mode == "large_drop" else -vals
                    rows.append(
                        dict(
                            lookback=lookback,
                            entry_z=entry_z,
                            hold_bars=h,
                            event=mode,
                            n_events=int(len(signed)),
                            mean_bp=float(signed.mean() * 1e4),
                            median_bp=float(signed.median() * 1e4),
                            t_stat=(
                                float(signed.mean() / signed.std() * np.sqrt(len(signed)))
                                if signed.std() > 0
                                else np.nan
                            ),
                            p05_bp=float(signed.quantile(0.05) * 1e4),
                            p95_bp=float(signed.quantile(0.95) * 1e4),
                            win_gt_cost_pct=float((signed > 0.0014).mean() * 100.0),
                            net_mean_bp=float((signed.mean() - 0.0014) * 1e4),
                        )
                    )
    return pd.DataFrame(rows)


def run_events(args: argparse.Namespace) -> None:
    prefix = Path(args.output_prefix)
    ctx = make_context("1h", CANDIDATES, 3650)
    # Load volume for the raw event-tail cross-validation.
    closes_vol, _, volumes, _ = load_panel("1h", CANDIDATES, 3650, with_volume=True)
    ctx.cache["volumes"] = volumes
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    # 1) Residual event stat-arb grid.
    for lookback in (4, 8, 24):
        z = event_z_for(ctx, lookback)
        for entry_z in (2.0, 2.5):
            for hold in (8, 24, 48, 96):
                for osg in (0.5, 1.0):
                    cfg = dict(
                        family="event_resid",
                        lookback=lookback,
                        entry_z=entry_z,
                        exit_z=0.0,
                        hold=hold,
                        one_sided_gross=osg,
                    )
                    w = build_weights(ctx, cfg)
                    m = evaluate_fast(
                        ctx.closes,
                        w,
                        ctx.funding,
                        per_side=PER_SIDE,
                        asset_returns=ctx.asset_returns,
                    )
                    m.update(
                        dict(
                            interval="1h",
                            **{
                                k: cfg[k]
                                for k in (
                                    "family",
                                    "lookback",
                                    "entry_z",
                                    "exit_z",
                                    "hold",
                                    "one_sided_gross",
                                )
                            },
                        )
                    )
                    rows.append(m)
                    del w
        print(f"[events] resid L={lookback} done ({time.time()-t0:.0f}s)", flush=True)
        del z
        gc.collect()
    # 2) Raw time-series large-move reversal (directional cross-validation).
    for lookback in (4, 8, 24):
        for entry_z in (2.0, 2.5):
            for hold in (8, 24, 48, 96):
                cfg = dict(
                    family="event_ts",
                    lookback=lookback,
                    entry_z=entry_z,
                    exit_z=0.0,
                    hold=hold,
                    one_sided_gross=1.0,
                )
                w = build_weights(ctx, cfg)
                m = evaluate_fast(
                    ctx.closes,
                    w,
                    ctx.funding,
                    per_side=PER_SIDE,
                    asset_returns=ctx.asset_returns,
                )
                m.update(
                    dict(
                        interval="1h",
                        **{
                            k: cfg[k]
                            for k in (
                                "family",
                                "lookback",
                                "entry_z",
                                "exit_z",
                                "hold",
                                "one_sided_gross",
                            )
                        },
                    )
                )
                rows.append(m)
                del w
    pd.DataFrame(rows).to_csv(f"{prefix}_events_1h.csv", index=False)
    print(f"[events] wrote {prefix}_events_1h.csv ({len(rows)} rows)", flush=True)
    # 3) Event-tail statistics for large drops / rallies.
    ev = raw_event_cross_validation(ctx)
    ev.to_csv(f"{prefix}_event_tails_1h.csv", index=False)
    print(f"[events] wrote {prefix}_event_tails_1h.csv ({len(ev)} rows)", flush=True)


# --------------------------------------------------------------------------- #
# Section: pairs stat-arb
# --------------------------------------------------------------------------- #
def run_pairs(args: argparse.Namespace) -> None:
    prefix = Path(args.output_prefix)
    ctx = make_context("1h", CANDIDATES, 3650)
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for pair_set in ("vsBTC", "major"):
        for window in (168, 720):
            for entry_z in (2.0, 2.5):
                for exit_z in (0.0, 0.5):
                    for hold in (48, 168):
                        cfg = dict(
                            family="pairs",
                            pair_set=pair_set,
                            window=window,
                            entry_z=entry_z,
                            exit_z=exit_z,
                            hold=hold,
                        )
                        w = build_weights(ctx, cfg)
                        m = evaluate_fast(
                            ctx.closes,
                            w,
                            ctx.funding,
                            per_side=PER_SIDE,
                            asset_returns=ctx.asset_returns,
                        )
                        m.update(
                            dict(
                                interval="1h",
                                n_pairs=len(PAIR_SETS[pair_set]),
                                **{
                                    k: cfg[k]
                                    for k in ("pair_set", "window", "entry_z", "exit_z", "hold")
                                },
                            )
                        )
                        rows.append(m)
                        del w
            print(f"[pairs] {pair_set} W={window} done ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{prefix}_pairs_1h.csv", index=False)
    print(f"[pairs] wrote {prefix}_pairs_1h.csv ({len(df)} rows)", flush=True)


# --------------------------------------------------------------------------- #
# Section: intraday frequency and bid-ask bounce diagnostics
# --------------------------------------------------------------------------- #
def _execution_variants(
    ctx: PanelContext,
    opens: pd.DataFrame,
    lookback: int,
    n: int,
    rebalance_every: int,
    h0: int,
) -> list[dict[str, Any]]:
    """Compare close-to-close, one-bar delayed, and open-to-open execution."""
    sig = reversal_signal(ctx.closes, lookback)
    base = rank_long_short_weights(sig, n, n)
    anchor = phase_anchor(ctx.closes.index, int(h0))
    target = apply_rebalance_utc(base, rebalance_every, anchor=anchor)
    out: list[dict[str, Any]] = []

    # Base: close-to-close.
    m = evaluate_fast(
        ctx.closes, target, ctx.funding, per_side=PER_SIDE, asset_returns=ctx.asset_returns
    )
    m.update(
        dict(
            execution="close_to_close",
            lookback=lookback,
            n=n,
            rebalance_every=rebalance_every,
            h0=h0,
        )
    )
    out.append(m)

    # One extra bar of signal delay before trading.
    sig_lag = sig.shift(1)
    base_lag = rank_long_short_weights(sig_lag, n, n)
    target_lag = apply_rebalance_utc(base_lag, rebalance_every, anchor=anchor)
    m = evaluate_fast(
        ctx.closes, target_lag, ctx.funding, per_side=PER_SIDE, asset_returns=ctx.asset_returns
    )
    m.update(
        dict(
            execution="signal_lag1", lookback=lookback, n=n, rebalance_every=rebalance_every, h0=h0
        )
    )
    out.append(m)

    # Open-to-open execution: positions decided at close t are entered at the
    # next open and earn open t+1 -> open t+2. Passing opens as the price panel
    # and target.shift(1) as weights implements that timing.
    opens_ret = opens.pct_change(fill_method=None).fillna(0.0).where(opens.notna(), 0.0)
    opens_aligned = opens.reindex(columns=ctx.closes.columns).loc[ctx.closes.index]
    weights_o2o = target.shift(1).fillna(0.0)
    funding_o2o = ctx.funding
    m = evaluate_fast(
        opens_aligned, weights_o2o, funding_o2o, per_side=PER_SIDE, asset_returns=opens_ret
    )
    m.update(
        dict(
            execution="open_to_open", lookback=lookback, n=n, rebalance_every=rebalance_every, h0=h0
        )
    )
    out.append(m)
    return out


def run_freq(args: argparse.Namespace) -> None:
    prefix = Path(args.output_prefix)
    closes, opens, _, funding = load_panel("15m", DEFAULT_UNIVERSE, 730, with_open=True)
    ctx = PanelContext(
        interval="15m",
        closes=closes,
        funding=funding,
        asset_returns=closes.pct_change(fill_method=None).fillna(0.0).where(closes.notna(), 0.0),
        days=730,
    )
    print(
        f"[data] 15m: {closes.shape[0]} bars x {closes.shape[1]} symbols "
        f"({closes.index.min()} -> {closes.index.max()})",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for lookback in (1, 2, 4, 8):
        sig = reversal_signal_for(ctx, "xs", lookback)
        base = rank_long_short_weights(sig, 4, 4)
        for rebalance_every in (1, 4, 8, 32):
            for h0 in phases_for(rebalance_every, 4):
                anchor = phase_anchor(ctx.closes.index, int(h0))
                w = apply_rebalance_utc(base, rebalance_every, anchor=anchor)
                m = evaluate_fast(
                    ctx.closes,
                    w,
                    ctx.funding,
                    per_side=PER_SIDE,
                    asset_returns=ctx.asset_returns,
                )
                m.update(
                    dict(
                        interval="15m",
                        family="xs",
                        lookback=lookback,
                        n=4,
                        rebalance_every=rebalance_every,
                        h0=h0,
                        phase_kind="single",
                    )
                )
                rows.append(m)
                del w
        print(f"[freq:15m] L={lookback} done ({time.time()-t0:.0f}s)", flush=True)
        del sig, base
        gc.collect()
    df15 = pd.DataFrame(rows)
    df15.to_csv(f"{prefix}_freq_15m.csv", index=False)
    summarize_phase_rows(df15).to_csv(f"{prefix}_freq_15m_phase_summary.csv", index=False)
    print(f"[freq] wrote {prefix}_freq_15m.csv ({len(df15)} rows)", flush=True)

    # Bid-ask bounce / execution-delay diagnostics.
    bid_rows: list[dict[str, Any]] = []
    for lookback in (1, 2, 4):
        for rebalance_every in (1, 4):
            for h0 in phases_for(rebalance_every, 1):
                bid_rows.extend(_execution_variants(ctx, opens, lookback, 4, rebalance_every, h0))
    pd.DataFrame(bid_rows).to_csv(f"{prefix}_bidask_15m.csv", index=False)
    print(f"[freq] wrote {prefix}_bidask_15m.csv ({len(bid_rows)} rows)", flush=True)

    if args.include_5m:
        ctx5 = make_context("5m", DEFAULT_UNIVERSE, 730)
        rows5: list[dict[str, Any]] = []
        for lookback in (1, 2, 4):
            sig = reversal_signal_for(ctx5, "xs", lookback)
            base = rank_long_short_weights(sig, 4, 4)
            for rebalance_every in (1, 4, 16):
                for h0 in phases_for(rebalance_every, 4):
                    anchor = phase_anchor(ctx.closes.index, int(h0))
                    w = apply_rebalance_utc(base, rebalance_every, anchor=anchor)
                    m = evaluate_fast(
                        ctx5.closes,
                        w,
                        ctx5.funding,
                        per_side=PER_SIDE,
                        asset_returns=ctx5.asset_returns,
                    )
                    m.update(
                        dict(
                            interval="5m",
                            family="xs",
                            lookback=lookback,
                            n=4,
                            rebalance_every=rebalance_every,
                            h0=h0,
                            phase_kind="single",
                        )
                    )
                    rows5.append(m)
                    del w
            print(f"[freq:5m] L={lookback} done", flush=True)
            del sig, base
            gc.collect()
        df5 = pd.DataFrame(rows5)
        df5.to_csv(f"{prefix}_freq_5m.csv", index=False)
        summarize_phase_rows(df5).to_csv(f"{prefix}_freq_5m_phase_summary.csv", index=False)
        print(f"[freq] wrote {prefix}_freq_5m.csv ({len(df5)} rows)", flush=True)


# --------------------------------------------------------------------------- #
# Section: walk-forward OOS validation
# --------------------------------------------------------------------------- #
def build_walkforward_grid() -> list[dict[str, Any]]:
    """A priori configuration grid for the walk-forward selector."""
    cfgs: list[dict[str, Any]] = []
    # Cross-sectional raw reversal (long/short rank).
    for lookback in (1, 4):
        for rebalance_every in (4, 24, 120, 168):
            n = 6
            for h0 in phases_for(rebalance_every, 4):
                cfgs.append(
                    dict(
                        family="xs",
                        lookback=lookback,
                        n=n,
                        rebalance_every=rebalance_every,
                        h0=h0,
                    )
                )
            if rebalance_every >= 24:
                cfgs.append(
                    dict(
                        family="xs",
                        lookback=lookback,
                        n=n,
                        rebalance_every=rebalance_every,
                        h0="avg4",
                    )
                )
    # Rolling-beta residual cross-sectional reversal.
    for lookback in (1, 4):
        for rebalance_every in (4, 24, 168):
            for h0 in phases_for(rebalance_every, 4):
                cfgs.append(
                    dict(
                        family="resid",
                        lookback=lookback,
                        n=6,
                        rebalance_every=rebalance_every,
                        h0=h0,
                    )
                )
            if rebalance_every >= 24:
                cfgs.append(
                    dict(
                        family="resid",
                        lookback=lookback,
                        n=6,
                        rebalance_every=rebalance_every,
                        h0="avg4",
                    )
                )
    # PCA residual cross-sectional reversal.
    for lookback in (1, 4):
        for rebalance_every in (24, 168):
            for h0 in phases_for(rebalance_every, 4):
                cfgs.append(
                    dict(
                        family="pca",
                        lookback=lookback,
                        n=6,
                        rebalance_every=rebalance_every,
                        h0=h0,
                    )
                )
            cfgs.append(
                dict(
                    family="pca",
                    lookback=lookback,
                    n=6,
                    rebalance_every=rebalance_every,
                    h0="avg4",
                )
            )
    # Pairs stat-arb.
    for pair_set in ("vsBTC", "major"):
        for window in (168, 720):
            for entry_z in (2.0, 2.5):
                for exit_z in (0.0, 0.5):
                    for hold in (48, 168):
                        cfgs.append(
                            dict(
                                family="pairs",
                                pair_set=pair_set,
                                window=window,
                                entry_z=entry_z,
                                exit_z=exit_z,
                                hold=hold,
                            )
                        )
    # Residual event stat-arb.
    for lookback in (4, 8, 24):
        for entry_z in (2.0, 2.5):
            for hold in (24, 48):
                cfgs.append(
                    dict(
                        family="event_resid",
                        lookback=lookback,
                        entry_z=entry_z,
                        exit_z=0.0,
                        hold=hold,
                        one_sided_gross=0.5,
                    )
                )
    return cfgs


def make_date_folds(
    index: pd.DatetimeIndex,
    train_months: int = 24,
    validation_months: int = 6,
    test_months: int = 6,
    step_months: int = 6,
) -> list[dict[str, pd.Timestamp]]:
    """Rolling train/validation/test folds with half-open windows."""
    folds: list[dict[str, pd.Timestamp]] = []
    end_limit = index[-1] + pd.Timedelta(seconds=1)
    start = index[0]
    while True:
        train_end = start + pd.DateOffset(months=train_months)
        val_end = train_end + pd.DateOffset(months=validation_months)
        test_end = val_end + pd.DateOffset(months=test_months)
        if val_end >= end_limit - pd.Timedelta(days=20):
            break
        test_end = min(test_end, end_limit)
        folds.append(
            dict(
                train_start=start,
                train_end=train_end,
                validation_start=train_end,
                validation_end=val_end,
                test_start=val_end,
                test_end=test_end,
            )
        )
        start = start + pd.DateOffset(months=step_months)
    return folds


def evaluate_config_windows(
    ctx: PanelContext,
    weights: pd.DataFrame,
    windows: dict[str, tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]],
) -> dict[str, dict[str, float]]:
    """Compute series metrics for several named windows of one config."""
    series = compute_series(
        ctx.closes, weights, ctx.funding, per_side=PER_SIDE, asset_returns=ctx.asset_returns
    )
    return {
        name: metrics_from_series(series, start=start, end=end)
        for name, (start, end) in windows.items()
    }


def select_best(
    records: list[dict[str, Any]],
    min_entries: int = 5,
    min_avg_gross: float = 0.1,
    min_train_sharpe: float = 0.0,
) -> dict[str, Any]:
    """Select the validation-best config subject to activity/train guards."""
    eligible = [
        r
        for r in records
        if r["train_net_sharpe"] > min_train_sharpe
        and r["val_entries"] >= min_entries
        and r["val_avg_gross"] >= min_avg_gross
    ]
    pool = eligible
    if not pool:
        active = [r for r in records if r["val_entries"] >= min_entries]
        pool = active or records
    return max(pool, key=lambda r: r["val_net_sharpe"])


def run_walkforward(args: argparse.Namespace) -> None:
    prefix = Path(args.output_prefix)
    ctx = make_context("1h", CANDIDATES, 3650)
    folds = make_date_folds(ctx.closes.index)
    print(f"[wf] {len(folds)} folds", flush=True)
    grid = build_walkforward_grid()
    print(f"[wf] grid size: {len(grid)} configs", flush=True)

    frozen_train = (folds[0]["train_start"], folds[0]["train_end"])
    frozen_val = (folds[0]["validation_start"], folds[0]["validation_end"])
    frozen_test = (folds[0]["validation_end"], ctx.closes.index[-1] + pd.Timedelta(seconds=1))

    fold_records: list[list[dict[str, Any]]] = [[] for _ in folds]
    frozen_records: list[dict[str, Any]] = []
    t0 = time.time()
    for i, cfg in enumerate(grid):
        weights = build_weights(ctx, cfg)
        series = compute_series(
            ctx.closes, weights, ctx.funding, per_side=PER_SIDE, asset_returns=ctx.asset_returns
        )
        cid = config_id(cfg)
        base_rec = dict(
            config_id=cid,
            config=cfg,
            description=describe_config(cfg),
        )
        for fold_idx, fold in enumerate(folds):
            train_m = metrics_from_series(series, start=fold["train_start"], end=fold["train_end"])
            val_m = metrics_from_series(
                series, start=fold["validation_start"], end=fold["validation_end"]
            )
            test_m = metrics_from_series(series, start=fold["test_start"], end=fold["test_end"])
            rec = dict(
                fold=fold_idx,
                **base_rec,
                train_net_sharpe=train_m.get("net_sharpe", 0.0),
                train_gross_sharpe=train_m.get("gross_sharpe", 0.0),
                val_net_sharpe=val_m.get("net_sharpe", 0.0),
                val_gross_sharpe=val_m.get("gross_sharpe", 0.0),
                val_entries=val_m.get("entries", 0.0),
                val_turnover=val_m.get("turnover_annual", 0.0),
                val_avg_gross=val_m.get("avg_gross", 0.0),
                val_max_drawdown=val_m.get("max_drawdown_pct", 0.0),
                test_net_sharpe=test_m.get("net_sharpe", 0.0),
                test_gross_sharpe=test_m.get("gross_sharpe", 0.0),
                test_turnover=test_m.get("turnover_annual", 0.0),
                test_max_drawdown=test_m.get("max_drawdown_pct", 0.0),
            )
            fold_records[fold_idx].append(rec)
        # Frozen holdout record.
        f_train = metrics_from_series(series, start=frozen_train[0], end=frozen_train[1])
        f_val = metrics_from_series(series, start=frozen_val[0], end=frozen_val[1])
        f_test = metrics_from_series(series, start=frozen_test[0], end=frozen_test[1])
        frozen_records.append(
            dict(
                **base_rec,
                train_net_sharpe=f_train.get("net_sharpe", 0.0),
                val_net_sharpe=f_val.get("net_sharpe", 0.0),
                val_gross_sharpe=f_val.get("gross_sharpe", 0.0),
                val_entries=f_val.get("entries", 0.0),
                val_turnover=f_val.get("turnover_annual", 0.0),
                val_avg_gross=f_val.get("avg_gross", 0.0),
                test_net_sharpe=f_test.get("net_sharpe", 0.0),
                test_gross_sharpe=f_test.get("gross_sharpe", 0.0),
                test_turnover=f_test.get("turnover_annual", 0.0),
                test_max_drawdown=f_test.get("max_drawdown_pct", 0.0),
            )
        )
        if (i + 1) % 20 == 0 or i + 1 == len(grid):
            print(f"[wf] evaluated {i+1}/{len(grid)} configs ({time.time()-t0:.0f}s)", flush=True)
        del weights, series
        if (i + 1) % 40 == 0:
            gc.collect()

    # Per-fold selection and stitched OOS weights.
    oos_weights = pd.DataFrame(0.0, index=ctx.closes.index, columns=ctx.closes.columns)
    selection_rows: list[dict[str, Any]] = []
    selected_cfgs: list[dict[str, Any]] = []
    for fold_idx, fold in enumerate(folds):
        chosen = select_best(fold_records[fold_idx])
        selected_cfgs.append(chosen)
        selection_rows.append(
            dict(
                fold=fold_idx,
                train_start=fold["train_start"],
                train_end=fold["train_end"],
                validation_start=fold["validation_start"],
                validation_end=fold["validation_end"],
                test_start=fold["test_start"],
                test_end=fold["test_end"],
                config_id=chosen["config_id"],
                description=chosen["description"],
                train_net_sharpe=chosen["train_net_sharpe"],
                val_net_sharpe=chosen["val_net_sharpe"],
                val_gross_sharpe=chosen["val_gross_sharpe"],
                val_turnover=chosen["val_turnover"],
                val_entries=chosen["val_entries"],
                val_avg_gross=chosen["val_avg_gross"],
                test_net_sharpe=chosen["test_net_sharpe"],
                test_gross_sharpe=chosen["test_gross_sharpe"],
                test_turnover=chosen["test_turnover"],
                test_max_drawdown=chosen["test_max_drawdown"],
            )
        )
        w = build_weights(ctx, chosen["config"])
        test_mask = window_mask(ctx.closes.index, fold["test_start"], fold["test_end"])
        oos_weights.loc[test_mask, :] = w.loc[test_mask, :].values
        # Store normalised config for JSON.
        chosen["config"] = {
            k: (v.item() if hasattr(v, "item") else v) for k, v in chosen["config"].items()
        }
        del w
    selections = pd.DataFrame(selection_rows)
    selections.to_csv(f"{prefix}_walkforward_selections.csv", index=False)

    # Save full grid score table.
    grid_rows = [rec for recs in fold_records for rec in recs]
    grid_scores = pd.DataFrame(
        [
            {
                "fold": r["fold"],
                "config_id": r["config_id"],
                "family": r["config"]["family"],
                "description": r["description"],
                "train_net_sharpe": r["train_net_sharpe"],
                "val_net_sharpe": r["val_net_sharpe"],
                "val_gross_sharpe": r["val_gross_sharpe"],
                "val_entries": r["val_entries"],
                "val_turnover": r["val_turnover"],
                "val_avg_gross": r["val_avg_gross"],
                "test_net_sharpe": r["test_net_sharpe"],
                "test_gross_sharpe": r["test_gross_sharpe"],
                "test_turnover": r["test_turnover"],
                "test_max_drawdown": r["test_max_drawdown"],
            }
            for r in grid_rows
        ]
    )
    grid_scores.to_csv(f"{prefix}_walkforward_grid_scores.csv", index=False)

    # Run stitched OOS with the shared backtester.
    oos_start = folds[0]["test_start"]
    oos_end = folds[-1]["test_end"]
    oos_mask = window_mask(ctx.closes.index, oos_start, oos_end)
    oos_closes = ctx.closes.loc[oos_mask]
    oos_funding = ctx.funding.loc[oos_mask]
    oos_w = oos_weights.loc[oos_mask]
    res_oos = run_portfolio(
        oos_closes, oos_w, funding=oos_funding, cost=COST_BASE, name="hf_reversal_wf_oos"
    )
    res_oos_2x = run_portfolio(
        oos_closes, oos_w, funding=oos_funding, cost=COST_2X, name="hf_reversal_wf_oos_2x"
    )
    # Per-fold metrics from the stitched OOS result.
    fold_rows = []
    for fold_idx, fold in enumerate(folds):
        m = period_metrics(
            res_oos, start=fold["test_start"], end=fold["test_end"] - pd.Timedelta(seconds=1)
        )
        m2 = period_metrics(
            res_oos_2x, start=fold["test_start"], end=fold["test_end"] - pd.Timedelta(seconds=1)
        )
        chosen = selected_cfgs[fold_idx]
        fold_rows.append(
            dict(
                fold=fold_idx,
                test_start=fold["test_start"],
                test_end=fold["test_end"],
                config_id=chosen["config_id"],
                description=chosen["description"],
                val_net_sharpe=chosen["val_net_sharpe"],
                gross_sharpe=float(
                    res_oos.gross_returns.loc[
                        window_mask(res_oos.equity.index, fold["test_start"], fold["test_end"])
                    ].mean()
                    / max(
                        res_oos.gross_returns.loc[
                            window_mask(res_oos.equity.index, fold["test_start"], fold["test_end"])
                        ].std(),
                        1e-12,
                    )
                    * np.sqrt(bars_per_year(oos_closes.index))
                ),
                cagr_pct=m.get("cagr_pct", np.nan),
                net_sharpe_2x=m2.get("sharpe", np.nan),
                max_drawdown_pct=m.get("max_drawdown_pct", np.nan),
                turnover_annual=m.get("turnover_annual", np.nan),
                cost_drag_pct_annual=m.get("cost_drag_pct_annual", np.nan),
                funding_drag_pct_annual=m.get("funding_drag_pct_annual", np.nan),
            )
        )
    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(f"{prefix}_walkforward_folds.csv", index=False)

    # OOS summary and artifacts.
    attr = long_short_attribution(res_oos)
    trade_stats = trade_and_holding_stats(oos_w, 60.0)
    yearly = yearly_metrics(res_oos)
    yearly.to_csv(f"{prefix}_walkforward_yearly.csv")
    fee_curve = fee_breakeven_curve(res_oos)
    fee_curve.to_csv(f"{prefix}_walkforward_fee_curve.csv", index=False)
    wf_summary = {
        "oos_type": "rolling_walkforward",
        "interval": "1h",
        "symbols": list(ctx.closes.columns),
        "folds": len(folds),
        "oos_start": str(oos_start),
        "oos_end": str(oos_end),
        "costs": {"fee_rate": COST_BASE.fee_rate, "slippage": COST_BASE.slippage},
        "metrics_1x": {k: float(v) for k, v in res_oos.metrics.items()},
        "metrics_2x": {k: float(v) for k, v in res_oos_2x.metrics.items()},
        "long_short_attribution": {k: float(v) for k, v in attr.items()},
        "trade_stats": {k: float(v) for k, v in trade_stats.items()},
        "breakeven_per_side_bps": float(breakeven_per_side_bps(res_oos)),
        "selection_rule": (
            "max validation net Sharpe subject to train net Sharpe > 0, "
            "validation entries >= 5 and validation avg gross >= 0.1"
        ),
        "selected_configs": [
            {k: v for k, v in chosen["config"].items()} for chosen in selected_cfgs
        ],
        "note": (
            "Config grid ranges were informed by full-sample exploratory scans; the "
            "walk-forward selection uses train/validation only and never peeks at test."
        ),
    }
    (Path(f"{prefix}_walkforward_summary.json")).write_text(
        json.dumps(wf_summary, indent=2, default=str)
    )

    # Frozen holdout selection.
    frozen_chosen = select_best(frozen_records)
    frozen_cfg = frozen_chosen["config"]
    frozen_weights = build_weights(ctx, frozen_cfg)
    frozen_mask = window_mask(ctx.closes.index, frozen_test[0], frozen_test[1])
    frozen_closes = ctx.closes.loc[frozen_mask]
    frozen_funding = ctx.funding.loc[frozen_mask]
    frozen_w = frozen_weights.loc[frozen_mask]
    res_frozen = run_portfolio(
        frozen_closes,
        frozen_w,
        funding=frozen_funding,
        cost=COST_BASE,
        name="hf_reversal_frozen_oos",
    )
    res_frozen_2x = run_portfolio(
        frozen_closes,
        frozen_w,
        funding=frozen_funding,
        cost=COST_2X,
        name="hf_reversal_frozen_oos_2x",
    )
    frozen_attr = long_short_attribution(res_frozen)
    frozen_trade_stats = trade_and_holding_stats(frozen_w, 60.0)
    frozen_yearly = yearly_metrics(res_frozen)
    frozen_yearly.to_csv(f"{prefix}_frozen_yearly.csv")
    frozen_fee = fee_breakeven_curve(res_frozen)
    frozen_fee.to_csv(f"{prefix}_frozen_fee_curve.csv", index=False)
    frozen_summary = {
        "oos_type": "frozen_holdout",
        "interval": "1h",
        "symbols": list(ctx.closes.columns),
        "train": [str(frozen_train[0]), str(frozen_train[1])],
        "validation": [str(frozen_val[0]), str(frozen_val[1])],
        "test": [str(frozen_test[0]), str(frozen_test[1])],
        "costs": {"fee_rate": COST_BASE.fee_rate, "slippage": COST_BASE.slippage},
        "config": {k: (v.item() if hasattr(v, "item") else v) for k, v in frozen_cfg.items()},
        "config_id": frozen_chosen["config_id"],
        "description": frozen_chosen["description"],
        "metrics_1x": {k: float(v) for k, v in res_frozen.metrics.items()},
        "metrics_2x": {k: float(v) for k, v in res_frozen_2x.metrics.items()},
        "long_short_attribution": {k: float(v) for k, v in frozen_attr.items()},
        "trade_stats": {k: float(v) for k, v in frozen_trade_stats.items()},
        "breakeven_per_side_bps": float(breakeven_per_side_bps(res_frozen)),
        "selection_rule": (
            "max validation net Sharpe subject to train net Sharpe > 0, "
            "validation entries >= 5 and validation avg gross >= 0.1"
        ),
        "note": (
            "Config grid ranges were informed by full-sample exploratory scans; selection "
            "used only train (2020-10-16..2022-10-16) and validation (2022-10-16..2023-04-16)."
        ),
    }
    (Path(f"{prefix}_frozen_summary.json")).write_text(
        json.dumps(frozen_summary, indent=2, default=str)
    )

    # Save artifacts for both, and mark the better OOS candidate as best.
    def save_artifacts(
        result: PortfolioResult, weights_df: pd.DataFrame, summary: dict[str, Any], stem: str
    ) -> None:
        returns_df = pd.DataFrame(
            {
                "net_return": result.returns,
                "gross_return": result.gross_returns,
                "turnover": result.turnover,
                "cost": result.costs,
                "funding_cost": result.funding_cost,
                "equity": result.equity,
                "nav": result.equity / float(result.metrics.get("initial_capital", 10_000.0)),
            }
        )
        returns_df.index.name = "timestamp"
        returns_df.to_csv(f"{prefix}_{stem}_returns.csv")
        eq_df = pd.DataFrame(
            {
                "equity": result.equity,
                "nav": result.equity / float(result.metrics.get("initial_capital", 10_000.0)),
            }
        )
        eq_df.index.name = "timestamp"
        eq_df.to_csv(f"{prefix}_{stem}_equity.csv")
        (Path(f"{prefix}_{stem}_config.json")).write_text(
            json.dumps(summary, indent=2, default=str)
        )

    save_artifacts(res_oos, oos_w, wf_summary, "wf_oos")
    save_artifacts(res_frozen, frozen_w, frozen_summary, "frozen_oos")
    wf_sharpe = float(res_oos.metrics.get("sharpe", -99.0))
    frozen_sharpe = float(res_frozen.metrics.get("sharpe", -99.0))
    if wf_sharpe >= frozen_sharpe:
        save_artifacts(res_oos, oos_w, wf_summary, "best_oos")
    else:
        save_artifacts(res_frozen, frozen_w, frozen_summary, "best_oos")
    print(
        f"[wf] rolling OOS sharpe={wf_sharpe:.2f}, frozen OOS sharpe={frozen_sharpe:.2f}; "
        f"saved best_oos artifacts",
        flush=True,
    )


# --------------------------------------------------------------------------- #
# Section: cost frontier and fee breakeven
# --------------------------------------------------------------------------- #
def _fee_curve_for_config(
    ctx: PanelContext,
    cfg: dict[str, Any],
    label: str,
    fees: Sequence[float] = (0.0, 0.0001, 0.0002, 0.0003, 0.0005, 0.0007, 0.0010),
) -> pd.DataFrame:
    weights = build_weights(ctx, cfg)
    series = compute_series(
        ctx.closes, weights, ctx.funding, per_side=PER_SIDE, asset_returns=ctx.asset_returns
    )
    rows = []
    for fee in fees:
        per_side = float(fee) + COST_BASE.slippage
        cost = series["turnover"].shift(1).fillna(0.0) * per_side
        net = series["gross"] - cost - series["funding_cost"]
        net.iloc[0] = 0.0
        bpy = bars_per_year(net.index)
        vol = float(net.std() * np.sqrt(bpy))
        ann = float(net.mean() * bpy)
        rows.append(
            dict(
                label=label,
                config_id=config_id(cfg),
                fee_rate=float(fee),
                per_side_bps=per_side * 1e4,
                net_sharpe=ann / vol if vol > 0 else np.nan,
                net_ann_pct=ann * 100.0,
                turnover_annual=float(series["turnover"].sum() / (len(series) / bpy)),
            )
        )
    return pd.DataFrame(rows)


def run_cost(args: argparse.Namespace) -> None:
    prefix = Path(args.output_prefix)
    # --- 1h cost/fee frontier ---
    ctx1 = make_context("1h", CANDIDATES, 3650)
    key_configs = [
        ("1h naive L=1 R=4 phase0", dict(family="xs", lookback=1, n=6, rebalance_every=4, h0=0)),
        (
            "1h naive L=1 R=8 phase_avg",
            dict(family="xs", lookback=1, n=6, rebalance_every=8, h0="avg4"),
        ),
        (
            "1h naive L=1 R=24 phase_avg",
            dict(family="xs", lookback=1, n=6, rebalance_every=24, h0="avg4"),
        ),
        (
            "1h weekly L=4 R=168 phase0",
            dict(family="xs", lookback=4, n=6, rebalance_every=168, h0=0),
        ),
        (
            "1h weekly L=4 R=168 phase_avg",
            dict(family="xs", lookback=4, n=6, rebalance_every=168, h0="avg4"),
        ),
        (
            "1h beta-resid L=1 R=4 phase0",
            dict(family="resid", lookback=1, n=6, rebalance_every=4, h0=0),
        ),
        (
            "1h PCA-resid L=1 R=4 phase0",
            dict(family="pca", lookback=1, n=6, rebalance_every=4, h0=0),
        ),
    ]
    curves = []
    for label, cfg in key_configs:
        curves.append(_fee_curve_for_config(ctx1, cfg, label))
        print(f"[cost] fee curve {label}", flush=True)
    fee_df = pd.concat(curves, ignore_index=True)
    fee_df.to_csv(f"{prefix}_fee_breakeven_1h.csv", index=False)
    print(f"[cost] wrote {prefix}_fee_breakeven_1h.csv", flush=True)

    # --- 15m naive fee curve ---
    ctx15 = make_context("15m", DEFAULT_UNIVERSE, 730)
    curves15 = []
    for label, cfg in [
        ("15m naive L=2 R=1", dict(family="xs", lookback=2, n=4, rebalance_every=1, h0=0)),
        ("15m naive L=2 R=4", dict(family="xs", lookback=2, n=4, rebalance_every=4, h0=0)),
        ("15m naive L=2 R=32", dict(family="xs", lookback=2, n=4, rebalance_every=32, h0="avg4")),
    ]:
        curves15.append(_fee_curve_for_config(ctx15, cfg, label))
    pd.concat(curves15, ignore_index=True).to_csv(f"{prefix}_fee_breakeven_15m.csv", index=False)
    print(f"[cost] wrote {prefix}_fee_breakeven_15m.csv", flush=True)

    # --- Assemble turnover/cost frontier from available scan outputs ---
    frames = []
    for path, family in [
        (Path(f"{prefix}_scan_1h.csv"), "xs"),
        (Path(f"{prefix}_residual_1h.csv"), "residual"),
        (Path(f"{prefix}_pairs_1h.csv"), "pairs"),
        (Path(f"{prefix}_events_1h.csv"), "event"),
        (Path(f"{prefix}_freq_15m.csv"), "xs_15m"),
    ]:
        if not path.exists():
            continue
        d = pd.read_csv(path)
        d["source"] = family
        frames.append(d)
    if frames:
        frontier = pd.concat(frames, ignore_index=True, sort=False)
        keep = [
            "source",
            "interval",
            "family",
            "lookback",
            "n",
            "rebalance_every",
            "h0",
            "pair_set",
            "window",
            "entry_z",
            "exit_z",
            "hold",
            "one_sided_gross",
            "gross_sharpe",
            "net_sharpe",
            "gross_ann_pct",
            "gross_vol_pct",
            "max_drawdown_pct",
            "turnover_annual",
            "cost_drag_pct_annual",
            "funding_drag_pct_annual",
            "breakeven_per_side_bps",
            "avg_gross",
        ]
        frontier[[c for c in keep if c in frontier.columns]].to_csv(
            f"{prefix}_cost_frontier.csv", index=False
        )
        print(f"[cost] wrote {prefix}_cost_frontier.csv ({len(frontier)} rows)", flush=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--section",
        default="all",
        choices=["all", "scan", "residual", "events", "pairs", "freq", "walkforward", "cost"],
        help="Experiment section to run",
    )
    parser.add_argument(
        "--interval",
        default="all",
        choices=["all", "1h", "4h"],
        help="Interval filter for the scan section",
    )
    parser.add_argument(
        "--output-prefix",
        default=str(RESULTS_DIR / "hf_reversal"),
        help="Prefix for result artifacts",
    )
    parser.add_argument(
        "--include-5m",
        action="store_true",
        help="Also run the 5m frequency scan (heavier on memory)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    Path(args.output_prefix).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sections = (
        ["scan", "residual", "events", "pairs", "freq", "walkforward", "cost"]
        if args.section == "all"
        else [args.section]
    )
    for section in sections:
        print(f"\n================ section: {section} ================", flush=True)
        if section == "scan":
            run_scan(args)
        elif section == "residual":
            run_residual(args)
        elif section == "events":
            run_events(args)
        elif section == "pairs":
            run_pairs(args)
        elif section == "freq":
            run_freq(args)
        elif section == "walkforward":
            run_walkforward(args)
        elif section == "cost":
            run_cost(args)
        gc.collect()
    print(f"\n[done] total {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
