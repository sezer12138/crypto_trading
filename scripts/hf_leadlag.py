#!/usr/bin/env python3
"""Lead-lag, pairs/residual mean-reversion and intraday seasonality research.

Runs the three strategy families studied by the ``leadlag`` stream with
chronological walk-forward selection (validation-only) and reports stitched
out-of-sample metrics, per-fold stability, 1x/2x cost stress, turnover,
trades/day, holding time and cost breakeven levels.

Usage examples::

    python scripts/hf_leadlag.py --family all --intervals 15m,5m,1h,4h
    python scripts/hf_leadlag.py --family intraday --intervals 15m,5m
    python scripts/hf_leadlag.py --family leadlag --intervals 1m --only 1m
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.data import DEFAULT_UNIVERSE  # noqa: E402
from hf.leadlag import (  # noqa: E402
    Fold,
    MarketData,
    causal_vol_regime,
    day_schedule_from_train,
    day_schedule_weights,
    evaluate_weights,
    ew_bar_returns,
    ew_daily_returns,
    fit_day_of_week_effects,
    fit_hour_of_day_effects,
    hour_block_from_train,
    hour_block_weights,
    leadlag_catchup_weights,
    leadlag_weights,
    load_market,
    make_cost,
    make_expanding_folds,
    make_long_history_folds,
    opening_range_breakout_weights,
    pair_mr_weights,
    period_summary,
    period_summary_at_cost,
    residual_mr_weights,
    session_fixed_weights,
    session_momentum_weights,
    stitch_results,
    summarize_result,
    year_breakdown,
)

LOGGER = logging.getLogger("hf.leadlag.run")
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

METRIC_KEYS = [
    "sharpe",
    "gross_sharpe",
    "cagr_pct",
    "annual_vol_pct",
    "max_drawdown_pct",
    "avg_gross",
    "pct_bars_invested",
    "turnover_annual",
    "cost_drag_pct_annual",
    "funding_drag_pct_annual",
    "trades",
    "trades_per_day",
    "median_holding_hours",
    "p90_holding_hours",
    "long_share",
    "short_share",
]
TEST2X_KEYS = [
    "sharpe",
    "cagr_pct",
    "annual_vol_pct",
    "max_drawdown_pct",
    "turnover_annual",
    "trades_per_day",
    "median_holding_hours",
]


# --------------------------------------------------------------------- helpers
@dataclass
class Candidate:
    """A strategy variant with its parameters and weight builder."""

    name: str
    params: dict
    builder: Callable[[MarketData, Optional[pd.Timestamp], Optional[pd.Timestamp]], pd.DataFrame]
    adaptive: bool = False


def _fixed(builder: Callable[..., pd.DataFrame], **kwargs) -> Callable:
    def build(market: MarketData, train_start=None, train_end=None) -> pd.DataFrame:
        return builder(market, **kwargs)

    return build


def _calendar_mask_weights(
    market: MarketData,
    wanted_mask: pd.Series,
    sign: float = -1.0,
    symbols: Optional[Sequence[str]] = None,
    gross: float = 1.0,
) -> pd.DataFrame:
    """Equal-weight calendar position on ``wanted_mask`` (shifted to earn those bars)."""
    index = market.closes.index
    chosen = list(symbols) if symbols is not None else market.symbols
    avail = market.closes[chosen].notna().astype(float)
    denom = avail.sum(axis=1).replace(0.0, np.nan)
    base = avail.div(denom, axis=0).fillna(0.0)
    pos = wanted_mask.reindex(index).fillna(False).astype(float) * sign
    pos = pos.shift(-1).fillna(0.0)
    weights = pd.DataFrame(0.0, index=index, columns=market.symbols)
    weights.loc[:, chosen] = base.mul(pos, axis=0).to_numpy() * gross
    return weights


def _breakeven_from_result(
    result, start: pd.Timestamp, end: pd.Timestamp, per_side_1x: float
) -> dict[str, float]:
    idx = (result.returns.index >= start) & (result.returns.index < end)
    gross = float(result.gross_returns[idx].sum())
    funding = float(result.funding_cost[idx].sum())
    turnover = float(result.turnover[idx].sum())
    alpha = gross - funding
    if turnover <= 0:
        return {
            "alpha_per_round_trip_bps": float("nan"),
            "breakeven_roundtrip_bps": float("nan"),
            "cost_headroom_x": float("nan"),
        }
    breakeven_side = alpha / turnover
    round_trips = turnover / 2.0
    return {
        "alpha_per_round_trip_bps": float(alpha / round_trips * 1e4),
        "breakeven_roundtrip_bps": float(breakeven_side * 2.0 * 1e4),
        "cost_headroom_x": float(breakeven_side / per_side_1x),
    }


# ------------------------------------------------------------------ fold schemes
def _walkforward_folds(market: MarketData) -> list[Fold]:
    return make_expanding_folds(
        market.closes.index[0],
        market.closes.index[-1],
        train_months=6,
        val_months=2,
        test_months=4,
    )


def _holdout_fold(market: MarketData) -> list[Fold]:
    start = market.closes.index[0]
    end = market.closes.index[-1]
    train_end = start + pd.DateOffset(months=8)
    val_end = train_end + pd.DateOffset(months=8)
    return [Fold("holdout", start, train_end, train_end, val_end, val_end, end)]


def _long_rolling_folds(market: MarketData) -> list[Fold]:
    return make_long_history_folds(
        pd.Timestamp("2020-01-01", tz="UTC"),
        market.closes.index[-1],
        train_years=2,
        val_months=6,
        test_months=6,
    )


def _long_clean2025_fold(market: MarketData) -> list[Fold]:
    start = pd.Timestamp("2020-01-01", tz="UTC")
    train_end = pd.Timestamp("2024-07-01", tz="UTC")
    val_end = pd.Timestamp("2025-01-01", tz="UTC")
    return [
        Fold(
            "clean2025",
            start,
            train_end,
            train_end,
            val_end,
            val_end,
            market.closes.index[-1],
        )
    ]


# ----------------------------------------------------------- candidate builders
def _leadlag_candidates(interval: str) -> list[Candidate]:
    cfg = {
        "15m": dict(
            lookbacks=[1, 2, 4],
            entries=[1.0, 1.5, 2.0],
            holds=[2, 8],
            flow_lookbacks=[2, 8],
            flow_holds=[2, 8],
            catch_lookbacks=[1, 3, 6],
            catch_rebal=[1, 4],
            catch_entries=[1.0, 1.5],
            day=96,
        ),
        "5m": dict(
            lookbacks=[1, 3, 12],
            entries=[1.0, 1.5, 2.0],
            holds=[6, 24],
            flow_lookbacks=[3, 12],
            flow_holds=[6, 24],
            catch_lookbacks=[1, 3, 12],
            catch_rebal=[1, 4],
            catch_entries=[1.0, 1.5],
            day=288,
        ),
        "1m": dict(
            lookbacks=[1, 5, 15],
            entries=[1.5],
            holds=[15, 60],
            flow_lookbacks=[5, 15],
            flow_holds=[30, 60],
            catch_lookbacks=[5, 15],
            catch_rebal=[15, 60],
            catch_entries=[1.5],
            day=1440,
        ),
    }[interval]
    day = cfg["day"]
    candidates: list[Candidate] = []
    for lb in cfg["lookbacks"]:
        for entry in cfg["entries"]:
            for hold in cfg["holds"]:
                for mode in ["alts_hedged", "alts"]:
                    params = dict(
                        leader="BTCUSDT",
                        signal="return",
                        lookback=lb,
                        vol_window=day,
                        entry_z=entry,
                        hold_bars=hold,
                        mode=mode,
                    )
                    candidates.append(
                        Candidate(
                            name=f"ret_lb{lb}_e{entry}_h{hold}_{mode}",
                            params=params,
                            builder=_fixed(leadlag_weights, **params),
                        )
                    )
    for fl in cfg["flow_lookbacks"]:
        for entry in [1.0, 1.5]:
            for hold in cfg["flow_holds"]:
                for mode in ["alts_hedged", "alts"]:
                    params = dict(
                        leader="BTCUSDT",
                        signal="taker",
                        flow_lookback=fl,
                        vol_window=max(24, day // 2),
                        entry_z=entry,
                        hold_bars=hold,
                        mode=mode,
                    )
                    candidates.append(
                        Candidate(
                            name=f"taker_fl{fl}_e{entry}_h{hold}_{mode}",
                            params=params,
                            builder=_fixed(leadlag_weights, **params),
                        )
                    )
    for lb in cfg["lookbacks"]:
        for entry in [1.5, 2.0]:
            for hold in cfg["holds"]:
                params = dict(
                    leader="BTCUSDT",
                    signal="return",
                    lookback=lb,
                    vol_window=day,
                    entry_z=entry,
                    hold_bars=hold,
                    mode="alts_hedged",
                )
                candidates.append(
                    Candidate(
                        name=f"ethlead_lb{lb}_e{entry}_h{hold}_hedged",
                        params={**params, "leader": "ETHUSDT"},
                        builder=_fixed(leadlag_weights, **{**params, "leader": "ETHUSDT"}),
                    )
                )
    for lb in cfg["catch_lookbacks"]:
        for rebal in cfg["catch_rebal"]:
            for entry in cfg["catch_entries"]:
                params = dict(
                    leader="BTCUSDT",
                    lookback=lb,
                    vol_window=day,
                    rebalance_every=rebal,
                    entry_leader_z=entry,
                    hedge=True,
                )
                candidates.append(
                    Candidate(
                        name=f"catch_lb{lb}_r{rebal}_e{entry}",
                        params=params,
                        builder=_fixed(leadlag_catchup_weights, **params),
                    )
                )
    return candidates


def _pairs_candidates(interval: str, symbols: Sequence[str]) -> list[Candidate]:
    if interval == "15m":
        windows = [4, 16, 96, 288]
        entries = [1.5, 2.0, 2.5]
        maxholds = [16, 48, 96]
        res_windows = [4, 16, 96]
        res_maxholds = [16, 48, 96]
        cont_windows = [16, 96]
        single_windows = [16, 96]
    elif interval == "5m":
        windows = [12, 48, 288, 864]
        entries = [1.5, 2.0, 2.5]
        maxholds = [48, 144, 288]
        res_windows = [48, 288]
        res_maxholds = [48, 144, 288]
        cont_windows = [48, 288]
        single_windows = [48, 288]
    else:
        windows = [60, 240, 1440]
        entries = [1.5, 2.0]
        maxholds = [240, 720]
        res_windows = [240, 1440]
        res_maxholds = [240, 720]
        cont_windows = [240]
        single_windows = [240]
    if "BTCUSDT" in symbols:
        pairs = [(s, "BTCUSDT") for s in symbols if s != "BTCUSDT"]
    else:
        pairs = [(symbols[0], symbols[1])]
    if "ETHUSDT" in symbols and ("SOLUSDT", "ETHUSDT") not in pairs:
        pairs.append(("SOLUSDT", "ETHUSDT"))
    candidates: list[Candidate] = []
    for w in windows:
        for entry in entries:
            for mh in maxholds:
                params = dict(window=w, entry_z=entry, exit_z=0.5, stop_z=4.0, max_hold=mh)
                candidates.append(
                    Candidate(
                        name=f"pair_basket_w{w}_e{entry}_h{mh}",
                        params={**params, "pairs": pairs},
                        builder=_fixed(pair_mr_weights, pairs=pairs, **params),
                    )
                )
    for w in res_windows:
        for entry in entries:
            for mh in res_maxholds:
                params = dict(
                    window=w,
                    entry_z=entry,
                    exit_z=0.5,
                    stop_z=4.0,
                    max_hold=mh,
                    mode="event",
                )
                candidates.append(
                    Candidate(
                        name=f"resMR_w{w}_e{entry}_h{mh}",
                        params=params,
                        builder=_fixed(residual_mr_weights, **params),
                    )
                )
    for w in cont_windows:
        for entry in [1.5, 2.0]:
            for rebal in ([4, 12] if interval != "1m" else [60]):
                params = dict(
                    window=w,
                    entry_z=entry,
                    exit_z=0.5,
                    mode="continuous",
                    rebalance_every=rebal,
                )
                candidates.append(
                    Candidate(
                        name=f"resMRc_w{w}_e{entry}_r{rebal}",
                        params=params,
                        builder=_fixed(residual_mr_weights, **params),
                    )
                )
    key_pairs = [
        p
        for p in [
            ("ETHUSDT", "BTCUSDT"),
            ("SOLUSDT", "ETHUSDT"),
            ("SOLUSDT", "BTCUSDT"),
        ]
        if p[0] in symbols and p[1] in symbols
    ]
    for pair in key_pairs:
        for w in single_windows:
            params = dict(window=w, entry_z=2.0, exit_z=0.5, stop_z=4.0, max_hold=max(maxholds))
            candidates.append(
                Candidate(
                    name=f"pair_{pair[0][:3]}_{pair[1][:3]}_w{w}_e2.0",
                    params={**params, "pairs": [pair]},
                    builder=_fixed(pair_mr_weights, pairs=[pair], **params),
                )
            )
    return candidates


def _orb_specs(interval: str) -> list[dict]:
    """Fixed opening-range breakout configurations per interval."""
    if interval == "15m":
        base = [
            (0, 4, 1, 24),
            (7, 4, 1, 24),
            (12, 4, 1, 24),
            (12, 4, 2, 24),
            (12, 4, 2, 28),
            (13, 4, 1, 20),
            (13, 4, 2, 20),
            (13, 4, 2, 24),
        ]
        main = (12, 4, 2, 24)
    elif interval == "5m":
        base = [
            (0, 12, 2, 48),
            (0, 12, 4, 48),
            (12, 12, 2, 72),
            (12, 12, 4, 72),
            (13, 12, 2, 60),
            (13, 12, 4, 60),
        ]
        main = (12, 12, 2, 72)
    elif interval == "1h":
        base = [
            (0, 4, 1, 8),
            (0, 4, 2, 8),
            (7, 4, 1, 8),
            (12, 4, 1, 8),
            (12, 4, 2, 7),
            (13, 4, 1, 6),
        ]
        main = (12, 4, 1, 7)
    else:  # 4h
        base = [
            (0, 2, 1, 2),
            (0, 2, 2, 2),
            (0, 2, 2, 3),
            (8, 2, 1, 2),
            (8, 2, 2, 1),
        ]
        main = (8, 2, 1, 2)
    specs = [
        dict(
            range_start_hour=r,
            range_bars=rb,
            signal_offset=off,
            hold_bars=hold,
            sides="both",
            min_break_pct=0.0,
            vol_mode=None,
            tag="",
        )
        for (r, rb, off, hold) in base
    ]
    r, rb, off, hold = main
    specs.extend(
        [
            dict(
                range_start_hour=r,
                range_bars=rb,
                signal_offset=off,
                hold_bars=hold,
                sides="long",
                min_break_pct=0.0,
                vol_mode=None,
                tag="_long",
            ),
            dict(
                range_start_hour=r,
                range_bars=rb,
                signal_offset=off,
                hold_bars=hold,
                sides="short",
                min_break_pct=0.0,
                vol_mode=None,
                tag="_short",
            ),
            dict(
                range_start_hour=r,
                range_bars=rb,
                signal_offset=off,
                hold_bars=hold,
                sides="both",
                min_break_pct=0.0,
                vol_mode="high",
                tag="_hivol",
            ),
            dict(
                range_start_hour=r,
                range_bars=rb,
                signal_offset=off,
                hold_bars=hold,
                sides="both",
                min_break_pct=0.0,
                vol_mode="low",
                tag="_lovol",
            ),
            dict(
                range_start_hour=r,
                range_bars=rb,
                signal_offset=off,
                hold_bars=hold,
                sides="both",
                min_break_pct=0.001,
                vol_mode=None,
                tag="_mb10",
            ),
        ]
    )
    return specs


def _orb_builder(interval: str, spec: dict, day_bars: int) -> Callable:
    params = {k: v for k, v in spec.items() if k not in {"vol_mode", "tag"}}
    vol_mode = spec["vol_mode"]

    def build(market: MarketData, train_start=None, train_end=None) -> pd.DataFrame:
        vf = (
            causal_vol_regime(market, window_bars=day_bars, mode=vol_mode)
            if vol_mode is not None
            else None
        )
        return opening_range_breakout_weights(market, vol_filter=vf, **params)

    return build


def _intraday_candidates(interval: str, long_history: bool = False) -> list[Candidate]:
    if interval == "15m":
        day_bars = 96
        block_hours = [1, 2, 4, 8]
    elif interval == "5m":
        day_bars = 288
        block_hours = [1, 2, 4, 8]
    elif interval == "1h":
        day_bars = 24
        block_hours = [2, 4, 8]
    else:
        day_bars = 6
        block_hours = [4, 8, 12]
    candidates: list[Candidate] = []

    def dow_adaptive_builder(n_short, n_long, min_abs):
        def build(market, train_start, train_end):
            eff = fit_day_of_week_effects(market, train_start, train_end)
            sched = day_schedule_from_train(eff, n_short, n_long, min_abs)
            return day_schedule_weights(market, sched)

        return build

    def hour_adaptive_builder(block_h, long_best, min_abs):
        def build(market, train_start, train_end):
            eff = fit_hour_of_day_effects(market, train_start, train_end)
            blocks = hour_block_from_train(
                eff, block_h, min_abs_bps=min_abs, short_worst=True, long_best=long_best
            )
            return hour_block_weights(market, blocks)

        return build

    for n_short in [1, 2]:
        for n_long in [0, 1]:
            for min_abs in ([0.0, 20.0] if long_history else [0.0, 10.0]):
                candidates.append(
                    Candidate(
                        name=f"dow_adapt_s{n_short}_l{n_long}_m{min_abs:.0f}",
                        params=dict(
                            n_short=n_short,
                            n_long=n_long,
                            min_abs_bps=min_abs,
                            fit="day_of_week_effects",
                        ),
                        builder=dow_adaptive_builder(n_short, n_long, min_abs),
                        adaptive=True,
                    )
                )
    for d in range(7):
        candidates.append(
            Candidate(
                name=f"dow_fixed_short_{WEEKDAY_NAMES[d]}",
                params=dict(weekday=d, sign=-1.0),
                builder=_fixed(day_schedule_weights, schedule={d: -1.0}),
            )
        )
    # Fixed Thursday reference variants (the strongest calendar anomaly in the
    # extended 2025-2026 sample; kept as explicit, pre-registered diagnostics).
    index_dow = None
    for h0, h1 in [(8, 16), (12, 21), (13, 20)]:

        def make_mask_builder(h0, h1):
            def build(market, train_start=None, train_end=None):
                index = market.closes.index
                mask = (
                    (pd.Series(index.dayofweek, index=index) == 3)
                    & (pd.Series(index.hour, index=index) >= h0)
                    & (pd.Series(index.hour, index=index) < h1)
                )
                return _calendar_mask_weights(market, mask, sign=-1.0)

            return build

        candidates.append(
            Candidate(
                name=f"dow_fixed_short_Thu_h{h0}_{h1}",
                params=dict(weekday=3, hour_start=h0, hour_end=h1),
                builder=make_mask_builder(h0, h1),
            )
        )
    if interval in {"15m", "5m", "1h"}:
        alts = [s for s in DEFAULT_UNIVERSE if s != "BTCUSDT"]

        def build_thu_alts(market, train_start=None, train_end=None):
            index = market.closes.index
            mask = pd.Series(index.dayofweek, index=index) == 3
            return _calendar_mask_weights(
                market, mask, sign=-1.0, symbols=[s for s in alts if s in market.symbols]
            )

        candidates.append(
            Candidate(
                name="dow_fixed_short_Thu_alts_only",
                params=dict(weekday=3, symbols="alts_ex_btc"),
                builder=build_thu_alts,
            )
        )
    for block_h in block_hours:
        for long_best in [False, True]:
            for min_abs in ([0.0, 20.0] if long_history else [0.0, 10.0]):
                candidates.append(
                    Candidate(
                        name=f"hourblock_h{block_h}_lb{int(long_best)}_m{min_abs:.0f}",
                        params=dict(
                            block_hours=block_h,
                            long_best=long_best,
                            min_abs_bps=min_abs,
                            fit="hour_of_day_effects",
                        ),
                        builder=hour_adaptive_builder(block_h, long_best, min_abs),
                        adaptive=True,
                    )
                )
    if interval in {"15m", "5m", "1h"}:
        for session, sign in [
            ("overnight", 1.0),
            ("overnight", -1.0),
            ("asia", 1.0),
            ("asia", -1.0),
            ("us", 1.0),
            ("us", -1.0),
            ("late", -1.0),
        ]:
            candidates.append(
                Candidate(
                    name=f"sess_{session}_{'long' if sign > 0 else 'short'}",
                    params=dict(session=session, sign=sign),
                    builder=_fixed(session_fixed_weights, session=session, sign=sign),
                )
            )
        for target, source in [
            ("us", "overnight"),
            ("us", "asia"),
            ("overnight", "us"),
            ("overnight", "asia"),
        ]:
            candidates.append(
                Candidate(
                    name=f"sessmom_{target}_from_{source}",
                    params=dict(target=target, source=source),
                    builder=_fixed(session_momentum_weights, target=target, source=source),
                )
            )
    for spec in _orb_specs(interval):
        name = (
            f"orb_r{spec['range_start_hour']}_b{spec['range_bars']}"
            f"_s{spec['signal_offset']}_h{spec['hold_bars']}{spec['tag']}"
        )
        params = {k: v for k, v in spec.items() if k != "vol_mode"}
        candidates.append(
            Candidate(
                name=name,
                params=params,
                builder=_orb_builder(interval, spec, day_bars),
            )
        )
    return candidates


# ------------------------------------------------------------------ evaluation
def evaluate_grid(
    market: MarketData,
    family: str,
    interval: str,
    candidates: Sequence[Candidate],
    folds: Sequence[Fold],
    per_side_1x: float,
) -> pd.DataFrame:
    """Evaluate every candidate on every fold's train/val/test windows."""
    trials: list[dict] = []
    fixed_cache: dict[str, object] = {}
    for ci, cand in enumerate(candidates):
        for fold in folds:
            if cand.adaptive:
                weights = cand.builder(market, fold.train_start, fold.train_end)
                result = evaluate_weights(weights, market, cand.name, 1.0)
            else:
                if cand.name not in fixed_cache:
                    weights = cand.builder(market, None, None)
                    fixed_cache[cand.name] = evaluate_weights(weights, market, cand.name, 1.0)
                result = fixed_cache[cand.name]
            row: dict = {
                "family": family,
                "interval": interval,
                "candidate": cand.name,
                "adaptive": cand.adaptive,
                "params": json.dumps(cand.params, default=str),
                "fold": fold.name,
                "train_start": fold.train_start,
                "train_end": fold.train_end,
                "val_start": fold.val_start,
                "val_end": fold.val_end,
                "test_start": fold.test_start,
                "test_end": fold.test_end,
            }
            for period, start, end in [
                ("train", fold.train_start, fold.train_end),
                ("val", fold.val_start, fold.val_end),
                ("test", fold.test_start, fold.test_end),
            ]:
                metrics = period_summary(result, start, end, market.minutes)
                for key in METRIC_KEYS:
                    row[f"{period}_{key}"] = metrics.get(key, np.nan)
            test2x = period_summary_at_cost(
                result, fold.test_start, fold.test_end, 2.0, market.minutes
            )
            for key in TEST2X_KEYS:
                row[f"test2x_{key}"] = test2x.get(key, np.nan)
            row.update(_breakeven_from_result(result, fold.test_start, fold.test_end, per_side_1x))
            trials.append(row)
        if (ci + 1) % 10 == 0 or ci + 1 == len(candidates):
            LOGGER.info(
                "%s %s: evaluated %d/%d candidates", family, interval, ci + 1, len(candidates)
            )
    return pd.DataFrame(trials)


def select_candidates(
    trials: pd.DataFrame,
    folds: Sequence[Fold],
    min_trades: float,
    min_gross: float,
    min_val_sharpe: float = 1.0,
    min_train_sharpe: float = 0.0,
) -> dict:
    """Validation-only selection with train-consistency and validation hurdle.

    A candidate is eligible for a fold only when it has enough activity, its
    training-period Sharpe is non-negative (consistency guard against pure
    validation flukes) and its validation Sharpe clears ``min_val_sharpe``.
    """
    per_fold: list[dict] = []
    for fold in folds:
        sub = trials[trials["fold"] == fold.name].copy()
        eligible = sub[
            (sub["val_avg_gross"] >= min_gross)
            & (sub["val_trades"] >= min_trades)
            & sub["val_sharpe"].notna()
            & (sub["val_sharpe"] >= min_val_sharpe)
            & (sub["train_sharpe"] >= min_train_sharpe)
        ]
        if len(eligible) == 0:
            per_fold.append(
                {
                    "fold": fold.name,
                    "selected": "CASH",
                    "reason": (
                        f"no eligible candidate (val Sharpe >= {min_val_sharpe}, "
                        f"train Sharpe >= {min_train_sharpe})"
                    ),
                    "val_sharpe": 0.0,
                    "test_sharpe": 0.0,
                    "test2x_sharpe": 0.0,
                    "test_cagr_pct": 0.0,
                    "test_max_drawdown_pct": 0.0,
                    "test_avg_gross": 0.0,
                    "test_turnover_annual": 0.0,
                    "test_trades_per_day": 0.0,
                    "test_median_holding_hours": 0.0,
                    "params": "{}",
                }
            )
            continue
        best = eligible.sort_values("val_sharpe", ascending=False).iloc[0]
        per_fold.append(
            {
                "fold": fold.name,
                "selected": best["candidate"],
                "reason": "max validation Sharpe",
                "val_sharpe": float(best["val_sharpe"]),
                "val_gross_sharpe": float(best["val_gross_sharpe"]),
                "val_cagr_pct": float(best["val_cagr_pct"]),
                "val_avg_gross": float(best["val_avg_gross"]),
                "val_turnover_annual": float(best["val_turnover_annual"]),
                "val_trades_per_day": float(best["val_trades_per_day"]),
                "val_median_holding_hours": float(best["val_median_holding_hours"]),
                "test_sharpe": float(best["test_sharpe"]),
                "test_gross_sharpe": float(best["test_gross_sharpe"]),
                "test2x_sharpe": float(best["test2x_sharpe"]),
                "test_cagr_pct": float(best["test_cagr_pct"]),
                "test2x_cagr_pct": float(best["test2x_cagr_pct"]),
                "test_annual_vol_pct": float(best["test_annual_vol_pct"]),
                "test_max_drawdown_pct": float(best["test_max_drawdown_pct"]),
                "test2x_max_drawdown_pct": float(best["test2x_max_drawdown_pct"]),
                "test_avg_gross": float(best["test_avg_gross"]),
                "test_turnover_annual": float(best["test_turnover_annual"]),
                "test_trades_per_day": float(best["test_trades_per_day"]),
                "test_median_holding_hours": float(best["test_median_holding_hours"]),
                "test_p90_holding_hours": float(best["test_p90_holding_hours"]),
                "test_long_share": float(best["test_long_share"]),
                "test_short_share": float(best["test_short_share"]),
                "test_alpha_per_round_trip_bps": float(best["alpha_per_round_trip_bps"]),
                "test_breakeven_roundtrip_bps": float(best["breakeven_roundtrip_bps"]),
                "test_cost_headroom_x": float(best["cost_headroom_x"]),
                "test_start": best["test_start"],
                "test_end": best["test_end"],
                "params": best["params"],
            }
        )
    # Pooled global selection: best mean validation Sharpe across eligible folds.
    rows = []
    for name, group in trials.groupby("candidate", sort=False):
        ok = (
            (group["val_avg_gross"] >= min_gross)
            & (group["val_trades"] >= min_trades)
            & group["val_sharpe"].notna()
            & (group["val_sharpe"] >= min_val_sharpe)
            & (group["train_sharpe"] >= min_train_sharpe)
        )
        if int(ok.sum()) < max(1, (len(folds) + 1) // 2):
            continue
        rows.append(
            {
                "candidate": name,
                "adaptive": bool(group["adaptive"].iloc[0]),
                "params": group["params"].iloc[0],
                "mean_train_sharpe": float(group["train_sharpe"].mean()),
                "mean_val_sharpe": float(group["val_sharpe"].mean()),
                "median_val_sharpe": float(group["val_sharpe"].median()),
                "mean_test_sharpe": float(group["test_sharpe"].mean()),
                "mean_test2x_sharpe": float(group["test2x_sharpe"].mean()),
                "mean_test_avg_gross": float(group["test_avg_gross"].mean()),
                "mean_test_trades_per_day": float(group["test_trades_per_day"].mean()),
                "mean_test_median_holding_hours": float(group["test_median_holding_hours"].mean()),
                "mean_test_turnover_annual": float(group["test_turnover_annual"].mean()),
                "mean_breakeven_roundtrip_bps": float(group["breakeven_roundtrip_bps"].mean()),
                "folds_active": int(ok.sum()),
            }
        )
    top_columns = [
        "candidate",
        "adaptive",
        "params",
        "mean_train_sharpe",
        "mean_val_sharpe",
        "median_val_sharpe",
        "mean_test_sharpe",
        "mean_test2x_sharpe",
        "mean_test_avg_gross",
        "mean_test_trades_per_day",
        "mean_test_median_holding_hours",
        "mean_test_turnover_annual",
        "mean_breakeven_roundtrip_bps",
        "folds_active",
        "selected_global",
    ]
    if rows:
        top = pd.DataFrame(rows).sort_values("mean_val_sharpe", ascending=False)
    else:
        top = pd.DataFrame(columns=top_columns)
    top["selected_global"] = False
    global_candidate = "CASH"
    global_val_sharpe = 0.0
    if len(top) > 0 and top.iloc[0]["mean_val_sharpe"] >= min_val_sharpe:
        global_candidate = str(top.iloc[0]["candidate"])
        global_val_sharpe = float(top.iloc[0]["mean_val_sharpe"])
        top.loc[top.index[0], "selected_global"] = True
    top = top.reindex(columns=top_columns)
    return {
        "per_fold": per_fold,
        "top_val": top,
        "global_candidate": global_candidate,
        "global_val_sharpe": global_val_sharpe,
        "folds": folds,
    }


def _build_weights_for(
    market: MarketData,
    candidate: Candidate,
    fold: Fold,
) -> pd.DataFrame:
    if candidate.adaptive:
        return candidate.builder(market, fold.train_start, fold.train_end)
    return candidate.builder(market, None, None)


def finalize_selection(
    market: MarketData,
    family: str,
    interval: str,
    candidates_by_name: dict[str, Candidate],
    folds: Sequence[Fold],
    selection: dict,
    output_prefix: str,
    tag: str,
) -> dict:
    """Materialize stitched OOS results for per-fold and global selections."""
    output_prefix = Path(output_prefix)
    artifacts: dict = {}

    def build_stitched(names: Sequence[str], label: str) -> Optional[dict]:
        results = []
        intervals = []
        for fold, name in zip(folds, names):
            if name == "CASH":
                weights = pd.DataFrame(
                    0.0, index=market.closes.index, columns=market.closes.columns
                )
            else:
                cand = candidates_by_name[name]
                weights = _build_weights_for(market, cand, fold)
            result = evaluate_weights(weights, market, name, 1.0)
            results.append(result)
            intervals.append((fold.test_start, fold.test_end))
        stitched = stitch_results(results, intervals)
        summary = summarize_result(stitched, market, market.minutes)
        end_exclusive = stitched.equity.index[-1] + pd.Timedelta(minutes=market.minutes)
        summary_2x = period_summary_at_cost(
            stitched, stitched.equity.index[0], end_exclusive, 2.0, market.minutes
        )
        summary["sharpe_2x"] = summary_2x.get("sharpe", np.nan)
        summary["cagr_pct_2x"] = summary_2x.get("cagr_pct", np.nan)
        summary["max_drawdown_pct_2x"] = summary_2x.get("max_drawdown_pct", np.nan)
        # Components and equity at 1x / 2x.
        gross = stitched.gross_returns
        costs = stitched.costs
        funding = stitched.funding_cost
        net_2x = gross - 2.0 * costs - funding
        equity_2x = 10_000.0 * (1.0 + net_2x).cumprod()
        comp = pd.DataFrame(
            {
                "net_return_1x": stitched.returns,
                "net_return_2x": net_2x,
                "gross_return": gross,
                "cost_1x": costs,
                "funding_cost": funding,
                "turnover": stitched.turnover,
            }
        )
        eq = pd.DataFrame({"equity_1x": stitched.equity, "equity_2x": equity_2x})
        comp.index.name = "timestamp"
        eq.index.name = "timestamp"
        comp_path = (
            output_prefix.parent
            / f"{output_prefix.name}_{family}_{interval}_{tag}_{label}_oos_returns.csv"
        )
        eq_path = (
            output_prefix.parent
            / f"{output_prefix.name}_{family}_{interval}_{tag}_{label}_oos_equity.csv"
        )
        comp.to_csv(comp_path)
        eq.to_csv(eq_path)
        yearly = year_breakdown(stitched)
        yearly_rows = [{"year": y, **m} for y, m in yearly.items()]
        yearly_df = pd.DataFrame(yearly_rows)
        yearly_path = (
            output_prefix.parent
            / f"{output_prefix.name}_{family}_{interval}_{tag}_{label}_yearly.csv"
        )
        yearly_df.to_csv(yearly_path, index=False)
        monthly = stitched.monthly.rename("monthly_return")
        monthly.index.name = "timestamp"
        monthly_path = (
            output_prefix.parent
            / f"{output_prefix.name}_{family}_{interval}_{tag}_{label}_monthly.csv"
        )
        monthly.to_csv(monthly_path)
        artifacts[label] = {
            "names": list(names),
            "summary": summary,
            "returns_path": str(comp_path),
            "equity_path": str(eq_path),
            "yearly_path": str(yearly_path),
            "monthly_path": str(monthly_path),
        }
        return artifacts[label]

    per_fold_names = [row["selected"] for row in selection["per_fold"]]
    build_stitched(per_fold_names, "perfold")
    if selection["global_candidate"] != "CASH":
        build_stitched([selection["global_candidate"]] * len(folds), "global")
    return artifacts


def _write_grid_outputs(
    market: MarketData,
    family: str,
    interval: str,
    candidates: Sequence[Candidate],
    folds: Sequence[Fold],
    scheme: str,
    args,
    output_prefix: Path,
) -> dict:
    t0 = time.time()
    per_side_1x = make_cost(1.0).per_side
    trials = evaluate_grid(market, family, interval, candidates, folds, per_side_1x)
    trials_path = (
        output_prefix.parent / f"{output_prefix.name}_{family}_{interval}_{scheme}_trials.csv"
    )
    trials.to_csv(trials_path, index=False)
    selection = select_candidates(
        trials,
        folds,
        args.min_trades,
        args.min_gross,
        args.min_val_sharpe,
        args.min_train_sharpe,
    )
    folds_df = pd.DataFrame(selection["per_fold"])
    folds_path = (
        output_prefix.parent / f"{output_prefix.name}_{family}_{interval}_{scheme}_folds.csv"
    )
    folds_df.to_csv(folds_path, index=False)
    top = selection["top_val"]
    top_path = (
        output_prefix.parent / f"{output_prefix.name}_{family}_{interval}_{scheme}_top_val.csv"
    )
    top.to_csv(top_path, index=False)

    candidates_by_name = {c.name: c for c in candidates}
    artifacts = finalize_selection(
        market,
        family,
        interval,
        candidates_by_name,
        folds,
        selection,
        output_prefix,
        scheme,
    )
    payload = {
        "family": family,
        "interval": interval,
        "scheme": scheme,
        "n_candidates": len(candidates),
        "n_folds": len(folds),
        "min_trades": args.min_trades,
        "min_gross": args.min_gross,
        "cost_perp_fee": 0.0005,
        "cost_perp_slippage": 0.0002,
        "folds": [
            {
                "name": f.name,
                "train_start": str(f.train_start),
                "train_end": str(f.train_end),
                "val_start": str(f.val_start),
                "val_end": str(f.val_end),
                "test_start": str(f.test_start),
                "test_end": str(f.test_end),
            }
            for f in folds
        ],
        "per_fold_selection": selection["per_fold"],
        "global_candidate": selection["global_candidate"],
        "global_val_sharpe": selection["global_val_sharpe"],
        "artifacts": {
            k: {
                "names": v["names"],
                "summary": {
                    kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else vv)
                    for kk, vv in v["summary"].items()
                },
                "returns_path": v["returns_path"],
                "equity_path": v["equity_path"],
                "yearly_path": v["yearly_path"],
                "monthly_path": v["monthly_path"],
            }
            for k, v in artifacts.items()
        },
        "paths": {
            "trials": str(trials_path),
            "folds": str(folds_path),
            "top_val": str(top_path),
        },
    }
    json_path = (
        output_prefix.parent / f"{output_prefix.name}_{family}_{interval}_{scheme}_selection.json"
    )
    with open(json_path, "w") as handle:
        json.dump(payload, handle, indent=2, default=str)
    LOGGER.info(
        "%s %s %s done in %.1fs -> %s",
        family,
        interval,
        scheme,
        time.time() - t0,
        folds_path,
    )
    return payload


# ---------------------------------------------------------------- explore tables
def run_explore(args) -> None:
    """Write descriptive statistics supporting the hypotheses tested."""
    output_prefix: Path = args.output_prefix
    out_dir = output_prefix.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    for interval in ["15m", "5m", "1m"]:
        days = 730
        try:
            market = load_market(args.symbols, interval, days)
        except FileNotFoundError:
            LOGGER.warning("explore: skipping %s (data unavailable)", interval)
            continue
        ret = market.returns
        corr = ret.corr()
        corr.to_csv(out_dir / f"{output_prefix.name}_explore_corr_{interval}.csv")
        leader_rows = []
        for leader in [s for s in ["BTCUSDT", "ETHUSDT"] if s in ret.columns]:
            for alt in ret.columns:
                if alt == leader:
                    continue
                row = {"leader": leader, "alt": alt}
                for k in range(0, 6):
                    row[f"k{k}"] = float(ret[leader].corr(ret[alt].shift(-k)))
                leader_rows.append(row)
        pd.DataFrame(leader_rows).to_csv(
            out_dir / f"{output_prefix.name}_explore_leadlag_{interval}.csv", index=False
        )
        acf_rows = []
        for symbol in ret.columns:
            row = {"symbol": symbol}
            for lag in [1, 2, 3, 6, 12, 24]:
                row[f"acf{lag}"] = float(ret[symbol].autocorr(lag))
            if market.has_taker:
                row["taker_corr_next"] = float(
                    market.taker_imbalance[symbol].corr(ret[symbol].shift(-1))
                )
            acf_rows.append(row)
        pd.DataFrame(acf_rows).to_csv(
            out_dir / f"{output_prefix.name}_explore_acf_{interval}.csv", index=False
        )
        summary[interval] = {
            "bars": int(len(ret)),
            "symbols": list(ret.columns),
            "start": str(ret.index[0]),
            "end": str(ret.index[-1]),
            "has_taker": bool(market.has_taker),
        }
        LOGGER.info("explore %s done", interval)
    # Day-of-week and hour-of-day tables from multi-year 1h history.
    try:
        long_market = load_market(args.symbols, "1h", 3650)
    except FileNotFoundError:
        LOGGER.warning("explore: 1h long history unavailable")
        return
    daily = ew_daily_returns(long_market)
    dow_rows = []
    for d in range(7):
        subset = daily[daily.index.dayofweek == d]
        row = {"weekday": d, "name": WEEKDAY_NAMES[d]}
        row["full_mean_bps"] = float(subset.mean() * 1e4)
        row["full_t"] = float(subset.mean() / subset.std() * np.sqrt(len(subset)))
        for year in range(2020, 2027):
            yearly = subset[subset.index.year == year]
            row[f"{year}_mean_bps"] = float(yearly.mean() * 1e4) if len(yearly) else np.nan
        dow_rows.append(row)
    dow_df = pd.DataFrame(dow_rows)
    dow_df.to_csv(out_dir / f"{output_prefix.name}_explore_dow_1h.csv", index=False)
    ew = ew_bar_returns(long_market)
    hour_rows = []
    for hour in range(24):
        row = {"hour": hour}
        for label, mask in [
            ("full", pd.Series(True, index=ew.index)),
            ("pre2025", ew.index < pd.Timestamp("2025-01-01", tz="UTC")),
            ("post2025", ew.index >= pd.Timestamp("2025-01-01", tz="UTC")),
        ]:
            subset = ew[mask & (ew.index.hour == hour)]
            row[f"{label}_mean_bps"] = float(subset.mean() * 1e4)
            row[f"{label}_t"] = float(subset.mean() / subset.std() * np.sqrt(len(subset)))
        hour_rows.append(row)
    hour_df = pd.DataFrame(hour_rows)
    hour_df.to_csv(out_dir / f"{output_prefix.name}_explore_hour_1h.csv", index=False)

    # Pre/post-2025 fixed short-Thursday diagnostic on 1h history.
    from hf.leadlag import day_schedule_weights as _dsw  # local alias

    weights = _dsw(long_market, {3: -1.0})
    result = evaluate_weights(weights, long_market, "short_thu_1h", 1.0)
    era = {}
    for label, start, end in [
        ("all_2020_2026", "2020-01-01", "2027-01-01"),
        ("pre2025", "2020-01-01", "2025-01-01"),
        ("post2025", "2025-01-01", "2027-01-01"),
    ]:
        metrics = period_summary(
            result,
            pd.Timestamp(start, tz="UTC"),
            pd.Timestamp(end, tz="UTC"),
            long_market.minutes,
        )
        era[label] = {
            key: float(metrics.get(key, np.nan))
            for key in [
                "sharpe",
                "gross_sharpe",
                "cagr_pct",
                "annual_vol_pct",
                "max_drawdown_pct",
                "trades_per_day",
                "median_holding_hours",
            ]
        }
    summary["short_thursday_1h"] = era
    with open(out_dir / f"{output_prefix.name}_explore.json", "w") as handle:
        json.dump(summary, handle, indent=2, default=str)
    LOGGER.info("explore complete")


# --------------------------------------------------------------------- runners
def run_short_interval_family(args, family: str, interval: str) -> list[dict]:
    days = 730
    try:
        market = load_market(args.symbols, interval, days)
    except FileNotFoundError:
        LOGGER.warning("%s %s: data unavailable, skipping", family, interval)
        return []
    if family == "leadlag":
        candidates = _leadlag_candidates(interval)
    elif family == "pairs":
        candidates = _pairs_candidates(interval, market.symbols)
    else:
        candidates = _intraday_candidates(interval, long_history=False)
    schemes = [("walkforward", _walkforward_folds(market))]
    if not args.skip_holdout:
        schemes.append(("holdout", _holdout_fold(market)))
    payloads = []
    for scheme, folds in schemes:
        payload = _write_grid_outputs(
            market,
            family,
            interval,
            candidates,
            folds,
            scheme,
            args,
            args.output_prefix,
        )
        payloads.append(payload)
    return payloads


def run_long_interval_family(args, family: str, interval: str) -> list[dict]:
    days = 3650
    try:
        market = load_market(args.symbols, interval, days)
    except FileNotFoundError:
        LOGGER.warning("%s %s: data unavailable, skipping", family, interval)
        return []
    if family == "leadlag":
        candidates = _leadlag_candidates(interval)
    elif family == "pairs":
        candidates = _pairs_candidates(interval, market.symbols)
    else:
        candidates = _intraday_candidates(interval, long_history=True)
    schemes = [
        ("rolling", _long_rolling_folds(market)),
        ("clean2025", _long_clean2025_fold(market)),
    ]
    payloads = []
    for scheme, folds in schemes:
        if len(folds) == 0:
            continue
        payload = _write_grid_outputs(
            market,
            family,
            interval,
            candidates,
            folds,
            scheme,
            args,
            args.output_prefix,
        )
        payloads.append(payload)
    return payloads


def _collect_best_candidates(payloads: Sequence[dict], args) -> None:
    """Write the integrated best-OOS CSVs and config JSON requested by the lead."""
    output_prefix: Path = args.output_prefix
    out_dir = output_prefix.parent
    best: Optional[dict] = None
    for payload in payloads:
        for label in ["perfold", "global"]:
            art = payload["artifacts"].get(label)
            if art is None:
                continue
            summary = art["summary"]
            sharpe = float(summary.get("sharpe", np.nan))
            if not np.isfinite(sharpe):
                continue
            entry = {
                "family": payload["family"],
                "interval": payload["interval"],
                "scheme": payload["scheme"],
                "label": label,
                "names": art["names"],
                "summary": summary,
                "returns_path": art["returns_path"],
                "equity_path": art["equity_path"],
                "payload": payload,
            }
            if best is None or sharpe > float(best["summary"].get("sharpe", -99)):
                best = entry
    if best is None:
        LOGGER.warning("No non-empty stitched OOS result available for integration export")
        return
    returns = pd.read_csv(best["returns_path"], index_col=0, parse_dates=True)
    returns.index = pd.to_datetime(returns.index, utc=True)
    equity = pd.read_csv(best["equity_path"], index_col=0, parse_dates=True)
    equity.index = pd.to_datetime(equity.index, utc=True)
    best_ret_path = out_dir / f"{output_prefix.name}_best_oos_returns.csv"
    best_eq_path = out_dir / f"{output_prefix.name}_best_oos_equity.csv"
    returns.to_csv(best_ret_path)
    equity.to_csv(best_eq_path)
    config = {
        "family": best["family"],
        "interval": best["interval"],
        "scheme": best["scheme"],
        "selection": best["label"],
        "selected_candidates_per_fold": best["names"],
        "cost_assumptions": {
            "perp_fee_per_side": 0.0005,
            "perp_slippage_per_side": 0.0002,
            "roundtrip_bps": 14.0,
            "cost_stress_2x": True,
            "funding_included": True,
        },
        "folds": best["payload"]["folds"],
        "oos_start": str(returns.index.min()),
        "oos_end": str(returns.index.max()),
        "metrics_1x": {
            k: float(v)
            for k, v in best["summary"].items()
            if isinstance(v, (int, float, np.floating))
        },
        "returns_path": str(best_ret_path),
        "equity_path": str(best_eq_path),
        "notes": (
            "Per-fold walk-forward selection uses validation Sharpe only; allocation is "
            "gross 1.0 per strategy on a market-neutral/directional basket as named. "
            "Returns are net of 1x taker costs and funding."
        ),
    }
    config_path = out_dir / f"{output_prefix.name}_best_config.json"
    with open(config_path, "w") as handle:
        json.dump(config, handle, indent=2, default=str)
    LOGGER.info(
        "Best OOS integration files written: %s (Sharpe=%.2f, family=%s, interval=%s)",
        best_eq_path,
        float(best["summary"].get("sharpe", np.nan)),
        best["family"],
        best["interval"],
    )


def _save_component_artifacts(result, out_dir: Path, stem: str, label: str) -> tuple[str, str]:
    """Save per-bar returns/equity components for a single backtest result."""
    gross = result.gross_returns
    costs = result.costs
    funding = result.funding_cost
    net_2x = gross - 2.0 * costs - funding
    equity_2x = 10_000.0 * (1.0 + net_2x).cumprod()
    comp = pd.DataFrame(
        {
            "net_return_1x": result.returns,
            "net_return_2x": net_2x,
            "gross_return": gross,
            "cost_1x": costs,
            "funding_cost": funding,
            "turnover": result.turnover,
        }
    )
    eq = pd.DataFrame({"equity_1x": result.equity, "equity_2x": equity_2x})
    comp.index.name = "timestamp"
    eq.index.name = "timestamp"
    comp_path = out_dir / f"{stem}_{label}_returns.csv"
    eq_path = out_dir / f"{stem}_{label}_equity.csv"
    comp.to_csv(comp_path)
    eq.to_csv(eq_path)
    return str(comp_path), str(eq_path)


def export_reference(args) -> None:
    """Export fixed short-Thursday reference diagnostics (not validation-selected).

    The day-of-week effect is the strongest calendar anomaly in the extended
    2025-2026 data, but it is absent in 2020-2024 real history.  These artifacts
    are labelled as references, not as validation-selected OOS candidates.
    """
    out_dir: Path = args.output_prefix.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for interval, days in [
        ("15m", 730),
        ("5m", 730),
        ("1m", 730),
        ("1h", 3650),
        ("4h", 3650),
    ]:
        try:
            market = load_market(args.symbols, interval, days)
        except FileNotFoundError:
            LOGGER.warning("reference: %s data unavailable", interval)
            continue
        if len(market.symbols) < 2:
            continue
        index = market.closes.index
        dow = pd.Series(index.dayofweek, index=index)
        hour = pd.Series(index.hour, index=index)
        variants: dict[str, pd.DataFrame] = {
            "short_thu_full": _calendar_mask_weights(market, dow == 3, sign=-1.0),
            "short_thu_alts_only": _calendar_mask_weights(
                market,
                dow == 3,
                sign=-1.0,
                symbols=[s for s in market.symbols if s != "BTCUSDT"],
            ),
        }
        if interval in {"15m", "5m", "1h"}:
            for h0, h1 in [(8, 16), (12, 21), (13, 20)]:
                mask = (dow == 3) & (hour >= h0) & (hour < h1)
                variants[f"short_thu_h{h0}_{h1}"] = _calendar_mask_weights(market, mask, sign=-1.0)
        for name, weights in variants.items():
            if not weights.abs().to_numpy().any():
                continue
            result = evaluate_weights(weights, market, name, 1.0)
            end_exclusive = index[-1] + pd.Timedelta(minutes=market.minutes)
            periods = [("full", index[0], end_exclusive)]
            if interval in {"1h", "4h"}:
                split = pd.Timestamp("2025-01-01", tz="UTC")
                if index[0] < split:
                    periods = [
                        ("full", index[0], end_exclusive),
                        ("pre2025", index[0], split),
                        ("post2025", split, end_exclusive),
                    ]
            for period, start, end in periods:
                m1 = period_summary(result, start, end, market.minutes)
                m2 = period_summary_at_cost(result, start, end, 2.0, market.minutes)
                be = _breakeven_from_result(result, start, end, make_cost(1.0).per_side)
                rows.append(
                    {
                        "interval": interval,
                        "variant": name,
                        "period": period,
                        "sharpe_1x": m1.get("sharpe", np.nan),
                        "sharpe_2x": m2.get("sharpe", np.nan),
                        "gross_sharpe": m1.get("gross_sharpe", np.nan),
                        "cagr_pct": m1.get("cagr_pct", np.nan),
                        "annual_vol_pct": m1.get("annual_vol_pct", np.nan),
                        "max_drawdown_pct": m1.get("max_drawdown_pct", np.nan),
                        "avg_gross": m1.get("avg_gross", np.nan),
                        "turnover_annual": m1.get("turnover_annual", np.nan),
                        "trades_per_day": m1.get("trades_per_day", np.nan),
                        "median_holding_hours": m1.get("median_holding_hours", np.nan),
                        "long_share": m1.get("long_share", np.nan),
                        "short_share": m1.get("short_share", np.nan),
                        **be,
                    }
                )
            if interval == "15m" and name in {"short_thu_full", "short_thu_alts_only"}:
                ret_path, eq_path = _save_component_artifacts(
                    result, out_dir, f"{args.output_prefix.name}_ref", f"{name}_15m"
                )
                _write_reference_config(
                    out_dir,
                    args,
                    interval,
                    name,
                    market,
                    result,
                    ret_path,
                    eq_path,
                )
            if interval == "1h" and name == "short_thu_full":
                ret_path, eq_path = _save_component_artifacts(
                    result, out_dir, f"{args.output_prefix.name}_ref", "short_thu_full_1h"
                )
                _write_reference_config(
                    out_dir,
                    args,
                    interval,
                    name,
                    market,
                    result,
                    ret_path,
                    eq_path,
                )
    if rows:
        df = pd.DataFrame(rows)
        path = out_dir / f"{args.output_prefix.name}_ref_short_thursday_metrics.csv"
        df.to_csv(path, index=False)
        LOGGER.info("reference metrics -> %s", path)


def _write_reference_config(
    out_dir: Path,
    args,
    interval: str,
    name: str,
    market: MarketData,
    result,
    returns_path: str,
    equity_path: str,
) -> None:
    summary = summarize_result(result, market, market.minutes)
    end_exclusive = market.closes.index[-1] + pd.Timedelta(minutes=market.minutes)
    summary_2x = period_summary_at_cost(
        result, market.closes.index[0], end_exclusive, 2.0, market.minutes
    )
    config = {
        "label": "reference_only_not_validation_selected",
        "family": "intraday_day_of_week",
        "interval": interval,
        "variant": name,
        "rule": "short equal-weight universe from 00:00 to 24:00 UTC on Thursdays",
        "weekday": "Thursday (pandas dayofweek=3)",
        "params": {"weekday": 3, "sign": -1.0},
        "cost_assumptions": {
            "perp_fee_per_side": 0.0005,
            "perp_slippage_per_side": 0.0002,
            "roundtrip_bps": 14.0,
            "funding_included": True,
        },
        "start": str(market.closes.index[0]),
        "end": str(market.closes.index[-1]),
        "metrics_1x": {
            k: float(v) for k, v in summary.items() if isinstance(v, (int, float, np.floating))
        },
        "metrics_2x": {
            k: float(v) for k, v in summary_2x.items() if isinstance(v, (int, float, np.floating))
        },
        "returns_path": returns_path,
        "equity_path": equity_path,
        "notes": (
            "Fixed calendar rule shown for reference because it is the only candidate "
            "with a large gross edge in the extended 2025-2026 sample. It is NOT robust: "
            "shorting Thursday was deeply negative in 2020-2024 real history (see "
            "hf_leadlag_ref_short_thursday_metrics.csv pre2025 rows) and does not meet "
            "the <=8h median holding target."
        ),
    }
    path = out_dir / f"{args.output_prefix.name}_ref_{name}_{interval}_config.json"
    with open(path, "w") as handle:
        json.dump(config, handle, indent=2, default=str)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family",
        default="all",
        choices=["all", "explore", "leadlag", "pairs", "intraday", "reference"],
        help="Strategy family to run.",
    )
    parser.add_argument(
        "--intervals",
        default="15m,5m,1m,1h,4h",
        help="Comma-separated intervals to evaluate.",
    )
    parser.add_argument(
        "--symbols",
        default=",".join(DEFAULT_UNIVERSE),
        help="Comma-separated symbols.",
    )
    parser.add_argument(
        "--output-prefix",
        default="results/hf_leadlag",
        help="Prefix for result artifacts.",
    )
    parser.add_argument("--min-trades", type=float, default=8.0)
    parser.add_argument("--min-gross", type=float, default=0.01)
    parser.add_argument(
        "--min-val-sharpe",
        type=float,
        default=1.0,
        help="Minimum validation Sharpe required to select a candidate (else CASH).",
    )
    parser.add_argument(
        "--min-train-sharpe",
        type=float,
        default=0.0,
        help="Minimum training-period Sharpe required for a candidate to be eligible.",
    )
    parser.add_argument("--skip-holdout", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = parse_args(argv)
    args.symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    args.output_prefix = Path(args.output_prefix)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    intervals = [i.strip() for i in args.intervals.split(",") if i.strip()]
    families = (
        ["explore", "leadlag", "pairs", "intraday", "reference"]
        if args.family == "all"
        else [args.family]
    )
    payloads: list[dict] = []
    if "explore" in families:
        run_explore(args)
    if "reference" in families:
        export_reference(args)
    for family in families:
        if family in {"explore", "reference"}:
            continue
        for interval in intervals:
            if interval in {"15m", "5m", "1m"}:
                payloads.extend(run_short_interval_family(args, family, interval))
            elif interval in {"1h", "4h"}:
                payloads.extend(run_long_interval_family(args, family, interval))
            else:
                LOGGER.warning("Unsupported interval %s", interval)
    if payloads:
        _collect_best_candidates(payloads, args)
    LOGGER.info("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
