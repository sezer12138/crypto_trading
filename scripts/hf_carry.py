#!/usr/bin/env python3
"""Funding, basis, and delta-neutral carry research runner.

Families
--------
1. Delta-neutral funding carry on Binance spot + USD-M perps:
   static BTC / BTC+ETH / all-20 baskets, causal monthly/weekly/daily
   top-N baskets with trailing basis-vol filters, and threshold entry/exit
   state machines with optional basis stops.
2. Cross-sectional perp funding factors: long low-funding / short high-funding
   books, funding changes/acceleration, carry+momentum and carry+reversal
   blends, long-only and reverse variants.
3. Perp-spot basis: cross-sectional basis level/change factors (perp-only) and
   long-spot/short-perp basis mean-reversion pairs at 1h and 15m.

Every candidate is evaluated with the shared :mod:`hf.backtest` engine at 0x,
1x and 2x cost. Walk-forward folds select on the validation window only; the
test window is used once for the selected candidate. A fixed train/validation/
test split whose test window is the last two years is reported alongside the
rolling stitched out-of-sample results.

Outputs (default prefix ``results/hf_carry``):
    hf_carry_candidates_*.csv          full-period and last-2y candidate table
    hf_carry_wf_*_folds.csv            fold-by-fold selection and test metrics
    hf_carry_wf_*_validation.csv       validation grid for all candidates
    hf_carry_wf_*_oos_metrics.json     stitched OOS metrics (1x/2x, yearly)
    hf_carry_fixed_split.csv           fixed-split selection and test metrics
    hf_carry_oos_returns.csv           per-bar stitched OOS returns (all families)
    hf_carry_best_oos_returns.csv      integration file for the best pair carry
    hf_carry_best_oos_equity.csv       integration equity curve
    hf_carry_best_oos_config.json      integration config
    hf_carry_ref_btc_*/ref_btc_eth_*   static low-basis references
    hf_carry_best_dynamic_*            best dynamic basket OOS + config
    hf_carry_summary.json              consolidated numbers

Exact run command:
    python scripts/hf_carry.py --mode all
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import hf.carry as hc  # noqa: E402
from hf.backtest import CostConfig, PortfolioResult, period_metrics  # noqa: E402
from hf.signals import cross_sectional_zscore  # noqa: E402

LOGGER = logging.getLogger("hf.carry.runner")

DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "historical"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

# Data windows used across the study.
START_1H = pd.Timestamp("2020-10-17", tz="UTC")
LAST2_START = pd.Timestamp("2024-12-14", tz="UTC")
END_1H = pd.Timestamp("2026-12-14 12:00", tz="UTC")
START_15M = pd.Timestamp("2025-02-01", tz="UTC")
END_15M = pd.Timestamp("2026-12-14 12:00", tz="UTC")

# Fixed split used for the last-two-years holdout.
FIXED_TRAIN_START = START_1H
FIXED_VAL_START = pd.Timestamp("2023-10-17", tz="UTC")
FIXED_VAL_END = LAST2_START
FIXED_TEST_END = END_1H

FIXED15_TRAIN_START = START_15M
FIXED15_VAL_START = pd.Timestamp("2025-11-01", tz="UTC")
FIXED15_VAL_END = pd.Timestamp("2026-05-01", tz="UTC")
FIXED15_TEST_END = END_15M

DATA_CLEANING_ASSUMPTIONS = {
    "min_quote_volume_usdt_per_bar": 100000,
    "max_ffill_bars": 24,
    "ffill_treatment": (
        "1h closes ffilled up to 24 bars across spot/perp outages for mark-to-market; "
        "bars below min quote volume are not tradable and cannot trigger entry/exit"
    ),
    "alignment": "regular UTC 1h grid; spot and perp aligned by timestamp",
}
EXECUTION_ASSUMPTIONS = {
    "signal_timing": "weights decided at close t earn bar t+1 return",
    "funding": "settled at 00:00/08:00/16:00 UTC; credited to short perp, charged to long perp",
    "cost_accounting": "spot turnover * 12bps + perp turnover * 7bps per side",
}
MARGIN_ASSUMPTIONS = {
    "initial_margin_fraction_of_short_perp_notional": 0.20,
    "spot_leg": "fully cash-funded",
    "slot_sizing": "pair notional per active name = equity / (K * 1.20); unused slots in cash",
    "gross1_scaling": "multiply base pair returns by 0.6 for 50/50 gross-1 scaling",
    "liquidation": "not modelled explicitly",
}


# ---------------------------------------------------------------------------
# Run container.
# ---------------------------------------------------------------------------
@dataclass
class CandidateRun:
    """A fully built candidate with 0x/1x/2x cost backtests."""

    name: str
    family: str
    subfamily: str
    universe: str
    params: dict[str, Any]
    is_pair: bool
    hours_per_bar: float
    res0x: Any
    res1x: Any
    res2x: Any
    activity: pd.DataFrame
    start: pd.Timestamp
    eligible: bool = True

    def result(self, mult: float) -> Any:
        return {0.0: self.res0x, 1.0: self.res1x, 2.0: self.res2x}[float(mult)]

    def portfolio(self, mult: float) -> PortfolioResult:
        return self.result(mult).portfolio

    def total_costs(self, mult: float) -> pd.Series:
        return self.result(mult).total_costs


def evaluate_run(
    run: CandidateRun,
    mult: float = 1.0,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    include_activity: bool = True,
) -> dict[str, float]:
    """Evaluate a candidate on a window using shared period metrics."""
    begin = start or run.start
    res = run.result(mult)
    if run.is_pair:
        return hc.evaluate_pair(
            res,
            run.hours_per_bar,
            start=begin,
            end=end,
            include_activity=include_activity,
        )
    return hc.evaluate_xs(
        res,
        run.hours_per_bar,
        start=begin,
        end=end,
        include_activity=include_activity,
    )


def candidate_table_row(run: CandidateRun, last2_start: pd.Timestamp) -> dict[str, Any]:
    m1 = evaluate_run(run, 1.0)
    m2 = evaluate_run(run, 2.0, include_activity=False)
    m0 = evaluate_run(run, 0.0, include_activity=False)
    ml = evaluate_run(run, 1.0, start=last2_start, include_activity=False)
    ml2 = evaluate_run(run, 2.0, start=last2_start, include_activity=False)
    return {
        "family": run.family,
        "subfamily": run.subfamily,
        "universe": run.universe,
        "candidate": run.name,
        "eligible": run.eligible,
        "params": json.dumps(run.params, default=str),
        "sharpe_1x": m1.get("sharpe"),
        "cagr_1x": m1.get("cagr_pct"),
        "vol_1x": m1.get("annual_vol_pct"),
        "dd_1x": m1.get("max_drawdown_pct"),
        "turnover_annual": m1.get("turnover_annual"),
        "cost_annual_pct": m1.get("total_cost_drag_pct_annual"),
        "funding_income_annual_pct": m1.get("funding_income_pct_annual"),
        "gross_sum_annual_pct": m1.get("gross_sum_pct_annual"),
        "gross_sharpe_0x": m0.get("sharpe"),
        "net_ex_funding_annual_pct": m1.get("net_ex_funding_pct_annual"),
        "breakeven_per_side_bps": m1.get("breakeven_per_side_bps"),
        "breakeven_cost_multiplier": m1.get("breakeven_cost_multiplier"),
        "trades_per_day": m1.get("trades_per_day"),
        "trades_per_month": m1.get("trades_per_month"),
        "median_holding_hours": m1.get("median_holding_hours"),
        "pct_invested": m1.get("pct_invested"),
        "avg_gross": m1.get("avg_gross"),
        "sharpe_2x": m2.get("sharpe"),
        "cagr_2x": m2.get("cagr_pct"),
        "dd_2x": m2.get("max_drawdown_pct"),
        "last2y_sharpe_1x": ml.get("sharpe"),
        "last2y_cagr_1x": ml.get("cagr_pct"),
        "last2y_dd_1x": ml.get("max_drawdown_pct"),
        "last2y_sharpe_2x": ml2.get("sharpe"),
    }


# ---------------------------------------------------------------------------
# Feature builders.
# ---------------------------------------------------------------------------
def perp_panel_from(panel: hc.PairPanel, symbols: Sequence[str]) -> hc.PerpPanel:
    return hc.PerpPanel(
        index=panel.index,
        close=panel.perp[list(symbols)],
        valid=panel.perp_valid[list(symbols)],
        funding_events=panel.funding_events[list(symbols)],
        funding_mask=panel.funding_mask[list(symbols)],
        interval=panel.interval,
    )


def funding_features(pp: hc.PerpPanel) -> dict[str, pd.DataFrame]:
    """Causal funding, price and blend signals for a perp panel."""
    F, M = pp.funding_events, pp.funding_mask
    f8 = hc.trailing_funding(F, 8, M)
    f24 = hc.trailing_funding(F, 24, M)
    f72 = hc.trailing_funding(F, 72, M)
    f168 = hc.trailing_funding(F, 168, M)
    last = hc.last_funding(F, M)
    tsz = hc.time_series_zscore(f72, 720, 240)
    chg = f8 - f24
    acc = hc.funding_acceleration(F, M)
    mom168 = pp.close.pct_change(168, fill_method=None)
    rev24 = -pp.close.pct_change(24, fill_method=None)

    def cz(frame: pd.DataFrame) -> pd.DataFrame:
        return cross_sectional_zscore(frame, clip=3.0)

    carry72 = -f72
    carry168 = -f168
    return {
        "f8": f8,
        "f24": f24,
        "f72": f72,
        "f168": f168,
        "last_funding": last,
        "carry72": carry72,
        "carry168": carry168,
        "last_sig": -last,
        "carry_tsz": -tsz,
        "chg_mom": chg,
        "acc_mom": acc,
        "mom168": mom168,
        "rev24": rev24,
        "carry72+0.5*mom168": cz(carry72) + 0.5 * cz(mom168),
        "carry168+0.5*mom168": cz(carry168) + 0.5 * cz(mom168),
        "carry72+0.5*rev24": cz(carry72) + 0.5 * cz(rev24),
        "reverse_carry": -carry72,
    }


def basis_features(panel: hc.PairPanel) -> dict[str, pd.DataFrame]:
    """Causal basis level/change/volatility features (bar-count aware)."""
    hpb = panel.hours_per_bar
    b = panel.basis.where(panel.trade_valid)

    def bars(hours: float) -> int:
        return max(1, int(round(hours / hpb)))

    w7, w30 = bars(24 * 7), bars(24 * 30)
    chg1 = b - b.shift(1)
    chg4 = b - b.shift(bars(4))
    chg8 = b - b.shift(bars(8))
    chg24 = b - b.shift(bars(24))
    bvol30 = chg1.rolling(w30, min_periods=max(24, w30 // 3)).std() * np.sqrt(8760)
    return {
        "basis": b,
        "bz7": hc.basis_zscore(b, w7, max(24, w7 // 5)),
        "bz30": hc.basis_zscore(b, w30, max(24, w30 // 5)),
        "chg1": chg1,
        "chg4": chg4,
        "chg8": chg8,
        "chg24": chg24,
        "bdev24": b - b.rolling(bars(24), min_periods=max(8, bars(24) // 3)).mean(),
        "bvol30": bvol30,
    }


# ---------------------------------------------------------------------------
# Candidate builders: delta-neutral pair carry.
# ---------------------------------------------------------------------------
def build_pair_runs(
    panel: hc.PairPanel,
    feat: dict[str, pd.DataFrame],
    start: pd.Timestamp,
) -> list[CandidateRun]:
    """Build static, dynamic and threshold delta-neutral funding carry runs."""
    symbols = list(panel.spot.columns)
    runs: list[CandidateRun] = []

    def add(
        name: str,
        spot: pd.DataFrame,
        perp: pd.DataFrame,
        params: dict[str, Any],
        subfamily: str,
        eligible: bool = True,
    ) -> None:
        r1 = hc.run_pair_portfolio(panel, spot, perp, cost_multiplier=1.0, name=name)
        r0 = hc.run_pair_portfolio(panel, spot, perp, cost_multiplier=0.0, name=f"{name}_0x")
        r2 = hc.run_pair_portfolio(panel, spot, perp, cost_multiplier=2.0, name=f"{name}_2x")
        runs.append(
            CandidateRun(
                name=name,
                family="pair_carry",
                subfamily=subfamily,
                universe="candidates20",
                params=params,
                is_pair=True,
                hours_per_bar=panel.hours_per_bar,
                res0x=r0,
                res1x=r1,
                res2x=r2,
                activity=spot,
                start=start,
                eligible=eligible,
            )
        )

    # Static references.
    for name, names in [
        ("static_btc", ["BTCUSDT"]),
        ("static_btc_eth", ["BTCUSDT", "ETHUSDT"]),
        ("static_all20", symbols),
    ]:
        spot, perp = hc.static_basket_weights(panel, names, margin_fraction=0.20, start=start)
        add(
            name,
            spot,
            perp,
            {"kind": "static", "names": names, "margin": 0.20, "start": str(start)},
            subfamily="static",
        )

    # Dynamic monthly/weekly/daily top-N baskets with trailing basis-vol filter.
    bvol = feat["bvol30"]
    events_m = hc.calendar_events(panel.index, "MS")
    events_w = hc.calendar_events(panel.index, "W")
    events_d = hc.calendar_events(panel.index, "D")
    risk_score = feat["f72"] / bvol.clip(lower=1e-4)
    dynamic_specs: list[tuple[str, pd.DataFrame, pd.DatetimeIndex, dict[str, Any], str]] = [
        ("dyn_f72_k3_bv06_m", feat["f72"], events_m, {"k": 3, "bvol_max": 0.06}, "monthly"),
        ("dyn_f72_k5_bv08_m", feat["f72"], events_m, {"k": 5, "bvol_max": 0.08}, "monthly"),
        ("dyn_risk_k3_bv06_m", risk_score, events_m, {"k": 3, "bvol_max": 0.06}, "monthly"),
        ("dyn_risk_k5_bv08_m", risk_score, events_m, {"k": 5, "bvol_max": 0.08}, "monthly"),
        ("dyn_f168_k8_bv04_m", feat["f168"], events_m, {"k": 8, "bvol_max": 0.04}, "monthly"),
        (
            "dyn_btceth_plus_risk_k5_bv08_m",
            risk_score,
            events_m,
            {"k": 5, "bvol_max": 0.08, "always_include": ["BTCUSDT", "ETHUSDT"]},
            "monthly",
        ),
        ("dyn_f72_k5_bv08_w", feat["f72"], events_w, {"k": 5, "bvol_max": 0.08}, "weekly"),
        ("dyn_f72_k5_bv08_d", feat["f72"], events_d, {"k": 5, "bvol_max": 0.08}, "daily"),
        (
            "dyn_risk_k5_bv08_allin_m",
            risk_score,
            events_m,
            {"k": 5, "bvol_max": 0.08, "all_in": True},
            "monthly",
        ),
    ]
    for name, score, events, opts, freq in dynamic_specs:
        spot, perp = hc.dynamic_basket_weights(
            panel,
            score,
            events,
            max_names=opts["k"],
            margin_fraction=0.20,
            bvol=bvol,
            bvol_max=opts["bvol_max"],
            always_include=opts.get("always_include", ()),
            all_in=opts.get("all_in", False),
            start=start,
        )
        add(
            name,
            spot,
            perp,
            {
                "kind": "dynamic",
                "rebalance": freq,
                "k": opts["k"],
                "bvol_max": opts["bvol_max"],
                "always_include": opts.get("always_include", []),
                "all_in": opts.get("all_in", False),
                "margin": 0.20,
                "score": "funding72/bvol30" if "risk" in name else "funding",
            },
            subfamily="dynamic",
        )

    # Threshold entry/exit state machines.
    threshold_specs: list[tuple[str, dict[str, Any]]] = [
        (
            "th_f72_e10_x00_k5_h72_d1_bs500",
            {
                "signal": "f72",
                "entry_bps": 1.0,
                "exit_bps": 0.0,
                "max_names": 5,
                "min_hold_hours": 72,
                "check_hours": (0, 8, 16),
                "check_every_n": 3,
                "basis_stop_bps": 500,
            },
        ),
        (
            "th_f72_e15_x00_k5_h72_d1_bs500",
            {
                "signal": "f72",
                "entry_bps": 1.5,
                "exit_bps": 0.0,
                "max_names": 5,
                "min_hold_hours": 72,
                "check_hours": (0, 8, 16),
                "check_every_n": 3,
                "basis_stop_bps": 500,
            },
        ),
        (
            "th_f72_e05_xm05_k5_h168_d1_bs500",
            {
                "signal": "f72",
                "entry_bps": 0.5,
                "exit_bps": -0.5,
                "max_names": 5,
                "min_hold_hours": 168,
                "check_hours": (0, 8, 16),
                "check_every_n": 3,
                "basis_stop_bps": 500,
            },
        ),
        (
            "th_f24_e10_x00_k5_h24_d1_bs500",
            {
                "signal": "f24",
                "entry_bps": 1.0,
                "exit_bps": 0.0,
                "max_names": 5,
                "min_hold_hours": 24,
                "check_hours": (0, 8, 16),
                "check_every_n": 3,
                "basis_stop_bps": 500,
            },
        ),
        (
            "th_f72_e20_x05_k3_h168_d1_bs500",
            {
                "signal": "f72",
                "entry_bps": 2.0,
                "exit_bps": 0.5,
                "max_names": 3,
                "min_hold_hours": 168,
                "check_hours": (0, 8, 16),
                "check_every_n": 3,
                "basis_stop_bps": 500,
            },
        ),
        (
            "rot_f72_k5_m_bs500",
            {
                "signal": "f72",
                "entry_bps": -1e9,
                "exit_bps": -1e9,
                "max_names": 5,
                "min_hold_hours": 24 * 7,
                "check_hours": (0,),
                "check_every_n": 30,
                "basis_stop_bps": 500,
                "rank_rotation": True,
            },
        ),
        (
            "rot_risk_k5_m_bs500",
            {
                "signal": "risk",
                "entry_bps": -1e9,
                "exit_bps": -1e9,
                "max_names": 5,
                "min_hold_hours": 24 * 7,
                "check_hours": (0,),
                "check_every_n": 30,
                "basis_stop_bps": 500,
                "rank_rotation": True,
            },
        ),
    ]
    for name, opts in threshold_specs:
        signal_name = opts["signal"]
        signal = risk_score if signal_name == "risk" else feat[signal_name]
        config = hc.CarryConfig(
            entry_bps=opts["entry_bps"],
            exit_bps=opts["exit_bps"],
            max_names=opts["max_names"],
            margin_fraction=0.20,
            min_hold_hours=opts["min_hold_hours"],
            check_hours=opts["check_hours"],
            check_every_n=opts["check_every_n"],
            basis_stop_bps=opts["basis_stop_bps"],
            rank_rotation=opts.get("rank_rotation", False),
        )
        weights = hc.carry_pair_weights(panel, signal, config, start=start)
        add(
            name,
            weights.spot,
            weights.perp,
            {
                **opts,
                "signal": signal_name,
                "margin": 0.20,
                "entries": len(weights.log.entries),
                "exits": len(weights.log.exits),
                "stops": len(weights.log.stops),
            },
            subfamily="threshold",
        )
    return runs


# ---------------------------------------------------------------------------
# Candidate builders: cross-sectional perp funding factors.
# ---------------------------------------------------------------------------
def build_xs_runs(
    panel: hc.PairPanel,
    feat: dict[str, pd.DataFrame],
    start: pd.Timestamp,
    universe_name: str,
) -> list[CandidateRun]:
    """Build perp-only cross-sectional funding factor runs."""
    pp = perp_panel_from(panel, list(panel.perp.columns))
    runs: list[CandidateRun] = []

    def add(
        name: str,
        weights: pd.DataFrame,
        params: dict[str, Any],
        subfamily: str,
        eligible: bool = True,
    ) -> None:
        r1 = hc.run_xs_portfolio(pp, weights, cost_multiplier=1.0, name=name)
        r0 = hc.run_xs_portfolio(pp, weights, cost_multiplier=0.0, name=f"{name}_0x")
        r2 = hc.run_xs_portfolio(pp, weights, cost_multiplier=2.0, name=f"{name}_2x")
        runs.append(
            CandidateRun(
                name=name,
                family="xs_funding",
                subfamily=subfamily,
                universe=universe_name,
                params=params,
                is_pair=False,
                hours_per_bar=panel.hours_per_bar,
                res0x=r0,
                res1x=r1,
                res2x=r2,
                activity=r1.portfolio.weights,
                start=start,
                eligible=eligible,
            )
        )

    rebalance_map = {8: 1, 24: 3, 72: 9}
    signals = [
        "carry72",
        "carry168",
        "last_sig",
        "carry_tsz",
        "chg_mom",
        "acc_mom",
        "carry72+0.5*mom168",
        "carry168+0.5*mom168",
        "carry72+0.5*rev24",
    ]
    for signal_name in signals:
        signal = feat[signal_name]
        for reb_hours, every_n in rebalance_map.items():
            events = hc.make_events(pp.index, hours=(0, 8, 16), every_n=every_n)
            events = events[events >= start]
            for mode in ["rank3b", "rank5"]:
                if mode == "rank3b":
                    weights = hc.rank_ls_weights(signal, events, 3, 3, entry_rank=3, exit_rank=5)
                else:
                    weights = hc.rank_ls_weights(signal, events, 5, 5, entry_rank=5, exit_rank=5)
                add(
                    f"{universe_name}|{signal_name}|reb{reb_hours}|{mode}",
                    weights,
                    {
                        "signal": signal_name,
                        "rebalance_hours": reb_hours,
                        "mode": mode,
                        "gross": 1.0,
                    },
                    subfamily="carry",
                )

    # Long-only low-funding variants (diagnostic, excluded from selection).
    for signal_name in ["carry72", "carry168", "last_sig"]:
        signal = feat[signal_name]
        for reb_hours, every_n in rebalance_map.items():
            events = hc.make_events(pp.index, hours=(0, 8, 16), every_n=every_n)
            events = events[events >= start]
            weights = hc.rank_ls_weights(
                signal, events, 5, 0, entry_rank=5, exit_rank=7, long_only=True, gross=1.0
            )
            add(
                f"{universe_name}|long_{signal_name}|reb{reb_hours}",
                weights,
                {
                    "signal": signal_name,
                    "rebalance_hours": reb_hours,
                    "mode": "long_only_top5",
                    "gross": 1.0,
                },
                subfamily="long_only",
                eligible=False,
            )

    # Reverse carry (negative control, excluded from selection).
    reverse = feat["reverse_carry"]
    for reb_hours, every_n in rebalance_map.items():
        events = hc.make_events(pp.index, hours=(0, 8, 16), every_n=every_n)
        events = events[events >= start]
        weights = hc.rank_ls_weights(reverse, events, 3, 3, entry_rank=3, exit_rank=5)
        add(
            f"{universe_name}|reverse_carry|reb{reb_hours}|rank3b",
            weights,
            {"signal": "reverse_carry", "rebalance_hours": reb_hours, "mode": "rank3b"},
            subfamily="reverse",
            eligible=False,
        )
    return runs


# ---------------------------------------------------------------------------
# Candidate builders: basis factors and basis mean-reversion pairs.
# ---------------------------------------------------------------------------
def build_basis_runs(
    panel: hc.PairPanel,
    start: pd.Timestamp,
    label: str,
    universe: str,
    pair_specs: Sequence[dict[str, Any]],
) -> list[CandidateRun]:
    """Build perp-only basis factor runs and pair basis MR runs."""
    bf = basis_features(panel)
    pp = perp_panel_from(panel, list(panel.perp.columns))
    runs: list[CandidateRun] = []
    hpb = panel.hours_per_bar

    def add_xs(
        name: str,
        weights: pd.DataFrame,
        params: dict[str, Any],
    ) -> None:
        r1 = hc.run_xs_portfolio(pp, weights, cost_multiplier=1.0, name=name)
        r0 = hc.run_xs_portfolio(pp, weights, cost_multiplier=0.0, name=f"{name}_0x")
        r2 = hc.run_xs_portfolio(pp, weights, cost_multiplier=2.0, name=f"{name}_2x")
        runs.append(
            CandidateRun(
                name=name,
                family=f"basis_xs_{label}",
                subfamily="basis_xs",
                universe=universe,
                params=params,
                is_pair=False,
                hours_per_bar=hpb,
                res0x=r0,
                res1x=r1,
                res2x=r2,
                activity=r1.portfolio.weights,
                start=start,
            )
        )

    def add_pair(name: str, weights: hc.CarryWeights, params: dict[str, Any]) -> None:
        r1 = hc.run_pair_portfolio(
            panel, weights.spot, weights.perp, cost_multiplier=1.0, name=name
        )
        r0 = hc.run_pair_portfolio(
            panel, weights.spot, weights.perp, cost_multiplier=0.0, name=f"{name}_0x"
        )
        r2 = hc.run_pair_portfolio(
            panel, weights.spot, weights.perp, cost_multiplier=2.0, name=f"{name}_2x"
        )
        runs.append(
            CandidateRun(
                name=name,
                family=f"basis_pair_{label}",
                subfamily="basis_pair",
                universe=universe,
                params=params,
                is_pair=True,
                hours_per_bar=hpb,
                res0x=r0,
                res1x=r1,
                res2x=r2,
                activity=weights.spot,
                start=start,
            )
        )

    # Cross-sectional perp basis signals.
    if hpb == 1.0:
        reb_hours = [4, 24]
    else:
        reb_hours = [1, 4]
    signal_map = {
        "xbz7": -bf["bz7"],
        "xchg4": -bf["chg4"],
        "xchg4_mom": bf["chg4"],
        "xchg24": -bf["chg24"],
    }
    for signal_name, signal in signal_map.items():
        for reb in reb_hours:
            if hpb == 1.0:
                hours = (0, 4, 8, 12, 16, 20) if reb == 4 else (0,)
            else:
                hours = (0, 4, 8, 12, 16, 20) if reb == 4 else tuple(range(24))
            events = hc.make_events(panel.index, hours=hours, minute=0)
            events = events[events >= start]
            for mode in ["rank3b", "rank5"]:
                if mode == "rank3b":
                    weights = hc.rank_ls_weights(signal, events, 3, 3, entry_rank=3, exit_rank=5)
                else:
                    weights = hc.rank_ls_weights(signal, events, 5, 5, entry_rank=5, exit_rank=5)
                add_xs(
                    f"{label}|{signal_name}|reb{reb}|{mode}",
                    weights,
                    {"signal": signal_name, "rebalance_hours": reb, "mode": mode},
                )
    # One L1 z-score configuration for turnover/cost comparison.
    events = hc.make_events(panel.index, hours=(0,), minute=0)
    events = events[events >= start]
    weights = hc.zscore_ls_weights(-bf["bz7"], events, max_weight=0.25)
    add_xs(
        f"{label}|xbz7|reb24|l1",
        weights,
        {"signal": "xbz7", "rebalance_hours": 24, "mode": "l1"},
    )

    # Pair basis mean reversion (long spot / short perp when basis is rich).
    for spec in pair_specs:
        config = hc.BasisConfig(**spec)
        weights = hc.basis_pair_weights(panel, config, start=start)
        name = (
            f"{label}|bp_ez{spec['entry_z']}_xz{spec['exit_z']}"
            f"_ch{len(spec['check_hours'])}_{spec['max_names']}"
        )
        add_pair(
            name,
            weights,
            {
                "kind": "basis_pair",
                "entry_z": spec["entry_z"],
                "exit_z": spec["exit_z"],
                "max_hold_hours": spec["max_hold_hours"],
                "check_hours": list(spec["check_hours"]),
                "max_names": spec["max_names"],
                "margin": spec["margin_fraction"],
                "z_window_bars": spec["z_window_bars"],
            },
        )
    return runs


# ---------------------------------------------------------------------------
# Walk-forward and fixed-split evaluation.
# ---------------------------------------------------------------------------
def _series_bundle(run: CandidateRun, mult: float) -> dict[str, pd.Series]:
    portfolio = run.portfolio(mult)
    return {
        "returns": portfolio.returns,
        "gross": portfolio.gross_returns,
        "costs": run.total_costs(mult),
        "funding": portfolio.funding_cost,
        "turnover": portfolio.turnover,
        "weights": portfolio.weights,
    }


def _stitch_slices(
    runs_selected: dict[str, CandidateRun],
    slices: dict[str, list[pd.Timestamp]],
    mult: float,
) -> dict[str, pd.Series]:
    """Stitch per-fold slices of selected candidates into one OOS series."""
    parts: dict[str, list[pd.Series]] = {
        "returns": [],
        "gross": [],
        "costs": [],
        "funding": [],
        "turnover": [],
    }
    weight_parts: list[pd.DataFrame] = []
    activity_parts: list[pd.DataFrame] = []
    for fold_key, timestamps in slices.items():
        if not timestamps:
            continue
        run = runs_selected[fold_key]
        bundle = _series_bundle(run, mult)
        begin, end = timestamps[0], timestamps[1]
        mask = (bundle["returns"].index >= begin) & (bundle["returns"].index <= end)
        for key in parts:
            parts[key].append(bundle[key].loc[mask])
        weight_parts.append(bundle["weights"].loc[mask])
        act = run.activity.loc[mask]
        activity_parts.append(act)
    out: dict[str, pd.Series] = {}
    for key, values in parts.items():
        if not values:
            out[key] = pd.Series(dtype=float)
        else:
            stitched = pd.concat(values).sort_index()
            out[key] = stitched[~stitched.index.duplicated(keep="last")]
    if weight_parts:
        weights = pd.concat(weight_parts).sort_index()
        weights = weights[~weights.index.duplicated(keep="last")]
    else:
        weights = pd.DataFrame()
    if activity_parts:
        activity = pd.concat(activity_parts).sort_index()
        activity = activity[~activity.index.duplicated(keep="last")]
    else:
        activity = pd.DataFrame()
    out["weights"] = weights
    out["activity"] = activity
    return out


def _metrics_from_stitched(
    stitched: dict[str, pd.Series],
    is_pair: bool,
    hours_per_bar: float,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    include_activity: bool = True,
) -> dict[str, float]:
    """Evaluate stitched series through shared period metrics."""
    returns = stitched["returns"]
    if returns.empty:
        return {}
    portfolio = hc.stitched_result(
        name="stitched",
        returns=returns,
        gross_returns=stitched["gross"],
        total_costs=stitched["costs"],
        funding_cost=stitched["funding"],
        turnover=stitched["turnover"],
        weights=stitched["weights"],
    )
    if is_pair:
        res = hc.PairBacktestResult(
            name="stitched",
            portfolio=portfolio,
            total_costs=stitched["costs"],
            extra_costs=stitched["costs"] * 0.0,
            spot_weights=stitched["activity"],
            perp_weights=-stitched["activity"],
        )
        return hc.evaluate_pair(
            res, hours_per_bar, start=start, end=end, include_activity=include_activity
        )
    res_xs = hc.XsBacktestResult(
        name="stitched", portfolio=portfolio, total_costs=stitched["costs"]
    )
    return hc.evaluate_xs(
        res_xs, hours_per_bar, start=start, end=end, include_activity=include_activity
    )


def _ensemble_slices(
    runs: list[CandidateRun],
    folds: list[dict[str, pd.Timestamp]],
    mult: float,
    is_pair: bool,
) -> dict[str, pd.Series]:
    """Equal-weight ensemble across candidates for each fold's test window."""
    parts = {"returns": [], "gross": [], "costs": [], "funding": [], "turnover": []}
    weights_parts: list[pd.DataFrame] = []
    activity_parts: list[pd.DataFrame] = []
    for fold in folds:
        begin, end = fold["validation_end"], fold["test_end"]
        returns_parts, gross_parts, cost_parts, funding_parts, turnover_parts = [], [], [], [], []
        w_list, a_list = [], []
        for run in runs:
            bundle = _series_bundle(run, mult)
            mask = (bundle["returns"].index >= begin) & (bundle["returns"].index <= end)
            returns_parts.append(bundle["returns"].loc[mask])
            gross_parts.append(bundle["gross"].loc[mask])
            cost_parts.append(bundle["costs"].loc[mask])
            funding_parts.append(bundle["funding"].loc[mask])
            turnover_parts.append(bundle["turnover"].loc[mask])
            w_list.append(bundle["weights"].loc[mask])
            a_list.append(run.activity.loc[mask])
        parts["returns"].append(pd.concat(returns_parts, axis=1).mean(axis=1))
        parts["gross"].append(pd.concat(gross_parts, axis=1).mean(axis=1))
        parts["costs"].append(pd.concat(cost_parts, axis=1).mean(axis=1))
        parts["funding"].append(pd.concat(funding_parts, axis=1).mean(axis=1))
        parts["turnover"].append(pd.concat(turnover_parts, axis=1).mean(axis=1))
        weights_parts.append(pd.concat(w_list).groupby(level=0).mean())
        activity_parts.append(pd.concat(a_list).groupby(level=0).mean())
    out: dict[str, pd.Series] = {}
    for key, values in parts.items():
        stitched = pd.concat(values).sort_index()
        out[key] = stitched[~stitched.index.duplicated(keep="last")]
    weights = pd.concat(weights_parts).sort_index()
    out["weights"] = weights[~weights.index.duplicated(keep="last")]
    activity = pd.concat(activity_parts).sort_index()
    out["activity"] = activity[~activity.index.duplicated(keep="last")]
    return out


def run_walk_forward(
    runs: list[CandidateRun],
    family_label: str,
    is_pair: bool,
    hours_per_bar: float,
    data_start: pd.Timestamp,
    data_end: pd.Timestamp,
    train_months: int,
    val_months: int,
    test_months: int,
    step_months: int,
    min_pct_invested: float,
    selection_pool: Optional[list[CandidateRun]] = None,
    output_prefix: str = "hf_carry",
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Rolling walk-forward selection, stitched OOS and fold metrics."""
    pool = [r for r in (selection_pool or runs) if r.eligible]
    if not pool:
        pool = list(runs)
    folds = hc.generate_folds(
        data_start, data_end, train_months, val_months, test_months, step_months
    )
    if not folds:
        raise ValueError(f"No folds fit for {family_label}")
    validation_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    selected_runs: dict[str, CandidateRun] = {}
    slices: dict[str, list[pd.Timestamp]] = {}
    selections: list[dict[str, Any]] = []
    for fold_number, fold in enumerate(folds):
        candidates: dict[str, dict[str, float]] = {}
        for run in pool:
            val_metrics = evaluate_run(
                run,
                1.0,
                start=fold["train_end"],
                end=fold["validation_end"],
                include_activity=False,
            )
            candidates[run.name] = val_metrics
            validation_rows.append(
                {
                    "family": family_label,
                    "fold": fold_number,
                    "train_start": str(fold["train_start"]),
                    "train_end": str(fold["train_end"]),
                    "validation_end": str(fold["validation_end"]),
                    "test_end": str(fold["test_end"]),
                    "candidate": run.name,
                    "subfamily": run.subfamily,
                    "val_sharpe": val_metrics.get("sharpe"),
                    "val_cagr": val_metrics.get("cagr_pct"),
                    "val_vol": val_metrics.get("annual_vol_pct"),
                    "val_dd": val_metrics.get("max_drawdown_pct"),
                    "val_pct_invested": val_metrics.get("pct_invested"),
                    "val_turnover": val_metrics.get("turnover_annual"),
                }
            )
        selected_name, selected_val = hc.select_on_validation(
            candidates,
            min_return_pct=0.0,
            min_sharpe=0.0,
            max_drawdown_pct=-60.0,
            min_pct_invested=min_pct_invested,
        )
        selected_run = next(r for r in pool if r.name == selected_name)
        selected_runs[str(fold_number)] = selected_run
        slices[str(fold_number)] = [fold["validation_end"], fold["test_end"]]
        test1x = evaluate_run(selected_run, 1.0, start=fold["validation_end"], end=fold["test_end"])
        test2x = evaluate_run(
            selected_run,
            2.0,
            start=fold["validation_end"],
            end=fold["test_end"],
            include_activity=False,
        )
        test0x = evaluate_run(
            selected_run,
            0.0,
            start=fold["validation_end"],
            end=fold["test_end"],
            include_activity=False,
        )
        train1x = evaluate_run(
            selected_run,
            1.0,
            start=fold["train_start"],
            end=fold["train_end"],
            include_activity=False,
        )
        selections.append(
            {
                "fold": fold_number,
                "selected": selected_name,
                "subfamily": selected_run.subfamily,
                "params": selected_run.params,
                "validation": {
                    k: selected_val.get(k)
                    for k in [
                        "sharpe",
                        "cagr_pct",
                        "annual_vol_pct",
                        "max_drawdown_pct",
                        "pct_invested",
                        "turnover_annual",
                    ]
                },
            }
        )
        fold_rows.append(
            {
                "family": family_label,
                "fold": fold_number,
                "train_start": str(fold["train_start"]),
                "train_end": str(fold["train_end"]),
                "validation_end": str(fold["validation_end"]),
                "test_end": str(fold["test_end"]),
                "selected": selected_name,
                "subfamily": selected_run.subfamily,
                "train_sharpe_1x": train1x.get("sharpe"),
                "val_sharpe_1x": selected_val.get("sharpe"),
                "val_cagr_1x": selected_val.get("cagr_pct"),
                "val_dd_1x": selected_val.get("max_drawdown_pct"),
                "test_sharpe_1x": test1x.get("sharpe"),
                "test_cagr_1x": test1x.get("cagr_pct"),
                "test_vol_1x": test1x.get("annual_vol_pct"),
                "test_dd_1x": test1x.get("max_drawdown_pct"),
                "test_turnover": test1x.get("turnover_annual"),
                "test_cost_pct": test1x.get("total_cost_drag_pct_annual"),
                "test_funding_pct": test1x.get("funding_income_pct_annual"),
                "test_trades_per_day": test1x.get("trades_per_day"),
                "test_median_hold_h": test1x.get("median_holding_hours"),
                "test_pct_invested": test1x.get("pct_invested"),
                "test_sharpe_2x": test2x.get("sharpe"),
                "test_sharpe_0x": test0x.get("sharpe"),
                "test_cagr_2x": test2x.get("cagr_pct"),
            }
        )

    # Stitched selected OOS (1x/2x/0x) and ensemble (1x/2x).
    stitched_1x = _stitch_slices(selected_runs, slices, 1.0)
    stitched_2x = _stitch_slices(selected_runs, slices, 2.0)
    stitched_0x = _stitch_slices(selected_runs, slices, 0.0)
    ensemble_1x = _ensemble_slices(runs, folds, 1.0, is_pair)
    ensemble_2x = _ensemble_slices(runs, folds, 2.0, is_pair)

    oos_start = folds[0]["validation_end"]
    oos_end = folds[-1]["test_end"]
    selected_oos_1x = _metrics_from_stitched(stitched_1x, is_pair, hours_per_bar)
    selected_oos_2x = _metrics_from_stitched(
        stitched_2x, is_pair, hours_per_bar, include_activity=False
    )
    selected_oos_0x = _metrics_from_stitched(
        stitched_0x, is_pair, hours_per_bar, include_activity=False
    )
    ensemble_oos_1x = _metrics_from_stitched(
        ensemble_1x, is_pair, hours_per_bar, include_activity=False
    )
    ensemble_oos_2x = _metrics_from_stitched(
        ensemble_2x, is_pair, hours_per_bar, include_activity=False
    )
    last2_1x = _metrics_from_stitched(
        stitched_1x, is_pair, hours_per_bar, start=LAST2_START, include_activity=False
    )
    last2_2x = _metrics_from_stitched(
        stitched_2x, is_pair, hours_per_bar, start=LAST2_START, include_activity=False
    )
    ensemble_last2_1x = _metrics_from_stitched(
        ensemble_1x, is_pair, hours_per_bar, start=LAST2_START, include_activity=False
    )

    # Per-year OOS table.
    yearly_rows: list[dict[str, Any]] = []
    for year in range(int(oos_start.year), int(oos_end.year) + 1):
        begin = pd.Timestamp(f"{year}-01-01", tz="UTC")
        finish = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
        ym = _metrics_from_stitched(stitched_1x, is_pair, hours_per_bar, start=begin, end=finish)
        if ym:
            yearly_rows.append(
                {
                    "family": family_label,
                    "year": year,
                    "sharpe_1x": ym.get("sharpe"),
                    "cagr_1x": ym.get("cagr_pct"),
                    "vol_1x": ym.get("annual_vol_pct"),
                    "dd_1x": ym.get("max_drawdown_pct"),
                    "turnover": ym.get("turnover_annual"),
                    "cost_pct": ym.get("total_cost_drag_pct_annual"),
                    "funding_pct": ym.get("funding_income_pct_annual"),
                    "trades_per_day": ym.get("trades_per_day"),
                    "median_hold_h": ym.get("median_holding_hours"),
                }
            )

    # Persist fold and validation tables.
    pd.DataFrame(fold_rows).to_csv(
        results_dir / f"{output_prefix}_wf_{family_label}_folds.csv", index=False
    )
    pd.DataFrame(validation_rows).to_csv(
        results_dir / f"{output_prefix}_wf_{family_label}_validation.csv", index=False
    )
    return {
        "family": family_label,
        "is_pair": is_pair,
        "hours_per_bar": hours_per_bar,
        "folds": [dict(f) for f in folds],
        "selections": selections,
        "selected_oos_1x": selected_oos_1x,
        "selected_oos_2x": selected_oos_2x,
        "selected_oos_0x": selected_oos_0x,
        "ensemble_oos_1x": ensemble_oos_1x,
        "ensemble_oos_2x": ensemble_oos_2x,
        "last2y_1x": last2_1x,
        "last2y_2x": last2_2x,
        "ensemble_last2y_1x": ensemble_last2_1x,
        "yearly": yearly_rows,
        "stitched_1x": stitched_1x,
        "stitched_2x": stitched_2x,
        "stitched_0x": stitched_0x,
        "ensemble_1x": ensemble_1x,
        "ensemble_2x": ensemble_2x,
        "oos_start": oos_start,
        "oos_end": oos_end,
        "run_names": [r.name for r in runs],
    }


def run_fixed_split(
    runs: list[CandidateRun],
    family_label: str,
    is_pair: bool,
    hours_per_bar: float,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
    test_end: pd.Timestamp,
    min_pct_invested: float,
    selection_pool: Optional[list[CandidateRun]] = None,
) -> dict[str, Any]:
    """Select on validation once and evaluate on the last-two-years test window."""
    pool = [r for r in (selection_pool or runs) if r.eligible]
    if not pool:
        pool = list(runs)
    candidates: dict[str, dict[str, float]] = {}
    for run in pool:
        candidates[run.name] = evaluate_run(
            run, 1.0, start=train_end, end=validation_end, include_activity=False
        )
    selected_name, selected_val = hc.select_on_validation(
        candidates,
        min_return_pct=0.0,
        min_sharpe=0.0,
        max_drawdown_pct=-60.0,
        min_pct_invested=min_pct_invested,
    )
    selected_run = next(r for r in pool if r.name == selected_name)
    test1x = evaluate_run(selected_run, 1.0, start=validation_end, end=test_end)
    test2x = evaluate_run(
        selected_run, 2.0, start=validation_end, end=test_end, include_activity=False
    )
    test0x = evaluate_run(
        selected_run, 0.0, start=validation_end, end=test_end, include_activity=False
    )
    train1x = evaluate_run(
        selected_run, 1.0, start=train_start, end=train_end, include_activity=False
    )
    # Ensemble across all candidates on the test window.
    parts = {"returns": [], "gross": [], "costs": [], "funding": [], "turnover": []}
    w_list, a_list = [], []
    for run in runs:
        bundle = _series_bundle(run, 1.0)
        mask = (bundle["returns"].index >= validation_end) & (bundle["returns"].index <= test_end)
        parts["returns"].append(bundle["returns"].loc[mask])
        parts["gross"].append(bundle["gross"].loc[mask])
        parts["costs"].append(bundle["costs"].loc[mask])
        parts["funding"].append(bundle["funding"].loc[mask])
        parts["turnover"].append(bundle["turnover"].loc[mask])
        w_list.append(bundle["weights"].loc[mask])
        a_list.append(run.activity.loc[mask])
    ens: dict[str, pd.Series] = {}
    for key, values in parts.items():
        ens[key] = pd.concat(values, axis=1).mean(axis=1)
    ens["weights"] = pd.concat(w_list).groupby(level=0).mean()
    ens["activity"] = pd.concat(a_list).groupby(level=0).mean()
    ensemble_metrics = _metrics_from_stitched(ens, is_pair, hours_per_bar, include_activity=False)
    return {
        "family": family_label,
        "selected": selected_name,
        "subfamily": selected_run.subfamily,
        "params": selected_run.params,
        "train": {
            k: train1x.get(k) for k in ["sharpe", "cagr_pct", "annual_vol_pct", "max_drawdown_pct"]
        },
        "validation": {
            k: selected_val.get(k)
            for k in ["sharpe", "cagr_pct", "annual_vol_pct", "max_drawdown_pct", "pct_invested"]
        },
        "test_1x": {
            k: test1x.get(k)
            for k in [
                "sharpe",
                "cagr_pct",
                "annual_vol_pct",
                "max_drawdown_pct",
                "turnover_annual",
                "total_cost_drag_pct_annual",
                "funding_income_pct_annual",
                "trades_per_day",
                "trades_per_month",
                "median_holding_hours",
                "pct_invested",
                "breakeven_per_side_bps",
                "breakeven_cost_multiplier",
            ]
        },
        "test_2x": {k: test2x.get(k) for k in ["sharpe", "cagr_pct", "max_drawdown_pct"]},
        "test_0x": {"sharpe": test0x.get("sharpe"), "cagr_pct": test0x.get("cagr_pct")},
        "ensemble_test_1x": {
            k: ensemble_metrics.get(k) for k in ["sharpe", "cagr_pct", "max_drawdown_pct"]
        },
        "train_start": str(train_start),
        "train_end": str(train_end),
        "validation_end": str(validation_end),
        "test_end": str(test_end),
    }


# ---------------------------------------------------------------------------
# Reference and integration outputs.
# ---------------------------------------------------------------------------
def build_static_reference(
    symbols: Sequence[str],
    start: pd.Timestamp,
    kind: str,
    cache_dir: Path,
) -> tuple[CandidateRun, pd.DataFrame]:
    """Full-history static delta-neutral reference (base margin 0.20)."""
    panel = hc.load_pair_panel(
        symbols,
        "1h",
        3650,
        cache_dir=cache_dir,
        min_quote_volume=1e5,
        max_ffill_bars=24,
    )
    spot, perp = hc.static_basket_weights(panel, symbols, margin_fraction=0.20, start=start)
    r1 = hc.run_pair_portfolio(panel, spot, perp, name=kind)
    r0 = hc.run_pair_portfolio(panel, spot, perp, cost_multiplier=0.0, name=f"{kind}_0x")
    r2 = hc.run_pair_portfolio(panel, spot, perp, cost_multiplier=2.0, name=f"{kind}_2x")
    run = CandidateRun(
        name=kind,
        family="reference",
        subfamily="static",
        universe=",".join(symbols),
        params={
            "kind": "static_delta_neutral",
            "symbols": list(symbols),
            "margin_fraction": 0.20,
            "gross1_scale": 0.5 * 1.20,
            "start": str(start),
            "data_end": str(panel.index.max()),
        },
        is_pair=True,
        hours_per_bar=1.0,
        res0x=r0,
        res1x=r1,
        res2x=r2,
        activity=spot,
        start=start,
    )
    return run, panel


def write_pair_series(
    run: CandidateRun,
    results_dir: Path,
    prefix: str,
    oos_start: Optional[pd.Timestamp] = None,
    oos_end: Optional[pd.Timestamp] = None,
    note: str = "",
) -> dict[str, Any]:
    """Write per-bar returns/equity CSVs (base and gross-1 scaled)."""
    portfolio = run.portfolio(1.0)
    costs = run.total_costs(1.0)
    scale = 0.5 * (1.0 + 0.20)  # margin 20% full deployment -> gross 1
    index = portfolio.returns.index
    mask = pd.Series(True, index=index)
    if oos_start is not None:
        mask &= index >= oos_start
    if oos_end is not None:
        mask &= index <= oos_end
    idx = index[mask]
    net = portfolio.returns.reindex(idx).fillna(0.0)
    gross = portfolio.gross_returns.reindex(idx).fillna(0.0)
    funding_pnl = -portfolio.funding_cost.reindex(idx).fillna(0.0)
    cost = costs.reindex(idx).fillna(0.0)
    equity = 10_000.0 * (1.0 + net).cumprod()
    equity_g1 = 10_000.0 * (1.0 + net * scale).cumprod()
    returns_frame = pd.DataFrame(
        {
            "net_return": net,
            "gross_return": gross,
            "funding_pnl": funding_pnl,
            "total_cost": cost,
            "net_return_gross1": net * scale,
            "gross_return_gross1": gross * scale,
            "funding_pnl_gross1": funding_pnl * scale,
            "total_cost_gross1": cost * scale,
        },
        index=idx,
    )
    returns_frame.index.name = "timestamp"
    returns_frame.to_csv(results_dir / f"{prefix}_returns.csv")
    equity_frame = pd.DataFrame(
        {
            "equity_base": equity,
            "equity_gross1": equity_g1,
            "net_return": net,
            "net_return_gross1": net * scale,
        },
        index=idx,
    )
    equity_frame.index.name = "timestamp"
    equity_frame.to_csv(results_dir / f"{prefix}_equity.csv")
    config = {
        "name": run.name,
        "family": run.family,
        "subfamily": run.subfamily,
        "universe": run.universe,
        "params": run.params,
        "costs": {
            "perp_fee_per_side": hc.PERP_FEE_RATE,
            "perp_slippage_per_side": hc.PERP_SLIPPAGE,
            "spot_fee_per_side": hc.SPOT_FEE_RATE,
            "spot_slippage_per_side": hc.SPOT_SLIPPAGE,
            "cost_multiplier": 1.0,
        },
        "margin_fraction": 0.20,
        "gross1_scale": scale,
        "data_cleaning": DATA_CLEANING_ASSUMPTIONS,
        "margin_assumptions": MARGIN_ASSUMPTIONS,
        "execution": EXECUTION_ASSUMPTIONS,
        "oos_start": str(oos_start) if oos_start is not None else str(idx.min()),
        "oos_end": str(oos_end) if oos_end is not None else str(idx.max()),
        "bars": int(len(idx)),
        "note": note,
    }
    (results_dir / f"{prefix}_config.json").write_text(json.dumps(config, indent=2, default=str))
    return config


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["all", "explore", "walkforward"], default="all")
    parser.add_argument("--output-prefix", default="hf_carry")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--skip-15m", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    prefix = args.output_prefix
    t_start = time.time()

    LOGGER.info("Loading 1h pair panel (20 candidates) ...")
    panel_1h = hc.load_pair_panel(
        hc.DEFAULT_CANDIDATES,
        "1h",
        3650,
        cache_dir=cache_dir,
        min_quote_volume=1e5,
        max_ffill_bars=24,
    )
    pp_all20 = perp_panel_from(panel_1h, hc.DEFAULT_CANDIDATES)
    feat_all20 = funding_features(pp_all20)
    feat_all20.update(basis_features(panel_1h))
    pair_runs = build_pair_runs(panel_1h, feat_all20, START_1H)
    LOGGER.info("Built %d pair carry candidates (%.1fs)", len(pair_runs), time.time() - t_start)

    # Cross-sectional funding candidates for both universes.
    xs_runs_all20 = build_xs_runs(panel_1h, feat_all20, START_1H, "all20")
    panel_majors = hc.PairPanel(
        index=panel_1h.index,
        spot=panel_1h.spot[hc.DEFAULT_MAJORS],
        perp=panel_1h.perp[hc.DEFAULT_MAJORS],
        spot_valid=panel_1h.spot_valid[hc.DEFAULT_MAJORS],
        perp_valid=panel_1h.perp_valid[hc.DEFAULT_MAJORS],
        funding_events=panel_1h.funding_events[hc.DEFAULT_MAJORS],
        funding_mask=panel_1h.funding_mask[hc.DEFAULT_MAJORS],
        interval="1h",
    )
    pp_majors = perp_panel_from(panel_majors, hc.DEFAULT_MAJORS)
    feat_majors = funding_features(pp_majors)
    feat_majors.update(basis_features(panel_majors))
    xs_runs_majors = build_xs_runs(panel_majors, feat_majors, START_1H, "majors10")
    LOGGER.info("Built XS funding candidates (%.1fs)", time.time() - t_start)

    # Basis candidates on 1h majors.
    pair_basis_specs_1h = [
        {
            "entry_z": 2.0,
            "exit_z": 0.0,
            "max_hold_hours": 24.0,
            "max_names": 3,
            "margin_fraction": 0.20,
            "z_window_bars": 168,
            "z_min_periods": 48,
            "check_hours": (0, 4, 8, 12, 16, 20),
        },
        {
            "entry_z": 2.5,
            "exit_z": 0.0,
            "max_hold_hours": 24.0,
            "max_names": 3,
            "margin_fraction": 0.20,
            "z_window_bars": 168,
            "z_min_periods": 48,
            "check_hours": (0, 8, 16),
        },
        {
            "entry_z": 2.5,
            "exit_z": 0.5,
            "max_hold_hours": 24.0,
            "max_names": 5,
            "margin_fraction": 0.20,
            "z_window_bars": 168,
            "z_min_periods": 48,
            "check_hours": (0, 8, 16),
        },
        {
            "entry_z": 3.0,
            "exit_z": 0.0,
            "max_hold_hours": 24.0,
            "max_names": 3,
            "margin_fraction": 0.20,
            "z_window_bars": 168,
            "z_min_periods": 48,
            "check_hours": (0, 8, 16),
        },
        {
            "entry_z": 3.0,
            "exit_z": 0.0,
            "max_hold_hours": 24.0,
            "max_names": 5,
            "margin_fraction": 0.20,
            "z_window_bars": 168,
            "z_min_periods": 48,
            "check_hours": (0, 8, 16),
        },
        {
            "entry_z": 2.0,
            "exit_z": 0.0,
            "max_hold_hours": 24.0,
            "max_names": 5,
            "margin_fraction": 0.20,
            "z_window_bars": 168,
            "z_min_periods": 48,
            "check_hours": (0, 4, 8, 12, 16, 20),
        },
    ]
    basis_runs_1h = build_basis_runs(panel_majors, START_1H, "1h", "majors10", pair_basis_specs_1h)
    LOGGER.info("Built 1h basis candidates (%.1fs)", time.time() - t_start)

    # 15m basis candidates.
    panel_15m = None
    basis_runs_15m: list[CandidateRun] = []
    if not args.skip_15m:
        LOGGER.info("Loading 15m pair panel (10 majors) ...")
        panel_15m = hc.load_pair_panel(
            hc.DEFAULT_MAJORS,
            "15m",
            730,
            cache_dir=cache_dir,
            min_quote_volume=2.5e4,
            max_ffill_bars=96,
        )
        pair_basis_specs_15m = [
            {
                "entry_z": 2.5,
                "exit_z": 0.0,
                "max_hold_hours": 24.0,
                "max_names": 3,
                "margin_fraction": 0.20,
                "z_window_bars": 672,
                "z_min_periods": 168,
                "check_hours": (0, 4, 8, 12, 16, 20),
            },
            {
                "entry_z": 2.5,
                "exit_z": 0.0,
                "max_hold_hours": 24.0,
                "max_names": 3,
                "margin_fraction": 0.20,
                "z_window_bars": 672,
                "z_min_periods": 168,
                "check_hours": tuple(range(24)),
            },
            {
                "entry_z": 3.0,
                "exit_z": 0.0,
                "max_hold_hours": 24.0,
                "max_names": 3,
                "margin_fraction": 0.20,
                "z_window_bars": 672,
                "z_min_periods": 168,
                "check_hours": (0, 4, 8, 12, 16, 20),
            },
            {
                "entry_z": 3.0,
                "exit_z": 0.0,
                "max_hold_hours": 24.0,
                "max_names": 5,
                "margin_fraction": 0.20,
                "z_window_bars": 672,
                "z_min_periods": 168,
                "check_hours": (0, 4, 8, 12, 16, 20),
            },
        ]
        basis_runs_15m = build_basis_runs(
            panel_15m, START_15M, "15m", "majors10", pair_basis_specs_15m
        )
        LOGGER.info("Built 15m basis candidates (%.1fs)", time.time() - t_start)
    basis_xs_1h = [r for r in basis_runs_1h if not r.is_pair]
    basis_pair_1h = [r for r in basis_runs_1h if r.is_pair]
    basis_xs_15m = [r for r in basis_runs_15m if not r.is_pair]
    basis_pair_15m = [r for r in basis_runs_15m if r.is_pair]

    # Reference static full-history files (BTC, BTC+ETH).
    btc_ref, _ = build_static_reference(
        ["BTCUSDT"], pd.Timestamp("2019-09-10", tz="UTC"), "ref_btc", cache_dir
    )
    btc_eth_ref, _ = build_static_reference(
        ["BTCUSDT", "ETHUSDT"], pd.Timestamp("2019-11-28", tz="UTC"), "ref_btc_eth", cache_dir
    )
    reference_rows = [
        candidate_table_row(btc_ref, LAST2_START),
        candidate_table_row(btc_eth_ref, LAST2_START),
    ]
    pd.DataFrame(reference_rows).to_csv(results_dir / f"{prefix}_references.csv", index=False)
    for run, ref_prefix, note in [
        (
            btc_ref,
            f"{prefix}_ref_btc",
            "Static BTC-only delta-neutral, full history since 2019-09-10.",
        ),
        (
            btc_eth_ref,
            f"{prefix}_ref_btc_eth",
            "Static equal-weight BTC+ETH delta-neutral, full history since 2019-11-28.",
        ),
    ]:
        write_pair_series(run, results_dir, ref_prefix, note=note)
    LOGGER.info("Wrote static references (%.1fs)", time.time() - t_start)

    # Candidate tables (full period and last 2y).
    all_candidates = pair_runs + xs_runs_all20 + xs_runs_majors + basis_runs_1h + basis_runs_15m
    candidate_rows = [candidate_table_row(r, LAST2_START) for r in all_candidates]
    pd.DataFrame(candidate_rows).to_csv(results_dir / f"{prefix}_candidates.csv", index=False)
    # Family-specific tables.
    for family_name, group in [
        ("pair_carry", pair_runs),
        ("xs_funding_all20", xs_runs_all20),
        ("xs_funding_majors10", xs_runs_majors),
        ("basis_xs_1h", basis_xs_1h),
        ("basis_pair_1h", basis_pair_1h),
        ("basis_xs_15m", basis_xs_15m),
        ("basis_pair_15m", basis_pair_15m),
    ]:
        if group:
            pd.DataFrame([candidate_table_row(r, LAST2_START) for r in group]).to_csv(
                results_dir / f"{prefix}_candidates_{family_name}.csv", index=False
            )
    LOGGER.info("Wrote candidate tables (%.1fs)", time.time() - t_start)

    if args.mode == "explore":
        print("Explore mode complete; candidate tables written.")
        return 0

    # Walk-forward evaluations.
    wf_results: dict[str, Any] = {}
    wf_results["pair_carry_all"] = run_walk_forward(
        pair_runs,
        "pair_carry_all",
        True,
        1.0,
        START_1H,
        END_1H,
        24,
        6,
        6,
        6,
        min_pct_invested=5.0,
        output_prefix=prefix,
        results_dir=results_dir,
    )
    pair_dynamic = [r for r in pair_runs if r.subfamily == "dynamic"]
    wf_results["pair_carry_dynamic"] = run_walk_forward(
        pair_dynamic,
        "pair_carry_dynamic",
        True,
        1.0,
        START_1H,
        END_1H,
        24,
        6,
        6,
        6,
        min_pct_invested=5.0,
        output_prefix=prefix,
        results_dir=results_dir,
    )
    pair_threshold = [r for r in pair_runs if r.subfamily == "threshold"]
    wf_results["pair_carry_threshold"] = run_walk_forward(
        pair_threshold,
        "pair_carry_threshold",
        True,
        1.0,
        START_1H,
        END_1H,
        24,
        6,
        6,
        6,
        min_pct_invested=5.0,
        output_prefix=prefix,
        results_dir=results_dir,
    )
    wf_results["xs_funding_all20"] = run_walk_forward(
        xs_runs_all20,
        "xs_funding_all20",
        False,
        1.0,
        START_1H,
        END_1H,
        24,
        6,
        6,
        6,
        min_pct_invested=0.0,
        output_prefix=prefix,
        results_dir=results_dir,
    )
    wf_results["xs_funding_majors10"] = run_walk_forward(
        xs_runs_majors,
        "xs_funding_majors10",
        False,
        1.0,
        START_1H,
        END_1H,
        24,
        6,
        6,
        6,
        min_pct_invested=0.0,
        output_prefix=prefix,
        results_dir=results_dir,
    )
    wf_results["basis_xs_1h"] = run_walk_forward(
        basis_xs_1h,
        "basis_xs_1h",
        False,
        1.0,
        START_1H,
        END_1H,
        24,
        6,
        6,
        6,
        min_pct_invested=0.0,
        output_prefix=prefix,
        results_dir=results_dir,
    )
    wf_results["basis_pair_1h"] = run_walk_forward(
        basis_pair_1h,
        "basis_pair_1h",
        True,
        1.0,
        START_1H,
        END_1H,
        24,
        6,
        6,
        6,
        min_pct_invested=0.0,
        output_prefix=prefix,
        results_dir=results_dir,
    )
    if basis_xs_15m:
        wf_results["basis_xs_15m"] = run_walk_forward(
            basis_xs_15m,
            "basis_xs_15m",
            False,
            0.25,
            START_15M,
            END_15M,
            6,
            3,
            3,
            3,
            min_pct_invested=0.0,
            output_prefix=prefix,
            results_dir=results_dir,
        )
    if basis_pair_15m:
        wf_results["basis_pair_15m"] = run_walk_forward(
            basis_pair_15m,
            "basis_pair_15m",
            True,
            0.25,
            START_15M,
            END_15M,
            6,
            3,
            3,
            3,
            min_pct_invested=0.0,
            output_prefix=prefix,
            results_dir=results_dir,
        )
    LOGGER.info("Completed walk-forward runs (%.1fs)", time.time() - t_start)

    # Fixed train/validation/test split (test = last two years for 1h).
    fixed_rows: list[dict[str, Any]] = []
    fixed_specs: list[tuple] = [
        (
            "pair_carry_all",
            pair_runs,
            True,
            1.0,
            FIXED_TRAIN_START,
            FIXED_VAL_START,
            FIXED_VAL_END,
            FIXED_TEST_END,
            5.0,
        ),
        (
            "pair_carry_dynamic",
            pair_dynamic,
            True,
            1.0,
            FIXED_TRAIN_START,
            FIXED_VAL_START,
            FIXED_VAL_END,
            FIXED_TEST_END,
            5.0,
        ),
        (
            "pair_carry_threshold",
            pair_threshold,
            True,
            1.0,
            FIXED_TRAIN_START,
            FIXED_VAL_START,
            FIXED_VAL_END,
            FIXED_TEST_END,
            5.0,
        ),
        (
            "xs_funding_all20",
            xs_runs_all20,
            False,
            1.0,
            FIXED_TRAIN_START,
            FIXED_VAL_START,
            FIXED_VAL_END,
            FIXED_TEST_END,
            0.0,
        ),
        (
            "xs_funding_majors10",
            xs_runs_majors,
            False,
            1.0,
            FIXED_TRAIN_START,
            FIXED_VAL_START,
            FIXED_VAL_END,
            FIXED_TEST_END,
            0.0,
        ),
        (
            "basis_xs_1h",
            basis_xs_1h,
            False,
            1.0,
            FIXED_TRAIN_START,
            FIXED_VAL_START,
            FIXED_VAL_END,
            FIXED_TEST_END,
            0.0,
        ),
        (
            "basis_pair_1h",
            basis_pair_1h,
            True,
            1.0,
            FIXED_TRAIN_START,
            FIXED_VAL_START,
            FIXED_VAL_END,
            FIXED_TEST_END,
            0.0,
        ),
    ]
    if basis_xs_15m:
        fixed_specs.append(
            (
                "basis_xs_15m",
                basis_xs_15m,
                False,
                0.25,
                FIXED15_TRAIN_START,
                FIXED15_VAL_START,
                FIXED15_VAL_END,
                FIXED15_TEST_END,
                0.0,
            )
        )
    if basis_pair_15m:
        fixed_specs.append(
            (
                "basis_pair_15m",
                basis_pair_15m,
                True,
                0.25,
                FIXED15_TRAIN_START,
                FIXED15_VAL_START,
                FIXED15_VAL_END,
                FIXED15_TEST_END,
                0.0,
            )
        )
    for (
        label,
        runs_group,
        is_pair,
        hpb,
        train_start,
        val_start,
        val_end,
        test_end,
        min_inv,
    ) in fixed_specs:
        fixed_rows.append(
            run_fixed_split(
                runs_group,
                label,
                is_pair,
                hpb,
                train_start,
                val_start,
                val_end,
                test_end,
                min_pct_invested=min_inv,
            )
        )
    pd.DataFrame(
        [
            {
                "family": row["family"],
                "selected": row["selected"],
                "subfamily": row["subfamily"],
                "train_sharpe": row["train"].get("sharpe"),
                "val_sharpe": row["validation"].get("sharpe"),
                "val_cagr": row["validation"].get("cagr_pct"),
                "val_dd": row["validation"].get("max_drawdown_pct"),
                "test_sharpe_1x": row["test_1x"].get("sharpe"),
                "test_cagr_1x": row["test_1x"].get("cagr_pct"),
                "test_vol_1x": row["test_1x"].get("annual_vol_pct"),
                "test_dd_1x": row["test_1x"].get("max_drawdown_pct"),
                "test_turnover": row["test_1x"].get("turnover_annual"),
                "test_cost_pct": row["test_1x"].get("total_cost_drag_pct_annual"),
                "test_funding_pct": row["test_1x"].get("funding_income_pct_annual"),
                "test_trades_per_day": row["test_1x"].get("trades_per_day"),
                "test_median_hold_h": row["test_1x"].get("median_holding_hours"),
                "test_pct_invested": row["test_1x"].get("pct_invested"),
                "test_breakeven_bps": row["test_1x"].get("breakeven_per_side_bps"),
                "test_sharpe_2x": row["test_2x"].get("sharpe"),
                "test_sharpe_0x": row["test_0x"].get("sharpe"),
                "ensemble_test_sharpe_1x": row["ensemble_test_1x"].get("sharpe"),
                "validation_end": row["validation_end"],
                "test_end": row["test_end"],
            }
            for row in fixed_rows
        ]
    ).to_csv(results_dir / f"{prefix}_fixed_split.csv", index=False)
    (results_dir / f"{prefix}_fixed_split.json").write_text(
        json.dumps(fixed_rows, indent=2, default=str)
    )
    LOGGER.info("Completed fixed split (%.1fs)", time.time() - t_start)

    # ------------------------------------------------------------------
    # Integration deliverables for the lead.
    # ------------------------------------------------------------------
    pair_wf = wf_results["pair_carry_all"]
    dynamic_wf = wf_results["pair_carry_dynamic"]
    best_oos_config = {
        "family": "pair_carry_all",
        "selection": "rolling 24m train / 6m validation / 6m test, step 6m; select on validation Sharpe",
        "oos_start": str(pair_wf["oos_start"]),
        "oos_end": str(pair_wf["oos_end"]),
        "folds": pair_wf["folds"],
        "selections": pair_wf["selections"],
        "costs": {
            "perp_fee_per_side": hc.PERP_FEE_RATE,
            "perp_slippage_per_side": hc.PERP_SLIPPAGE,
            "spot_fee_per_side": hc.SPOT_FEE_RATE,
            "spot_slippage_per_side": hc.SPOT_SLIPPAGE,
        },
        "margin_fraction": 0.20,
        "gross1_scale": 0.5 * 1.20,
        "data_cleaning": DATA_CLEANING_ASSUMPTIONS,
        "margin_assumptions": MARGIN_ASSUMPTIONS,
        "execution": EXECUTION_ASSUMPTIONS,
        "universe": "candidates20: BTC,ETH,SOL,BNB,XRP,DOGE,ADA,AVAX,LINK,DOT,LTC,TRX,BCH,ETC,XLM,ATOM,FIL,NEAR,UNI,AAVE",
        "notes": (
            "Weights are +w spot and -w short perp per active name; base config uses "
            "margin 20% of short-perp notional and fully deploys K slots. "
            "Multiply base returns by gross1_scale=0.6 to get gross-1 (50/50) scaling. "
            "Fills at next bar open/close-to-close; both-leg costs; funding credited to short leg."
        ),
    }
    (results_dir / f"{prefix}_best_oos_config.json").write_text(
        json.dumps(best_oos_config, indent=2, default=str)
    )
    # Write best overall OOS portfolio series.
    pair_wf_1x = pair_wf["stitched_1x"]
    write_stitched_pair_series(
        pair_wf_1x,
        results_dir,
        f"{prefix}_best_oos",
        pair_wf["oos_start"],
        pair_wf["oos_end"],
        "Rolling walk-forward selected pair carry OOS (selected on validation each fold).",
    )
    # Write dynamic-only OOS series.
    dyn_1x = dynamic_wf["stitched_1x"]
    write_stitched_pair_series(
        dyn_1x,
        results_dir,
        f"{prefix}_best_dynamic",
        dynamic_wf["oos_start"],
        dynamic_wf["oos_end"],
        "Rolling walk-forward selected dynamic basket OOS (dynamic candidates only).",
    )
    dyn_config = {
        "family": "pair_carry_dynamic",
        "selection": "rolling 24m train / 6m validation / 6m test; select among dynamic baskets on validation Sharpe",
        "oos_start": str(dynamic_wf["oos_start"]),
        "oos_end": str(dynamic_wf["oos_end"]),
        "folds": dynamic_wf["folds"],
        "selections": dynamic_wf["selections"],
        "margin_fraction": 0.20,
        "gross1_scale": 0.6,
        "data_cleaning": DATA_CLEANING_ASSUMPTIONS,
        "margin_assumptions": MARGIN_ASSUMPTIONS,
        "execution": EXECUTION_ASSUMPTIONS,
        "universe": "candidates20",
    }
    (results_dir / f"{prefix}_best_dynamic_config.json").write_text(
        json.dumps(dyn_config, indent=2, default=str)
    )

    # Fixed-split last-2y series for the selected pair carry candidate.
    pair_fixed = next(row for row in fixed_rows if row["family"] == "pair_carry_all")
    selected_fixed_run = next(r for r in pair_runs if r.name == pair_fixed["selected"])
    write_pair_series(
        selected_fixed_run,
        results_dir,
        f"{prefix}_fixed_last2y_{pair_fixed['selected']}",
        oos_start=FIXED_VAL_END,
        oos_end=FIXED_TEST_END,
        note=f"Fixed-split selected candidate ({pair_fixed['selected']}); last-2y test window.",
    )

    # Per-family OOS return and equity series for blending.
    combined_1h: dict[str, pd.Series] = {}
    for label, result in wf_results.items():
        stitched = result["stitched_1x"]
        if stitched["returns"].empty:
            continue
        frame = pd.DataFrame(
            {
                "net_return": stitched["returns"],
                "gross_return": stitched["gross"],
                "funding_pnl": -stitched["funding"],
                "total_cost": stitched["costs"],
            }
        )
        frame.index.name = "timestamp"
        frame.to_csv(results_dir / f"{prefix}_oos_{label}_returns.csv")
        equity = 10_000.0 * (1.0 + stitched["returns"]).cumprod()
        eq = pd.DataFrame({"equity": equity, "net_return": stitched["returns"]})
        eq.index.name = "timestamp"
        eq.to_csv(results_dir / f"{prefix}_oos_{label}_equity.csv")
        if float(result.get("hours_per_bar", 1.0)) == 1.0:
            combined_1h[f"{label}|net_return"] = stitched["returns"]
            combined_1h[f"{label}|gross_return"] = stitched["gross"]
    if combined_1h:
        frame = pd.DataFrame(combined_1h).sort_index()
        frame.index.name = "timestamp"
        frame.to_csv(results_dir / f"{prefix}_oos_returns.csv")

    # Summary JSON (drop large series; keep metrics/folds/selections).
    def clean_result(result: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in result.items()
            if k
            not in {
                "stitched_1x",
                "stitched_2x",
                "stitched_0x",
                "ensemble_1x",
                "ensemble_2x",
            }
        }

    summary = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "data": {
            "pair_1h_rows": int(len(panel_1h.index)),
            "pair_1h_start": str(panel_1h.index.min()),
            "pair_1h_end": str(panel_1h.index.max()),
            "basis_15m_rows": int(len(panel_15m.index)) if panel_15m is not None else 0,
            "basis_15m_start": str(panel_15m.index.min()) if panel_15m is not None else None,
            "basis_15m_end": str(panel_15m.index.max()) if panel_15m is not None else None,
        },
        "costs": {
            "perp_fee_per_side": hc.PERP_FEE_RATE,
            "perp_slippage_per_side": hc.PERP_SLIPPAGE,
            "spot_fee_per_side": hc.SPOT_FEE_RATE,
            "spot_slippage_per_side": hc.SPOT_SLIPPAGE,
        },
        "walk_forward": {k: clean_result(v) for k, v in wf_results.items()},
        "fixed_split": fixed_rows,
        "references": reference_rows,
    }
    (results_dir / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    LOGGER.info("Wrote summary JSON and integration files (%.1fs)", time.time() - t_start)
    print(f"Done in {time.time() - t_start:.1f}s. Results in {results_dir}")
    return 0


def write_stitched_pair_series(
    stitched: dict[str, pd.Series],
    results_dir: Path,
    prefix: str,
    oos_start: pd.Timestamp,
    oos_end: pd.Timestamp,
    note: str,
) -> None:
    """Write per-bar returns/equity for a stitched pair-carry OOS series."""
    returns = stitched["returns"]
    gross = stitched["gross"]
    costs = stitched["costs"]
    funding_cost = stitched["funding"]
    scale = 0.6
    equity = 10_000.0 * (1.0 + returns).cumprod()
    equity_g1 = 10_000.0 * (1.0 + returns * scale).cumprod()
    frame = pd.DataFrame(
        {
            "net_return": returns,
            "gross_return": gross,
            "funding_pnl": -funding_cost,
            "total_cost": costs,
            "net_return_gross1": returns * scale,
            "gross_return_gross1": gross * scale,
            "funding_pnl_gross1": -funding_cost * scale,
            "total_cost_gross1": costs * scale,
        }
    )
    frame.index.name = "timestamp"
    frame.to_csv(results_dir / f"{prefix}_returns.csv")
    eq = pd.DataFrame(
        {
            "equity_base": equity,
            "equity_gross1": equity_g1,
            "net_return": returns,
            "net_return_gross1": returns * scale,
        }
    )
    eq.index.name = "timestamp"
    eq.to_csv(results_dir / f"{prefix}_equity.csv")


if __name__ == "__main__":
    raise SystemExit(main())
