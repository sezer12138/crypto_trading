"""Phase-1 shadow-runner primitives for the default 13-factor portfolio.

This is the allocation-level shadow lane.  It does not place exchange orders;
it reproduces the default sleeve-level daily target weights, keeps a small
forward shadow ledger, and validates the exact last-fold replay against the
published walk-forward artifacts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from live.state import append_journal
from perp_backtest.factor_portfolio import load_factor_returns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "factor_portfolio_default.yaml"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "factor13_default_20261220"
DEFAULT_STATE_DIR = PROJECT_ROOT / "data" / "live" / "factor13_shadow"
RETURNS_FILE = "factor_portfolio_optimized_13_returns.csv"
WEIGHTS_FILE = "factor_portfolio_optimized_13_weights.csv"
SUMMARY_FILE = "factor_portfolio_optimized_13_summary.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_date(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC").normalize()


def load_default_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def ordered_base_weights(config: Mapping[str, Any]) -> pd.Series:
    """Return the default base weights in the config cluster order."""
    names: list[str] = []
    for cluster_names in config["clusters"].values():
        names.extend(cluster_names)
    weights = pd.Series(config["weights"], dtype=float).reindex(names)
    if weights.isna().any():
        raise ValueError("default config weights do not cover all cluster sleeves")
    if abs(float(weights.sum()) - 1.0) > 1e-8:
        raise ValueError("default base weights must sum to one")
    return weights


def latest_fold_window(
    summary: Mapping[str, Any], decision_date: Any
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the current nominal fold [start, end_exclusive) for a decision date."""
    folds = summary["folds"]
    if not folds:
        raise ValueError("summary contains no walk-forward folds")
    start = _utc_date(folds[-1]["test"][0])
    step_months = int(summary["method"]["walk_forward"]["step_months"])
    end = start + pd.DateOffset(months=step_months)
    date = _utc_date(decision_date)
    if date < start:
        raise ValueError(f"{date.date()} is before the latest fold start {start.date()}")
    if date >= end:
        raise ValueError(
            f"fold expired after {end.date()}: rerun optimize_factor_portfolio.py with new data "
            "before making a shadow decision"
        )
    return start, end


def load_shadow_frames(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load the published default artifacts used by the shadow lane.

    Returns ``(factor_returns, portfolio_returns, summary)``.  ``factor_returns``
    has the 13 sleeve columns on the portfolio return dates.
    """
    results_dir = Path(results_dir)
    returns = pd.read_csv(results_dir / RETURNS_FILE, index_col=0, parse_dates=True)
    returns.index = pd.to_datetime(returns.index, utc=True)
    factor_returns = load_factor_returns(
        results_dir, include_momentum=True, include_alt_alpha=True
    ).reindex(returns.index)
    if factor_returns.isna().any().any():
        raise ValueError("factor return panel does not cover every portfolio return date")
    summary = json.loads((results_dir / SUMMARY_FILE).read_text())
    return factor_returns, returns, summary


def causal_vol_scale(
    base_returns: pd.Series,
    *,
    target_vol: float,
    lookback: int,
    lower_scale: float,
    upper_scale: float,
) -> pd.Series:
    """Reproduce ``apply_causal_volatility_target``'s scale calculation."""
    values = pd.Series(base_returns, dtype=float).sort_index()
    realized = values.rolling(lookback, min_periods=lookback).std() * np.sqrt(365.0)
    return (target_vol / realized).clip(lower_scale, upper_scale).shift(1).fillna(1.0)


def scale_from_history(
    base_returns: list[float],
    *,
    target_vol: float,
    lookback: int,
    lower_scale: float,
    upper_scale: float,
) -> float:
    """Scale for the next day from a trailing base-return window."""
    values = pd.Series(base_returns, dtype=float).iloc[-lookback:]
    if len(values) < lookback:
        return 1.0
    vol = float(values.std() * np.sqrt(365.0))
    if not np.isfinite(vol) or vol <= 0.0:
        return 1.0
    return float(np.clip(target_vol / vol, lower_scale, upper_scale))


def validate_last_fold(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate that the config-driven shadow targets reproduce the last fold."""
    config = load_default_config(config_path)
    factor_returns, returns, summary = load_shadow_frames(results_dir)
    weights = pd.read_csv(Path(results_dir) / WEIGHTS_FILE, index_col=0, parse_dates=True)
    weights.index = pd.to_datetime(weights.index, utc=True)

    start, _ = latest_fold_window(summary, returns.index.max())
    idx = returns.index[returns.index >= start]
    vol_cfg = config["volatility_target"]
    target_vol = float(vol_cfg["target_vol"])
    lookback = int(vol_cfg["lookback"])
    lower_scale = float(vol_cfg["lower_scale"])
    upper_scale = float(vol_cfg["upper_scale"])
    cost_bps = float(config["allocation_cost_bps"])

    base = ordered_base_weights(config)
    base_diff = weights.loc[idx, base.index].fillna(0.0).sub(base, axis=1).abs().max().max()
    recalculated_scale = causal_vol_scale(
        returns["base_net_return"],
        target_vol=target_vol,
        lookback=lookback,
        lower_scale=lower_scale,
        upper_scale=upper_scale,
    )
    scale_diff = recalculated_scale.loc[idx].sub(returns.loc[idx, "vol_scale"]).abs().max()
    shadow_target_weights = pd.DataFrame(
        np.outer(recalculated_scale.loc[idx].to_numpy(), base.to_numpy()),
        index=idx,
        columns=base.index,
    )
    effective_backtest_weights = (
        weights.loc[idx, base.index].fillna(0.0).mul(returns.loc[idx, "vol_scale"], axis=0)
    )
    target_diff = shadow_target_weights.sub(effective_backtest_weights).abs().max().max()

    full_targets = (
        weights.loc[returns.index, base.index].fillna(0.0).mul(returns["vol_scale"], axis=0)
    )
    from perp_backtest.factor_optimizer import simulate_dynamic_weights

    replay_net, _ = simulate_dynamic_weights(
        factor_returns.loc[returns.index],
        full_targets.reindex(columns=factor_returns.columns).fillna(0.0),
        cost_bps=cost_bps,
    )
    replay_diff = replay_net.sub(returns["vol_targeted_net_return"]).abs().max()

    checks = {
        "max_abs_base_weight_diff": float(base_diff),
        "max_abs_scale_diff": float(scale_diff),
        "max_abs_target_weight_diff": float(target_diff),
        "max_abs_return_diff": float(replay_diff),
    }
    ok = base_diff < 1e-8 and scale_diff < 1e-10 and target_diff < 1e-8 and replay_diff < 1e-9
    result = {
        "generated_at": utc_now(),
        "window": [str(start.date()), str(idx.max().date())],
        "n_days": int(len(idx)),
        "checks": checks,
        "ok": bool(ok),
    }
    if state_dir is not None:
        out = Path(state_dir)
        out.mkdir(parents=True, exist_ok=True)
        _atomic_json(out / "validation_last_fold.json", result)
    if not ok:
        raise RuntimeError(f"last-fold shadow validation failed: {checks}")
    return result


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


@dataclass
class FactorShadowState:
    version: int = 1
    created_at: str = ""
    updated_at: str = ""
    last_mark_date: str | None = None
    last_decision_date: str | None = None
    next_target_date: str | None = None
    fold_start: str | None = None
    fold_end_exclusive: str | None = None
    equity: float = 10_000.0
    peak_equity: float = 10_000.0
    base_weights: dict[str, float] = field(default_factory=dict)
    target_weights: dict[str, float] = field(default_factory=dict)
    # Actual sleeve weights after the previous day's return (for drift/cost accounting).
    holdings_weights: dict[str, float] = field(default_factory=dict)
    base_return_history: list[dict[str, Any]] = field(default_factory=list)
    last_scale: float | None = None
    needs_refit: bool = False

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FactorShadowState":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: payload[key] for key in known if key in payload})


def load_shadow_state(path: Path) -> FactorShadowState:
    if not path.exists():
        return FactorShadowState(created_at=utc_now(), updated_at=utc_now())
    return FactorShadowState.from_dict(json.loads(path.read_text()))


def save_shadow_state(path: Path, state: FactorShadowState) -> None:
    state.updated_at = utc_now()
    _atomic_json(path, asdict(state))


def _write_decision(
    state_dir: Path,
    *,
    decision_date: pd.Timestamp,
    target_date: pd.Timestamp,
    base_weights: pd.Series,
    scale: float,
    target_weights: pd.Series,
    equity: float,
) -> None:
    payload = {
        "generated_at": utc_now(),
        "decision_date": str(decision_date.date()),
        "target_date": str(target_date.date()),
        "base_weights": {k: float(v) for k, v in base_weights.items()},
        "vol_scale": float(scale),
        "target_weights": {k: float(v) for k, v in target_weights.items()},
        "target_gross": float(target_weights.abs().sum()),
        "equity": float(equity),
    }
    _atomic_json(state_dir / "decisions" / f"decision_{decision_date.date()}.json", payload)


def _base_history_tail(returns: pd.DataFrame, lookback: int) -> list[dict[str, Any]]:
    tail = returns["base_net_return"].iloc[-lookback:]
    return [{"date": str(stamp.date()), "return": float(value)} for stamp, value in tail.items()]


def _decision_for_next_day(
    state: FactorShadowState,
    decision_date: pd.Timestamp,
    config: Mapping[str, Any],
) -> pd.Series:
    """Set state target weights for decision_date + 1 UTC day."""
    vol_cfg = config["volatility_target"]
    history = [item["return"] for item in state.base_return_history]
    scale = scale_from_history(
        history,
        target_vol=float(vol_cfg["target_vol"]),
        lookback=int(vol_cfg["lookback"]),
        lower_scale=float(vol_cfg["lower_scale"]),
        upper_scale=float(vol_cfg["upper_scale"]),
    )
    target_date = decision_date + pd.Timedelta(days=1)
    base = pd.Series(state.base_weights, dtype=float)
    target = base * scale
    state.last_decision_date = str(decision_date.date())
    state.next_target_date = str(target_date.date())
    state.last_scale = scale
    state.target_weights = {k: float(v) for k, v in target.items()}
    # Starting from the next-day target is the initial entry.  Keeping this as
    # the current holding makes the first marked day charge zero entry cost,
    # matching simulate_dynamic_weights' first-row convention.
    if not state.holdings_weights:
        state.holdings_weights = dict(state.target_weights)
    return target


def initialise_shadow_state(
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    state_dir: str | Path = DEFAULT_STATE_DIR,
    initial_capital: float = 10_000.0,
) -> tuple[FactorShadowState, dict]:
    """Validate the last fold and create the first forward shadow decision."""
    state_dir = Path(state_dir)
    config = load_default_config(config_path)
    factor_returns, returns, summary = load_shadow_frames(results_dir)
    validation = validate_last_fold(results_dir, config_path, state_dir)

    state_path = state_dir / "state.json"
    if state_path.exists():
        raise RuntimeError(f"shadow state already exists: {state_path}")
    last_date = returns.index.max()
    start, end = latest_fold_window(summary, last_date)
    state = FactorShadowState(
        created_at=utc_now(),
        updated_at=utc_now(),
        last_mark_date=str(last_date.date()),
        fold_start=str(start.date()),
        fold_end_exclusive=str(end.date()),
        equity=float(initial_capital),
        peak_equity=float(initial_capital),
        base_weights={k: float(v) for k, v in ordered_base_weights(config).items()},
        base_return_history=_base_history_tail(
            returns, int(config["volatility_target"]["lookback"])
        ),
    )
    target = _decision_for_next_day(state, last_date, config)
    save_shadow_state(state_path, state)
    _write_decision(
        state_dir,
        decision_date=last_date,
        target_date=pd.Timestamp(state.next_target_date, tz="UTC"),
        base_weights=pd.Series(state.base_weights),
        scale=float(state.last_scale or 1.0),
        target_weights=target,
        equity=state.equity,
    )
    append_journal(
        state_dir / "journal.jsonl",
        {
            "event": "shadow_initialised",
            "validation": validation,
            "decision": state.last_decision_date,
        },
    )
    print(f"Initialised shadow state at {state_path}; target for {state.next_target_date}")
    return state, validation


def advance_shadow(
    state: FactorShadowState,
    *,
    factor_returns: pd.DataFrame,
    config: Mapping[str, Any],
    state_dir: str | Path,
) -> FactorShadowState:
    """Mark any newly available daily returns and write the next decision."""
    state_dir = Path(state_dir)
    if state.last_mark_date is None:
        raise ValueError("shadow state has not been initialised")
    last_mark = pd.Timestamp(state.last_mark_date, tz="UTC")
    new_dates = factor_returns.index[factor_returns.index > last_mark].sort_values()
    if len(new_dates) == 0:
        return state
    ledger_path = state_dir / "ledger.csv"
    ledger = (
        pd.read_csv(ledger_path)
        if ledger_path.exists()
        else pd.DataFrame(
            columns=[
                "date",
                "base_return",
                "gross_return",
                "turnover",
                "cost",
                "net_return",
                "equity",
            ]
        )
    )
    if "date" in ledger:
        already = set(ledger["date"].astype(str))
    else:
        already = set()

    cost_bps = float(config["allocation_cost_bps"])
    for date in new_dates:
        if str(date.date()) != state.next_target_date:
            raise RuntimeError(
                f"shadow date gap: expected target {state.next_target_date}, got {date.date()}"
            )
        target = (
            pd.Series(state.target_weights, dtype=float).reindex(factor_returns.columns).fillna(0.0)
        )
        holding = (
            pd.Series(state.holdings_weights, dtype=float)
            .reindex(factor_returns.columns)
            .fillna(0.0)
        )
        returns = factor_returns.loc[date].astype(float)
        turnover = float((target - holding).abs().sum())
        gross = float((target * returns).sum())
        cost = turnover * cost_bps / 10_000.0
        net = gross - cost
        state.equity *= 1.0 + net
        state.peak_equity = max(state.peak_equity, state.equity)
        # Weights after the day's return; this is the familiar daily-rebalance
        # drift formula used by simulate_dynamic_weights.
        if 1.0 + net <= 0:
            raise RuntimeError("shadow equity became non-positive")
        after = target.mul(1.0 + returns) / (1.0 + net)
        base = (
            pd.Series(state.base_weights, dtype=float).reindex(factor_returns.columns).fillna(0.0)
        )
        base_return = float((base * returns).sum())
        state.base_return_history.append({"date": str(date.date()), "return": base_return})
        state.base_return_history = state.base_return_history[
            -int(config["volatility_target"]["lookback"]) :
        ]
        state.holdings_weights = {k: float(v) for k, v in after.items()}
        state.last_mark_date = str(date.date())

        # The last fold is fixed; crossing into a new six-month fold requires
        # a fresh canonical optimization, not a silent continuation with old weights.
        if date + pd.Timedelta(days=1) >= _utc_date(state.fold_end_exclusive):
            if str(date.date()) not in already:
                ledger.loc[len(ledger)] = {
                    "date": str(date.date()),
                    "base_return": base_return,
                    "gross_return": gross,
                    "turnover": turnover,
                    "cost": cost,
                    "net_return": net,
                    "equity": state.equity,
                }
                ledger.to_csv(ledger_path, index=False)
                already.add(str(date.date()))
            state.next_target_date = None
            state.target_weights = {}
            state.needs_refit = True
            save_shadow_state(state_dir / "state.json", state)
            append_journal(
                state_dir / "journal.jsonl",
                {"event": "shadow_fold_end", "date": str(date.date()), "equity": state.equity},
            )
            return state
        target_next = _decision_for_next_day(state, date, config)
        if str(date.date()) not in already:
            ledger.loc[len(ledger)] = {
                "date": str(date.date()),
                "base_return": base_return,
                "gross_return": gross,
                "turnover": turnover,
                "cost": cost,
                "net_return": net,
                "equity": state.equity,
            }
            ledger.to_csv(ledger_path, index=False)
            already.add(str(date.date()))
        _write_decision(
            state_dir,
            decision_date=date,
            target_date=pd.Timestamp(state.next_target_date, tz="UTC"),
            base_weights=base,
            scale=float(state.last_scale or 1.0),
            target_weights=target_next,
            equity=state.equity,
        )
        append_journal(
            state_dir / "journal.jsonl",
            {
                "event": "shadow_marked",
                "date": str(date.date()),
                "gross_return": gross,
                "net_return": net,
                "equity": state.equity,
                "next_target_date": state.next_target_date,
            },
        )
    return state


def roll_shadow_to_new_fold(
    state: FactorShadowState,
    *,
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
    state_dir: str | Path,
) -> FactorShadowState:
    """Adopt newly fitted base weights after a confirmed fold boundary.

    Call this only after rerunning the default optimizer on the new data.  The
    equity and trailing base-return history carry over; the base weights and
    fold window switch atomically.
    """
    if not state.needs_refit:
        raise ValueError("shadow state is not waiting for a fold refit")
    if state.last_mark_date is None:
        raise ValueError("shadow state has no last mark date")
    new_start = _utc_date(summary["folds"][-1]["test"][0])
    old_end = _utc_date(state.fold_end_exclusive)
    if new_start <= _utc_date(state.fold_start):
        raise RuntimeError(
            "no new walk-forward fold in the results; rerun optimize_factor_portfolio.py first"
        )
    if new_start != old_end:
        raise RuntimeError(
            f"new fold starts {new_start.date()}, expected {old_end.date()}; results are not aligned"
        )
    step_months = int(summary["method"]["walk_forward"]["step_months"])
    new_end = new_start + pd.DateOffset(months=step_months)
    state.base_weights = {k: float(v) for k, v in ordered_base_weights(config).items()}
    state.fold_start = str(new_start.date())
    state.fold_end_exclusive = str(new_end.date())
    state.needs_refit = False
    state.target_weights = {}
    state.next_target_date = None
    target = _decision_for_next_day(state, _utc_date(state.last_mark_date), config)
    state_dir = Path(state_dir)
    save_shadow_state(state_dir / "state.json", state)
    _write_decision(
        state_dir,
        decision_date=_utc_date(state.last_mark_date),
        target_date=pd.Timestamp(state.next_target_date, tz="UTC"),
        base_weights=pd.Series(state.base_weights),
        scale=float(state.last_scale or 1.0),
        target_weights=target,
        equity=state.equity,
    )
    append_journal(
        state_dir / "journal.jsonl",
        {"event": "shadow_fold_rolled", "fold_start": state.fold_start, "next_target": state.next_target_date},
    )
    return state


def latest_target_frame(state: FactorShadowState) -> pd.DataFrame:
    """Return the current target weights as a date-indexed one-row frame."""
    if not state.target_weights:
        return pd.DataFrame()
    return pd.DataFrame(
        [state.target_weights],
        index=pd.DatetimeIndex([pd.Timestamp(state.next_target_date, tz="UTC")]),
    )
