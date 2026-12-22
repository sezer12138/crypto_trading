#!/usr/bin/env python3
"""Persistent scheduler for the 13-factor Binance testnet simulation.

Every hour after the UTC close: refresh event 1h data, refresh event weights,
rewrite the symbol-target snapshot, and reconcile/execute the testnet delta.

At 00:05 UTC: refresh all daily data, rebuild factor sleeves and the P/event
artifacts, rerun the walk-forward optimizer, sync a new fold's base weights into
the default config if necessary, advance the shadow state, rewrite targets, and
reconcile/execute the new daily target.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RESULTS = PROJECT_ROOT / "results" / "factor13_default_20261220"
STATE_DIR = PROJECT_ROOT / "data" / "live" / "factor13_shadow"
SCHEDULER_STATE = STATE_DIR / "scheduler_state.json"
LOCK = STATE_DIR / "scheduler.lock"
LOG = PROJECT_ROOT / "logs" / "factor13_scheduler.log"
CONFIG = PROJECT_ROOT / "config" / "factor_portfolio_default.yaml"


def log(message: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat()} {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as handle:
        handle.write(line + "\n")


def run(script: str, *args: str, timeout: int = 1800) -> None:
    command = [PY, str(PROJECT_ROOT / "scripts" / script), *args]
    log("RUN " + " ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True, timeout=timeout)


def load_scheduler_state() -> dict:
    if SCHEDULER_STATE.exists():
        return json.loads(SCHEDULER_STATE.read_text())
    return {"last_daily_date": None, "last_event_hour": None}


def save_scheduler_state(state: dict) -> None:
    SCHEDULER_STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SCHEDULER_STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    tmp.replace(SCHEDULER_STATE)


def latest_closed_event_hour() -> str:
    path = PROJECT_ROOT / "data" / "historical" / "perp_full_BTCUSDT_1h_3650d.csv"
    stamp = pd.read_csv(path, usecols=["timestamp"]).timestamp.iloc[-1]
    return pd.Timestamp(stamp).tz_convert("UTC").isoformat()


def sync_default_weights() -> None:
    summary = json.loads((RESULTS / "factor_portfolio_optimized_13_summary.json").read_text())
    final = {k: float(v) for k, v in summary["final_fold_weights"].items()}
    returns = pd.read_csv(
        RESULTS / "factor_portfolio_optimized_13_returns.csv",
        index_col=0,
        parse_dates=True,
    )
    config = yaml.safe_load(CONFIG.read_text())
    average = {
        k: float(v) for k, v in summary.get("average_walk_forward_weights", {}).items()
    }
    scale = float(returns["vol_scale"].dropna().iloc[-1])
    as_of = str(summary["method"]["walk_forward"]["last_test"])
    changed = (
        any(abs(float(config["weights"].get(k, 0.0)) - v) > 1e-10 for k, v in final.items())
        or abs(float(config.get("last_volatility_scale", 0.0)) - scale) > 1e-12
        or str(config.get("as_of")) != as_of
        or any(
            abs(float(config.get("average_walk_forward_weights", {}).get(k, 0.0)) - v)
            > 1e-12
            for k, v in average.items()
        )
    )
    if changed:
        config["weights"] = final
        config["average_walk_forward_weights"] = average
        config["last_volatility_scale"] = scale
        config["as_of"] = as_of
        CONFIG.write_text(yaml.safe_dump(config, sort_keys=False))
        log("default config weights synced from optimizer final_fold_weights")
        # A fresh fold after a refit requires a shadow state rebuild. Fail early.
        if (STATE_DIR / "state.json").exists():
            log("WARNING: new fold weights detected; shadow state may need rollover via run_factor_shadow --once")


def daily_cycle(now: datetime) -> None:
    log("DAILY cycle start")
    run("refresh_factor_live_data.py")
    run("backtest_turtle.py", "--cache-dir", "data/historical", "--results-dir", str(RESULTS),
        "--system", "both", "--symbols", "BTCUSDT,ETHUSDT,SOLUSDT")
    run("backtest_factor_zoo.py", "--cache-dir", "data/historical", "--results-dir", str(RESULTS))
    run("build_momentum_factor.py", "--cache-dir", "data/historical", "--results-dir", str(RESULTS))
    run("refresh_p_top30_factor.py")
    p_daily = pd.read_csv(PROJECT_ROOT / "results/binance_refresh_20261220/p_top30_hold3_daily.csv", index_col=0, parse_dates=True)["net"]
    p_eq = (1.0 + p_daily).cumprod() * 10_000.0
    p_eq.rename("equity").to_csv(RESULTS / "factor_p_top30_equity.csv")
    # Rebuild the event sleeve and its walk-forward top-8 selection from fresh data.
    run("hf_event_carry.py", "--prefix", "hf_event_binance_to_now_20261220")
    event_daily = pd.read_csv(PROJECT_ROOT / "results/hf_event_binance_to_now_20261220_daily.csv", index_col=0, parse_dates=True)["event"]
    event_eq = (1.0 + event_daily).cumprod() * 10_000.0
    event_eq.rename("equity").to_csv(RESULTS / "factor_vwap_event_equity.csv")
    run("optimize_factor_portfolio.py", "--results-dir", str(RESULTS))
    sync_default_weights()
    # A fold-boundary advance exits 2 with needs_refit=true; re-run once so
    # roll_shadow_to_new_fold adopts the newly fitted config weights.
    shadow_command = [PY, str(PROJECT_ROOT / "scripts/run_factor_shadow.py"), "--once"]
    first = subprocess.run(shadow_command, cwd=PROJECT_ROOT)
    if first.returncode == 2:
        subprocess.run(shadow_command, cwd=PROJECT_ROOT, check=True)
    elif first.returncode != 0:
        raise RuntimeError(f"run_factor_shadow.py --once exited {first.returncode}")
    run("run_factor_targets.py", "--json")
    run("run_factor_testnet.py", "--once", "--execute")
    log("DAILY cycle complete")


def hourly_tick(now: datetime) -> None:
    # Refresh only event symbols, then use the latest closed hour.
    run("refresh_factor_live_data.py", "--event-only", "--skip-funding")
    stamp = latest_closed_event_hour()
    run("run_factor_targets.py", "--event-timestamp", stamp, "--json")
    run("run_factor_testnet.py", "--once", "--execute")
    log(f"EVENT tick complete for {stamp}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-now", action="store_true", help="run one daily cycle and exit")
    parser.add_argument("--event-now", action="store_true", help="run one hourly event tick and exit")
    args = parser.parse_args()
    if args.daily_now:
        daily_cycle(datetime.now(timezone.utc)); return 0
    if args.event_now:
        hourly_tick(datetime.now(timezone.utc)); return 0
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock_handle = LOCK.open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another scheduler instance holds the lock; exiting"); return 0
    state = load_scheduler_state()
    log("scheduler started")
    while True:
        now = datetime.now(timezone.utc)
        # 00:05 UTC: the UTC day has closed. Only run once per date.
        if now.hour == 0 and now.minute >= 5 and state.get("last_daily_date") != now.date().isoformat():
            try:
                daily_cycle(now)
                state["last_daily_date"] = now.date().isoformat()
                # Daily target already used the latest event hour; avoid a duplicate tick.
                state["last_event_hour"] = latest_closed_event_hour()
                save_scheduler_state(state)
            except Exception as exc:
                log(f"DAILY failed: {exc}")
        # Every hour at :02 UTC, after the previous hourly candle has closed.
        # The first closed hour after the daily cycle is handled explicitly above.
        event_hour = (now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)).isoformat()
        if now.minute >= 2 and state.get("last_event_hour") != event_hour:
            try:
                hourly_tick(now)
                state["last_event_hour"] = latest_closed_event_hour()
                save_scheduler_state(state)
            except Exception as exc:
                log(f"EVENT tick failed: {exc}")
        time.sleep(20)


if __name__ == "__main__":
    raise SystemExit(main())
