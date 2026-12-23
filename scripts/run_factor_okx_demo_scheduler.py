#!/usr/bin/env python3
"""Persistent scheduler for the 13-factor OKX demo executor.

The shared factor pipeline (the existing daily/hourly shadow scheduler) rewrites
``data/live/factor13_shadow/symbol_targets/target_<date>.csv``.  This process
watches that shared target snapshot and runs the independent OKX demo executor
(``run_factor_okx_demo.py --once --execute``) whenever it is rewritten.
It never places Binance orders and shares no Binance exchange client.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = PROJECT_ROOT / "data" / "live" / "factor13_okx_demo"
SHADOW_DIR = PROJECT_ROOT / "data" / "live" / "factor13_shadow"
SCHEDULER_STATE = STATE_DIR / "scheduler_state.json"
LOCK_PATH = STATE_DIR / "scheduler.lock"
LOG_PATH = PROJECT_ROOT / "logs" / "factor13_okx_demo_scheduler.log"
EXECUTOR_LOG_PATH = PROJECT_ROOT / "logs" / "factor13_okx_demo_executor.log"
RUNNER = PROJECT_ROOT / "scripts" / "run_factor_okx_demo.py"


def log(message: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat()} {message}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as handle:
        handle.write(line + "\n")


def _read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text())
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def target_signature(shadow_dir: Path = SHADOW_DIR) -> dict | None:
    """Return the current shared target identity, or ``None`` when unavailable."""
    state = _read_json(shadow_dir / "state.json")
    target_date = state.get("next_target_date")
    if not target_date:
        return None
    target_path = shadow_dir / "symbol_targets" / f"target_{target_date}.csv"
    if not target_path.exists():
        return None
    return {
        "target_date": str(target_date),
        "sha256": hashlib.sha256(target_path.read_bytes()).hexdigest(),
        # The shared pipeline rewrites this file every hourly/daily cycle.  A
        # new rewrite is also a rebalance trigger even when the content is
        # unchanged, mirroring the Binance-lane hourly cadence.
        "mtime_ns": int(target_path.stat().st_mtime_ns),
    }


def _run_executor(args: argparse.Namespace) -> int:
    command = [
        sys.executable,
        str(RUNNER),
        "--once",
        "--execute",
        "--state-dir",
        str(args.state_dir),
        "--shadow-dir",
        str(args.shadow_dir),
    ]
    log("RUN " + " ".join(command))
    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=args.executor_timeout,
        )
    except subprocess.TimeoutExpired:
        log(f"OKX demo executor timed out after {args.executor_timeout}s")
        return 124
    EXECUTOR_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EXECUTOR_LOG_PATH.open("a") as handle:
        handle.write(f"\n=== {datetime.now(timezone.utc).isoformat()} ===\n")
        handle.write(result.stdout)
        if result.stderr:
            handle.write("\n[stderr]\n" + result.stderr)
    log(f"OKX demo executor exit={result.returncode}")
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
        log("okx executor failure tail: " + " | ".join(tail))
    return result.returncode


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=30, help="poll interval in seconds")
    parser.add_argument("--retry", type=int, default=300, help="retry delay after a failed run")
    parser.add_argument(
        "--executor-timeout", type=int, default=1800, help="timeout for one executor run"
    )
    parser.add_argument("--state-dir", type=Path, default=STATE_DIR)
    parser.add_argument("--shadow-dir", type=Path, default=SHADOW_DIR)
    parser.add_argument(
        "--once",
        action="store_true",
        help="check the current target once and exit (for cron/smoke testing)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    lock_handle = (args.state_dir / "scheduler.lock").open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another OKX demo scheduler is already running; exiting", flush=True)
        return 0

    state_path = args.state_dir / "scheduler_state.json"
    state = _read_json(state_path)
    if args.once:
        try:
            signature = target_signature(args.shadow_dir)
            if signature is None:
                log("no shared symbol target is available yet")
                return 0
            if state.get("last_target_signature") == signature:
                log("shared symbol target already processed")
                return 0
            returncode = _run_executor(args)
            if returncode != 0:
                return returncode
            state["last_target_signature"] = signature
            state["last_executed_at"] = datetime.now(timezone.utc).isoformat()
            _save_state(state_path, state)
            log(f"executed target {signature['target_date']} {signature['sha256'][:12]}")
            return 0
        finally:
            lock_handle.close()

    log(
        f"OKX demo scheduler started; interval={args.interval}s retry={args.retry}s; "
        "watching shared target snapshots"
    )
    last_attempt = 0.0
    try:
        while True:
            signature = target_signature(args.shadow_dir)
            if signature is not None and state.get("last_target_signature") != signature:
                now = time.time()
                if now - last_attempt >= args.retry:
                    log(
                        f"new shared target {signature['target_date']} "
                        f"sha={signature['sha256'][:12]}"
                    )
                    returncode = _run_executor(args)
                    last_attempt = time.time()
                    if returncode == 0:
                        state["last_target_signature"] = signature
                        state["last_executed_at"] = datetime.now(timezone.utc).isoformat()
                        _save_state(state_path, state)
                        last_attempt = 0.0
                        log(f"executed target {signature['target_date']}")
                    else:
                        log(f"executor failed (exit={returncode}); retry after {args.retry}s")
            time.sleep(max(1, args.interval))
    except KeyboardInterrupt:
        log("OKX demo scheduler stopped")
        return 0
    finally:
        lock_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
