#!/usr/bin/env python3
"""One-command supervisor for the complete OKX demo 13-factor stack.

Starts and supervises:
  1. the shared factor data/target scheduler (run_factor_live_scheduler.py),
  2. the OKX demo execution scheduler (run_factor_okx_demo_scheduler.py),
  3. the read-only OKX demo dashboard (run_factor_okx_demo_dashboard.py).

Ctrl-C stops all three.  Child output is appended to the normal log files.
"""

from __future__ import annotations

import argparse
import fcntl
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "logs"
OKX_STATE_DIR = PROJECT_ROOT / "data" / "live" / "factor13_okx_demo"
SHADOW_STATE_DIR = PROJECT_ROOT / "data" / "live" / "factor13_shadow"
STACK_LOCK = OKX_STATE_DIR / "stack.lock"
STACK_LOG = LOG_DIR / "factor13_okx_demo_stack.log"

SHARED_SCHEDULER = PROJECT_ROOT / "scripts" / "run_factor_live_scheduler.py"
OKX_SCHEDULER = PROJECT_ROOT / "scripts" / "run_factor_okx_demo_scheduler.py"
DASHBOARD = PROJECT_ROOT / "scripts" / "run_factor_okx_demo_dashboard.py"

SHARED_PID = SHADOW_STATE_DIR / "scheduler.pid"
OKX_PID = OKX_STATE_DIR / "scheduler.pid"
DASHBOARD_PID = OKX_STATE_DIR / "dashboard.pid"


def _request_stop(signum, frame) -> None:  # noqa: ANN001
    raise KeyboardInterrupt


def log(message: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat()} {message}"
    print(line, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with STACK_LOG.open("a") as handle:
        handle.write(line + "\n")


def component_specs(
    *, no_dashboard: bool = False, port: int = 8766, no_shared: bool = False
) -> list[dict]:
    """Return the child processes this supervisor should run."""
    specs = []
    if not no_shared:
        specs.append(
            {
                "name": "shared-scheduler",
                "script": SHARED_SCHEDULER,
                "args": [],
                "log": LOG_DIR / "factor13_scheduler.out",
                "pid_file": SHARED_PID,
            }
        )
    specs.append(
        {
            "name": "okx-scheduler",
            "script": OKX_SCHEDULER,
            "args": [],
            "log": LOG_DIR / "factor13_okx_demo_scheduler.out",
            "pid_file": OKX_PID,
        }
    )
    if not no_dashboard:
        specs.append(
            {
                "name": "dashboard",
                "script": DASHBOARD,
                "args": ["--port", str(port)],
                "log": LOG_DIR / "factor13_okx_demo_dashboard.out",
                "pid_file": DASHBOARD_PID,
            }
        )
    return specs


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _tail(path: Path, lines: int = 3) -> str:
    try:
        rows = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return " | ".join(rows[-lines:])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766, help="dashboard port")
    parser.add_argument("--no-dashboard", action="store_true", help="do not start the dashboard")
    parser.add_argument(
        "--no-shared-scheduler",
        action="store_true",
        help="do not start the shared data/target scheduler (for special setups only)",
    )
    parser.add_argument("--dry-run", action="store_true", help="print child commands and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    specs = component_specs(
        no_dashboard=args.no_dashboard,
        port=args.port,
        no_shared=args.no_shared_scheduler,
    )
    if args.dry_run:
        for spec in specs:
            print(spec["name"], sys.executable, spec["script"], *spec["args"])
        return 0

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGHUP, _request_stop)
    OKX_STATE_DIR.mkdir(parents=True, exist_ok=True)
    SHADOW_STATE_DIR.mkdir(parents=True, exist_ok=True)
    lock_handle = STACK_LOCK.open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("OKX demo stack is already running in another process", flush=True)
        return 0

    if not args.no_dashboard and _port_in_use(args.port):
        print(
            f"dashboard port {args.port} is already in use; stop the old dashboard or use --port",
            flush=True,
        )
        lock_handle.close()
        return 1

    log(
        "starting OKX demo stack: "
        + ", ".join(spec["name"] for spec in specs)
        + f" (dashboard http://127.0.0.1:{args.port}/)"
    )
    children: list[dict] = []
    try:
        for spec in specs:
            log_path = spec["log"]
            log_path.parent.mkdir(parents=True, exist_ok=True)
            output = log_path.open("a")
            proc = subprocess.Popen(
                [sys.executable, str(spec["script"]), *spec["args"]],
                cwd=PROJECT_ROOT,
                stdout=output,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
            output.close()
            spec["pid_file"].write_text(str(proc.pid))
            children.append({"spec": spec, "proc": proc})
            log(f"started {spec['name']} pid={proc.pid} log={log_path}")
        log(f"dashboard: http://127.0.0.1:{args.port}/  (Ctrl-C stops the whole stack)")
        while True:
            for child in children:
                proc = child["proc"]
                returncode = proc.poll()
                if returncode is not None:
                    spec = child["spec"]
                    log(
                        f"{spec['name']} exited unexpectedly with code {returncode}; "
                        f"tail: {_tail(spec['log'])}"
                    )
                    return 1
            time.sleep(1)
    except KeyboardInterrupt:
        log("stopping OKX demo stack")
        return 0
    finally:
        for child in children:
            proc = child["proc"]
            if proc.poll() is None:
                proc.terminate()
        deadline = time.time() + 10
        for child in children:
            proc = child["proc"]
            remaining = max(0.0, deadline - time.time())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.kill()
        for child in children:
            pid_file = child["spec"]["pid_file"]
            try:
                if pid_file.read_text().strip() == str(child["proc"].pid):
                    pid_file.unlink()
            except OSError:
                pass
        lock_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
