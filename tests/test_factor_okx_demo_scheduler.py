"""Tests for the OKX demo target-change scheduler (no network, no subprocess)."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_scheduler():
    path = PROJECT_ROOT / "scripts" / "run_factor_okx_demo_scheduler.py"
    spec = importlib.util.spec_from_file_location("run_factor_okx_demo_scheduler", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_target(shadow: Path) -> Path:
    (shadow / "symbol_targets").mkdir(parents=True, exist_ok=True)
    (shadow / "state.json").write_text(
        json.dumps({"next_target_date": "2026-12-20", "last_decision_date": "2026-12-19"})
    )
    path = shadow / "symbol_targets" / "target_2026-12-20.csv"
    pd.DataFrame(
        {"futures_weight": [0.1, -0.05], "spot_weight": [0.0, 0.0]},
        index=["BTCUSDT", "ETHUSDT"],
    ).to_csv(path)
    return path


def test_target_signature_changes_with_target_content(tmp_path) -> None:
    scheduler = _load_scheduler()
    shadow = tmp_path / "shadow"
    path = _write_target(shadow)
    first = scheduler.target_signature(shadow)
    assert first is not None
    assert first["target_date"] == "2026-12-20"
    assert len(first["sha256"]) == 64
    path.write_text(path.read_text() + "\n")
    second = scheduler.target_signature(shadow)
    assert second["sha256"] != first["sha256"]
    assert scheduler.target_signature(tmp_path / "missing") is None


def test_once_mode_executes_only_when_shared_target_changes(tmp_path, monkeypatch) -> None:
    scheduler = _load_scheduler()
    shadow = tmp_path / "shadow"
    state_dir = tmp_path / "okx"
    path = _write_target(shadow)
    monkeypatch.setattr(scheduler, "LOG_PATH", tmp_path / "scheduler.log")
    calls = []

    def fake_executor(args):
        calls.append(args)
        return 0

    monkeypatch.setattr(scheduler, "_run_executor", fake_executor)
    args = [
        "--once",
        "--state-dir",
        str(state_dir),
        "--shadow-dir",
        str(shadow),
    ]
    assert scheduler.main(args) == 0
    assert len(calls) == 1
    state = json.loads((state_dir / "scheduler_state.json").read_text())
    assert state["last_target_signature"]["target_date"] == "2026-12-20"

    assert scheduler.main(args) == 0
    assert len(calls) == 1

    path.write_text(path.read_text() + "\n")
    assert scheduler.main(args) == 0
    assert len(calls) == 2


def test_once_mode_does_not_record_failed_target(tmp_path, monkeypatch) -> None:
    scheduler = _load_scheduler()
    shadow = tmp_path / "shadow"
    _write_target(shadow)
    monkeypatch.setattr(scheduler, "LOG_PATH", tmp_path / "scheduler.log")
    monkeypatch.setattr(scheduler, "_run_executor", lambda args: 1)
    args = ["--once", "--state-dir", str(tmp_path / "okx"), "--shadow-dir", str(shadow)]
    assert scheduler.main(args) == 1
    assert not (tmp_path / "okx" / "scheduler_state.json").exists()

    monkeypatch.setattr(scheduler, "_run_executor", lambda args: 0)
    assert scheduler.main(args) == 0
    state = json.loads((tmp_path / "okx" / "scheduler_state.json").read_text())
    assert "last_target_signature" in state


def test_executor_command_is_okx_only_once_execute(tmp_path, monkeypatch) -> None:
    scheduler = _load_scheduler()
    monkeypatch.setattr(scheduler, "LOG_PATH", tmp_path / "scheduler.log")
    monkeypatch.setattr(scheduler, "EXECUTOR_LOG_PATH", tmp_path / "executor.log")
    captured = {}

    class Result:
        returncode = 0
        stdout = "{}"
        stderr = ""

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return Result()

    monkeypatch.setattr(scheduler.subprocess, "run", fake_run)
    args = scheduler.parse_args(["--state-dir", str(tmp_path / "okx")])
    args.shadow_dir = tmp_path / "shadow"
    assert scheduler._run_executor(args) == 0
    command = captured["command"]
    assert Path(command[1]).name == "run_factor_okx_demo.py"
    assert command[2:4] == ["--once", "--execute"]
    assert "--state-dir" in command and "--shadow-dir" in command
    assert not any("binance" in str(part).lower() for part in command)


def test_scheduler_does_not_import_binance_clients() -> None:
    tree = ast.parse((PROJECT_ROOT / "scripts" / "run_factor_okx_demo_scheduler.py").read_text())
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert not any("binance" in name.lower() for name in imported)


def test_loop_runs_again_immediately_after_success(tmp_path, monkeypatch) -> None:
    scheduler = _load_scheduler()
    monkeypatch.setattr(scheduler, "LOG_PATH", tmp_path / "scheduler.log")
    monkeypatch.setattr(scheduler, "EXECUTOR_LOG_PATH", tmp_path / "executor.log")
    current = {"sig": {"target_date": "2026-12-23", "sha256": "a" * 64, "mtime_ns": 1}}
    next_sig = {"target_date": "2026-12-23", "sha256": "a" * 64, "mtime_ns": 2}
    monkeypatch.setattr(scheduler, "target_signature", lambda *args, **kwargs: current["sig"])
    calls: list[int] = []

    def fake_executor(args):
        calls.append(1)
        if len(calls) == 1:
            # A new target is published right after the previous successful run.
            current["sig"] = next_sig
        return 0

    monkeypatch.setattr(scheduler, "_run_executor", fake_executor)
    sleeps: list[int] = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) >= 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(scheduler.time, "sleep", fake_sleep)
    rc = scheduler.main(
        [
            "--state-dir",
            str(tmp_path / "okx"),
            "--shadow-dir",
            str(tmp_path / "shadow"),
            "--interval",
            "1",
            "--retry",
            "300",
        ]
    )
    assert rc == 0
    assert len(calls) == 2
