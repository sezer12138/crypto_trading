"""Tests for the one-command OKX demo stack supervisor."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_stack():
    path = PROJECT_ROOT / "scripts" / "run_okx_demo_stack.py"
    spec = importlib.util.spec_from_file_location("run_okx_demo_stack", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_component_specs_include_shared_scheduler_okx_scheduler_and_dashboard() -> None:
    stack = _load_stack()
    specs = stack.component_specs(port=8766)
    assert [item["name"] for item in specs] == [
        "shared-scheduler",
        "okx-scheduler",
        "dashboard",
    ]
    assert specs[0]["script"] == stack.SHARED_SCHEDULER
    assert specs[1]["script"] == stack.OKX_SCHEDULER
    assert specs[2]["script"] == stack.DASHBOARD
    assert specs[2]["args"] == ["--port", "8766"]


def test_component_specs_can_run_headless_and_without_shared() -> None:
    stack = _load_stack()
    specs = stack.component_specs(no_dashboard=True, no_shared=True)
    assert [item["name"] for item in specs] == ["okx-scheduler"]
    specs = stack.component_specs(no_dashboard=True)
    assert [item["name"] for item in specs] == ["shared-scheduler", "okx-scheduler"]


def test_dry_run_prints_all_components(capsys) -> None:
    stack = _load_stack()
    assert stack.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "shared-scheduler" in out
    assert "okx-scheduler" in out
    assert "dashboard" in out
    assert "run_factor_live_scheduler.py" in out
    assert "run_factor_okx_demo_scheduler.py" in out
    assert "run_factor_okx_demo_dashboard.py" in out


def test_stack_has_no_binance_client_imports() -> None:
    tree = ast.parse((PROJECT_ROOT / "scripts" / "run_okx_demo_stack.py").read_text())
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert not any("binance" in name.lower() for name in imported)
