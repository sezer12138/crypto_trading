"""Tests for the compact 13-factor audit builder helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

spec = importlib.util.spec_from_file_location(
    "build_factor13_audit", PROJECT_ROOT / "scripts" / "build_factor13_audit.py"
)
audit = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(audit)


def test_event_top8_export_flattens_selected_configs(tmp_path: Path) -> None:
    payload = {
        "config": {
            "folds": [
                {
                    "fold": 0,
                    "val_start": "2022-01-01",
                    "test_start": "2022-07-01",
                    "test_end": "2023-01-01",
                    "selected": [[4, 0.025, 4, 0.5], [2, 0.03, 12, 0.25]],
                    "val_sharpe_best": 2.0,
                    "test_sharpe": 1.0,
                }
            ]
        }
    }
    path = tmp_path / "event.json"
    path.write_text(json.dumps(payload))
    frame = audit._event_top8(path)
    assert len(frame) == 2
    assert list(frame["rank"]) == [1, 2]
    assert list(frame["hold_hours"]) == [4, 12]


def test_contribution_is_additive_and_matches_total_mean():
    index = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    returns = pd.DataFrame(
        {"vol_scale": [1.0, 1.0, 1.0, 1.0], "vol_targeted_net_return": [0.01] * 4},
        index=index,
    )
    weights = pd.DataFrame({"A": [0.5] * 4, "B": [0.5] * 4}, index=index)
    sleeves = pd.DataFrame({"A": [0.02, 0.02, 0.0, 0.0], "B": [0.0, 0.0, 0.02, 0.02]}, index=index)
    contribution = audit._contribution(returns, weights, sleeves)
    assert contribution["contribution_bp_per_day"].sum() == 100.0
    assert contribution["contribution_share_pct"].sum() == 100.0
