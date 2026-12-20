#!/usr/bin/env python3
"""Expand the saved 13-factor shadow state into a per-symbol target snapshot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from factor_live.shadow import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_RESULTS_DIR,
    DEFAULT_STATE_DIR,
    load_shadow_state,
)  # noqa: E402
from factor_live.targets import expand_symbol_targets  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--include-spot-carry", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--event-timestamp", help="override event decision hour, e.g. 2026-12-20T08:00:00Z")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    state = load_shadow_state(args.state_dir / "state.json")
    if not state.target_weights or not state.last_decision_date:
        raise SystemExit(
            "shadow state has no pending decision; run run_factor_shadow.py --once first"
        )
    plan = expand_symbol_targets(
        state.target_weights,
        state.last_decision_date,
        results_dir=args.results_dir,
        include_spot_carry=args.include_spot_carry,
        event_timestamp=args.event_timestamp,
    )
    out = args.state_dir / "symbol_targets" / f"target_{state.next_target_date}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "futures_weight": plan["futures_weights"]
            .reindex(plan["futures_weights"].index.union(plan["spot_weights"].index, sort=False))
            .fillna(0.0),
            "spot_weight": plan["spot_weights"]
            .reindex(plan["futures_weights"].index.union(plan["spot_weights"].index, sort=False))
            .fillna(0.0),
        }
    ).sort_index()
    frame.to_csv(out)
    summary = {
        "decision_date": plan["decision_date"],
        "target_date": state.next_target_date,
        "skipped": plan["skipped"],
        "diagnostics": plan["diagnostics"],
        "n_output": len(frame),
        "output": str(out),
    }
    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(json.dumps(summary, indent=2, default=str))
        print(frame.loc[frame.abs().max(axis=1) > 0].sort_values("futures_weight").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
