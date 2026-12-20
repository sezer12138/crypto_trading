#!/usr/bin/env python3
"""Run the Phase-1 allocation-level shadow lane for the default 13-factor strategy.

Examples:
    python scripts/run_factor_shadow.py --check
    python scripts/run_factor_shadow.py --once
    python scripts/run_factor_shadow.py --status
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from factor_live.shadow import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    DEFAULT_RESULTS_DIR,
    DEFAULT_STATE_DIR,
    advance_shadow,
    initialise_shadow_state,
    load_default_config,
    load_shadow_frames,
    load_shadow_state,
    roll_shadow_to_new_fold,
    save_shadow_state,
    validate_last_fold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="validate the last fold and exit")
    group.add_argument("--status", action="store_true", help="show the saved shadow state")
    group.add_argument("--once", action="store_true", help="initialise or mark new days once")
    return parser.parse_args()


def print_status(state) -> None:
    print(
        json.dumps(
            {
                "last_mark_date": state.last_mark_date,
                "last_decision_date": state.last_decision_date,
                "next_target_date": state.next_target_date,
                "equity": state.equity,
                "peak_equity": state.peak_equity,
                "last_scale": state.last_scale,
                "target_gross": sum(abs(v) for v in state.target_weights.values()),
                "n_base_history": len(state.base_return_history),
                "needs_refit": state.needs_refit,
            },
            indent=2,
        )
    )


def main() -> int:
    args = parse_args()
    state_dir = args.state_dir
    state_path = state_dir / "state.json"
    try:
        if args.check:
            result = validate_last_fold(args.results_dir, args.config, state_dir)
            print(json.dumps(result, indent=2))
            return 0
        if args.status:
            state = load_shadow_state(state_path)
            print_status(state)
            return 0
        if not state_path.exists():
            state, validation = initialise_shadow_state(
                results_dir=args.results_dir,
                config_path=args.config,
                state_dir=state_dir,
                initial_capital=args.initial_capital,
            )
            print("last_fold_validation:", json.dumps(validation["checks"]))
            print_status(state)
            return 0
        state = load_shadow_state(state_path)
        factor_returns, _returns, summary = load_shadow_frames(args.results_dir)
        config = load_default_config(args.config)
        if state.needs_refit:
            state = roll_shadow_to_new_fold(
                state, config=config, summary=summary, state_dir=state_dir
            )
            print("Rolled shadow state onto the new walk-forward fold.")
        # advance_shadow is idempotent: with no new dates it returns unchanged.
        state = advance_shadow(
            state,
            factor_returns=factor_returns,
            config=config,
            state_dir=state_dir,
        )
        save_shadow_state(state_path, state)
        print_status(state)
        if state.needs_refit:
            print(
                "shadow reached the fold end; rerun optimize_factor_portfolio.py on new data "
                "before the next --once",
                file=sys.stderr,
            )
            return 2
        return 0
    except Exception as exc:  # keep CLI failures readable for cron/launchd logs
        print(f"factor shadow error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
