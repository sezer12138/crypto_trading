"""Perpetual-futures research tools.

``perp.momentum`` contains the legacy vectorized long-only momentum study.
The margin-aware event-driven contract engine lives in ``perp_backtest``; see
``PERP_CONTRACT_BACKTEST.md`` for its accounting rules and limitations.
"""

from perp_backtest import (
    ContractBacktestConfig,
    ContractBacktestEngine,
    ContractBacktestResult,
    ContractSpec,
    MarginMode,
    TurtleConfig,
    TurtlePlan,
    build_turtle_plan,
    run_contract_backtest,
)
from perp.data import DEFAULT_UNIVERSE, PerpDataFetcher
from perp.momentum import PerpBacktestConfig, PerpBacktestResult, run_perp_momentum_backtest

__all__ = [
    "ContractBacktestConfig",
    "ContractBacktestEngine",
    "ContractBacktestResult",
    "ContractSpec",
    "DEFAULT_UNIVERSE",
    "MarginMode",
    "PerpDataFetcher",
    "PerpBacktestConfig",
    "PerpBacktestResult",
    "TurtleConfig",
    "TurtlePlan",
    "build_turtle_plan",
    "run_contract_backtest",
    "run_perp_momentum_backtest",
]
