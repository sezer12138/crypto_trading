"""Margin-aware perpetual-futures backtest engine.

This package is independent from the spot long/flat engine in ``backtest.py``.
It models signed positions, linear USDT-margined leverage, isolated/cross
margin, funding, fees, slippage, intrabar stops, and forced liquidations.
"""

from .accounting import isolated_liquidation_price, isolated_maintenance_margin
from .config import ContractBacktestConfig, ContractSpec, MarginMode, RebalancePolicy
from .engine import ContractBacktestEngine, run_contract_backtest
from .result import FILL_COLUMNS, REJECTION_COLUMNS, ContractBacktestResult
from .turtle import TurtleConfig, TurtlePlan, build_turtle_plan

__all__ = [
    "ContractBacktestConfig",
    "ContractBacktestEngine",
    "ContractBacktestResult",
    "ContractSpec",
    "FILL_COLUMNS",
    "MarginMode",
    "RebalancePolicy",
    "REJECTION_COLUMNS",
    "TurtleConfig",
    "TurtlePlan",
    "build_turtle_plan",
    "isolated_liquidation_price",
    "isolated_maintenance_margin",
    "run_contract_backtest",
]
