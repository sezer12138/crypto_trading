"""Margin-aware perpetual-futures backtest engine.

This package is independent from the spot long/flat engine in ``backtest.py``.
It models signed positions, linear USDT-margined leverage, isolated/cross
margin, funding, fees, slippage, intrabar stops, and forced liquidations.
"""

from .accounting import isolated_liquidation_price, isolated_maintenance_margin
from .config import ContractBacktestConfig, ContractSpec, MarginMode, RebalancePolicy
from .engine import ContractBacktestEngine, run_contract_backtest
from .factor_portfolio import (
    DEFAULT_PORTFOLIO_CONFIG,
    DEFAULT_PORTFOLIO_METHOD,
    FACTOR_PORTFOLIO_NAMES,
    fit_bounded_sharpe_weights,
    fit_ols_weights,
    load_default_portfolio_weights,
    load_factor_returns,
    simulate_daily_rebalanced_portfolio,
)
from .factor_zoo import FACTOR_NAMES, FACTOR_SPECS, FactorSpec, build_factor_weights
from .result import FILL_COLUMNS, REJECTION_COLUMNS, ContractBacktestResult
from .turtle import TURTLE_DEFAULT_UNIVERSE, TurtleConfig, TurtlePlan, build_turtle_plan

__all__ = [
    "ContractBacktestConfig",
    "ContractBacktestEngine",
    "ContractBacktestResult",
    "ContractSpec",
    "DEFAULT_PORTFOLIO_CONFIG",
    "DEFAULT_PORTFOLIO_METHOD",
    "FILL_COLUMNS",
    "FACTOR_NAMES",
    "FACTOR_PORTFOLIO_NAMES",
    "FACTOR_SPECS",
    "FactorSpec",
    "MarginMode",
    "RebalancePolicy",
    "REJECTION_COLUMNS",
    "TurtleConfig",
    "TurtlePlan",
    "TURTLE_DEFAULT_UNIVERSE",
    "build_turtle_plan",
    "build_factor_weights",
    "fit_bounded_sharpe_weights",
    "fit_ols_weights",
    "isolated_liquidation_price",
    "isolated_maintenance_margin",
    "load_default_portfolio_weights",
    "load_factor_returns",
    "run_contract_backtest",
    "simulate_daily_rebalanced_portfolio",
]
