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
    DEFAULT_PORTFOLIO_METHOD,
    EXTENDED_FACTOR_PORTFOLIO_NAMES,
    FACTOR_NAMES,
    FACTOR_PORTFOLIO_NAMES,
    LEGACY_PORTFOLIO_METHOD,
    MOMENTUM_FACTOR,
    MarginMode,
    TURTLE_DEFAULT_UNIVERSE,
    TurtleConfig,
    TurtlePlan,
    build_factor_weights,
    build_turtle_plan,
    fit_bounded_sharpe_weights,
    fit_ols_weights,
    load_default_portfolio_weights,
    load_factor_returns,
    load_legacy_portfolio_weights,
    load_momentum_factor_returns,
    run_contract_backtest,
    simulate_daily_rebalanced_portfolio,
)
from perp.data import DEFAULT_UNIVERSE, PerpDataFetcher
from perp.momentum import PerpBacktestConfig, PerpBacktestResult, run_perp_momentum_backtest

__all__ = [
    "ContractBacktestConfig",
    "ContractBacktestEngine",
    "ContractBacktestResult",
    "ContractSpec",
    "DEFAULT_UNIVERSE",
    "DEFAULT_PORTFOLIO_METHOD",
    "EXTENDED_FACTOR_PORTFOLIO_NAMES",
    "FACTOR_NAMES",
    "FACTOR_PORTFOLIO_NAMES",
    "LEGACY_PORTFOLIO_METHOD",
    "MOMENTUM_FACTOR",
    "MarginMode",
    "PerpDataFetcher",
    "PerpBacktestConfig",
    "PerpBacktestResult",
    "TurtleConfig",
    "TURTLE_DEFAULT_UNIVERSE",
    "TurtlePlan",
    "build_turtle_plan",
    "build_factor_weights",
    "fit_bounded_sharpe_weights",
    "fit_ols_weights",
    "load_default_portfolio_weights",
    "load_factor_returns",
    "load_legacy_portfolio_weights",
    "load_momentum_factor_returns",
    "run_contract_backtest",
    "run_perp_momentum_backtest",
    "simulate_daily_rebalanced_portfolio",
]
