"""Margin-aware perpetual-futures backtest engine.

This package is independent from the spot long/flat engine in ``backtest.py``.
It models signed positions, linear USDT-margined leverage, isolated/cross
margin, funding, fees, slippage, intrabar stops, and forced liquidations.
"""

from .accounting import isolated_liquidation_price, isolated_maintenance_margin
from .config import ContractBacktestConfig, ContractSpec, MarginMode, RebalancePolicy
from .engine import ContractBacktestEngine, run_contract_backtest
from .factor_optimizer import (
    CLUSTER_CAPS,
    CLUSTER_RISK_CAPS,
    FACTOR_CLUSTERS,
    apply_causal_volatility_target,
    build_walk_forward_weights,
    capped_max_sharpe_with_risk_caps,
    cluster_max_sharpe_weights,
    cpcv_cluster_validation,
    deflated_sharpe_ratio,
    risk_contribution_shares,
    walk_forward_folds,
)
from .factor_portfolio import (
    DEFAULT_PORTFOLIO_CONFIG,
    DEFAULT_PORTFOLIO_METHOD,
    EXTENDED_FACTOR_PORTFOLIO_NAMES,
    FACTOR_PORTFOLIO_NAMES,
    LEGACY_PORTFOLIO_CONFIG,
    LEGACY_PORTFOLIO_METHOD,
    MOMENTUM_FACTOR,
    fit_bounded_sharpe_weights,
    fit_ols_weights,
    load_default_portfolio_weights,
    load_factor_returns,
    load_legacy_portfolio_weights,
    load_momentum_factor_returns,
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
    "CLUSTER_CAPS",
    "CLUSTER_RISK_CAPS",
    "DEFAULT_PORTFOLIO_CONFIG",
    "DEFAULT_PORTFOLIO_METHOD",
    "EXTENDED_FACTOR_PORTFOLIO_NAMES",
    "FILL_COLUMNS",
    "FACTOR_NAMES",
    "FACTOR_PORTFOLIO_NAMES",
    "FACTOR_CLUSTERS",
    "FACTOR_SPECS",
    "FactorSpec",
    "LEGACY_PORTFOLIO_CONFIG",
    "LEGACY_PORTFOLIO_METHOD",
    "MOMENTUM_FACTOR",
    "MarginMode",
    "RebalancePolicy",
    "REJECTION_COLUMNS",
    "TurtleConfig",
    "TurtlePlan",
    "TURTLE_DEFAULT_UNIVERSE",
    "build_turtle_plan",
    "build_factor_weights",
    "build_walk_forward_weights",
    "apply_causal_volatility_target",
    "capped_max_sharpe_with_risk_caps",
    "cluster_max_sharpe_weights",
    "cpcv_cluster_validation",
    "deflated_sharpe_ratio",
    "fit_bounded_sharpe_weights",
    "fit_ols_weights",
    "isolated_liquidation_price",
    "isolated_maintenance_margin",
    "load_default_portfolio_weights",
    "load_factor_returns",
    "load_legacy_portfolio_weights",
    "load_momentum_factor_returns",
    "risk_contribution_shares",
    "run_contract_backtest",
    "simulate_daily_rebalanced_portfolio",
    "walk_forward_folds",
]
