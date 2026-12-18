"""Result container for the margin-aware perpetual-futures backtester."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import pandas as pd

from .config import ContractBacktestConfig, ContractSpec

FILL_COLUMNS = [
    "timestamp",
    "symbol",
    "side",
    "quantity",
    "price",
    "reference_price",
    "notional",
    "trading_fee",
    "liquidation_fee",
    "slippage_cost",
    "realized_pnl",
    "qty_after",
    "entry_price_after",
    "margin_mode",
    "reason",
]

REJECTION_COLUMNS = [
    "timestamp",
    "symbol",
    "side",
    "requested_quantity",
    "current_quantity",
    "delta_quantity",
    "reference_price",
    "reason",
]


@dataclass
class ContractBacktestResult:
    """Auditable outputs from one contract backtest.

    Positive ``funding_cost`` means the account paid funding; negative values
    are funding received.  ``trading_fees``, ``liquidation_fees`` and
    ``funding_cost`` are explicit cash flows.  ``slippage_cost`` is diagnostic
    only: the actual cost is already embedded in fill prices and the equity
    curve, so it must not be subtracted again.
    """

    equity: pd.Series
    returns: pd.Series
    gross_exposure: pd.Series
    net_exposure: pd.Series
    weights: pd.DataFrame
    margin_used: pd.Series
    maintenance_margin: pd.Series
    positions: pd.DataFrame
    funding_cost: pd.Series
    funding_by_symbol: pd.DataFrame
    trading_fees: pd.Series
    liquidation_fees: pd.Series
    slippage_cost: pd.Series
    turnover: pd.Series
    fills: pd.DataFrame
    rejections: pd.DataFrame
    liquidations: pd.DataFrame
    metrics: Dict[str, float]
    yearly: pd.Series
    monthly: pd.Series
    config: ContractBacktestConfig
    specs: Dict[str, ContractSpec] = field(default_factory=dict)
    insurance_shortfall: float = 0.0

    def summary(self) -> str:
        """Return a compact text summary suitable for research logs."""
        keys = [
            "total_return_pct",
            "cagr_pct",
            "annual_vol_pct",
            "sharpe",
            "max_drawdown_pct",
            "calmar",
            "avg_gross_leverage",
            "max_gross_leverage",
            "avg_margin_utilization",
            "max_margin_utilization",
            "total_trading_fees",
            "total_liquidation_fees",
            "total_funding_cost",
            "liquidation_count",
        ]
        return "\n".join(f"{key}: {self.metrics.get(key, float('nan')):.6f}" for key in keys)


__all__ = ["ContractBacktestResult", "FILL_COLUMNS", "REJECTION_COLUMNS"]
