"""Configuration for the margin-aware perpetual-futures backtester.

All rates are decimal fractions (0.0005 = 5 bps), not percentages.  The
backtester models linear, USDT-margined perpetual contracts.  It is deliberately
separate from both the spot long/flat engine in ``backtest.py`` and the simple
close-to-close HF weight engine in ``hf/backtest.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class MarginMode(str, Enum):
    """Margin treatment for positions in one instrument."""

    ISOLATED = "isolated"
    CROSS = "cross"


class RebalancePolicy(str, Enum):
    """When target weights are turned into actual position quantities.

    ``ALWAYS`` restores every symbol to its target weight at every bar (the
    previous behaviour).  ``ON_CHANGE`` only trades when a symbol's target
    weight differs from the previous decision row, so constant targets let
    actual quantities drift.  The latter is useful for unit-based strategies
    such as Turtle, where adding a unit or closing a position is an explicit
    event rather than a continuous reweighting rule.
    """

    ALWAYS = "always"
    ON_CHANGE = "on_change"


@dataclass(frozen=True)
class ContractSpec:
    """Leverage and margin rules for one linear perpetual contract.

    ``maintenance_margin_rate`` is a flat fraction of mark notional.  It is not
    a tiered exchange risk schedule: a value of 0.005 means a 0.5% maintenance
    requirement on the entire position.

    ``fee_rate`` and ``slippage_rate`` optionally override the account-level
    settings for this symbol.  They are useful when one run mixes instruments
    with different fee tiers (for example a spot-book leg and a perp leg).
    """

    leverage: float = 2.0
    maintenance_margin_rate: float = 0.005
    margin_mode: MarginMode = MarginMode.ISOLATED
    fee_rate: Optional[float] = None
    slippage_rate: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.margin_mode, MarginMode):
            object.__setattr__(self, "margin_mode", MarginMode(self.margin_mode))
        if not math.isfinite(self.leverage) or self.leverage < 1.0:
            raise ValueError("leverage must be finite and at least 1.0")
        if (
            not math.isfinite(self.maintenance_margin_rate)
            or not 0.0 < self.maintenance_margin_rate < 1.0
        ):
            raise ValueError("maintenance_margin_rate must be in (0, 1)")
        if self.maintenance_margin_rate >= 1.0 / self.leverage:
            raise ValueError(
                "maintenance_margin_rate must be below the initial margin rate "
                "(1 / leverage), otherwise a new position is liquidated immediately"
            )
        for name in ("fee_rate", "slippage_rate"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or not 0.0 <= value < 1.0):
                raise ValueError(f"{name} must be in [0, 1) when provided")

    @property
    def initial_margin_rate(self) -> float:
        """Initial margin as a fraction of notional."""
        return 1.0 / self.leverage


@dataclass(frozen=True)
class ContractBacktestConfig:
    """Account-level costs, optional protective stops, and execution settings.

    Args:
        initial_capital: Starting wallet equity in quote currency.
        fee_rate: Taker/market fee charged on every filled notional.
        slippage_rate: Adverse price movement applied to every market or
            stop-triggered fill, as a fraction of the reference price.
        liquidation_fee_rate: Additional fee charged on forced-liquidation
            notional, on top of the normal taker fee and slippage.
        stop_loss_pct: Optional per-position stop distance from the average
            entry.  For example, 0.05 is a long stop 5% below entry and a short
            stop 5% above entry.  ``None`` disables it.
        trailing_stop_pct: Optional trailing distance.  The stop is updated from
            the bar high (long) or low (short) after each completed bar and is
            active from the next bar.
        allow_reentry_after_stop: If false, a stopped-out direction is blocked
            until the target weight becomes zero or flips sign.
        allow_reentry_after_liquidation: Same rule for forced liquidations.
        rebalance_policy: ``ALWAYS`` restores target weights every bar;
            ``ON_CHANGE`` trades only when the target weight changes.
    """

    initial_capital: float = 10_000.0
    fee_rate: float = 0.0005
    slippage_rate: float = 0.0002
    liquidation_fee_rate: float = 0.0005
    stop_loss_pct: Optional[float] = None
    trailing_stop_pct: Optional[float] = None
    allow_reentry_after_stop: bool = False
    allow_reentry_after_liquidation: bool = False
    rebalance_policy: RebalancePolicy = RebalancePolicy.ALWAYS

    def __post_init__(self) -> None:
        if not isinstance(self.rebalance_policy, RebalancePolicy):
            object.__setattr__(self, "rebalance_policy", RebalancePolicy(self.rebalance_policy))
        self.validate()

    def validate(self) -> None:
        """Raise ``ValueError`` for settings that would make the ledger invalid."""
        if not math.isfinite(self.initial_capital) or self.initial_capital <= 0.0:
            raise ValueError("initial_capital must be finite and positive")
        for name in ("fee_rate", "slippage_rate", "liquidation_fee_rate"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        for name in ("stop_loss_pct", "trailing_stop_pct"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or not 0.0 < value < 1.0):
                raise ValueError(f"{name} must be in (0, 1) when provided")


__all__ = ["ContractBacktestConfig", "ContractSpec", "MarginMode", "RebalancePolicy"]
