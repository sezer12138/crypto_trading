"""Event-driven, margin-aware backtest engine for linear perpetual contracts.

This engine is intentionally independent from ``backtest.BacktestEngine`` (the
spot long/flat engine) and from ``hf.backtest.run_portfolio`` (the vectorised
HF weight engine).  It simulates a wallet, signed positions, isolated and cross
margin, funding, market-order fees and slippage, intrabar stops and forced
liquidations from OHLC bars.

See ``../PERP_CONTRACT_BACKTEST.md`` for the execution model, assumptions, and
examples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from metrics import infer_periods_per_year, performance_metrics

from .accounting import isolated_liquidation_price, isolated_maintenance_margin
from .config import ContractBacktestConfig, ContractSpec, MarginMode, RebalancePolicy
from .result import FILL_COLUMNS, REJECTION_COLUMNS, ContractBacktestResult

_EPS = 1e-12
_OHLC = ("open", "high", "low", "close")


def _sign(value: float) -> int:
    if value > _EPS:
        return 1
    if value < -_EPS:
        return -1
    return 0


@dataclass
class _Position:
    """Mutable position state held by the simulation loop."""

    symbol: str
    qty: float
    entry_price: float
    spec: ContractSpec
    isolated_margin: float = 0.0
    stop_price: Optional[float] = None
    peak_price: Optional[float] = None
    trough_price: Optional[float] = None

    @property
    def is_isolated(self) -> bool:
        return self.spec.margin_mode is MarginMode.ISOLATED


def _prepare_ohlcv(
    ohlcv: Mapping[str, pd.DataFrame],
) -> tuple[Dict[str, pd.DataFrame], pd.DatetimeIndex, list[str]]:
    """Validate and align one OHLC frame per symbol on their common union index."""
    if not isinstance(ohlcv, Mapping) or not ohlcv:
        raise ValueError("ohlcv must be a non-empty mapping of symbol -> OHLC DataFrame")

    prepared: Dict[str, pd.DataFrame] = {}
    for symbol, frame in ohlcv.items():
        if not isinstance(symbol, str) or not symbol:
            raise ValueError("ohlcv keys must be non-empty symbols")
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{symbol}: OHLC data must be a pandas DataFrame")
        if frame.empty:
            raise ValueError(f"{symbol}: OHLC DataFrame must not be empty")

        df = frame.copy()
        df.columns = [str(column).strip().lower() for column in df.columns]
        if df.columns.duplicated().any():
            raise ValueError(f"{symbol}: duplicate OHLC column names")
        missing = [column for column in _OHLC if column not in df.columns]
        if missing:
            raise ValueError(f"{symbol}: missing OHLC columns: {missing}")

        index = df.index
        if not isinstance(index, pd.DatetimeIndex):
            index = pd.DatetimeIndex(pd.to_datetime(index))
        if index.has_duplicates:
            raise ValueError(f"{symbol}: OHLC index contains duplicate timestamps")
        if not index.is_monotonic_increasing:
            order = np.argsort(index.asi8)
            df = df.iloc[order]
            index = index[order]
        df.index = index
        try:
            values = df[list(_OHLC)].apply(pd.to_numeric, errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{symbol}: OHLC values must be numeric") from exc

        row_values = values.to_numpy(dtype=float)
        any_nan = np.isnan(row_values).any(axis=1)
        all_nan = np.isnan(row_values).all(axis=1)
        if np.any(any_nan & ~all_nan):
            raise ValueError(f"{symbol}: OHLC rows must be either complete or entirely missing")
        complete = ~any_nan
        if np.any(~np.isfinite(row_values[complete])):
            raise ValueError(f"{symbol}: OHLC values must be finite")
        if np.any(row_values[complete] <= 0.0):
            raise ValueError(f"{symbol}: OHLC prices must be strictly positive")
        if complete.any():
            open_, high, low, close = row_values[complete].T
            if np.any(high < np.maximum(open_, close)) or np.any(low > np.minimum(open_, close)):
                raise ValueError(
                    f"{symbol}: OHLC must satisfy high >= open/close and low <= open/close"
                )
            if np.any(high < low):
                raise ValueError(f"{symbol}: high must be greater than or equal to low")
        prepared[symbol] = values

    timezones = {str(frame.index.tz) for frame in prepared.values()}
    if len(timezones) > 1:
        raise ValueError("all OHLC frames must use the same timezone convention")

    index = prepared[next(iter(prepared))].index
    for frame in prepared.values():
        index = index.union(frame.index)
    index = index.sort_values()
    aligned = {symbol: frame.reindex(index) for symbol, frame in prepared.items()}
    return aligned, index, list(prepared)


def _prepare_weights(
    target_weights: pd.DataFrame,
    index: pd.DatetimeIndex,
    symbols: Sequence[str],
) -> pd.DataFrame:
    if not isinstance(target_weights, pd.DataFrame):
        raise TypeError("target_weights must be a pandas DataFrame")
    weights = target_weights.copy()
    if not isinstance(weights.index, pd.DatetimeIndex):
        weights.index = pd.DatetimeIndex(pd.to_datetime(weights.index))
    if weights.index.has_duplicates:
        raise ValueError("target_weights index contains duplicate timestamps")
    unknown = [column for column in weights.columns if column not in symbols]
    if unknown:
        raise ValueError(f"target_weights has unknown symbols: {unknown}")
    weights = weights.reindex(index=index).reindex(columns=list(symbols)).fillna(0.0)
    try:
        weights = weights.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_weights values must be numeric") from exc
    if not np.isfinite(weights.to_numpy()).all():
        raise ValueError("target_weights values must be finite")
    return weights


def _prepare_stop_prices(
    stop_prices: Optional[pd.DataFrame],
    index: pd.DatetimeIndex,
    symbols: Sequence[str],
) -> Optional[pd.DataFrame]:
    """Align optional absolute stop levels; NaN/zero means no active stop."""
    if stop_prices is None:
        return None
    if not isinstance(stop_prices, pd.DataFrame):
        raise TypeError("stop_prices must be a pandas DataFrame")
    stops = stop_prices.copy()
    if not isinstance(stops.index, pd.DatetimeIndex):
        stops.index = pd.DatetimeIndex(pd.to_datetime(stops.index))
    if stops.index.has_duplicates:
        raise ValueError("stop_prices index contains duplicate timestamps")
    unknown = [column for column in stops.columns if column not in symbols]
    if unknown:
        raise ValueError(f"stop_prices has unknown symbols: {unknown}")
    stops = stops.reindex(index=index).reindex(columns=list(symbols))
    try:
        stops = stops.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("stop_prices values must be numeric or NaN") from exc
    values = stops.to_numpy(dtype=float)
    if np.any(np.isfinite(values) & (values < 0.0)):
        raise ValueError("stop_prices must be non-negative (NaN/0 disables a stop)")
    if np.any(~np.isfinite(values) & ~np.isnan(values)):
        raise ValueError("stop_prices must be finite or NaN")
    return stops


def _prepare_funding(
    funding: Optional[Mapping[str, pd.Series] | pd.DataFrame],
    index: pd.DatetimeIndex,
    symbols: Sequence[str],
) -> pd.DataFrame:
    if funding is None:
        return pd.DataFrame(0.0, index=index, columns=list(symbols))

    if isinstance(funding, pd.DataFrame):
        frame = funding.copy()
    elif isinstance(funding, Mapping):
        unknown = [symbol for symbol in funding if symbol not in symbols]
        if unknown:
            raise ValueError(f"funding has unknown symbols: {unknown}")
        series_by_symbol: Dict[str, pd.Series] = {}
        for symbol, series in funding.items():
            if not isinstance(series, pd.Series):
                raise TypeError(f"funding[{symbol!r}] must be a pandas Series")
            candidate = series.copy()
            if not isinstance(candidate.index, pd.DatetimeIndex):
                candidate.index = pd.DatetimeIndex(pd.to_datetime(candidate.index))
            if candidate.index.has_duplicates:
                raise ValueError(f"funding[{symbol!r}] index contains duplicate timestamps")
            candidate = pd.to_numeric(candidate, errors="raise").astype(float)
            candidate.name = symbol
            series_by_symbol[symbol] = candidate
        frame = pd.concat(series_by_symbol, axis=1) if series_by_symbol else pd.DataFrame()
    else:
        raise TypeError("funding must be a DataFrame, a mapping of symbol -> Series, or None")

    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index))
    if frame.index.has_duplicates:
        raise ValueError("funding index contains duplicate timestamps")
    unknown = [column for column in frame.columns if column not in symbols]
    if unknown:
        raise ValueError(f"funding has unknown symbols: {unknown}")
    try:
        frame = frame.apply(pd.to_numeric, errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("funding values must be numeric") from exc
    frame = frame.reindex(index=index).reindex(columns=list(symbols)).fillna(0.0)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("funding values must be finite")
    return frame


class _Simulation:
    """One run's mutable ledger and bar-by-bar event loop."""

    def __init__(
        self,
        data: Dict[str, pd.DataFrame],
        index: pd.DatetimeIndex,
        symbols: list[str],
        weights: pd.DataFrame,
        funding: pd.DataFrame,
        config: ContractBacktestConfig,
        specs: Dict[str, ContractSpec],
        stop_prices: Optional[pd.DataFrame] = None,
    ) -> None:
        self.data = data
        self.index = index
        self.symbols = symbols
        self.weights = weights
        self.stop_prices = stop_prices
        self.funding = funding
        self.config = config
        self.specs = specs
        self.n = len(index)
        self.column = {symbol: column for column, symbol in enumerate(symbols)}
        self.open = {symbol: data[symbol]["open"].to_numpy(dtype=float) for symbol in symbols}
        self.high = {symbol: data[symbol]["high"].to_numpy(dtype=float) for symbol in symbols}
        self.low = {symbol: data[symbol]["low"].to_numpy(dtype=float) for symbol in symbols}
        self.close = {symbol: data[symbol]["close"].to_numpy(dtype=float) for symbol in symbols}
        self.tradable = {symbol: np.isfinite(self.open[symbol]) for symbol in symbols}

        self.positions: Dict[str, _Position] = {}
        self.wallet_balance = float(config.initial_capital)
        self.blocked_directions: Dict[str, int] = {}
        self.insurance_shortfall = 0.0
        self.fills: list[dict] = []
        self.rejections: list[dict] = []

        n = self.n
        k = len(symbols)
        self.equity_arr = np.zeros(n)
        self.gross_arr = np.zeros(n)
        self.net_arr = np.zeros(n)
        self.margin_used_arr = np.zeros(n)
        self.maintenance_arr = np.zeros(n)
        self.trading_fees_arr = np.zeros(n)
        self.liquidation_fees_arr = np.zeros(n)
        self.slippage_arr = np.zeros(n)
        self.funding_cost_arr = np.zeros(n)
        self.turnover_arr = np.zeros(n)
        self.position_arr = np.zeros((n, k))
        self.weights_arr = np.zeros((n, k))
        self.funding_by_symbol_arr = np.zeros((n, k))

    # ------------------------------------------------------------------
    # Shared accounting helpers
    # ------------------------------------------------------------------
    def _fill_terms(
        self, delta: float, reference_price: float, liquidate: bool, spec: ContractSpec
    ):
        side = _sign(delta)
        fee_rate = spec.fee_rate if spec.fee_rate is not None else self.config.fee_rate
        slippage_rate = (
            spec.slippage_rate if spec.slippage_rate is not None else self.config.slippage_rate
        )
        fill_price = reference_price * (1.0 + side * slippage_rate)
        notional = abs(delta) * fill_price
        trading_fee = notional * fee_rate
        liquidation_fee = notional * self.config.liquidation_fee_rate if liquidate else 0.0
        slippage_cost = abs(delta) * abs(fill_price - reference_price)
        return fill_price, notional, trading_fee, liquidation_fee, slippage_cost

    def _log_fill(
        self,
        i: int,
        timestamp: pd.Timestamp,
        symbol: str,
        delta: float,
        reference_price: float,
        fill_price: float,
        notional: float,
        trading_fee: float,
        liquidation_fee: float,
        slippage_cost: float,
        realized_pnl: float,
        qty_after: float,
        entry_after: float,
        reason: str,
    ) -> None:
        self.fills.append(
            {
                "timestamp": timestamp,
                "symbol": symbol,
                "side": "buy" if delta > 0 else "sell",
                "quantity": abs(delta),
                "price": fill_price,
                "reference_price": reference_price,
                "notional": notional,
                "trading_fee": trading_fee,
                "liquidation_fee": liquidation_fee,
                "slippage_cost": slippage_cost,
                "realized_pnl": realized_pnl,
                "qty_after": qty_after,
                "entry_price_after": entry_after,
                "margin_mode": self.specs[symbol].margin_mode.value,
                "reason": reason,
            }
        )
        self.trading_fees_arr[i] += trading_fee
        self.liquidation_fees_arr[i] += liquidation_fee
        self.slippage_arr[i] += slippage_cost
        self.turnover_arr[i] += notional

    def _log_rejection(
        self,
        i: int,
        timestamp: pd.Timestamp,
        symbol: str,
        requested_qty: float,
        current_qty: float,
        reference_price: float,
    ) -> None:
        delta = requested_qty - current_qty
        self.rejections.append(
            {
                "timestamp": timestamp,
                "symbol": symbol,
                "side": "buy" if delta > 0 else "sell",
                "requested_quantity": requested_qty,
                "current_quantity": current_qty,
                "delta_quantity": delta,
                "reference_price": reference_price,
                "reason": "insufficient_margin",
            }
        )

    def _isolated_equity(self, position: _Position, price: float) -> float:
        return position.isolated_margin + position.qty * (price - position.entry_price)

    def _cross_positions(self) -> Iterable[_Position]:
        return (p for p in self.positions.values() if p.spec.margin_mode is MarginMode.CROSS)

    def _cross_equity(self, marks: Mapping[str, float]) -> float:
        equity = self.wallet_balance
        for position in self._cross_positions():
            equity += position.qty * (marks[position.symbol] - position.entry_price)
        return equity

    def _cross_initial_margin(self, marks: Mapping[str, float]) -> float:
        return sum(abs(p.qty) * marks[p.symbol] / p.spec.leverage for p in self._cross_positions())

    def _cross_maintenance(self, marks: Mapping[str, float]) -> float:
        return sum(
            abs(p.qty) * marks[p.symbol] * p.spec.maintenance_margin_rate
            for p in self._cross_positions()
        )

    def _total_equity(self, marks: Mapping[str, float]) -> float:
        equity = self.wallet_balance
        for position in self.positions.values():
            equity += position.qty * (marks[position.symbol] - position.entry_price)
            if position.is_isolated:
                equity += position.isolated_margin
        return equity

    # ------------------------------------------------------------------
    # Position changes
    # ------------------------------------------------------------------
    def _reduce_position(
        self,
        i: int,
        timestamp: pd.Timestamp,
        symbol: str,
        delta: float,
        reference_price: float,
        reason: str,
    ) -> None:
        position = self.positions[symbol]
        old_qty = position.qty
        new_qty = old_qty + delta
        if abs(new_qty) > abs(old_qty) + 1e-9 or _sign(delta) == _sign(old_qty):
            raise AssertionError("_reduce_position must reduce or close an existing position")
        if abs(new_qty) <= 1e-9:
            new_qty = 0.0

        liquidate = reason == "liquidation"
        fill_price, notional, trading_fee, liquidation_fee, slippage_cost = self._fill_terms(
            delta, reference_price, liquidate, position.spec
        )
        realized = (fill_price - position.entry_price) * (old_qty - new_qty)
        if position.is_isolated:
            position.isolated_margin += realized - trading_fee - liquidation_fee
        else:
            self.wallet_balance += realized - trading_fee - liquidation_fee
        position.qty = new_qty

        self._log_fill(
            i,
            timestamp,
            symbol,
            delta,
            reference_price,
            fill_price,
            notional,
            trading_fee,
            liquidation_fee,
            slippage_cost,
            realized,
            new_qty,
            position.entry_price,
            reason,
        )

        if new_qty == 0.0:
            if position.is_isolated:
                remaining = position.isolated_margin
                if remaining < 0.0:
                    self.insurance_shortfall += -remaining
                    remaining = 0.0
                self.wallet_balance += remaining
            del self.positions[symbol]

    def _refresh_stop_after_entry(self, position: _Position, old_stop: Optional[float]) -> None:
        config = self.config
        if config.stop_loss_pct is None and config.trailing_stop_pct is None:
            position.stop_price = None
            return

        candidates: list[float] = []
        if position.qty > 0:
            if config.stop_loss_pct is not None:
                candidates.append(position.entry_price * (1.0 - config.stop_loss_pct))
            if config.trailing_stop_pct is not None:
                candidates.append(position.entry_price * (1.0 - config.trailing_stop_pct))
            if old_stop is not None:
                candidates.append(old_stop)
            position.stop_price = max(candidates)
            if position.peak_price is None:
                position.peak_price = position.entry_price
        else:
            if config.stop_loss_pct is not None:
                candidates.append(position.entry_price * (1.0 + config.stop_loss_pct))
            if config.trailing_stop_pct is not None:
                candidates.append(position.entry_price * (1.0 + config.trailing_stop_pct))
            if old_stop is not None:
                candidates.append(old_stop)
            position.stop_price = min(candidates)
            if position.trough_price is None:
                position.trough_price = position.entry_price

    def _try_increase(
        self,
        i: int,
        timestamp: pd.Timestamp,
        symbol: str,
        delta: float,
        reference_price: float,
        marks: Mapping[str, float],
    ) -> bool:
        """Try to increase a position; return False when margin is insufficient."""
        spec = self.specs[symbol]
        position = self.positions.get(symbol)
        old_qty = position.qty if position is not None else 0.0
        old_entry = position.entry_price if position is not None else 0.0
        new_qty = old_qty + delta
        if abs(new_qty) <= _EPS:
            return True

        fill_price, _, trading_fee, _, slippage_cost = self._fill_terms(
            delta, reference_price, liquidate=False, spec=spec
        )
        new_entry = (
            (abs(old_qty) * old_entry + abs(delta) * fill_price) / abs(new_qty)
            if old_qty != 0.0
            else fill_price
        )

        if spec.margin_mode is MarginMode.CROSS:
            equity_after = self._cross_equity(marks) - trading_fee - slippage_cost
            new_initial_margin = self._cross_initial_margin(marks)
            old_im = abs(old_qty) * reference_price / spec.leverage
            new_im = abs(new_qty) * reference_price / spec.leverage
            required = new_initial_margin - old_im + new_im
            if equity_after + 1e-9 < required:
                return False
            self.wallet_balance -= trading_fee
            if position is None:
                position = _Position(
                    symbol=symbol, qty=0.0, entry_price=0.0, spec=spec, isolated_margin=0.0
                )
                self.positions[symbol] = position
        else:
            equity_before = (
                position.isolated_margin + old_qty * (reference_price - old_entry)
                if position is not None
                else 0.0
            )
            equity_after_fee = equity_before - trading_fee - slippage_cost
            required_im = abs(new_qty) * reference_price / spec.leverage
            topup = max(0.0, required_im - equity_after_fee)
            if topup > self.wallet_balance + 1e-9:
                return False
            self.wallet_balance -= topup
            if position is None:
                position = _Position(
                    symbol=symbol, qty=0.0, entry_price=0.0, spec=spec, isolated_margin=0.0
                )
                self.positions[symbol] = position
            position.isolated_margin += topup - trading_fee

        old_stop = position.stop_price
        position.qty = new_qty
        position.entry_price = new_entry
        self._refresh_stop_after_entry(position, old_stop)
        self._log_fill(
            i,
            timestamp,
            symbol,
            delta,
            reference_price,
            fill_price,
            abs(delta) * fill_price,
            trading_fee,
            0.0,
            slippage_cost,
            0.0,
            new_qty,
            new_entry,
            "rebalance",
        )
        return True

    def _liquidate_isolated(
        self, i: int, timestamp: pd.Timestamp, position: _Position, reference_price: float
    ) -> None:
        symbol = position.symbol
        if not self.config.allow_reentry_after_liquidation:
            self.blocked_directions[symbol] = _sign(position.qty)
        self._reduce_position(i, timestamp, symbol, -position.qty, reference_price, "liquidation")

    def _liquidate_cross(self, i: int, timestamp: pd.Timestamp, marks: Mapping[str, float]) -> None:
        targets = [(s, p.qty) for s, p in self.positions.items() if not p.is_isolated]
        if not targets:
            return
        if not self.config.allow_reentry_after_liquidation:
            for symbol, qty in targets:
                self.blocked_directions[symbol] = _sign(qty)
        for symbol, _ in targets:
            position = self.positions.get(symbol)
            if position is None or position.is_isolated:
                continue
            self._reduce_position(i, timestamp, symbol, -position.qty, marks[symbol], "liquidation")
        if self.wallet_balance < 0.0:
            self.insurance_shortfall += -self.wallet_balance
            self.wallet_balance = 0.0

    # ------------------------------------------------------------------
    # Bar event handlers
    # ------------------------------------------------------------------
    def _check_required_data(self, i: int, weights: pd.Series) -> None:
        for symbol in self.symbols:
            if self.tradable[symbol][i]:
                continue
            if symbol in self.positions:
                raise ValueError(f"missing OHLC for open position {symbol} at {self.index[i]}")
            if abs(float(weights.get(symbol, 0.0))) > _EPS:
                raise ValueError(
                    f"non-zero target weight for {symbol} has no OHLC at {self.index[i]}"
                )

    def _check_open_liquidations(
        self, i: int, timestamp: pd.Timestamp, opens: Mapping[str, float]
    ) -> None:
        for symbol in list(self.positions):
            position = self.positions.get(symbol)
            if position is None or not position.is_isolated:
                continue
            equity = self._isolated_equity(position, opens[symbol])
            maintenance = isolated_maintenance_margin(
                position.qty, opens[symbol], position.spec.maintenance_margin_rate
            )
            if equity <= maintenance:
                self._liquidate_isolated(i, timestamp, position, opens[symbol])

        if any(not p.is_isolated for p in self.positions.values()):
            if self._cross_equity(opens) <= self._cross_maintenance(opens):
                self._liquidate_cross(i, timestamp, opens)

    def _check_gap_stops(self, i: int, timestamp: pd.Timestamp, opens: Mapping[str, float]) -> None:
        for symbol in list(self.positions):
            position = self.positions.get(symbol)
            if position is None or position.stop_price is None:
                continue
            if position.qty > 0:
                hit = opens[symbol] <= position.stop_price
            else:
                hit = opens[symbol] >= position.stop_price
            if not hit:
                continue
            if not self.config.allow_reentry_after_stop:
                self.blocked_directions[symbol] = _sign(position.qty)
            self._reduce_position(i, timestamp, symbol, -position.qty, opens[symbol], "stop_loss")

    def _refresh_blocks(self, desired_weights: pd.Series) -> Dict[str, float]:
        """Clear stale reentry blocks and return effective target weights."""
        effective = {}
        for symbol in self.symbols:
            weight = float(desired_weights.get(symbol, 0.0))
            block = self.blocked_directions.get(symbol)
            if block is not None:
                if _sign(weight) == 0 or _sign(weight) != block:
                    del self.blocked_directions[symbol]
                else:
                    weight = 0.0
            effective[symbol] = weight
        return effective

    def _rebalance(
        self,
        i: int,
        timestamp: pd.Timestamp,
        opens: Mapping[str, float],
        desired_weights: pd.Series,
        previous_equity: float,
    ) -> None:
        effective = self._refresh_blocks(desired_weights)
        targets: Dict[str, float] = {}
        previous_weights: Optional[pd.Series] = None
        if self.config.rebalance_policy is RebalancePolicy.ON_CHANGE and i >= 2:
            previous_weights = self.weights.iloc[i - 2]
        for symbol in self.symbols:
            multiplier = float(effective[symbol])
            unchanged = (
                previous_weights is not None
                and abs(multiplier - float(previous_weights.get(symbol, 0.0))) <= _EPS
            )
            if unchanged:
                position = self.positions.get(symbol)
                targets[symbol] = position.qty if position is not None else 0.0
            elif (
                abs(multiplier) <= _EPS or previous_equity <= 0.0 or not np.isfinite(opens[symbol])
            ):
                targets[symbol] = 0.0
            else:
                targets[symbol] = multiplier * previous_equity / opens[symbol]

        # Reductions first: they release collateral and realize PnL before new risk is added.
        for symbol in self.symbols:
            position = self.positions.get(symbol)
            if position is None:
                continue
            current = position.qty
            target = targets[symbol]
            if target == 0.0 or _sign(target) != _sign(current):
                delta = -current
            elif abs(target) < abs(current) - _EPS:
                delta = target - current
            else:
                continue
            self._reduce_position(i, timestamp, symbol, delta, opens[symbol], "rebalance")

        # Increases are checked against initial margin; insufficient orders are rejected.
        for symbol in self.symbols:
            target = targets[symbol]
            if abs(target) <= _EPS:
                continue
            position = self.positions.get(symbol)
            current = position.qty if position is not None else 0.0
            if current != 0.0 and _sign(current) != _sign(target):
                continue
            if abs(target) <= abs(current) + _EPS:
                continue
            delta = target - current
            if not self._try_increase(i, timestamp, symbol, delta, opens[symbol], opens):
                self._log_rejection(i, timestamp, symbol, target, current, opens[symbol])

    def _apply_external_stops(self, decision_row: int) -> None:
        """Set absolute stop levels supplied for the previous close."""
        if self.stop_prices is None:
            return
        for symbol, position in self.positions.items():
            value = float(self.stop_prices.iat[decision_row, self.column[symbol]])
            position.stop_price = value if np.isfinite(value) and value > 0.0 else None

    def _check_intrabar_stops(
        self,
        i: int,
        timestamp: pd.Timestamp,
        opens: Mapping[str, float],
        highs: Mapping[str, float],
        lows: Mapping[str, float],
    ) -> None:
        for symbol in list(self.positions):
            position = self.positions.get(symbol)
            if position is None or position.stop_price is None:
                continue
            if position.qty > 0:
                if lows[symbol] > position.stop_price:
                    continue
                reference = min(opens[symbol], position.stop_price)
            else:
                if highs[symbol] < position.stop_price:
                    continue
                reference = max(opens[symbol], position.stop_price)
            if not self.config.allow_reentry_after_stop:
                self.blocked_directions[symbol] = _sign(position.qty)
            self._reduce_position(i, timestamp, symbol, -position.qty, reference, "stop_loss")

    def _check_intrabar_liquidations(
        self,
        i: int,
        timestamp: pd.Timestamp,
        opens: Mapping[str, float],
        highs: Mapping[str, float],
        lows: Mapping[str, float],
    ) -> None:
        for symbol in list(self.positions):
            position = self.positions.get(symbol)
            if position is None or not position.is_isolated:
                continue
            liq_price = isolated_liquidation_price(
                position.qty,
                position.entry_price,
                position.isolated_margin,
                position.spec.maintenance_margin_rate,
            )
            if position.qty > 0:
                hit = lows[symbol] <= liq_price
                reference = min(opens[symbol], liq_price)
            else:
                hit = highs[symbol] >= liq_price
                reference = max(opens[symbol], liq_price)
            if hit:
                self._liquidate_isolated(i, timestamp, position, reference)

        if not any(not p.is_isolated for p in self.positions.values()):
            return
        # Cross margin is account-level.  With only OHLC data we cannot know the
        # intrabar path across assets, so use the conservative assumption that
        # every cross position prints its adverse extreme within the same bar.
        shocks = {
            symbol: lows[symbol] if p.qty > 0 else highs[symbol]
            for symbol, p in self.positions.items()
            if not p.is_isolated
        }
        shock_equity = self.wallet_balance + sum(
            p.qty * (shocks[p.symbol] - p.entry_price)
            for p in self.positions.values()
            if not p.is_isolated
        )
        shock_maintenance = sum(
            abs(p.qty) * shocks[p.symbol] * p.spec.maintenance_margin_rate
            for p in self.positions.values()
            if not p.is_isolated
        )
        if shock_equity <= shock_maintenance:
            self._liquidate_cross(i, timestamp, shocks)

    def _update_trailing_stops(self, highs: Mapping[str, float], lows: Mapping[str, float]) -> None:
        trailing = self.config.trailing_stop_pct
        if trailing is None:
            return
        for position in self.positions.values():
            if position.qty > 0:
                peak = (
                    position.peak_price if position.peak_price is not None else position.entry_price
                )
                position.peak_price = max(peak, highs[position.symbol])
                candidate = position.peak_price * (1.0 - trailing)
                if position.stop_price is None or candidate > position.stop_price:
                    position.stop_price = candidate
            else:
                trough = (
                    position.trough_price
                    if position.trough_price is not None
                    else position.entry_price
                )
                position.trough_price = min(trough, lows[position.symbol])
                candidate = position.trough_price * (1.0 + trailing)
                if position.stop_price is None or candidate < position.stop_price:
                    position.stop_price = candidate

    def _settle_funding(self, i: int, closes: Mapping[str, float]) -> None:
        row = self.funding.iloc[i]
        for symbol in list(self.positions):
            position = self.positions[symbol]
            rate = float(row[symbol])
            if rate == 0.0:
                continue
            cost = position.qty * closes[symbol] * rate
            if position.is_isolated:
                position.isolated_margin -= cost
            else:
                self.wallet_balance -= cost
            self.funding_cost_arr[i] += cost
            self.funding_by_symbol_arr[i, self.column[symbol]] += cost

    def _check_close_liquidations(
        self, i: int, timestamp: pd.Timestamp, closes: Mapping[str, float]
    ) -> None:
        for symbol in list(self.positions):
            position = self.positions.get(symbol)
            if position is None or not position.is_isolated:
                continue
            equity = self._isolated_equity(position, closes[symbol])
            maintenance = isolated_maintenance_margin(
                position.qty, closes[symbol], position.spec.maintenance_margin_rate
            )
            if equity <= maintenance:
                self._liquidate_isolated(i, timestamp, position, closes[symbol])
        if any(not p.is_isolated for p in self.positions.values()):
            if self._cross_equity(closes) <= self._cross_maintenance(closes):
                self._liquidate_cross(i, timestamp, closes)

    def _record_bar(
        self,
        i: int,
        closes: Mapping[str, float],
    ) -> None:
        equity = max(0.0, self._total_equity(closes))
        gross = 0.0
        net = 0.0
        margin_used = 0.0
        maintenance = 0.0
        for symbol, position in self.positions.items():
            close = closes[symbol]
            notional = abs(position.qty) * close
            gross += notional
            net += position.qty * close
            maintenance += notional * position.spec.maintenance_margin_rate
            if position.is_isolated:
                margin_used += position.isolated_margin
            else:
                margin_used += notional / position.spec.leverage
            self.position_arr[i, self.column[symbol]] = position.qty
            self.weights_arr[i, self.column[symbol]] = (
                position.qty * close / equity if equity > 0.0 else 0.0
            )
        self.equity_arr[i] = equity
        self.gross_arr[i] = gross
        self.net_arr[i] = net
        self.margin_used_arr[i] = margin_used
        self.maintenance_arr[i] = maintenance

    # ------------------------------------------------------------------
    # Main loop and result assembly
    # ------------------------------------------------------------------
    def run(self) -> ContractBacktestResult:
        for i, timestamp in enumerate(self.index):
            opens = {symbol: self.open[symbol][i] for symbol in self.symbols}
            highs = {symbol: self.high[symbol][i] for symbol in self.symbols}
            lows = {symbol: self.low[symbol][i] for symbol in self.symbols}
            closes = {symbol: self.close[symbol][i] for symbol in self.symbols}

            if i > 0:
                desired_weights = self.weights.iloc[i - 1]
                self._check_required_data(i, desired_weights)
                previous_equity = self.equity_arr[i - 1]
                self._check_open_liquidations(i, timestamp, opens)
                self._check_gap_stops(i, timestamp, opens)
                self._rebalance(i, timestamp, opens, desired_weights, previous_equity)
                self._apply_external_stops(i - 1)
                self._check_intrabar_stops(i, timestamp, opens, highs, lows)
                self._check_intrabar_liquidations(i, timestamp, opens, highs, lows)
                self._update_trailing_stops(highs, lows)
                self._settle_funding(i, closes)
                self._check_close_liquidations(i, timestamp, closes)
            self._record_bar(i, closes)

        return self._build_result()

    def _build_result(self) -> ContractBacktestResult:
        equity = pd.Series(self.equity_arr, index=self.index, name="equity")
        returns = equity.pct_change(fill_method=None).fillna(0.0)
        returns.iloc[0] = 0.0
        returns = returns.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        gross = pd.Series(self.gross_arr, index=self.index, name="gross_exposure")
        net = pd.Series(self.net_arr, index=self.index, name="net_exposure")
        margin_used = pd.Series(self.margin_used_arr, index=self.index, name="margin_used")
        maintenance = pd.Series(self.maintenance_arr, index=self.index, name="maintenance_margin")
        trading_fees = pd.Series(self.trading_fees_arr, index=self.index, name="trading_fees")
        liquidation_fees = pd.Series(
            self.liquidation_fees_arr, index=self.index, name="liquidation_fees"
        )
        funding_cost = pd.Series(self.funding_cost_arr, index=self.index, name="funding_cost")
        slippage_cost = pd.Series(self.slippage_arr, index=self.index, name="slippage_cost")
        turnover = pd.Series(self.turnover_arr, index=self.index, name="turnover")
        positions = pd.DataFrame(self.position_arr, index=self.index, columns=self.symbols)
        weights = pd.DataFrame(self.weights_arr, index=self.index, columns=self.symbols)
        funding_by_symbol = pd.DataFrame(
            self.funding_by_symbol_arr, index=self.index, columns=self.symbols
        )

        fills = (
            pd.DataFrame(self.fills, columns=FILL_COLUMNS)
            if self.fills
            else pd.DataFrame(columns=FILL_COLUMNS)
        )
        if not fills.empty:
            fills["timestamp"] = pd.to_datetime(fills["timestamp"])
        rejections = (
            pd.DataFrame(self.rejections, columns=REJECTION_COLUMNS)
            if self.rejections
            else pd.DataFrame(columns=REJECTION_COLUMNS)
        )
        if not rejections.empty:
            rejections["timestamp"] = pd.to_datetime(rejections["timestamp"])
        liquidations = fills.loc[fills["reason"] == "liquidation"].reset_index(drop=True)

        bpy = infer_periods_per_year(self.index)
        performance = performance_metrics(
            returns,
            periods_per_year=bpy,
            risk_free_rate=0.0,
            equity=equity,
            starting_equity=float(self.config.initial_capital),
        )
        metrics: Dict[str, float] = dict(performance)
        safe_equity = equity.replace(0.0, np.nan)
        leverage = (gross / safe_equity).fillna(0.0)
        utilization = (margin_used / safe_equity).fillna(0.0)
        years = float(performance.get("years", 0.0))
        metrics.update(
            {
                "final_equity": float(equity.iloc[-1]) if len(equity) else 0.0,
                "bars": int(len(self.index)),
                "years": years,
                "avg_gross_leverage": float(leverage.mean()),
                "max_gross_leverage": float(leverage.max()),
                "avg_margin_utilization": float(utilization.mean()),
                "max_margin_utilization": float(utilization.max()),
                "pct_time_in_market": float((gross > 0.0).mean() * 100.0),
                "total_trading_fees": float(trading_fees.sum()),
                "total_liquidation_fees": float(liquidation_fees.sum()),
                "total_funding_cost": float(funding_cost.sum()),
                "total_slippage_cost": float(slippage_cost.sum()),
                "net_costs": float(
                    trading_fees.sum() + liquidation_fees.sum() + funding_cost.sum()
                ),
                "total_turnover_notional": float(turnover.sum()),
                "turnover_annual": float(turnover.sum() / years) if years > 0 else 0.0,
                "liquidation_count": int(len(liquidations)),
                "stop_exit_count": (
                    int((fills["reason"] == "stop_loss").sum()) if not fills.empty else 0
                ),
                "rejected_order_count": int(len(rejections)),
                "insurance_shortfall": float(self.insurance_shortfall),
            }
        )

        yearly = self._calendar_returns(equity, "YE")
        monthly = self._calendar_returns(equity, "ME")
        return ContractBacktestResult(
            equity=equity,
            returns=returns,
            gross_exposure=gross,
            net_exposure=net,
            weights=weights,
            margin_used=margin_used,
            maintenance_margin=maintenance,
            positions=positions,
            funding_cost=funding_cost,
            funding_by_symbol=funding_by_symbol,
            trading_fees=trading_fees,
            liquidation_fees=liquidation_fees,
            slippage_cost=slippage_cost,
            turnover=turnover,
            fills=fills,
            rejections=rejections,
            liquidations=liquidations,
            metrics=metrics,
            yearly=yearly,
            monthly=monthly,
            config=self.config,
            specs=dict(self.specs),
            insurance_shortfall=float(self.insurance_shortfall),
        )

    @staticmethod
    def _calendar_returns(equity: pd.Series, frequency: str) -> pd.Series:
        if equity.empty:
            return pd.Series(dtype=float)
        ends = equity.resample(frequency).last().dropna()
        if ends.empty:
            return pd.Series(dtype=float)
        result = ends.pct_change()
        first_end = ends.index[0]
        first_equity = equity.loc[:first_end].iloc[-1]
        result.iloc[0] = first_equity / equity.iloc[0] - 1.0
        result.name = "return"
        return result


class ContractBacktestEngine:
    """Run the margin-aware perpetual-futures backtester on aligned OHLC data.

    Args:
        config: Account-level costs and optional stop settings.
        default_spec: Leverage/margin rules used for symbols without an override.
        specs: Optional mapping from symbol to :class:`ContractSpec`.
    """

    def __init__(
        self,
        config: Optional[ContractBacktestConfig] = None,
        default_spec: Optional[ContractSpec] = None,
        specs: Optional[Mapping[str, ContractSpec]] = None,
    ) -> None:
        self.config = config or ContractBacktestConfig()
        self.default_spec = default_spec or ContractSpec()
        self.specs = dict(specs or {})
        if not isinstance(self.config, ContractBacktestConfig):
            raise TypeError("config must be a ContractBacktestConfig")
        if not isinstance(self.default_spec, ContractSpec):
            raise TypeError("default_spec must be a ContractSpec")
        for symbol, spec in self.specs.items():
            if not isinstance(spec, ContractSpec):
                raise TypeError(f"specs[{symbol!r}] must be a ContractSpec")

    def run(
        self,
        ohlcv: Mapping[str, pd.DataFrame],
        target_weights: pd.DataFrame,
        funding: Optional[Mapping[str, pd.Series] | pd.DataFrame] = None,
        stop_prices: Optional[pd.DataFrame] = None,
    ) -> ContractBacktestResult:
        """Execute one backtest.

        ``target_weights.loc[t, symbol]`` is the signed target notional as a
        fraction of account equity at the close of bar ``t``.  It executes at
        the open of bar ``t + 1``; the first bar's target is therefore not
        filled.  NaN weights are treated as zero.  Positive weights are long,
        negative weights are short.

        ``stop_prices.loc[t, symbol]`` is an optional absolute stop level for
        the position held after the decision at close ``t`` and therefore
        active during bar ``t + 1``.  NaN and zero disable a stop.  Passing an
        explicit stop schedule is mutually exclusive with the percentage stop
        settings in :class:`ContractBacktestConfig`.
        """
        data, index, symbols = _prepare_ohlcv(ohlcv)
        unknown = [symbol for symbol in self.specs if symbol not in symbols]
        if unknown:
            raise ValueError(f"specs contains symbols absent from ohlcv: {unknown}")
        weights = _prepare_weights(target_weights, index, symbols)
        funding_frame = _prepare_funding(funding, index, symbols)
        if stop_prices is not None and (
            self.config.stop_loss_pct is not None or self.config.trailing_stop_pct is not None
        ):
            raise ValueError(
                "stop_prices cannot be combined with stop_loss_pct or trailing_stop_pct"
            )
        stop_frame = _prepare_stop_prices(stop_prices, index, symbols)
        specs = {symbol: self.specs.get(symbol, self.default_spec) for symbol in symbols}
        simulation = _Simulation(
            data=data,
            index=index,
            symbols=symbols,
            weights=weights,
            funding=funding_frame,
            config=self.config,
            specs=specs,
            stop_prices=stop_frame,
        )
        return simulation.run()


def run_contract_backtest(
    ohlcv: Mapping[str, pd.DataFrame],
    target_weights: pd.DataFrame,
    funding: Optional[Mapping[str, pd.Series] | pd.DataFrame] = None,
    *,
    config: Optional[ContractBacktestConfig] = None,
    default_spec: Optional[ContractSpec] = None,
    specs: Optional[Mapping[str, ContractSpec]] = None,
    stop_prices: Optional[pd.DataFrame] = None,
) -> ContractBacktestResult:
    """Convenience wrapper around :class:`ContractBacktestEngine`."""
    return ContractBacktestEngine(config=config, default_spec=default_spec, specs=specs).run(
        ohlcv=ohlcv,
        target_weights=target_weights,
        funding=funding,
        stop_prices=stop_prices,
    )


__all__ = ["ContractBacktestEngine", "run_contract_backtest"]
