"""Configuration for the carry-anchored event strategy testnet runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, Optional, Sequence

import yaml

SUPPORTED_EXCHANGES = {"binance"}
SUPPORTED_MODES = {"testnet", "live"}
SUPPORTED_INTERVALS = {"1h"}
SUPPORTED_TREND_FILTERS = {"none", "sma1680", "sma2400", "ema1680", "ema2400"}
SYMBOL_PATTERN = re.compile(r"^[A-Z0-9]{2,20}USDT$")


@dataclass(frozen=True)
class HFRiskConfig:
    """Account-level risk limits for the combined strategy."""

    daily_loss_pct: float = 0.05
    max_drawdown_pct: float = 0.20
    halt_margin_ratio: float = 0.95
    stale_data_multiplier: float = 2.0
    kill_switch_path: str = "data/live/KILL"

    def validate(self) -> None:
        if not 0 < self.daily_loss_pct < 1:
            raise ValueError("risk.daily_loss_pct must be in (0, 1)")
        if not 0 < self.max_drawdown_pct < 1:
            raise ValueError("risk.max_drawdown_pct must be in (0, 1)")
        if not 0 < self.halt_margin_ratio <= 1:
            raise ValueError("risk.halt_margin_ratio must be in (0, 1]")
        if self.stale_data_multiplier <= 0:
            raise ValueError("risk.stale_data_multiplier must be positive")


@dataclass(frozen=True)
class HFLiveConfig:
    """Runtime configuration for the combined testnet/live runner."""

    exchange: str = "binance"
    mode: str = "testnet"
    interval: str = "1h"
    poll_seconds: int = 30

    carry_symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
    event_symbols: tuple[str, ...] = (
        "BTCUSDT",
        "ETHUSDT",
        "SOLUSDT",
        "BNBUSDT",
        "XRPUSDT",
        "DOGEUSDT",
        "ADAUSDT",
        "AVAXUSDT",
        "LINKUSDT",
        "DOTUSDT",
        "LTCUSDT",
        "TRXUSDT",
        "BCHUSDT",
        "ETCUSDT",
        "XLMUSDT",
        "ATOMUSDT",
        "FILUSDT",
        "NEARUSDT",
        "UNIUSDT",
        "AAVEUSDT",
    )
    carry_weight: float = 0.70
    event_weight: float = 0.30
    carry_gross: float = 1.6667
    # Maximum spot equity counted as strategy capital. None uses the full spot
    # account. Set this to shrink the strategy proportionally when the futures
    # wallet cannot support margin for the full spot balance.
    spot_equity_cap: Optional[float] = None

    trend_filter: str = "ema2400"
    top_k: int = 8
    train_months: int = 12
    val_months: int = 6
    selection_history_days: int = 730
    selection_refresh_days: int = 30

    leverage: int = 5
    margin_fraction: float = 0.20
    max_margin_usage: float = 0.75
    carry_rebalance_days: int = 30
    carry_rebalance_band: float = 0.20
    min_order_notional: float = 10.0

    state_path: str = "data/live/state_hf_testnet.json"
    journal_path: str = "logs/hf_testnet.jsonl"
    kline_cache_dir: str = "data/live/hf_klines"
    risk: HFRiskConfig = field(default_factory=HFRiskConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "exchange", self.exchange.lower())
        object.__setattr__(self, "mode", self.mode.lower())
        object.__setattr__(self, "interval", self.interval.lower())
        object.__setattr__(
            self,
            "carry_symbols",
            tuple(s.strip().upper() for s in self.carry_symbols),
        )
        object.__setattr__(
            self,
            "event_symbols",
            tuple(s.strip().upper() for s in self.event_symbols),
        )

    @property
    def all_symbols(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.carry_symbols, *self.event_symbols)))

    @property
    def interval_minutes(self) -> int:
        return 60 if self.interval == "1h" else 0

    def validate(self) -> None:
        if self.exchange not in SUPPORTED_EXCHANGES:
            raise ValueError(
                f"exchange must be one of {sorted(SUPPORTED_EXCHANGES)}; OKX perp is not implemented"
            )
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f"mode must be one of {sorted(SUPPORTED_MODES)}")
        if self.interval not in SUPPORTED_INTERVALS:
            raise ValueError(f"interval must be one of {sorted(SUPPORTED_INTERVALS)}")
        if self.poll_seconds < 5:
            raise ValueError("poll_seconds must be at least 5")
        if not self.carry_symbols:
            raise ValueError("carry_symbols must not be empty")
        if not self.event_symbols and self.event_weight > 0:
            raise ValueError("event_symbols must not be empty when event_weight > 0")
        for name, symbols in (
            ("carry_symbols", self.carry_symbols),
            ("event_symbols", self.event_symbols),
        ):
            if len(set(symbols)) != len(symbols):
                raise ValueError(f"{name} must not contain duplicates")
            for symbol in symbols:
                if not SYMBOL_PATTERN.match(symbol):
                    raise ValueError(f"invalid USDⓈ-M symbol in {name}: {symbol!r}")
        if self.trend_filter not in SUPPORTED_TREND_FILTERS:
            raise ValueError(f"trend_filter must be one of {sorted(SUPPORTED_TREND_FILTERS)}")
        if self.trend_filter != "none" and "BTCUSDT" not in self.event_symbols:
            raise ValueError("BTCUSDT must be in event_symbols when trend_filter is not 'none'")
        if not (0 <= self.carry_weight <= 1) or not (0 <= self.event_weight <= 1):
            raise ValueError("carry_weight and event_weight must be in [0, 1]")
        if abs(self.carry_weight + self.event_weight - 1.0) > 1e-6:
            raise ValueError("carry_weight + event_weight must equal 1.0")
        if self.carry_weight > 0 and self.carry_gross <= 0:
            raise ValueError("carry_gross must be positive")
        if self.spot_equity_cap is not None and self.spot_equity_cap <= 0:
            raise ValueError("spot_equity_cap must be positive when set")
        if self.carry_weight > 0 and len(self.carry_symbols) < 1:
            raise ValueError("carry requires at least one symbol")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.train_months < 6 or self.val_months < 1:
            raise ValueError("train_months must be >= 6 and val_months >= 1")
        if self.selection_history_days < 180:
            raise ValueError("selection_history_days must be >= 180")
        if not 1 <= self.leverage <= 20:
            raise ValueError("leverage must be in [1, 20]")
        if not 0 < self.margin_fraction <= 0.5:
            raise ValueError("margin_fraction must be in (0, 0.5]")
        if abs(self.margin_fraction - 1.0 / self.leverage) > 1e-9:
            raise ValueError(
                "margin_fraction must equal 1/leverage (e.g. leverage 5 -> margin_fraction 0.20); "
                "the sizing model assumes initial margin = 1/leverage"
            )
        if not 0 < self.max_margin_usage <= 1:
            raise ValueError("max_margin_usage must be in (0, 1]")
        if self.carry_rebalance_days < 1:
            raise ValueError("carry_rebalance_days must be >= 1")
        if not 0 <= self.carry_rebalance_band < 1:
            raise ValueError("carry_rebalance_band must be in [0, 1)")
        if self.min_order_notional < 0:
            raise ValueError("min_order_notional cannot be negative")
        self.risk.validate()


def _load_yaml(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}. Copy config/hf_testnet.example.yaml to config/hf_testnet.yaml."
        )
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("Config root must be a mapping")
    return payload


def load_config(
    path: Path = Path("config/hf_testnet.yaml"),
    mode: Optional[str] = None,
    exchange: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> HFLiveConfig:
    """Load YAML config with optional CLI overrides."""
    payload = _load_yaml(Path(path))
    known = {
        "exchange",
        "mode",
        "interval",
        "poll_seconds",
        "carry_symbols",
        "event_symbols",
        "carry_weight",
        "event_weight",
        "carry_gross",
        "spot_equity_cap",
        "trend_filter",
        "top_k",
        "train_months",
        "val_months",
        "selection_history_days",
        "selection_refresh_days",
        "leverage",
        "margin_fraction",
        "max_margin_usage",
        "carry_rebalance_days",
        "carry_rebalance_band",
        "min_order_notional",
        "state_path",
        "journal_path",
        "kline_cache_dir",
        "risk",
    }
    unknown = set(payload) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    risk_payload = payload.get("risk") or {}
    if not isinstance(risk_payload, dict):
        raise ValueError("risk must be a mapping")
    risk = HFRiskConfig(**risk_payload)
    kwargs = dict(payload)
    kwargs.pop("risk", None)
    if mode is not None:
        kwargs["mode"] = mode
    if exchange is not None:
        kwargs["exchange"] = exchange
    if overrides:
        kwargs.update(overrides)
    config = HFLiveConfig(risk=risk, **kwargs)
    config.validate()
    return config
