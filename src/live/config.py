"""YAML and environment configuration for live Momentum trading."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

COIN_CONFIG = {
    "btc": {"base": "BTC", "quote": "USDT"},
    "eth": {"base": "ETH", "quote": "USDT"},
    "sol": {"base": "SOL", "quote": "USDT"},
}
SUPPORTED_MODES = {"paper", "testnet", "live"}
SUPPORTED_EXCHANGES = {"binance", "okx"}
SUPPORTED_INTERVALS = {"1m", "5m", "15m", "1h"}
INTERVAL_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}


@dataclass(frozen=True)
class RiskConfig:
    """Portfolio and order risk limits."""

    max_position_pct: float = 0.95
    stop_loss_pct: float = 0.05
    daily_loss_pct: float = 0.03
    max_drawdown_pct: float = 0.20
    min_notional: float = 5.0
    kill_switch_path: str = "data/live/KILL"
    stale_data_multiplier: float = 2.0

    def validate(self) -> None:
        """Reject nonsensical limits."""
        if not 0 < self.max_position_pct <= 1:
            raise ValueError("risk.max_position_pct must be in (0, 1]")
        if not 0 < self.stop_loss_pct < 1:
            raise ValueError("risk.stop_loss_pct must be in (0, 1)")
        if not 0 < self.daily_loss_pct < 1:
            raise ValueError("risk.daily_loss_pct must be in (0, 1)")
        if not 0 < self.max_drawdown_pct < 1:
            raise ValueError("risk.max_drawdown_pct must be in (0, 1)")
        if self.min_notional < 0:
            raise ValueError("risk.min_notional cannot be negative")
        if self.stale_data_multiplier <= 0:
            raise ValueError("risk.stale_data_multiplier must be positive")


@dataclass(frozen=True)
class PaperConfig:
    """Paper fill assumptions."""

    commission_rate: float = 0.001
    slippage: float = 0.001

    def validate(self) -> None:
        """Reject negative cost assumptions."""
        if not 0 <= self.commission_rate < 1:
            raise ValueError("paper.commission_rate must be in [0, 1)")
        if not 0 <= self.slippage < 1:
            raise ValueError("paper.slippage must be in [0, 1)")


@dataclass(frozen=True)
class LiveConfig:
    """Complete runtime configuration."""

    exchange: str = "binance"
    mode: str = "paper"
    coin: str = "btc"
    interval: str = "1h"
    initial_capital: float = 10_000.0
    candle_buffer: int = 2_500
    poll_seconds: int = 30
    state_path: str = "data/live/state.json"
    journal_path: str = "logs/live_momentum.jsonl"
    plain_momentum: bool = False
    fast_test: bool = False
    risk: RiskConfig = field(default_factory=RiskConfig)
    paper: PaperConfig = field(default_factory=PaperConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "exchange", self.exchange.lower())
        object.__setattr__(self, "mode", self.mode.lower())
        object.__setattr__(self, "coin", self.coin.lower())
        object.__setattr__(self, "interval", self.interval.lower())

    @property
    def base_currency(self) -> str:
        """Base asset for the configured coin."""
        return COIN_CONFIG[self.coin]["base"]

    @property
    def quote_currency(self) -> str:
        """Quote asset for the configured coin."""
        return COIN_CONFIG[self.coin]["quote"]

    @property
    def interval_minutes(self) -> int:
        """Candle duration in minutes."""
        return INTERVAL_MINUTES[self.interval]

    @property
    def symbol(self) -> str:
        """Venue-native symbol."""
        if self.exchange == "okx":
            return f"{self.base_currency}-{self.quote_currency}"
        return f"{self.base_currency}{self.quote_currency}"

    def validate(self) -> None:
        """Validate all settings that do not depend on secrets."""
        if self.exchange not in SUPPORTED_EXCHANGES:
            raise ValueError(f"exchange must be one of {sorted(SUPPORTED_EXCHANGES)}")
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f"mode must be one of {sorted(SUPPORTED_MODES)}")
        if self.coin not in COIN_CONFIG:
            raise ValueError(f"coin must be one of {sorted(COIN_CONFIG)}")
        if self.interval not in SUPPORTED_INTERVALS:
            raise ValueError(f"interval must be one of {sorted(SUPPORTED_INTERVALS)}")
        if self.interval != "1h" and not self.fast_test:
            raise ValueError("Sub-hourly intervals are plumbing tests only; set fast_test: true")
        if self.fast_test and self.mode == "live":
            raise ValueError("fast_test is not allowed in live mode")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if self.candle_buffer < 2_000:
            raise ValueError("candle_buffer must be at least 2000 for the 1500h trend filter")
        if self.poll_seconds < 5:
            raise ValueError("poll_seconds must be at least 5")
        self.risk.validate()
        self.paper.validate()


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}. Copy config/live.example.yaml to config/live.yaml."
        )
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("Config root must be a mapping")
    return payload


def load_config(
    path: Path = Path("config/live.yaml"),
    exchange: Optional[str] = None,
    mode: Optional[str] = None,
    fast_test: bool = False,
) -> LiveConfig:
    """Load YAML configuration with optional CLI overrides."""
    payload = _load_yaml(Path(path))
    risk_payload = payload.get("risk") or {}
    paper_payload = payload.get("paper") or {}
    config = LiveConfig(
        exchange=exchange or payload.get("exchange", "binance"),
        mode=mode or payload.get("mode", "paper"),
        coin=payload.get("coin", "btc"),
        interval=payload.get("interval", "1h"),
        initial_capital=float(payload.get("initial_capital", 10_000.0)),
        candle_buffer=int(payload.get("candle_buffer", 2_500)),
        poll_seconds=int(payload.get("poll_seconds", 30)),
        state_path=payload.get("state_path", "data/live/state.json"),
        journal_path=payload.get("journal_path", "logs/live_momentum.jsonl"),
        plain_momentum=bool(payload.get("plain_momentum", False)),
        fast_test=bool(fast_test or payload.get("fast_test", False)),
        risk=RiskConfig(**risk_payload),
        paper=PaperConfig(**paper_payload),
    )
    config.validate()
    return config
