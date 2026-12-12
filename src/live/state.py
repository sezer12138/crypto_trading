"""Durable engine state and append-only trade journal."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def utc_day(now: Optional[datetime] = None) -> str:
    """Return the current UTC date string."""
    return (now or utc_now()).astimezone(timezone.utc).date().isoformat()


@dataclass
class EngineState:
    """State required to resume a single-symbol bot safely."""

    last_processed_ts: Optional[str] = None
    quote_free: float = 0.0
    base_free: float = 0.0
    avg_entry: float = 0.0
    entry_ts: Optional[str] = None
    peak_equity: float = 0.0
    day: str = ""
    day_start_equity: float = 0.0
    halted: bool = False
    halt_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EngineState":
        """Build state from a JSON mapping."""
        return cls(**{key: payload[key] for key in cls.__dataclass_fields__ if key in payload})


def load_state(path: Path, initial_capital: float) -> EngineState:
    """Load state or create a fresh one for paper mode."""
    path = Path(path)
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        state = EngineState.from_dict(payload)
        if state.day == "":
            state.day = utc_day()
        if state.peak_equity <= 0:
            state.peak_equity = max(state.quote_free + state.base_free, initial_capital)
        if state.day_start_equity <= 0:
            state.day_start_equity = state.peak_equity
        return state
    now = utc_day()
    return EngineState(
        quote_free=float(initial_capital),
        peak_equity=float(initial_capital),
        day=now,
        day_start_equity=float(initial_capital),
    )


def save_state(path: Path, state: EngineState) -> None:
    """Atomically persist state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(state.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def append_journal(path: Path, record: Dict[str, Any]) -> None:
    """Append one JSON record to the trade journal."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": utc_now().isoformat(), **record}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")
