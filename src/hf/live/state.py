"""Durable state for the combined carry + event testnet runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from live.state import append_journal, utc_day, utc_now


@dataclass
class HFLiveState:
    """All state needed to resume the combined strategy safely."""

    version: int = 1
    last_processed_ts: Optional[str] = None
    selection: List[Dict[str, Any]] = field(default_factory=list)
    selection_ts: Optional[str] = None
    selection_val_start: Optional[str] = None
    selection_val_end: Optional[str] = None
    selection_trend_filter: Optional[str] = None
    event_entries: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    event_qty: Dict[str, float] = field(default_factory=dict)
    last_event_weights: Dict[str, float] = field(default_factory=dict)
    carry_qty: Dict[str, float] = field(default_factory=dict)
    # Spot sleeve partitioning: idle USDT stays outside the strategy; managed
    # spot equity = account spot equity - spot_idle_usdt, so spot PnL flows
    # into strategy equity (a fixed cap would hide the spot hedge PnL).
    spot_idle_usdt: Optional[float] = None
    spot_cap_used: Optional[float] = None
    spot_managed_capital: Optional[float] = None
    carry_ts: Optional[str] = None
    carry_entry_equity: float = 0.0
    peak_equity: float = 0.0
    day: str = ""
    day_start_equity: float = 0.0
    halted: bool = False
    halt_reason: str = ""
    needs_flatten: bool = False
    last_cycle_ts: Optional[str] = None
    last_event_budget: float = 0.0
    last_target_gross: float = 0.0
    last_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "HFLiveState":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: payload[key] for key in known if key in payload})


def load_state(path: Path) -> HFLiveState:
    """Load state or return a fresh object when the file does not exist."""
    path = Path(path)
    if path.exists():
        state = HFLiveState.from_dict(json.loads(path.read_text(encoding="utf-8")))
        if not state.day:
            state.day = utc_day()
        return state
    return HFLiveState(day=utc_day())


def save_state(path: Path, state: HFLiveState) -> None:
    """Atomically persist state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(state.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def journal(path: Path, event: str, **fields: Any) -> None:
    """Append a JSON journal record with a common event key."""
    append_journal(path, {"event": event, **fields})


__all__ = [
    "HFLiveState",
    "append_journal",
    "journal",
    "load_state",
    "save_state",
    "utc_day",
    "utc_now",
]
