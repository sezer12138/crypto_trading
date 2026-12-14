#!/usr/bin/env python3
"""Run the carry-anchored event strategy on Binance testnet (spot + USDⓈ-M futures)."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.live.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
