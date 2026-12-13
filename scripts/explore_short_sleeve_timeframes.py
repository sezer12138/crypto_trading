#!/usr/bin/env python3
"""Run short-sleeve grids on 15m or 5m bars."""

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp.data import fetch_universe
from perp.short_sleeve import ShortSleeveConfig, run_short_sleeve

SYMBOLS = [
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
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", choices=["15m", "5m"], default="15m")
    parser.add_argument("--days", type=int, default=0)
    parser.add_argument("--output-prefix", default="")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    days = args.days or (730 if args.interval == "15m" else 365)
    prefix = Path(args.output_prefix or f"results/short_sleeve_{args.interval}")
    prices, funding = fetch_universe(SYMBOLS, args.interval, days)
    index = pd.concat([f["close"] for f in prices.values()], axis=1).index
    mask = pd.DataFrame(True, index=index, columns=list(prices))

    if args.interval == "15m":
        params = dict(
            roc_period=64,
            momentum_period=48,
            trend_window=6000,
            vol_lookback=2880,
            btc_trend_window=6000,
        )
        thresholds, stops, holds = (0.02, 0.035, 0.055), (0.05, 0.10), (0, 288, 672)
        vol_filters = [(float("inf"), "none"), (0.005, "low<=0.5%")]
    else:
        params = dict(
            roc_period=192,
            momentum_period=144,
            trend_window=18000,
            vol_lookback=8640,
            btc_trend_window=18000,
        )
        thresholds, stops, holds = (0.035, 0.055, 0.08), (0.10,), (0, 864)
        vol_filters = [(float("inf"), "none"), (0.003, "low<=0.3%")]

    rows = []
    for threshold in thresholds:
        for stop in stops:
            for hold in holds:
                for regime in (True, False):
                    for vol_max, vol_label in vol_filters:
                        config = ShortSleeveConfig(
                            threshold=threshold,
                            stop_loss_pct=stop,
                            max_hold_bars=hold,
                            use_regime=regime,
                            short_gross=0.25,
                            n_short=3,
                            vol_max=vol_max,
                            **params,
                        )
                        result = run_short_sleeve(prices, funding, mask, config)
                        rows.append(
                            {
                                "threshold": threshold,
                                "stop": stop,
                                "hold_bars": hold,
                                "regime": regime,
                                "vol_filter": vol_label,
                                **result.metrics,
                            }
                        )
    grid = pd.DataFrame(rows).sort_values("sharpe_ratio", ascending=False)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(prefix.with_name(prefix.name + "_grid.csv"), index=False)
    print(grid.head(15).to_string(index=False))
    print(f"Grid: {prefix.with_name(prefix.name + '_grid.csv')}")


if __name__ == "__main__":
    main()
