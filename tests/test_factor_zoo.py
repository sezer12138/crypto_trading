"""Tests for the nine factor-zoo builders added after the Turtle strategy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp_backtest.factor_zoo import (  # noqa: E402
    FACTOR_NAMES,
    FACTOR_SPECS,
    MAJOR_SYMBOLS,
    build_factor_weights,
    keltner_breakout,
    range_expansion,
    spot_perp_carry,
)


def _index(periods: int) -> pd.DatetimeIndex:
    return pd.date_range("2023-01-01", periods=periods, freq="D", tz="UTC")


def _synthetic_market(periods: int = 420, symbols: int = 20, seed: int = 7):
    rng = np.random.default_rng(seed)
    index = _index(periods)
    names = list(MAJOR_SYMBOLS) + [f"X{i}USDT" for i in range(symbols - 3)]
    btc_ret = rng.normal(0.0004, 0.02, periods)
    betas = np.linspace(0.2, 1.8, symbols)
    rets = btc_ret[:, None] * betas + rng.normal(0.0, 0.01, (periods, symbols))
    close = 100.0 * np.exp(np.cumsum(np.log1p(rets), axis=0))
    open_ = close * (1.0 + rng.normal(0.0, 0.002, (periods, symbols)))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.02, (periods, symbols)))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.02, (periods, symbols)))
    volume = rng.lognormal(10.0, 1.0, (periods, symbols))
    bars = {
        name: pd.DataFrame(
            {
                "open": open_[:, i],
                "high": high[:, i],
                "low": low[:, i],
                "close": close[:, i],
                "volume": volume[:, i],
            },
            index=index,
        )
        for i, name in enumerate(names)
    }
    share = pd.DataFrame(rng.uniform(0.4, 0.6, (periods, symbols)), index=index, columns=names)
    return bars, share


def _bars_for(name: str, bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    if name == "spot_perp_carry":
        return {
            "BTCUSDT": bars["BTCUSDT"],
            "ETHUSDT": bars["ETHUSDT"],
            "SPOTBTC": bars["BTCUSDT"].copy(),
            "SPOTETH": bars["ETHUSDT"].copy(),
        }
    if name in {
        "quality_momentum_lowvol",
        "regime_trend_blend",
        "multihorizon_trend",
        "keltner_breakout",
        "dual_momentum",
        "range_expansion",
    }:
        return {symbol: bars[symbol] for symbol in MAJOR_SYMBOLS}
    return bars


def test_factor_zoo_has_nine_unique_names():
    assert len(FACTOR_NAMES) == 9
    assert len(set(FACTOR_NAMES)) == 9
    assert "spot_perp_carry" in FACTOR_NAMES
    assert "triple_reversion_flow" in FACTOR_NAMES


def test_factor_specs_cover_all_names_with_metadata():
    assert set(FACTOR_SPECS) == set(FACTOR_NAMES)
    assert all(spec.title and spec.universe for spec in FACTOR_SPECS.values())
    assert {spec.universe for spec in FACTOR_SPECS.values()} == {"majors", "all20", "spot_carry"}


def test_every_factor_is_causal_under_prefix_truncation():
    bars, share = _synthetic_market()
    cut = 330
    bars_prefix = {s: f.iloc[:cut].copy() for s, f in bars.items()}
    share_prefix = share.iloc[:cut].copy()
    for name in FACTOR_NAMES:
        full = build_factor_weights(name, _bars_for(name, bars), share)
        prefix = build_factor_weights(name, _bars_for(name, bars_prefix), share_prefix)
        # The final row of a truncated ISO week is allowed to differ for the
        # weekly dual-momentum rebalance, so exclude that one boundary row.
        np.testing.assert_allclose(
            full.iloc[: cut - 1].to_numpy(),
            prefix.iloc[: cut - 1].to_numpy(),
            rtol=1e-10,
            atol=1e-12,
            err_msg=name,
        )


def test_all_factor_weights_are_finite_and_respect_gross_limits():
    bars, share = _synthetic_market()
    for name in FACTOR_NAMES:
        weights = build_factor_weights(name, _bars_for(name, bars), share)
        assert np.isfinite(weights.to_numpy()).all(), name
        gross = weights.abs().sum(axis=1)
        assert float(gross.max()) <= 3.05, name


def test_spot_perp_carry_is_dollar_neutral_and_refreshes_weekly():
    bars, _ = _synthetic_market(periods=30)
    carry_bars = _bars_for("spot_perp_carry", bars)
    weights = spot_perp_carry(carry_bars)
    assert list(weights.columns) == ["BTCUSDT", "ETHUSDT", "SPOTBTC", "SPOTETH"]
    assert np.allclose(weights.sum(axis=1), 0.0)
    assert weights.loc[weights.index[0], "BTCUSDT"] == -0.5
    assert weights.loc[weights.index[0], "SPOTBTC"] == 0.5
    # The alternating +1% target is an execution reset, not a directional bet.
    assert np.isclose(weights.loc[weights.index[7], "BTCUSDT"], -0.505)
    assert np.isclose(weights.loc[weights.index[14], "BTCUSDT"], -0.5)
    perp_total = weights[["BTCUSDT", "ETHUSDT"]].sum(axis=1)
    spot_total = weights[["SPOTBTC", "SPOTETH"]].sum(axis=1)
    assert np.allclose(perp_total, -spot_total)
    assert set(np.round(perp_total, 3)) == {-1.0, -1.01}


def test_keltner_breakout_enters_and_exits_on_midline():
    periods = 80
    index = _index(periods)
    close = np.full(periods, 100.0)
    high = np.full(periods, 101.0)
    low = np.full(periods, 99.0)
    close[65] = 120.0
    high[65] = 121.0
    low[65] = 119.0
    close[68] = 90.0
    high[68] = 91.0
    low[68] = 89.0
    frame = pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close, "volume": 1.0}, index=index
    )
    weights = keltner_breakout({"XUSDT": frame}, symbols=("XUSDT",))
    assert weights.loc[index[64], "XUSDT"] == 0.0
    assert weights.loc[index[65], "XUSDT"] > 0.0
    assert weights.loc[index[68], "XUSDT"] == 0.0


def test_range_expansion_requires_prior_wide_bar_and_breakout():
    periods = 100
    index = _index(periods)
    frame = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0},
        index=index,
        dtype=float,
    )
    # t=80 is a wide expansion bar.  t=81 breaks its high and closes near its high.
    frame.loc[index[80], ["open", "high", "low", "close"]] = [100.0, 120.0, 90.0, 115.0]
    frame.loc[index[81], ["open", "high", "low", "close"]] = [116.0, 128.0, 115.0, 127.0]
    weights = range_expansion({"XUSDT": frame}, symbols=("XUSDT",))
    assert weights.loc[index[80], "XUSDT"] == 0.0
    assert weights.loc[index[81], "XUSDT"] > 0.0
    assert weights.loc[index[99], "XUSDT"] == 0.0


def test_low_beta_trend_is_long_only_and_gross_at_most_one():
    bars, _ = _synthetic_market()
    weights = build_factor_weights("low_beta_trend", bars)
    assert (weights.to_numpy() >= 0.0).all()
    assert (weights.abs().sum(axis=1).max()) <= 1.0 + 1e-12
    assert weights.abs().sum().sum() > 0.0
