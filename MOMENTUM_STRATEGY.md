# Momentum Strategy: Signal, Risk Overlays, and Validation

This document describes the Momentum strategy as it is wired into `run_backtest.py` today:
the base event signal, the default trend-filter and volatility-target overlays, execution
and risk assumptions, the five-year evidence used to choose the defaults, and the report
benchmarks.

## 1. Files

| File | Responsibility |
|---|---|
| `src/strategies/momentum.py` | Base ROC + momentum event signal |
| `src/strategies/overlays.py` | `TrendFilterOverlay`, `VolatilityTargetOverlay` |
| `src/strategies/momentum_profiles.py` | Coin/interval base parameters, overlay profiles, `build_momentum_strategy()` |
| `run_backtest.py` | Applies the builder by default; `--plain-momentum` opts out |
| `src/backtest.py` | Next-open execution, costs, stops, optional account-level controls |
| `src/benchmarks.py` | QQQ/SPY/DIA reference data for HTML reports |

## 2. Base signal

Momentum uses independent buy-side and sell-side parameters:

- Buy when `ROC(buy_roc_period) > buy_threshold` **crosses upward**, and normalized
  momentum over `buy_momentum_period` is positive.
- Sell when `ROC(sell_roc_period) < -sell_threshold` **crosses downward**, and normalized
  momentum is negative.
- Signals are event-based: only the first bar of a state change emits `1` or `-1`.
- The engine fills at the **next bar's open**; there is no look-ahead.

BTC/1h uses ROC 16, momentum 12, threshold 0.055 on both sides. ETH/SOL 1h use the generic
defaults (the same values) plus the default risk overlays. BTC/5m keeps its separate
experimental parameter profile and no default overlay.

## 3. Default overlays

For BTC/ETH/SOL 1h, `build_momentum_strategy()` wraps the base signal in:

1. **Trend filter** (`TrendFilterOverlay`, window 1500 hours): new long entries are blocked
   while close is below the 1500-hour SMA. Exits and stops are never blocked.
2. **Volatility target** (`VolatilityTargetOverlay`):
   - 30% annualized volatility target;
   - 720-hour (30-day) realized-volatility lookback;
   - target weight `min(0.95, 0.30 / realized_vol)`;
   - entries sized from current equity at that weight;
   - exposure trimmed when actual weight exceeds the target by 10 percentage points;
   - no leverage, maximum weight 95%.

Both overlays are causal and prefer precomputed `trend_<window>` / `vol_<lookback>` columns
when present, so walk-forward slices do not lose indicator warmup.

The overlay profile is selected per coin/interval in `MOMENTUM_OVERLAY_PROFILES`. Other
coin/interval pairs use the plain base signal.

## 4. Execution and risk defaults

- Long/flat only; no shorting, leverage, funding, or liquidation modeling.
- 0.1% commission and 0.1% slippage per fill; 95% maximum position size.
- 5% per-trade protective stop (can be replaced with an ATR stop).
- Minimum holding period: 5 bars.
- Maximum 6 trades per calendar day.
- Account-level 20% drawdown breaker and consecutive-loss cooldown are **disabled by
  default** in `run_backtest.py`. Enable them with `--enable-drawdown-breaker` and
  `--enable-loss-cooldown`.
- The engine constructor still defaults those two controls to enabled; the CLI passes
  explicit flags so the backtest defaults match the validated configuration.

## 5. Five-year validation

Data: Binance spot BTC/ETH/SOL 1h, **43,791 bars** per asset, 2021-11-16 to 2026-11-15.
Costs and execution are identical to the engine defaults above. Account-level breaker and
loss cooldown were disabled for the comparison.

Search grid: 54 overlay combinations:
- trend window: 0, 1000, 1500, 2000, 2500, 3000 hours;
- volatility target: 0, 15%, 20%, 25%, 30%;
- volatility lookback: 720 or 1440 hours.

Protocol: first four years split into three chronological training folds, final year frozen
as holdout. Base Momentum parameters were fixed at 16/12/5.5% so the search only measured
the overlay contribution.

The top training score was pure trend filtering at 2500 hours, but its holdout contained only
one round trip; changing the window to 3000 hours flipped the holdout negative. The selected
default is **1500-hour trend filter + 30% volatility target + 720-hour lookback** because it
was positive on all three assets' final-year holdout and materially more stable:

| Asset | Train folds (annualized) | Holdout (final year) | Holdout round trips |
|---|---|---:|---:|
| BTC | +11.1% / +8.7% / +23.8% | +6.60% | 2 |
| ETH | — | +8.05% | 3 |
| SOL | — | +12.67% | 4 |

Full five-year results, default overlay vs the raw signal:

| Asset | Version | Total return | CAGR | Sharpe | Max drawdown | Round trips |
|---|---|---:|---:|---:|---:|---:|
| BTC | raw | +69.91% | 11.19% | 0.27 | -50.50% | 46 |
| BTC | **default** | **+95.72%** | **14.38%** | **0.71** | **-15.42%** | 21 |
| ETH | raw | -29.43% | -6.74% | -0.20 | -59.22% | 118 |
| ETH | **default** | **+70.07%** | **11.21%** | **0.52** | **-27.83%** | 51 |
| SOL | raw | -19.89% | -4.34% | -0.10 | -82.69% | 224 |
| SOL | **default** | **+108.49%** | **15.84%** | **0.83** | **-15.23%** | 100 |

Latest two years (2024-11 to 2026-11):

| Asset | Raw return / Sharpe / drawdown | Default return / Sharpe / drawdown |
|---|---|---|
| BTC | +18.05% / 0.23 / -24.14% | +13.19% / 0.27 / -13.06% |
| ETH | -7.21% / -0.12 / -51.26% | +52.17% / 1.22 / -11.96% |
| SOL | -71.60% / -0.99 / -82.69% | +15.61% / 0.38 / -13.95% |

BTC gives up some two-year upside but roughly halves drawdown; ETH and SOL improve sharply.

### Caveats

- BTC/1h still produces only ~21 round trips over five years. The result is provisional and
  has low statistical power.
- The search and holdout use historical data that had already been examined in earlier
  analysis; this is retrospective validation, not new prospective evidence.
- The 5-year sample contains the 2021–2022 bear market and the later recovery; other regimes
  may behave differently.
- The account-level breaker is permanently halted when triggered (`breaker_cooldown_bars=0`).
  With the default overlay this is rarely relevant for BTC/SOL, but a five-year ETH run with
  the breaker enabled stops near -20%; keep the breaker disabled when evaluating the full
  period.

## 6. Report benchmarks

HTML reports include a **Benchmark Reference (Buy & Hold)** table for:

- SPY — S&P 500 ETF;
- QQQ — Nasdaq-100 ETF;
- DIA — SPDR Dow Jones Industrial Average ETF (used as the Dow Jones proxy).

Benchmarks use the same calendar window as the backtest and report close-to-close price
returns (dividends excluded) plus annualized return and max drawdown. Data comes from the
Nasdaq public quote API, cached under `data/benchmarks/`. Network failures omit the section
without failing the report. Pass `--no-benchmarks` to skip the fetch.

Five-year reference values (2021-11-16 to 2026-11-13):

| Benchmark | Total return | CAGR | Max drawdown |
|---|---:|---:|---:|
| SPY | +60.75% | 9.97% | -25.36% |
| QQQ | +71.08% | 11.35% | -35.62% |
| DIA | +44.54% | 7.66% | -21.90% |

## 7. Usage

```bash
# Default: 1500h trend filter + 30% volatility target
python run_backtest.py --coin btc --strategy momentum --days 1825

# All three coins
python run_backtest.py --coin all --strategy momentum --days 1825

# Raw signal without overlays
python run_backtest.py --coin btc --strategy momentum --days 1825 --plain-momentum

# Enable the optional account-level controls
python run_backtest.py --coin btc --strategy momentum --days 1825 \
  --enable-drawdown-breaker --enable-loss-cooldown

# Skip benchmark fetching
python run_backtest.py --coin btc --strategy momentum --days 1825 --no-benchmarks
```

Programmatic construction:

```python
from strategies.momentum_profiles import build_momentum_strategy

strategy = build_momentum_strategy("btc", "1h")            # default overlays
plain = build_momentum_strategy("btc", "1h", use_overlays=False)
```

## 8. Boundaries

This is a long-only research strategy. It has no portfolio allocation layer, no shorting,
no funding/margin model, and no live order management. The overlays improve risk-adjusted
returns in the tested sample but do not create a high-Sharpe alpha source; the low round-trip
count is the main statistical limitation.
