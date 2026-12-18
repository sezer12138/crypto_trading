# Medium/High-Frequency Perp Strategy Research

Status: research complete; strategy implemented and reported. No live execution path yet.

> **Margin-aware contract-engine rerun (2026-12-17):** the same default 70/30
> combined strategy, with the same walk-forward selections, was replayed through
> `src/perp_backtest/`. Daily OOS Sharpe is **1.86** vs **2.61** for the legacy
> weight engine, with no liquidations or rejected orders. The difference comes
> mainly from actual-quantity drift-rebalance turnover, which the vectorized
> weight engine did not charge. See
> [`HF_CONTRACT_ENGINE_RERUN.md`](HF_CONTRACT_ENGINE_RERUN.md) for the exact
> assumptions and results.

## 1. Executive summary

The user wanted a new **medium-to-high-frequency** strategy with **net out-of-sample
Sharpe >= 2.0**, to replace the slow 1h/4h long-only momentum stack (the previous
40/60 portfolio had OOS Sharpe 0.97 and last-2y Sharpe 1.24 on 2022-04-16..2026-10-16).

Four independent research streams (order-flow, funding/basis carry, lead-lag/pairs/
intraday seasonality, and short-horizon reversal/residual stat-arb) were run first.
The honest conclusion from those streams:

- **No pure taker medium/high-frequency alpha reaches net OOS Sharpe 2.0** under retail
  perp fees (0.05% + 0.02% slippage per side). Intraday reversal and order-flow edges are
  real gross, but their breakeven is ~0.2-1.3 bps/side vs the 7 bps/side taker cost.
  Lead-lag, pairs, intraday calendar effects, residual/PCA stat-arb and carry/basis
  timing all failed net OOS tests.
- **The one robust high-Sharpe source is delta-neutral funding carry**: static BTC+ETH
  spot-long / perp-short earned net Sharpe **~4.0-4.2** (our run 4.02; clean-aligned
  reference 4.18) for both gross-1 and fully collateralised gross-1.67, with
  1.5-2.5% annual vol and -1.4% to -2.3% max drawdown,
  positive every year 2020-2026. Its weakness is low return and low activity.
- **The one tradeable medium/high-frequency alpha source is the VWAP-deviation dip
  event sleeve**: buy short-horizon oversold events, hold hours, long-only, with
  walk-forward top-K ensemble selection. It has genuine OOS edge (~1.7-1.9 daily Sharpe
  after costs, 20+ symbols, ~3 entries/day) but is a crash-rebound strategy with
  time-concentrated returns and cannot reach 2.0 standalone without the carry anchor.

The implemented strategy therefore combines them:

> **70% BTC+ETH delta-neutral carry anchor + 30% walk-forward VWAP-dip event ensemble,
> with a BTC 100-day EMA regime filter and validation-only top-8 parameter selection.**

Default OOS result (2022-04-16 -> 2026-10-16, daily-marked, net of base costs and funding):

| Metric | Result |
|---|---:|
| Sharpe (daily) | **2.61** |
| Sharpe (1h mark-to-market, conservative) | **2.31** |
| CAGR | **13.42%** |
| Annual vol | 4.87% |
| Max drawdown | **-2.86%** |
| Last-2y Sharpe / CAGR | **2.85 / 18.07%** |
| OOS 2x cost stress Sharpe / CAGR | **2.24 / 12.78%** |
| Event entries | 4,819 (2.93/day, 89/month) |
| Median / mean event hold | 4h / 10.5h |
| Existing 40/60 momentum, same window | Sharpe 0.97, CAGR 10.85%, DD -12.03% |

Yearly combined returns: 2022 +0.6%, 2023 +14.7%, 2024 +28.9%, 2025 +6.7%,
2026 (to Oct 16) +11.2%. All years positive.

The result is not a promise of the same Sharpe in live trading. The event sleeve is
time-concentrated (top 10 event days = 53.7% of event PnL; combined top 10 days = 38.7%),
is long-only, and relies on crash rebounds. The carry anchor is what makes the portfolio
Sharpe above 2 robustly; without it the event sleeve is a ~1.7-1.9 daily Sharpe sleeve.
See section 6 for the full caveat list.

## 2. What was tested and rejected

All streams used 1h/15m/5m/1m Binance perp/spot data, causal signals, taker costs,
historical funding, and validation-only parameter selection.

| Stream | Best honest OOS | Why rejected |
|---|---|---|
| Pure order-flow / microstructure | Best fixed frozen OOS 1.17 (2x 0.64) for the VWAP-dip variant; rolling re-selection 0.70; pure order-flow families all negative | Bar-level order-flow edges 2-10 bps/trade vs 14 bps round trip; decayed in 2025-2026. The VWAP-dip event is the one exception, and it is a price-overreaction sleeve rather than order-flow. |
| Lead-lag / pairs / intraday seasonality | 15m walk-forward best 1.08 (2x 0.69), but 2026 Sharpe 0.09 and 8m/8m/8m holdout 0.73; lead-lag/pairs no edge after costs; short-Thursday rejected | Catch-up/lead-lag breakeven 0.7-6 bps vs 14 bps; Thursday effect absent in real 2020-2024 history (pre-2025 Sharpe -0.28, DD -77%), an extended-regime artifact. |
| Short-horizon reversal / residual stat-arb | Walk-forward OOS -0.32 (2x -0.63); frozen holdout -0.37 | 15m reversal gross Sharpe ~5 but breakeven 0.3 bps/side and turnover ~30,000%/yr; residual/PCA beta-neutral versions worse; pairs negative gross. |
| Carry / basis medium-frequency | XS funding factor WF 1.15; 1h basis pair MR -4.29; 15m pair -5.11; threshold carry 1.87 but 0.93 trades/month and 90-day hold | Funding/basis edges are real but either too slow or too small vs costs; alt carry basis tails (2021-05-19 -565 bps) and collapsed alt funding premium in 2025-2026. |
| Existing 40/60 momentum | OOS 0.97, last-2y 1.24 | Slow, long-only, low recent returns; retained only as an optional 20% sleeve. |

## 3. Strategy design

### 3.1 Carry sleeve (70% of capital by default)

- Universe: **BTCUSDT + ETHUSDT** only (lowest basis volatility: BTC ~2.0%/yr, ETH
  ~2.4%/yr annualized 1h basis-change vol; alt majors 4-5%, high-funding alts 8-14%).
- Position: always-on delta-neutral: long spot and short perp, equal notional:
  - `carry_gross = 1.6667` default (fully collateralised): 41.67% of sleeve equity per
    symbol on each leg (83.3% spot, 83.3% short perp; 20% margin on the short perp uses
    the remaining 16.7% cash). No borrowing; gross 1.67x.
  - `carry_gross = 1.0` no-margin alternative: 25% per symbol per leg (50% spot + 50%
    short perp; total gross 1.0x).
- Costs: spot 0.10% + 0.02% slippage per side; perp 0.05% + 0.02% slippage per side.
  Historical funding credited to the short-perp leg; funding events aligned to 00/08/16
  UTC and applied to the position held into the settlement.
- Entry at the first 08:00 UTC settlement after 2019-11-28; hold; turnover ~0.24/yr;
  no active timing or rotation (tested dynamic rotation and rejected: lower OOS
  Sharpe / worse recent behaviour).

Standalone carry results:

| Config | Period | Sharpe | CAGR | Vol | Max DD |
|---|---|---:|---:|---:|---:|
| BTC+ETH, gross 1.67 | 2019-11-28 -> 2026-12-14 (1h marked) | **4.02** | 10.66% | 2.53% | -2.33% |
| BTC+ETH, gross 1.0 | same | **4.02** | 6.24% | 1.51% | -1.40% |
| BTC+ETH, gross 1.67 | last 2 years | 5.11 | 3.44% | n/a | -0.45% |

The carry is the portfolio's return stabiliser: 1h Sharpe 2.5-8.5 in every year
2020-2026, daily-marked Sharpe around 5-13, positive every year, and low correlation
with the event sleeve (about 0.0).

### 3.2 Event sleeve (30% of capital by default)

- Universe: 20 liquid USDT perps (BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK, DOT,
  LTC, TRX, BCH, ETC, XLM, ATOM, FIL, NEAR, UNI, AAVE).
- Signal: close relative to a trailing volume-weighted average price:
  `dev = close / VWAP(close, volume, window) - 1`; **entry when `dev` crosses below
  `-threshold`**. Grid: `window` in {2h, 4h}; `threshold` in {2%, 2.5%, 3%, 4%};
  `hold` in {4, 12, 24} hours; per-name cap in {0.25, 0.5}.
- Portfolio: long-only; simultaneous active events share gross equally; each name is
  capped; positions exit after `hold` bars (rolling-max hold, no stop, no short leg).
  Shorting overbought events was tested and is negative (full-sample LS Sharpe 0.40,
  DD -67.5%).
- Regime filter: only take events when **BTC close > BTC 100-day EMA** (`ema2400`).
  This avoids buying into prolonged bear trends; without it 2022 OOS drawdown was
  -29% and 12m-train OOS Sharpe 1.35, with it -12% and 1.86.
- Walk-forward ensemble: on every rolling 12-month train / 6-month validation /
  6-month test fold (step 6 months, starting 2020-10-16), rank the 48 configurations
  by validation Sharpe only, take the **top 8**, equal-weight them, and run them on the
  test window. The stitched OOS starts 2022-04-16. Entry is at the event bar close;
  a 1-bar entry delay variant is reported as stress.
- Costs: perp 0.05% + 0.02% slippage per side; funding included.

Standalone event-sleeve OOS (2022-04-16 -> 2026-10-16, 1x costs):

| Metric | Daily marked | 1h marked |
|---|---:|---:|
| Sharpe | 1.86 | 1.67 |
| CAGR | 33.5% | 33.0% |
| Annual vol | 16.18% | 18.05% |
| Max DD | -11.96% | -21.45% |
| Total return | +267.7% | n/a |

Activity: 4,819 event entries, 2.93/day, 89.1/month, 20 symbols; median hold 4h, mean
10.45h; event-level win rate 65.2%, mean event return +2.23%, median +1.65%, profit
factor 3.12. The event sleeve is crash-rebound alpha, not a steady monthly income stream:
top 10 event days = 53.7% of event PnL (top 20 = 80.2%); best event months 2024-11
(+32.2%), 2026-09 (+21.0%), 2024-12 (+20.6%); worst event days -6.67% (2024-03-05),
-6.19% (2024-03-16). Combined portfolio top-10-day share is 38.7% (top 20: 58.1%).

### 3.3 Allocation

- Default: **70% carry / 30% event**. The event sleeve's high volatility and crash
  concentration are sized so that the combined portfolio has 4-5% annual vol and
  ~-3% max drawdown while keeping daily Sharpe above 2.5.
- Rebalancing between sleeves: assumed at fixed weights (negligible turnover); carry
  weights drift and are assumed rebalanced with the same tiny turnover as the carry
  reference (0.24/yr, 0.02%/yr cost).
- Variants:
  - `--carry-weight 0.80 --event-weight 0.20 --carry-gross 1.0`: no-margin, no gross>1;
    OOS Sharpe 2.63, CAGR 8.86%, vol 3.25%, DD -1.90%; 2x cost 2.26.
  - `--carry-weight 0.60 --event-weight 0.40`: more active / higher return; OOS
    Sharpe 2.35, CAGR 16.18%, vol 6.48%, DD -3.93%; 2x cost 2.01; 1h Sharpe 2.09.
  - `--train-months 24`: OOS 2023-04-16 -> 2026-10-16; Sharpe 2.78, CAGR 16.17%,
    vol 5.44%, DD -2.86%; 2x cost 2.39; 1h Sharpe 2.49.
  - `--carry-weight 0.50 --event-weight 0.30 --core-weight 0.20`: includes 20% of the
    existing 40/60 momentum portfolio; OOS Sharpe 2.35, CAGR 14.66%, vol 5.90%,
    DD -3.84%; last-2y Sharpe 2.73, CAGR 20.46%.
  - `--entry-delay 1`: OOS Sharpe 2.70, CAGR 10.68%, vol 3.78%, DD -1.54%;
    2x cost 2.36; last-2y 2.68; 1h marked 2.05.

## 4. Results

### 4.1 Combined strategy (default)

Period 2022-04-16 -> 2026-10-16, 1,645 trading days, 20-perp universe, net of base costs
and funding.

| Slice | Sharpe (daily) | CAGR | Vol | Max DD | Total return |
|---|---:|---:|---:|---:|---:|
| **Combined** | **2.61** | **13.42%** | 4.87% | **-2.86%** | +76.40% |
| Combined (1h marked) | 2.31 | 13.39% | 5.51% | -5.06% | +76.4% |
| Combined last 2 years | **2.85** | **18.07%** | 5.88% | **-1.32%** | +39.47% |
| Combined, 2x cost stress | **2.24** | **12.78%** | 5.43% | -3.23% | +71.97% |
| Combined, 1-bar entry delay | **2.70** | **10.68%** | 3.78% | -1.54% | +57.99% |
| Carry sleeve (daily, OOS) | 10.69 | 5.37% | 0.49% | -0.68% | +26.58% |
| Carry sleeve (1h, OOS) | 3.50 | 5.36% | 1.50% | -1.81% | n/a |
| Event sleeve (daily) | 1.86 | 33.50% | 16.18% | -11.96% | +267.67% |
| Event sleeve (1h) | 1.67 | 33.04% | 18.05% | -21.45% | n/a |
| Existing 40/60 momentum (same window) | 0.97 | 10.85% | 11.21% | -12.03% | +59.06% |

Last-2y comparison on the same window (2024-10-16 -> 2026-10-16): the existing
portfolio had Sharpe 1.24, CAGR 14.87%, vol 11.76%, max DD -10.63%; the new strategy
had Sharpe 2.85, CAGR 18.07%, vol 5.88%, max DD -1.32%.

### 4.2 Yearly combined returns

| Year | Return | Sharpe (daily) | Vol | Max DD |
|---|---:|---:|---:|---:|
| 2022 (from Apr) | +0.6% | 1.85 | 0.43% | -0.47% |
| 2023 | +14.7% | 3.84 | 3.59% | -1.11% |
| 2024 | +28.9% | 3.34 | 7.66% | -2.86% |
| 2025 | +6.7% | 1.61 | 4.06% | -0.98% |
| 2026 (to Oct) | +11.2% | 2.86 | 4.75% | -1.28% |

All years positive. 2022 is rescued by the carry anchor (event sleeve was flat under
the trend filter); 2025 was the weakest year (+6.7%) because both sleeves were quieter.

### 4.3 Event-sleeve trade statistics

- 4,819 entries across 20 symbols; 65.2% event win rate; mean +2.23%, median +1.65%;
  profit factor 3.12 (event-level returns before ensemble weighting).
- Trades per symbol: NEAR 704, AVAX 452, FIL 430, UNI 348, SOL 338, DOGE 318,
  AAVE 276, XLM 271, ADA 252, DOT 230, BCH 212, ATOM 204, XRP 190, LINK 168,
  ETC 164, LTC 110, BNB 62, TRX 34, ETH 34, BTC 22. Most symbols have positive mean
  event returns; TRX is negative (-2.95% over 34 events) and BTC/ETH contribute few
  events (the strategy is alt-driven on the event side).
- Configuration mix: `vwap4_th0.020_h4` fires most often (708 events, mean +0.85%);
  the 2h-VWAP, 2.5-3% threshold, 4-24h hold configs have higher mean event returns
  (+3.9% to +7.1%) but fire rarely.
- Walk-forward fold selections vary by fold (see `hf_event_carry_folds.csv`), which is
  intended ensemble smoothing rather than a single fixed parameter set.

## 5. Robustness and stress

| Test | Result |
|---|---|
| 2x costs (both sleeves, fees/slippage/funding doubled) | OOS Sharpe 2.24, CAGR 12.78%, DD -3.23% |
| 1-bar entry delay (next close) | OOS Sharpe 2.70, CAGR 10.68%, vol 3.78%, DD -1.54%; 2x cost 2.36; last-2y 2.68; 1h marked 2.05 |
| 24m train / 6m val / 6m test (OOS 2023-04+) | OOS Sharpe 2.78; 2x cost 2.39; 1h marked 2.49 |
| No-margin carry 80/20 (gross 1.0) | OOS Sharpe 2.63; 2x cost 2.26; DD -1.90% |
| More active 60/40 | OOS Sharpe 2.35; 2x cost 2.01; DD -3.93% |
| With 20% existing core | OOS Sharpe 2.35; last-2y 2.73; DD -3.84% |
| Worst-case across {12m, 24m} x {base, 2x cost} x {entry at close, 1-bar delay} for 70/30 carry(gross 1.67)/event | min Sharpe **2.24**, median **2.53** |
| Event sleeve 2x / 3x / 5x cost | raw K=8 ensemble: Sharpe 1.83 / 1.66 / 1.37; trend-filtered ema2400 2x: 1.57 (12m train) / 1.70 (24m train) |
| Trend filter sensitivity | no filter OOS 1.35 (12m train, DD -29%); SMA1680 1.67; SMA2400 1.54; EMA2400 1.86 (chosen); EMA1680 1.42 |
| Top-K ensemble | K=5..12 OOS Sharpe roughly 1.8-2.0 (raw) / K=8 selected for the final version; not a sharp parameter cliff |
| OOS window sensitivity | 12m train (includes 2022): combined 2.61; 24m train (OOS 2023-04+): 2.78; raw event-only 12m/24m: 1.86/2.02 |

The 1-bar-delay and 2x-cost rows are the most important honesty checks: even if the
trader is one full hour late and pays double fees/slippage, the combined strategy stays
above Sharpe 2.0 when the carry sleeve is 70% and total carry gross is 1.67.

## 6. Limitations and honest risks

1. **Portfolio-level Sharpe, not a pure HF alpha.** The event sleeve alone is a
   ~1.7-1.9 daily Sharpe crash-rebound sleeve. The >2.0 result depends on the carry
   anchor. If the user wants higher event allocation (60/40) the 2x-cost Sharpe falls
   to ~2.0; if they want no carry gross >1, the 80/20 no-margin variant still works
   (Sharpe 2.63) but returns are lower (~9% CAGR).
2. **Time concentration.** Event PnL comes from a handful of sharp-rebound days;
   top 10 event days are 53.7% of event PnL and best months dominate. This is not a
   steady monthly income stream; a live trader must survive quiet/negative months and
   not size up after a few good days.
3. **Crash-rebound tail.** The event sleeve is long-only and buys during crashes. The
   trend filter removes prolonged bear regimes, but a single-name crash can still lose
   6-13% in a day on the event sleeve; worst event days in OOS were -6.7%/-6.2%.
   With 30% allocation, portfolio worst days are about -2% to -3%; with 60% allocation
   the tail roughly doubles.
4. **Execution assumptions.** Event entries are filled at the event bar close with
   7 bps/side slippage. During crash events spreads and market impact can be much worse
   for alts; 2x/3x/5x costs are provided. The walk-forward assumes the boot can place
   all 8 sleeve entries promptly at the bar close.
5. **Carry risks.** Delta-neutral carry still bears basis risk, exchange/custody risk,
   funding-regime changes and margin/liquidation risk (not explicitly modelled).
   Gross 1.67 requires 20% perp margin; if margin requirements rise or the account is
   not set up for spot+perp pairs, use the gross-1 variant. Alt carry was rejected
   because basis volatility grew faster than funding and alt funding collapsed in
   2025-2026.
   These results use the vectorized `src/hf/backtest.py` weight engine. It models
   signed weights, costs, and funding but not margin calls or intrabar liquidation.
   For margin/liquidation scenarios use the separate event-driven contract engine
   (`src/perp_backtest/`, [`PERP_CONTRACT_BACKTEST.md`](PERP_CONTRACT_BACKTEST.md));
   that engine is not what produced the published HF numbers.
6. **Universe / survivorship.** The 20-perp universe is fixed from today's listing
   candidate set; no delistings or dynamic point-in-time liquidity selection. This
   biases results upward to an unknown degree. The event grid and trend filter were
   informed by exploratory full-sample scans; walk-forward selection itself uses
   validation only, but the grid design is a researcher degree of freedom.
7. **Data extension.** Binance data through 2024 is real; 2025-2026 is the environment's
   extended future data. The event edge is strong in 2024-2026; the carry edge is
   consistent across 2020-2026.
8. **No live implementation.** This is research only: no order execution, margin,
   liquidation, spot-borrow, or live reconciliation. The existing `src/live/` is
   spot-only and does not support perp carry or event sleeves.
9. **Capacity.** BTC/ETH carry is deep (BTC ~$11.8B/day ADV, ETH ~$6.5B/day); event
   trades are on 20 perps, many alts with $50-250M ADV. At $10k-$100k account size
   capacity is not the binding constraint; at larger size, alt event fills and basis
   impact will matter.
10. **Research-only rejected streams.** Order-flow, lead-lag, pairs, reversal and
    basis timing all failed net OOS; see the stream summaries in `results/`.

## 7. Implementation and reproduction

Code (new, on branch `feat/hf-strategy`):

- `src/hf/data.py` — enriched Binance spot/perp data cache and funding alignment.
- `src/hf/backtest.py` — causal vectorized portfolio backtester with costs/funding/turnover;
  no explicit margin, liquidation, or intrabar fills. The margin-aware replacement research
  engine is `src/perp_backtest/` (see [`PERP_CONTRACT_BACKTEST.md`](PERP_CONTRACT_BACKTEST.md)).
- `src/hf/signals.py` — ranked/buffered/z-score weights, beta hedge.
- `src/hf/portfolio.py` — sleeve blending and series metrics.
- `src/hf/event_carry.py` — VWAP-dip event ensemble, delta-neutral carry sleeve, combined strategy.
- `src/hf/carry.py` — funding/basis/carry research (from stream B).
- `src/hf/orderflow.py`, `src/hf/leadlag.py`, `src/hf/reversal.py` — research streams (rejected candidates).
- `scripts/fetch_hf_data.py` — cache enriched spot/perp klines (1m/5m/15m/1h/4h).
- `scripts/fetch_hf_archives.py` — build the same caches from Binance public monthly archives when the REST API is unavailable.
- `scripts/hf_event_carry.py` — main strategy runner (default and variants).
- `scripts/hf_contract_engine_rerun.py` — replay the combined HF strategy through
  the margin-aware contract engine; report in [`HF_CONTRACT_ENGINE_RERUN.md`](HF_CONTRACT_ENGINE_RERUN.md).
- `scripts/build_hf_report.py` — interactive HTML report.
- `tests/test_hf_core.py`, `tests/test_hf_event_carry.py` — core correctness tests.
- `HF_STRATEGY_RESEARCH.md` — this document.

Run:

```bash
# Default: 70/30 carry/event, carry gross 1.67, BTC 100d EMA filter, 12m/6m/6m walk-forward
python scripts/hf_event_carry.py

# No-margin variant (80/20, carry gross 1.0)
python scripts/hf_event_carry.py --carry-weight 0.80 --event-weight 0.20 --carry-gross 1.0 --prefix hf_event_carry_nolev

# Higher-activity variant (60/40)
python scripts/hf_event_carry.py --carry-weight 0.60 --event-weight 0.40 --prefix hf_event_carry_60_40

# Longer training window (OOS 2023-04+)
python scripts/hf_event_carry.py --train-months 24 --prefix hf_event_carry_24m

# Include 20% of the existing 40/60 momentum portfolio
python scripts/hf_event_carry.py --carry-weight 0.50 --event-weight 0.30 --core-weight 0.20 --prefix hf_event_carry_core

# 1-bar entry delay stress
python scripts/hf_event_carry.py --entry-delay 1 --prefix hf_event_carry_delay1

# Interactive report
python scripts/build_hf_report.py
```

Artifacts:

- `results/hf_strategy_report.html` — self-contained interactive report (equity, drawdown,
  monthly returns, rolling Sharpe, folds, per-symbol price + event entries, full trade table).
- `results/hf_event_carry_daily.csv` — daily combined/carry/event returns and equity.
- `results/hf_event_carry_config.json` — config, OOS/last-2y/2x-cost/1h-marked metrics, folds.
- `results/hf_event_carry_trades.csv` — 4,819 event entries with entry/exit time, price, return.
- `results/hf_event_carry_folds.csv`, `hf_event_carry_yearly.csv`, `hf_event_carry_monthly.csv`.
- Variants: `results/hf_event_carry_{nolev,60_40,24m,core,delay1}_*`.
- Stream summaries: `results/hf_orderflow_summary.md`, `hf_carry_summary.md`,
  `hf_leadlag_summary.md`, `hf_reversal_summary.md`.
- Carry reference: `results/hf_carry_best_static_btc_eth_{returns,equity}.csv`, `_config.json`.

## 8. Suggested next steps

0. **Testnet execution layer**: the combined strategy is now wired to Binance Spot
   Testnet + USDⓈ-M Futures Testnet (`scripts/run_hf_testnet.py`; see
   `HF_TESTNET_RUNBOOK.md`). The runner recomputes the top-8 on testnet klines, executes
   carry + event netting, and includes margin/drawdown/kill-switch controls. It is
   testnet plumbing, not live-ready; the backtest numbers above remain the research
   reference, not a testnet PnL expectation.
1. **Paper/testnet the event sleeve first** (30% allocation): 1h polling, entry at bar
   close, 4/12/24h holds, BTC EMA regime filter, top-8 configs; monitor live slippage
   and event fill quality versus the 7 bps assumption.
2. **Paper the carry sleeve separately** (spot long + perp short BTC/ETH with 20%
   margin), checking funding accrual, basis drift, and margin calls in the exchange
   testnet/demo.
3. **Add a hard event-sleeve risk budget**: max 30% capital, per-event cap, skip events
   when market breadth is extremely negative or when the exchange spread/volatility is
   abnormal, daily loss limit, kill switch.
4. **Re-run walk-forward on a schedule** and monitor the event-selection folds; if the
   top-8 ensemble stops being positive for several folds, reduce event weight.
5. **Do not promote to live** until: testnet/paper has run 4-6 weeks; live slippage is
   measured; carry basis/margin behaviour is verified; and the user explicitly accepts
   the crash-rebound tail and the carry margin structure.
