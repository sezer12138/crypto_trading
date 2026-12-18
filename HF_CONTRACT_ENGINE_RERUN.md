# HF Combined Strategy — Contract-Engine Rerun

Date: 2026-12-17

This note records a fresh out-of-sample run of the default combined HF
strategy using the new margin-aware engine in `src/perp_backtest/`. The
original vectorized HF engine in `src/hf/backtest.py` is still the reference
for the published HF results; the run below shows what changes when target
weights are implemented as actual contract quantities with margin, funding,
fees, slippage, and liquidation checks.

## Run definition

- **Strategy:** same 70% BTC+ETH spot-long / perp-short carry + 30% walk-forward
  VWAP-dip event ensemble. `carry_gross=1.6667`; event config is the script
  default: `ema2400` trend filter, `top_k=8`, 12m/6m/6m walk-forward,
  `entry_delay=0`, cost multiplier 1x.
- **No re-optimization:** the nine fold selections from the legacy
  `run_event_ensemble` validation windows are reused. There is no OOS
  re-selection.
- **Data:** 20 USDⓈ-M perps, BTC/ETH spot, and funding history from Binance
  public monthly archives (`data.binance.vision`), 1h bars, 2020-01-01 ->
  2026-11-30. The archive-fetch script is `scripts/fetch_hf_archives.py`.
  OOS is the same 2022-04-16 -> 2026-10-16 window as the published report.
- **Initial capital:** 10,000 USD.
- **Perp rules:** 5x leverage (20% initial margin), **cross** margin, flat
  maintenance margin rate 0.5%, taker fee 5 bps, slippage 2 bps, liquidation
  fee 5 bps. This makes one unified cross account for all perps.
- **Spot-leg proxy:** BTC/ETH spot are represented inside the same account as
  1x fully-collateralised longs with 10 bps taker fee, 2 bps slippage, and
  zero funding. They share the cross wallet, so the fully funded spot hedge
  counts as portfolio collateral. This is the model's interpretation of the
  legacy "fully collateralised" carry; see the collateral caveat below.
- **Stops:** disabled. The HF strategy uses time/hold exits, not price stops.
- **Engine:** `ContractBacktestEngine` with target weights enforced at the next
  open. Target weights are the old sleeve weights after linear 70/30 scaling:
  perps additionally net the carry short and event long into one signed
  position, and spot is a separate `@spot` leg.

The target-weight schedule is:

```text
perp_weight(t, symbol) = 0.70 * carry_perp_weight + 0.30 * event_ensemble_weight
spot_weight(t, BTC/ETH) = 0.70 * carry_spot_weight
```

The spot leg uses spot fees and zero funding; the perp legs use perp fees and
the historical funding rate. The event weights are the equal-weight average of
the selected top-8 configs' causal weight matrices within each test fold.

## Headline results

### Daily-marked, same OOS window (2022-04-16 -> 2026-10-16)

| Metric | Legacy `hf.backtest` | New contract engine | Change |
|---|---:|---:|---:|
| Sharpe (daily) | **2.61** | **1.86** | -0.75 |
| CAGR | **13.42%** | **9.34%** | -4.09 pp |
| Annual volatility | 4.87% | 4.86% | -0.01 pp |
| Maximum drawdown | **-2.86%** | **-3.92%** | -1.07 pp |
| Total return | **+76.40%** | **+49.52%** | -26.88 pp |

### Last two years (2024-10-16 -> 2026-10-16, daily-marked)

| Metric | Legacy `hf.backtest` | New contract engine |
|---|---:|---:|
| Sharpe | 2.85 | 2.23 |
| CAGR | 18.07% | 13.78% |
| Annual volatility | 5.88% | 5.87% |
| Maximum drawdown | -1.32% | -3.92% |
| Total return | +39.47% | +29.51% |

### 1h-marked comparison

| Window / metric | Legacy `hf.backtest` | New contract engine |
|---|---:|---:|
| OOS Sharpe (1h) | 2.31 | 1.64 |
| OOS CAGR (1h) | 13.39% | 9.30% |
| OOS max drawdown (1h) | -5.06% | -5.36% |
| Last-2y Sharpe (1h) | 3.03 | 2.36 |
| Last-2y max drawdown (1h) | -2.06% | -4.24% |

The legacy baseline was reproduced from the archive data: daily OOS Sharpe
2.6115, CAGR 13.4215%, volatility 4.8683%, max drawdown -2.8574%, total return
76.4023%, matching the published report. Replaying the reconstructed weights
and funding through the old weight engine gives Sharpe 2.6206 and total return
76.73%, which confirms that the weight mapping itself is faithful. The lower
contract-engine result is therefore an execution/cost effect, not a selection
or data difference.

## What drove the difference

The largest difference is that the old weight engine charges turnover only
when the target-weight vector changes. It implicitly assumes the portfolio is
continuously restored to target weights without drift-rebalancing cost. The
contract engine holds actual quantities, so price moves create small weight
drifts and it must trade to return to the target weights:

- **173,383** fills in the OOS window (2022-04-16 -> 2026-10-16).
- **$3.573m** of OOS notional turnover on **$14,462** average equity, about
  **55x equity per year**.
- OOS trading fees **$2,412.76**, slippage **$714.60**, funding **-$2,294.15**
  (a net funding rebate), liquidation fees **$0**.
- **Zero liquidations, zero rejected increases, zero insurance shortfall.**
- OOS average gross exposure **1.175x** (max **1.485x**); average perp gross
  leverage **0.592x**, average spot gross share **0.583x**.
- OOS average initial-margin utilization **70.2%** (max **76.8%**); full-run
  max **81.3%**. Margin is comfortably funded and is not the binding constraint.

So the new engine's main verdict is: the combined HF strategy survives realistic
contract accounting at 5x cross leverage, but its return falls materially once
actual drift-rebalancing turnover is paid. The drawdown also worsens. There
were no margin calls to blame for the difference.

If the intended implementation is to rebalance only on signal changes rather
than every hour to the exact target weight, that is a separate strategy
choice: a no-trade band or daily rebalance should be tested before quoting a
new net result. The figure above is the literal target-weight enforcement
through the new engine.

## Funding attribution check

The answer depends on whether "the strategy" means the whole 70/30 combination
or the carry sleeve alone.

### New contract-engine OOS (2022-04-16 -> 2026-10-16, USD)

The account starts this window at $12,187.87 and ends at $18,195.25, a net gain
of **$6,007.38**. The additive P&L attribution is:

| Source | OOS USD | Share of net gain |
|---|---:|---:|
| Price/basis PnL after slippage | +6,125.99 | 102.0% |
| Funding net income | +2,294.15 | **38.2%** |
| Trading fees | -2,412.76 | -40.2% |
| Liquidation fees | 0.00 | 0% |
| **Net gain** | **+6,007.38** | **100%** |

The price/basis figure is a residual: `net gain + trading fees - funding
income`. Slippage is already embedded in fill prices, so it is not subtracted
again here. Equivalently, `funding_cost=-$2,294.15` and
`funding_income / net_gain = 2294.15 / 6007.38 = 38.2%`.

As a counterfactual, rerunning the same contract engine with all funding rates
set to zero gives OOS total return **27.28%** and Sharpe **1.13**, versus
**49.52%** and **1.86** with funding. That is a 22.24 percentage-point drop in
total return. Funding is material but is not the majority of the combined
strategy's net profit.

### Legacy weight engine OOS

- Funding net income, in additive return units, is **0.16114** against combined
  net return sum **0.57298**, i.e. **28.1%** of combined returns by this
  attribution. Setting only funding to zero reduces total return from
  **76.40% to 50.16%** and Sharpe from **2.61 to 1.89**.
- The sleeve split is the more important number. The weighted carry sleeve
  contributes **28.8%** of the combined additive return and the weighted event
  sleeve **71.2%**. Most of the combined profit therefore comes from the event
  sleeve's price/mean-reversion returns, not funding.
- The carry sleeve itself is almost entirely funding: its OOS total return is
  **26.57%** with funding, **-0.21%** with funding set to zero, and its gross
  price PnL before funding is only about **-0.21%**. Its funding income is
  **0.2378** return units and its net return is **0.2357**.
- Funding is concentrated in the BTC/ETH short-perp carry legs. The event
  sleeve's long perps pay a small amount of funding (the event ensemble funding
  cost sums to about **0.0177** return units before the 30% sleeve scaling).

In short: the idea that "the carry earns its return from funding" is correct.
The combined 70/30 strategy, however, is not mainly a funding trade at the
portfolio level: under the old engine funding is about **28%** of profit, and
under the new contract engine it is about **38%** of profit; the majority is
the event sleeve's price return. The new-engine share is higher mainly because
actual drift-rebalancing costs reduce the denominator (net profit), not because
funding income itself became the dominant source.

### Collateral caveat

The primary run puts the fully funded long spot proxy in the same cross wallet
as the perp short and event longs. This is the "portfolio collateral" reading
of the legacy fully-collateralised carry. If the actual spot and futures
wallets are separate and isolated spot profits cannot support the perp leg,
the result is much worse:

`--spot-margin-mode isolated` on the same engine produced **2 forced
liquidations and $3,757.81 of insurance shortfall** in the full run; the perp
side was already gone before the OOS window, so its OOS numbers are not a
meaningful strategy result. This is a collateral-separation sensitivity, not
the default interpretation. The engine does not currently auto-withdraw
excess isolated collateral; a real desk could transfer collateral or use a
portfolio-margin account, which this wrapper does not model.

## Artifacts

Generated under `results/` (gitignored; full command output also in the
conversation log):

- `hf_contract_engine_rerun_metrics.json` — all legacy, replay, contract
  metrics and OOS activity.
- `hf_contract_engine_rerun_daily.csv` — daily legacy/carry/event/contract
  returns.
- `hf_contract_engine_rerun_equity.csv` — hourly contract-engine equity.
- `hf_contract_engine_rerun_oos_fills.csv` — every OOS fill with price,
  reference price, fee, slippage, realized PnL, margin mode, and reason.
- `hf_contract_engine_rerun_oos_rejections.csv`,
  `hf_contract_engine_rerun_oos_liquidations.csv` — empty for the primary run.
- `hf_contract_engine_rerun_target_weights.csv` — combined target weights.
- `hf_contract_engine_rerun_event_weights.csv` — reconstructed OOS event
  ensemble weights.
- `hf_contract_engine_rerun_funding_attribution.json` — the funding-share
  calculations above (legacy and contract-engine definitions).
- `hf_contract_engine_rerun_nofunding_*` — the zero-funding counterfactual
  run used for the attribution check.
- `hf_contract_engine_rerun_isolated_spot_*` — the collateral-separation
  sensitivity.

## Reproduce

```bash
# Fetch monthly Binance archives into data/historical (only when the normal
# API fetch is unavailable; skip if the HF caches already exist).
python scripts/fetch_hf_archives.py --start-month 2019-01 --end-month 2026-11

# Primary unified-cross interpretation.
python scripts/hf_contract_engine_rerun.py

# Zero-funding counterfactual used for the funding attribution check.
python scripts/hf_contract_engine_rerun.py \
  --funding-multiplier 0 \
  --prefix hf_contract_engine_rerun_nofunding

# Optional collateral-separation sensitivity.
python scripts/hf_contract_engine_rerun.py \
  --spot-margin-mode isolated \
  --prefix hf_contract_engine_rerun_isolated_spot
```

The rerun script uses the same caches and cache directory as
`scripts/hf_event_carry.py`. It does not replace or alter the old engine, so
`python scripts/hf_event_carry.py` remains the reproduction command for the
published HF report.
