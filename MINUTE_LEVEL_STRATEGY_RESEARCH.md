# Minute-Level Strategy Research: Is Momentum Suitable, and What to Build Instead

Status: research + design note. No minute-level strategy is promoted to default or live trading.

## 1. Executive summary

- **1m bar-based Momentum is not suitable with taker orders.** On 30 days of BTC 1m data the
  current fast-test Momentum profile lost **3.92% even with zero fees and zero slippage**, and
  **47.71% after 0.1% commission + 0.1% slippage**. The cost drag alone was 43.76% of starting
  capital. Momentum needs a trend that survives noise; at 1m the noise dominates.
- **Mean reversion has a better gross shape at 1m, but taker execution destroys it.** A generic
  1m mean-reversion test earned **+4.79% gross** but lost **95.64% net** over 826 round trips.
  Gross edge per round trip was roughly **0.006%** while round-trip cost was roughly **0.19%**.
- **The binding constraint is execution and fees, not signal direction.** At retail spot fee
  tiers, a strategy that trades every few minutes cannot pay 0.1% per side. Scalping only makes
  sense with maker fills/rebates, low latency, and an order-book-aware simulator.
- **Recommended direction:** do not replace the validated 1h Momentum. If you want minute-level
  activity, build a **maker-first, order-book-aware mean-reversion scalper** as a separate
  research track, or use 1m only for execution timing of a 5m/15m signal. Start with data
  collection and an event-driven simulator, not with live orders.

## 2. Evidence from this repository

The following experiments used 30 days of BTC 1m data (42,720 bars, 98.9% complete), 10,000
USDT starting capital, 95% position size, 5-bar minimum holding, 1% stop, and no account-level
breaker/cooldown. `momentum` used the fast-test profile (ROC 16, threshold 0.3%, 120-bar trend
and volatility windows). Other strategies used their generic defaults; they are illustrative,
not tuned.

| Strategy | Costs | Return | Sharpe | Round trips | Cost drag |
|---|---|---:|---:|---:|---:|
| Momentum | none | **-3.92%** | -2.78 | 322 | 0% |
| Momentum | 0.1% + 0.1% | **-47.71%** | -4.42 | 322 | 43.76% |
| Mean reversion | none | **+4.79%** | 2.65 | 826 | 0% |
| Mean reversion | 0.1% + 0.1% | **-95.64%** | -1.95 | 835 | 95.01% |
| RSI | none | -18.86% | -2.40 | 610 | 0% |
| Bollinger | none | -22.49% | -1.82 | 546 | 0% |

Interpretation:

1. **Momentum has no gross edge at 1m.** Even before costs it is negative. Costs merely make it
   catastrophic.
2. **Mean reversion may have a small gross edge at 1m**, but it trades too often. The average
   gross gain per round trip (~0.006% of equity) is far below the ~0.19% round-trip cost at 95%
   sizing.
3. **Timeframe matters more than parameter tweaking.** Generic mean reversion was positive gross
   at 1m but negative at 15m/30m in this short sample; 1h mean reversion was positive gross but
   still lost after costs. A 30-day sample is not enough to rank timeframes, but it shows that
   cost per trade, not signal frequency, is the first-order constraint.

At 20 bps per round trip on spot, even 288 round trips per day generates costs that overwhelm
statistical edge by orders of magnitude; this is consistent with the published diagnosis in
[Frontiers (2026)](https://www.frontiersin.org/journals/blockchain/articles/10.3389/fbloc.2026.1811716/pdf).

## 3. What the literature says

Albers, Cucuringu, Howison, and Shestopaloff (2025) ran a large live maker-order experiment on
Binance's BTC perpetual and summarize the core trade-off:

- Maker orders get better prices and lower fees/rebates, but face **fill uncertainty** and
  **adverse selection**: fills are correlated with subsequent short-term moves against the
  maker.
- Taker orders fill with certainty, but must overcome the **taker fee**; simple imbalance
  strategies can predict direction yet still not cover the fee.
- "Natural" strategies (naive market making or trading in the direction of book imbalance) are
  not automatically profitable. The paper finds value only in specific **reversal** conditions
  with carefully engineered order-flow features.
- Queue position is central: a high fill probability often means a bad queue position or a
  toxic fill.

Source: [To Make, or to Take, That Is the Question (arXiv 2502.18625)](https://ar5iv.labs.arxiv.org/html/2502.18625v1).

Practical fee references:

- [Binance spot fee schedule](https://www.binance.com/en/fee/schedule)
- [OKX spot fee FAQ](https://www.okx.com/en-gb/help/what-are-the-new-trading-fees-for-eea-users)

At base tiers, spot fees are commonly around 0.1% per side before discounts; maker/taker
rebates require volume tiers or promotions. **Verify your own tier before designing any
minute-level strategy**; the conclusion changes completely at 0-2 bps.

## 4. Strategy suitability at minute frequency

| Family | 1m fit | Why | Main risk |
|---|---|---|---|
| Bar-based Momentum (taker) | **Poor** | Noise dominates; ROC thresholds cause whipsaw; taker cost per trade exceeds edge | Fees, false breakouts |
| Bar-based mean reversion (taker) | **Marginal gross, poor net** | Short-horizon reversal exists, but trade count is too high | Fees, adverse selection |
| Maker-first mean reversion / scalping | **Best conceptual fit** | Earn spread/maker fee; hold inventory briefly | Fill uncertainty, adverse selection, queue |
| Market making (two-sided) | **Good only with infrastructure** | Earn spread and rebates; inventory management | Latency, toxic flow, inventory |
| 5m/15m mean reversion, 1m execution | **Good compromise** | Fewer trades, larger per-trade edge; 1m used to time entries | Still fee-sensitive |
| 1h Momentum, 1m execution timing | **Good for current stack** | Keep validated edge; use 1m only to improve fills | Execution complexity |

### Is momentum suitable?

- **1m Momentum: no.** Gross negative in our sample; the strategy's edge comes from riding
  multi-hour trends with a regime filter, not from minute noise.
- **5m/15m Momentum: possible but not proven.** It can work with a trend filter and wider
  thresholds, but the trade count/cost ratio must be measured. Our 5m/15m generic momentum tests
  produced too few trades and negative gross returns in the short sample.
- **1h/4h Momentum: yes, that is the validated use case.** 1m should only be an execution layer.

### Is scalping suitable?

Conceptually yes for BTC/ETH/SOL because liquidity is deep and spreads are often one tick.
Practically, **retail taker scalping is structurally negative EV** at 0.1% per side. Maker
scalping can work only if:

- your effective maker fee is near zero or a rebate;
- you have L2/queue data and a realistic fill model;
- latency and cancel/replace are fast enough;
- inventory and adverse selection are controlled;
- you measure net PnL after fees, not gross.

## 5. Recommended design: maker-first range scalper

### 5.1 Scope

- Venue: Binance Spot or OKX Spot first, for parity with the current live layer.
- Instrument: BTC/USDT and ETH/USDT, one symbol per process.
- Direction: long-only spot MVP (buy dips, sell rebounds). A true two-sided scalper needs
  perpetual futures and shorting; that is a separate engine project.
- Horizon: 1m bars for context, order book for entry/exit; holding seconds to minutes.
- Default: paper/testnet only; live requires a separate promotion review.

### 5.2 Data and features

- 1m klines for regime/volatility.
- WebSocket `bookTicker` and `depth` for top-N book; `aggTrade` for trade flow.
- Features:
  - microprice = `(bid*ask_size + ask*bid_size) / (bid_size + ask_size)`;
  - order-book imbalance = `(bid_size - ask_size) / (bid_size + ask_size)`;
  - order-flow imbalance from signed taker volume;
  - short VWAP/EMA deviation and z-score over 15-60 minutes;
  - spread in bps, top-of-book depth, recent volatility;
  - queue position / liquidity ahead for the intended limit price.

### 5.3 Signal (MVP)

Long-only dip-buy scalper:

1. Regime: price above a slow filter (e.g., 4h EMA) or range filter; avoid strong downtrends.
2. Entry: 15m z-score of microprice vs VWAP < -1.5, imbalance turning positive (reversal, not
   continuation), spread <= 1 tick, depth above a minimum.
3. Order: post-only limit at best bid or one tick inside; cancel after 10-30 seconds if unfilled.
4. Exit: take-profit at mean/VWAP, +0.15% to +0.30%, or a 2-5 minute timeout; hard stop -0.3%
   to -0.5%; flatten on stale data or kill switch.
5. One position at a time; cap inventory at a small fraction of equity; no averaging down.

The exact thresholds must be calibrated from data; the numbers above are starting points, not
validated parameters. The edge condition is:

```text
expected move after fill > maker fee paid + spread crossed + adverse-selection buffer
```

If the expected move is not at least 2-3x the round-trip cost, do not trade.

### 5.4 Execution

- Maker-first: post-only limit orders; never cross the spread unless the signal is exceptional
  and the edge covers the taker fee.
- Cancel/replace on book movement; do not chase.
- Track fill probability and post-fill drift; a high fill rate with negative post-fill drift is
  toxic flow.
- Partial fills are normal; inventory and exit logic must handle them.
- Use client order IDs and reconcile on restart, as in the current live layer.

### 5.5 Risk

- Max position: small fixed notional (e.g., 10-25% of equity for a test).
- Per-trade stop: 0.3-0.5%; time stop: 2-5 minutes.
- Daily loss limit: 1-2%; max drawdown: 5-10%.
- Max trades per hour; cooldown after consecutive losses.
- Stale book/feed detection; kill switch; halt on reconciliation mismatch.
- Fee-aware circuit breaker: if realized cost per round trip exceeds the model, stop.

### 5.6 Backtest requirements

The current bar-based backtester cannot model maker fills, queue position, or adverse selection.
A new event-driven simulator is required:

- L2 snapshots or `bookTicker` + `aggTrade` replay;
- conservative queue model: only fill if the book trades through your price and your queue
  position reaches zero;
- latency and cancel/replace delays;
- maker/taker fees by tier, including rebates;
- partial fills and inventory;
- metrics: net PnL, fill rate, post-fill drift, adverse-selection cost, inventory, turnover,
  Sharpe after fees.

Without this simulator, a scalping backtest will be optimistic and meaningless.

## 6. What to do with the current Momentum system

1. **Keep 1h Momentum as the validated strategy.** Do not lower it to 1m.
2. **Use 1m only for execution**: if a 1h signal fires, use 1m/order-book data to enter with a
   maker order or to avoid a bad spread. This is an execution improvement, not a new alpha.
3. **Do not run the 1m fast-test profile in live.** It is a plumbing test; our 30-day backtest
   lost 47.71% after costs.
4. **Before any minute-level live test**, collect 2-4 weeks of L2/bookTicker/aggTrade data and
   build the event-driven simulator. Paper trading on bar data is not enough for a scalper.

## 7. Phased plan

### Phase 0 — Measurement (1 week)

- Record `bookTicker`, `depth`, `aggTrade` for BTC/ETH from Binance/OKX.
- Measure spread distribution, top-of-book depth, trade arrival, one-tick reversion, and your
  actual fee tier.
- Compute the minimum expected move needed to break even at maker and taker fees.

### Phase 1 — Simulator (1-2 weeks)

- Build the L2 replay + queue/fill simulator.
- Validate against a small live maker-order experiment (like the paper's design): submit
  minimum-size post-only orders agnostic to signal, measure fill rate and post-fill drift.

### Phase 2 — Strategy prototype (2-4 weeks)

- Implement the long-only dip scalper with maker-first execution.
- Evaluate on 30-90 days across BTC/ETH; require positive net PnL after fees, fill rate,
  controlled inventory, and walk-forward stability.
- Compare against a 5m/15m mean-reversion variant with 1m execution.

### Phase 3 — Paper/testnet (2-4 weeks)

- Run on testnet with zero or realistic fees? Testnet fees are zero, so also run a fee-adjusted
  paper simulation.
- Verify order lifecycle, partial fills, cancels, restart recovery, and risk halts.

### Phase 4 — Live, small (weeks)

- Start with the minimum notional, monitor fill quality and adverse selection manually.
- Scale only if net PnL after fees remains positive for at least a month.

## 8. Decision

**Do not use 1m Momentum as a production strategy.** The current 1m backtest is a useful
plumbing test, not an alpha source. If you want minute-level trading, the research direction
should be a **maker-first, order-book-aware mean-reversion scalper**, with a new event-driven
simulator. If you want to stay with the current infrastructure and taker orders, the realistic
choice is **5m/15m mean reversion or 1h Momentum with 1m execution timing**, not 1m signal
generation.

## References

- Albers, Cucuringu, Howison, Shestopaloff. *To Make, or to Take, That Is the Question: Impact
  of LOB Mechanics on Natural Trading Strategies.* arXiv:2502.18625, 2025.
  https://ar5iv.labs.arxiv.org/html/2502.18625v1
- Frontiers in Blockchain (2026), cost/turnover analysis of high-frequency crypto strategies.
  https://www.frontiersin.org/journals/blockchain/articles/10.3389/fbloc.2026.1811716/pdf
- Binance spot fee schedule: https://www.binance.com/en/fee/schedule
- OKX spot fee FAQ: https://www.okx.com/en-gb/help/what-are-the-new-trading-fees-for-eea-users
