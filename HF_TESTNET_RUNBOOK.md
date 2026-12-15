# HF Combined Strategy — Binance Testnet Runbook

This runbook describes how to run the **70% BTC+ETH delta-neutral carry + 30% VWAP-dip event
ensemble** on Binance testnet. The strategy design and backtest evidence are in
`HF_STRATEGY_RESEARCH.md`; the interactive report is `results/hf_strategy_report.html`.

The runner is research-grade testnet plumbing, **not** a live-ready execution system. Read the
limitations at the end before pointing it at real money.

## 1. What gets traded, and where

| Sleeve | Instrument | Venue | Testnet account |
|---|---|---|---|
| Carry (70%) | Long BTC/ETH spot + short equal BTC/ETH USDⓈ-M perp | Binance Spot + Binance USDⓈ-M Futures | **Two separate testnet wallets** |
| Event (30%) | Long-only BTC/ETH/SOL/... perps, up to 8 walk-forward configs | Binance USDⓈ-M Futures | Same futures testnet wallet |

Binance **Spot Testnet** (`testnet.binance.vision`) and **USDⓈ-M Futures Testnet**
(`testnet.binancefuture.com`) are different accounts with different API keys and balances.
They cannot be funded from each other by the bot. The runner reads both accounts, computes a
combined equity, and sizes positions from that combined equity.

Key mechanics:

- **Carry**: one base-quantity long spot and one base-quantity short perp per symbol, so the
  futures account is short BTC/ETH while the spot account holds the hedge. Carry is entered on
  the first cycle and resized monthly (or when total equity moves more than `carry_rebalance_band`).
- **Event**: at the close of each 1h bar, the runner selects the top-8 configs from the last
  validation window, detects VWAP-dip crossings, and holds each triggered symbol for its config's
  hold period (4/12/24h). Each config is a 1/8 sub-sleeve; active symbols share that sub-sleeve
  equally, capped at 25% or 50%. Event base quantities are frozen while the active set is
  unchanged; they are recomputed only when an entry expires, a new event fires, the selected
  configs change, or a margin cap forces a trim.
- **Netting**: carry short and event long live in the same one-way futures account. The runner
  computes a net target per symbol each bar (e.g. BTC event long partly offsets the BTC carry
  short), then trades the delta. The two sleeves remain separate in state and sizing.
- **Testnet data**: event selection and signals use Binance testnet futures 1h klines (testnet
  history starts around 2024-12-14; 730 days are cached under `data/live/hf_klines/`). Spot
  prices come from the Spot Testnet ticker.

## 2. Prerequisites and API keys

You need two testnet API keys. **Never paste keys into chat, config files, or logs.**

1. **Binance Spot Testnet** — https://testnet.binance.vision/
   - Log in with GitHub, create an API key, and fund the spot testnet wallet with USDT.
   - The runner uses `BINANCE_SPOT_API_KEY` / `BINANCE_SPOT_API_SECRET`; if those are absent it
     falls back to the existing `BINANCE_API_KEY` / `BINANCE_API_SECRET`.
2. **Binance USDⓈ-M Futures Testnet** — https://testnet.binancefuture.com/
   - Register/login, create an API key with futures trading enabled, and ensure the futures
     wallet has testnet USDT. This is a **separate account** from the Spot Testnet.
   - The runner reads `BINANCE_FUTURES_API_KEY` / `BINANCE_FUTURES_API_SECRET`.
   - Set the account to **One-way Mode** (the runner rejects `hedge` mode). The runner sets
     leverage to `5x` for every traded symbol before the first cycle; cross margin is assumed.

Export the keys in the shell that runs the bot:

```bash
export BINANCE_SPOT_API_KEY="..."
export BINANCE_SPOT_API_SECRET="..."
export BINANCE_FUTURES_API_KEY="..."
export BINANCE_FUTURES_API_SECRET="..."
```

Optional endpoint overrides for debugging: `BINANCE_SPOT_TESTNET_BASE`,
`BINANCE_FUTURES_TESTNET_BASE`, `BINANCE_SPOT_BASE`, `BINANCE_FUTURES_BASE`.

Alternatively, put the four keys in a gitignored `.env` file (the CLI loads `.env`
automatically; see `.env.example`) instead of exporting them in each shell. Never commit
`.env` or paste keys into chat/logs.

## 3. Fund the two testnet accounts

The runner self-sizes from what is actually in the accounts; there is no `initial_capital`
setting. For the default 70/30 allocation with `carry_gross=1.6667`:

- desired carry spot leg = `0.70 × total_equity × 1.6667 / 2` ≈ **58.3% of total equity**;
- desired carry short perp leg = the same notional ≈ 58.3% of total equity;
- desired event budget = `0.30 × total_equity` of long perp notional.

At the 20% margin assumption (`margin_fraction: 0.20`, `max_margin_usage: 0.75`), the futures
account needs roughly `0.20 × (carry short + event notional) + buffer`:

| Total equity example | Spot account USDT | Futures account USDT | Notes |
|---:|---:|---:|---|
| 10,000 | ~5,800 | ~4,200 | Clean starting point; carry ~5,833 notional per leg, event budget ~3,000 |
| 20,000 | ~11,700 | ~8,300 | Scales linearly |

What happens if the split is different:

- Spot equity caps the carry spot leg; if the spot account cannot fund the desired carry spot
  leg, carry is scaled down.
- Futures margin caps both the carry short and the event budget. **Carry has priority**: it is
  sized first from `max_margin_usage`, and the event budget is sized from the remaining margin
  room. If futures equity is too low even for the desired carry leg, carry is scaled too.
- Carry uses the same base quantity on both legs (rounded to the coarser of the spot and futures
  step sizes), and a carry symbol is only traded when **both** legs clear their minimum
  quantity and notional filters. This prevents an unhedged spot leg when the perp leg is below
  the exchange minimum.
- **Best practice**: start with spot testnet mostly in USDT and futures testnet mostly in USDT,
  with no pre-existing BTC/ETH or futures positions. Pre-existing spot BTC/ETH is included in
  carry and may be rebalanced; pre-existing futures positions are reconciled toward the target
  or flattened first.
- Minimum notionals on Binance Futures testnet are 50 USDT for BTCUSDT, 20 for ETHUSDT and 5
  for most alts. With small accounts, carry symbols or event orders can be skipped; `--check`
  shows the target sizing and notes, and cycle journal records `futures_skips`/`spot_skips`
  counts. A total equity of at least ~5,000–10,000 USDT is recommended for meaningful testnet
  behavior.

### If the spot wallet is much larger than the futures wallet

Spot and futures testnet wallets cannot be funded from each other, and futures testnet may have
no visible faucet. Instead of adding funds, cap how much of the spot wallet is counted as
strategy capital with `spot_equity_cap`:

```yaml
spot_equity_cap: 16000   # only 16,000 of spot equity counts; the rest stays idle
```

For the default 70/30 allocation (`carry_gross=1.6667`, `margin_fraction=0.20`,
`max_margin_usage=0.75`), full sizing fits when:

```text
strategy equity E = spot_equity_cap + futures_equity
futures margin    = 0.20 × (0.70×1.6667/2 + 0.30) × E ≈ 0.1767 × E  ≤ 0.75 × futures_equity
=> spot_equity_cap ≈ 3.25 × futures_equity
```

Examples:

| Futures USDT | Suggested `spot_equity_cap` | Strategy equity | Carry leg (each) | Event budget |
|---:|---:|---:|---:|---:|
| 5,000 | 16,000 | 21,000 | 12,250 | 6,300 |
| 10,000 | 32,500 | 42,500 | 24,800 | 12,750 |
| 15,000 | 48,750 | 63,750 | 37,200 | 19,125 |

The idle spot balance (e.g. 43,448 USDT when spot is 59,448 and the cap is 16,000) is **not**
counted in strategy equity, PnL, drawdown or margin checks and is not traded. `--check` and
`--account` print `managed` vs `idle` spot equity and the resulting strategy equity separately
from the account total. If `spot_equity_cap` is below the current spot BTC/ETH value, the bot
may sell base assets to fit the cap; choose a cap above the base value you want to keep.

On Binance Demo Trading the "Margin Balance" figure may also include USDC/BTC assets. This
runner uses **USDT margin only** (one-way USDⓈ-M); USDC/BTC in the futures wallet are not
counted as USDT margin unless you convert them to USDT or enable multi-asset mode (not assumed
here). If you convert USDC to USDT, raise `spot_equity_cap` using the 3.25× rule above.

Before the first trade, run the read-only check; it prints the required vs available capital
and whether carry/event will be scaled:

```bash
python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --check
```

## 4. Configure and run

```bash
cp config/hf_testnet.example.yaml config/hf_testnet.yaml
# Edit config/hf_testnet.yaml if you want a different allocation, leverage, risk limit, etc.
```

The example defaults are the research default: 70/30, carry gross 1.6667, `top_k=8`,
`trend_filter=ema2400`, leverage 5x, margin fraction 0.20, max margin usage 0.75.

### Read-only check (no orders, no state writes)

```bash
python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --check
```

The check prints:

- spot/futures balances, equity, margin and positions;
- selected event configs and validation Sharpes, current trend-filter state, active entries and
  events triggered on the latest closed bar;
- target carry/event sizing, target vs current positions, and any scaling warnings.

The first run downloads ~24 months of 1h testnet klines for 20 symbols into
`data/live/hf_klines/` and caches them; later runs are incremental. This first fetch can take a
minute or two.

### One cycle

```bash
python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --once
```

The first `--once` will:

1. select the event top-8 configs (unless a fresh selection is already in state);
2. open the carry spot buys and perp shorts;
3. enter any events triggered on the latest closed 1h bar;
4. write `data/live/state_hf_testnet.json` and append events to `logs/hf_testnet.jsonl`.

### Continuous run

```bash
python scripts/run_hf_testnet.py --config config/hf_testnet.yaml
```

The loop polls every 30 seconds. Trading only happens when a new 1h bar is available (plus the
first cycle). Keep it attached to a terminal or manage it with `tmux`/`nohup`.

### Account and fill view

```bash
python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --account
```

Shows spot balances, futures equity/margin/positions, funding rate info, open orders, recent
futures and spot fills, and state summary.

### Read-only web dashboard

For continuous observation, run the local web dashboard alongside the bot (it is read-only,
does not take the single-instance lock, does not write state/journal, and never exposes API keys
to the browser):

```bash
python scripts/run_hf_dashboard.py --config config/hf_testnet.yaml --port 8765
# open http://127.0.0.1:8765/
```

The page auto-refreshes every 5 seconds and shows:

- KPI cards: strategy equity, day PnL, futures equity/available, unrealized PnL, margin usage,
  event budget, carry notional, drawdown from peak;
- Spot and Futures account cards (managed vs idle spot equity, funding rates and next-funding
  countdown, open orders);
- positions and delta table (spot qty/value, futures qty, entry, mark, uPnL, notional,
  leverage, liquidation price, net delta, carry/event targets);
- runner/regime state (RUNNING/OFFLINE/HALTED/KILL, last cycle, next 1h bar close countdown,
  BTC EMA regime ON/OFF, selection timestamp);
- strategy state (carry/event target quantities, event budget/margin capacity, last cycle notes);
- Top-8 event configs with validation Sharpe and active counts, active event entries;
- strategy equity curve from completed bars (it starts accumulating after the next 1h close);
- order history tabs: strategy journal orders (`logs/hf_testnet.jsonl`, with client order IDs
  and errors), Futures fills, Spot fills; search filter by symbol/side/order ID;
- recent journal events (selection, carry plans, event entries, order errors, halts, flattens).
- a **spreads & fees** card: current BTC/ETH futures + spot bid/ask, spread in bps, top-of-book
  notional, perp-spot basis, testnet maker/taker fees, observed fill fees, and current spread
  distribution across the 20 event symbols;
- a **glossary** card explaining strategy equity vs account total, Futures equity, carry short
  notional, target notional/initial margin, event budget, net delta, and order vs fill rows.

Runtime options: `--host` (default `127.0.0.1`), `--port` (default `8765`),
`--cache-seconds` (default 3), `--fills-cache-seconds` (default 15), `--no-fills` (skip exchange
fill queries for faster refresh). Interface flags: `--config`, `--mode`, `--verbose`.

Notes:

- Keep the bind address on localhost; the dashboard has no authentication. Binding `0.0.0.0`
  prints a warning and exposes account data to the network.
- It reads the same `state` and `journal` files as the runner and queries the testnet account
  read-only. It can run while the continuous runner is active; `--check`/`--account` and the
  dashboard can all be used concurrently.
- The first snapshot can take 5–15 seconds because it queries fills for all 20 symbols; later
  refreshes use a short cache (`--cache-seconds` / `--fills-cache-seconds`). The first equity
  chart point appears after the first completed cycle; subsequent points are added on each new
  1h bar.
- If you close the terminal that started the dashboard, the page stops updating; restart the
  command or run it in `tmux`/`nohup`. The DSH Web GUI and this dashboard are separate pages.
- The order table's "策略订单" tab comes from the bot journal; "Futures 成交"/"Spot 成交" show
  exchange fills (including older testnet fills). Missing futures average prices are backfilled
  from order lookup for the journal table.

### Testnet spread and fee observations (2026-12-15)

The testnet venue does have both **spread** and **fees**, and they are not uniform:

- **Spot Testnet**: account `commissionRates` are all **0** (maker/taker 0); observed spot fills
  had zero commission. Spread is tiny (BTC/ETH ~0.01 USDT tick; ~0–0.1 bps) with decent depth.
- **Futures Testnet**: maker **0.02%**, taker **0.04%** (from `/fapi/v1/commissionRate`); this
  bot uses market orders, so it pays taker 0.04% per side. The actual carry entry paid
  **4.90 USDT** on ~12,250 USDT of short notional, exactly 4 bps per side.
- **Spread is implicit** (it shows up in fill price, not a separate bill). Current top-of-book
  futures spreads are volatile and depth is uneven: BTC futures ~3.5–12 bps (sometimes ask side
  very thin), ETH futures ~0.8–7.5 bps (sometimes bid side very thin). The 0.1345 BTC short
  filled in 3 fills and the 4.392 ETH short in 4 fills; market SELL hits the bid side, so thin
  bid depth can add impact. The dashboard's "点差与费用" card shows the current snapshot.
- **Event universe**: the 20 alts on testnet are much wider; observed median spread was roughly
  **5.7–8.9 bps** with worst names around **26–36 bps**, and some top-of-book sizes are only a
  few dollars. The research backtest assumes 7 bps/side total (5 bps fee + 2 bps slippage);
  testnet alt execution can be worse than that, while the carry leg (spot 0 fee + futures taker
  4 bps + BTC/ETH spread) is cheaper than the research assumptions. Testnet liquidity is not
  production liquidity; do not extrapolate testnet PnL or costs directly.
- **Funding** is separate from spread/fee: BTC/ETH funding is currently small and can be
  positive or negative; the futures card shows the last rate and next settlement countdown.

### PnL and spot-allocation accounting

The spot sleeve is partitioned with a **fixed idle USDT reserve** and a **floating managed
spot** sleeve:

- At first carry setup, the manager records `spot_idle_usdt` (idle USDT outside the strategy) and
  `spot_managed_capital` (initial managed spot equity, e.g. 16,000 from `spot_equity_cap`).
- `managed spot equity = spot equity - spot_idle_usdt`. It floats with BTC/ETH prices, so the
  spot hedge leg's mark-to-market PnL enters strategy PnL.
- `strategy equity = managed spot equity + futures equity`.
- `account equity = full spot equity (including idle USDT) + futures equity`.

Do **not** read the futures account's `unrealized PnL` as strategy PnL. For carry, it is only the
short perpetual leg: when BTC/ETH fall, futures uPnL is positive while the spot long leg loses a
similar amount (shown as negative `Spot 浮盈` / lower managed spot equity). Event longs are also
in futures uPnL. The economically meaningful number is the change in strategy equity / 当日 PnL.

Migration and restart:

- State written before this tracking existed (`spot_idle_usdt` missing) is migrated on the first
  snapshot by reading the first journal `cycle` (`idle_spot_usdt = spot_equity -
  managed_spot_equity`), and the peak is rebuilt from corrected cycle history. The dashboard does
  this read-only in memory; the continuous runner persists the new fields on its next cycle.
- **Restart the continuous runner after pulling this change** so its risk checks, peak/drawdown
  and new cycle records use the corrected accounting. Restart is safe: carry is not due for
  monthly/band rebalance and the event regime is off, so no orders are expected. State is
  preserved (no `--reset-state`).
- Legacy cycle records are reconciled for the equity curve using the fixed idle reserve; the
  earlier futures-only "bump" disappears. New cycles carry their own `spot_idle_usdt`.

## 5. State, journal, and resets

- State: `data/live/state_hf_testnet.json` — last processed bar, selected configs, active event
  entries and held event quantities, carry target quantities, risk anchors, halt flag and
  `needs_flatten` retry flag.
- Journal: `logs/hf_testnet.jsonl` — orders, lookup/order errors, selection, event entries,
  cycle summaries (including skip counts), carry plans, spot-allocation records, flatten and
  halt records.
- Kline cache: `data/live/hf_klines/futures_<SYMBOL>_1h.csv`.
- Selection refresh: every `selection_refresh_days` (default 30) or with `--refresh-selection`.
  When the selected config set changes, active event entries reset and the event book is
  re-targeted; carry is unaffected.
- **Single-instance lock**: trading commands (`--once`, continuous run, `--flatten-testnet`)
  take an exclusive lock at `<state_path>.lock`. A second runner on the same state exits
  immediately instead of placing duplicate orders. `--check` and `--account` are read-only and
  do not take the lock.

### Flatten and reset

```bash
# Close all futures positions and sell spot BTC/ETH; keep state for inspection
python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --flatten-testnet

# Flatten, then archive state to state_hf_testnet.json.bak after a clean flatten
python scripts/run_hf_testnet.py --config config/hf_testnet.yaml --flatten-testnet --reset-state
```

Stop the continuous runner before flattening (it takes the same single-instance lock).
`--flatten-testnet` is only allowed in testnet mode. Flatten uses attempt-unique client order
IDs, bypasses the client-order lookup, and **verifies flatness** against a fresh account
snapshot. `--reset-state` archives the state file **only when the account is verified flat**;
otherwise it exits non-zero and keeps the state so the next attempt has full context. If a
position is below the exchange minimum notional or quantity it may remain as dust; inspect the
printed remaining balances/positions and retry.

### Kill switch

```bash
touch data/live/KILL
```

The next cycle flattens all futures positions and sells spot BTC/ETH, then sets `halted` and
stops trading. Remove `data/live/KILL` and run flatten/reset before restarting. The same
flatten-and-halt behavior applies on `daily_loss_pct`, `max_drawdown_pct`, margin-ratio
breaches, critical order errors and order-lookup failures. If a flatten attempt fails or leaves
positions open, the runner stays halted with `needs_flatten` and retries the flatten on each
cycle (even while `halted`); it does not place new risk.

## 6. What to watch on testnet

- **Carry**: after the first cycle, expect a long spot position in BTC/ETH and an equal short
  perp position. Check that the futures margin ratio is comfortably below the halt threshold
  and that the spot account USDT covers the spot leg.
- **Funding**: carry PnL comes from funding and basis; the account view prints `lastFundingRate`
  and `nextFundingTime` for BTC/ETH. Testnet funding may differ from production.
- **Event entries**: in the historical backtest the ensemble averaged ~2.9 entries/day (89/month)
  across the 20 symbols. Testnet selection/signals will differ; some days may have none. Wait
  for several 1h bars and inspect journal `event_entries` and `order` records.
- **Regime filter**: the default event sleeve only enters when BTC closes above its 100-day EMA
  (`trend_filter: ema2400`). On 2026-12-14 testnet BTC was below that EMA, so a default run
  will open carry only and may show no event entries for an extended period. `--check` prints
  `BTC trend filter ... ok=False` and a warning in this state. This is the intended research
  behavior, not a bug.
- **Plumbing test of the event leg**: to exercise event orders while the regime filter is off,
  run a separate test with `--trend-filter none --refresh-selection` (or set `trend_filter: none`
  in a copy of the config). This is **only** for testing the event execution path: without the
  BTC EMA filter, event PnL in bear regimes is much worse (see `HF_STRATEGY_RESEARCH.md`), so
  do not treat that run as strategy performance. Use a fresh state/journal path or flatten/reset
  between the two modes; changing the filter automatically recomputes the top-8 selection.
- **Netting**: on BTC/ETH an event long can partly offset the carry short; the net position is
  what the futures account shows. The state keeps `carry_qty` and `event_entries` separate.
- **Order hygiene**: entries use market orders and deterministic client order IDs based on the
  bar timestamp. The runner persists event entries, held event quantities and carry sizing
  **before** placing orders. If the process crashes after an order and before the final state
  save, a same-bar retry reuses the existing client order ID and does not duplicate the fill; if
  it crashes before an order is sent, the entry is already persisted. Order-lookup failures are
  treated fail-closed: the runner does not place an order when it cannot verify whether a
  client order already exists.
- **Data/selection outages**: if testnet klines are stale/unavailable or event selection fails,
  the event sleeve pauses (existing event positions are preserved, no new event risk) and the
  carry sleeve continues using its existing sizing (or opens initially). The cycle returns
  `data_error:*`/`stale:*`/`selection_error:*` and retries; when data returns, missed 1h bars
  (up to 48 hours back) are replayed for event entries. `--once` exits non-zero for these
  statuses so scripts can detect them.
- **Skips**: orders below `min_order_notional` or exchange minimum notional are counted in the
  cycle journal (`futures_skips`/`spot_skips`) and retried next bar if the target remains.
  Individual skip details are not all journaled; use the counts and `--check` plan notes.

## 7. Design differences from the research backtest

The backtest is the reference for the strategy logic, but the testnet runner necessarily differs:

1. **Selection data**: the live runner recomputes the top-8 on Binance testnet futures klines
   (last 6 months validation, 12 months prior train/warmup) rather than the production dataset
   used in `results/hf_event_carry_*`. Selected configs may differ.
2. **Selection costs**: validation Sharpe uses the same 7 bps/side cost assumption, but
   funding is not included in the selection return calculation. Live funding is settled by the
   exchange and reflected in account equity.
3. **Sizing**: the research assumes fixed weights on a single equity pool. The runner sizes from
   the actual spot and futures testnet wallets, caps spot by spot equity and futures by margin
   usage, and may scale carry/event down. `spot_equity_cap` optionally limits how much spot
   equity is counted as strategy capital so a large spot wallet does not over-size against a
   small futures wallet; the rest stays idle and outside risk/PnL. It uses base-quantity
   delta-neutral carry (long Q spot,
   short Q perp) and rebalances monthly, whereas the backtest uses fixed weights. Carry has
   priority over event margin, and a carry symbol is skipped unless both legs clear exchange
   minimums.
4. **Event holding**: event base quantities are fixed while the active set is unchanged and are
   recomputed when a new event fires, an entry expires, the top-8 selection changes, or margin
   capacity forces a trim. The research backtest uses target weights each bar and does not
   charge price-drift rebalancing turnover, so live event turnover can differ slightly.
5. **Netting**: carry short and event long share one one-way futures position per symbol. The
   backtest adds sleeve returns linearly; netting changes margin/PnL mechanics slightly, not
   the target exposures.
6. **Execution**: market orders at the next poll after the 1h close (the first cycle can enter an
   event slightly after the bar close). The backtest fills at the bar close with 7 bps/side.
7. **Resilience**: the runner persists entries before orders, replays missed bars for event
   entries, and pauses the event sleeve (preserving positions) during data/selection failures
   while carry continues. It also uses a single-instance lock and fail-closed order lookup.
8. **Testnet market quality**: prices, fills, funding and min notionals on testnet are not
   production. Do not infer live PnL from testnet results.

## 8. Limitations and warnings

- **Not live-ready.** This is a testnet integration for validating architecture, execution,
  reconciliation and monitoring. Production execution needs at minimum a review of margin,
  liquidation, funding, exchange outages, order rejections, latency/maker fills, and capacity.
- **Carry risk is real**: basis spikes, funding regime changes, exchange/custody risk, margin
  calls and liquidation are not fully modelled. The 5x leverage setting is part of the testnet
  setup, not a recommendation for size.
- **Event sleeve is crash-rebound**: long-only, time-concentrated (the top 10 event days drove
  ~54% of event PnL in the backtest). It can lose several percent on a single bad day. The
  event budget is capped and margin checks are enforced, but a gap through stops is possible
  (the strategy has no per-event stop; it holds to expiry).
- **Universe/selection risk**: fixed 20 symbols, no dynamic delisting handling. Testnet history
  is shorter than the research sample (starts ~2024-12-14). 2025–2026 research data was an
  extended environment; treat testnet results as plumbing evidence only.
- **No OKX perp support**; Binance only. One-way mode only. Cross margin assumed.
- **Spot and futures testnet balances are separate**: the bot cannot move funds between them;
  scale behavior is reported by `--check`.
- **Carry disabled (`carry_weight: 0`)**: existing spot BTC/ETH is not managed or sold but still
  counts in total equity. Use a clean spot account (USDT only) for event-only test runs.
- **Event hold risk**: event positions have no per-event stop; they are held to expiry even if
  the market keeps falling. The 30% event budget and daily-loss/max-drawdown halts are the
  main protections. A gap through the halt can still exceed the configured loss.

## 9. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `Missing API credentials` | Export both spot and futures testnet keys; futures testnet needs its own key |
| `Futures account is in hedge mode` | Switch testnet futures account to One-way Mode, then retry |
| `Another HF runner holds ...` | A runner is already trading this state file; stop it before starting a second instance |
| `Could not set leverage ...` | The futures account rejected the configured leverage (e.g., open position with another leverage); flatten/reset or set leverage manually, then retry |
| `-2019 Margin is insufficient` | Futures wallet underfunded or target too large; run `--check`, add USDT, or lower `max_margin_usage`/weights |
| `-4164 Order's notional must be no smaller than ...` | Order below exchange minimum; counted as a skip in the cycle journal; larger account or fewer symbols/weights avoids it |
| `-2010 insufficient spot balance` | Spot account USDT below the carry spot leg; fund spot or lower carry weight |
| `-1021 Timestamp for this request is outside of the recvWindow` | Local clock skew; sync system time and retry |
| `-1022 Signature for this request is not valid` / `-2015 Invalid API-key` | Wrong key/secret pair or key lacks futures/spot trading permission; re-check which testnet account each key belongs to |
| `state is halted` | Inspect `logs/hf_testnet.jsonl`, then flatten and archive state (`--flatten-testnet --reset-state`); if positions remain the runner retries flatten while halted (`needs_flatten`) |
| `no_new_bar` | Normal: the loop only trades on a new closed 1h bar |
| `stale`, `data_error:*` | Testnet kline feed lagging/unavailable; event sleeve pauses, existing event positions are preserved, carry continues; the loop retries |
| Slow first check/run | Initial 20-symbol, 24-month kline download; cached after the first run |
| `selection_error:*` / Event selection fails | Testnet history shorter than needed or data gap; event sleeve pauses, carry continues, and selection retries; ensure `selection_history_days` is sufficient |

## 10. File map

- `scripts/run_hf_testnet.py` — entry point.
- `src/hf/live/config.py` — config dataclasses and YAML loader.
- `src/hf/live/binance_futures.py` — Binance USDⓈ-M futures REST adapter.
- `src/hf/live/data_store.py` — testnet 1h kline cache and incremental updates.
- `src/hf/live/selection.py` — top-K selection and event entry/weight logic.
- `src/hf/live/engine.py` — combined carry + event engine, sizing, reconciliation, risk.
- `src/hf/live/state.py` — durable state and journal helpers.
- `src/hf/live/cli.py` — `--check`, `--account`, `--once`, run, `--flatten-testnet`.
- `src/hf/live/dashboard.py`, `src/hf/live/dashboard.html`, `scripts/run_hf_dashboard.py` —
  read-only local web monitor.
- `config/hf_testnet.example.yaml` — template; copy to gitignored `config/hf_testnet.yaml`.
- `tests/test_hf_live*.py` — unit/engine tests with fake venues.
