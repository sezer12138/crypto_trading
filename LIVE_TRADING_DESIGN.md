# Live Momentum Trading Integration — Design and Rollout Plan

This document describes how the validated BTC/ETH/SOL 1h Momentum strategy is connected to
Binance Spot or OKX Spot for automated execution. It is intentionally scoped to a safe MVP:
**long/flat spot trading, one symbol per process, 1h candles, market orders, no leverage and no
shorting**.

The backtest engine remains the source of truth for the signal. The live layer only translates a
closed-bar signal into a sized order, applies portfolio risk limits, and persists state.

## 1. Goals and non-goals

### Goals

- Reuse the exact production strategy: `build_momentum_strategy(coin, interval)` with the default
  1500-hour trend filter and 30% volatility target.
- Support three execution modes behind one interface:
  - `paper`: real public market data, simulated fills, no API keys;
  - `testnet`/`demo`: exchange sandbox where available;
  - `live`: real orders, gated behind explicit configuration and a CLI confirmation.
- Support Binance Spot and OKX Spot with a common adapter.
- Enforce pre-trade and portfolio risk limits, persist state, and recover safely after restarts.
- Provide an auditable journal of every signal, order, fill, and risk halt.
- Be testable without network access or credentials.

### Non-goals (MVP)

- Shorting, leverage, margin, futures, funding, or options.
- Multiple symbols in one process, portfolio allocation across symbols, or cross-asset hedging.
- High-frequency intrabar execution. Stops are evaluated on each polling cycle using the latest
  closed candle price, not a tick stream.
- Exchange-side bracket/OCO orders. The protective stop is enforced by the bot.
- WebSocket order updates. REST polling is sufficient at 1h frequency.
- Automatic API-key rotation or secret-manager integration.

## 2. Architecture

```text
                 +-----------------------------+
                 |      live.cli / runner      |
                 +--------------+--------------+
                                |
                 +--------------v--------------+
                 |     LiveMomentumEngine      |
                 |  signal -> size -> risk ->  |
                 |  order -> state -> journal  |
                 +----+----------+----------+--+
                      |          |          |
          +-----------v--+  +----v-----+  +-v------------------+
          | Momentum     |  | Risk     |  | StateStore (JSON)  |
          | strategy +   |  | Manager  |  | last bar, equity,  |
          | overlays     |  |          |  | entry, halt flags  |
          +--------------+  +----------+  +--------------------+
                      |
          +-----------v-------------------------------+
          | ExchangeClient interface                  |
          |  candles | balances | instrument | orders  |
          +----+-------------+-------------+----------+
               |             |             |
        BinanceClient   OKXClient     PaperExchange
        (REST signed)   (REST signed)  (public feed + sim fills)
```

### Layering

- `live.models` — immutable value objects: balances, instruments, order requests/results.
- `live.exchange.*` — venue-specific REST clients and a paper venue.
- `live.risk` — pre-trade and portfolio limits, kill switch, stale-data checks.
- `live.state` — atomic JSON state and trade journal.
- `live.engine` — one polling cycle and the long-running loop.
- `live.config` — YAML + environment configuration and validation.
- `scripts/run_live_momentum.py` — thin CLI wrapper.

The strategy layer is untouched. `LiveMomentumEngine` calls the same
`generate_signals()` and `generate_order()` methods used by the backtester, so the signal and
volatility-target sizing cannot drift from the validated logic.

## 3. Venue integration

### 3.1 Binance Spot

- Public candles: `GET https://data-api.binance.vision/api/v3/klines` (the main
  `api.binance.com` host is unreachable in some regions).
- Signed endpoints: `POST /api/v3/order`, `GET /api/v3/account`,
  `GET /api/v3/exchangeInfo`, `GET /api/v3/order`. If the signed host is blocked, point
  `BINANCE_API_BASE` at a reachable signed endpoint; `BINANCE_PUBLIC_BASE` controls public
  candles independently.
- Authentication: `X-MBX-APIKEY` header plus `HMAC-SHA256(secret, query_string)` in
  `signature`; include `timestamp` and `recvWindow`.
- Testnet: `https://testnet.binance.vision` with testnet keys.
- Order type: `MARKET` with base-asset `quantity`. Binance filters:
  `LOT_SIZE.stepSize/minQty` and `NOTIONAL.minNotional`.
- Client order IDs: `newClientOrderId`; query by `origClientOrderId` for idempotency.
- Rate limits: weight-based; the bot uses a handful of requests per hour, far below limits.

### 3.2 OKX Spot

- Public candles: `GET /api/v5/market/candles?instId=BTC-USDT&bar=1H&limit=300`; paginate with
  `after` and keep only `confirm == "1"` rows.
- Signed endpoints: `POST /api/v5/trade/order`, `GET /api/v5/account/balance`,
  `GET /api/v5/public/instruments`, `GET /api/v5/trade/order`.
- Authentication: `OK-ACCESS-KEY`, `OK-ACCESS-SIGN` (Base64 HMAC-SHA256 of
  `timestamp + method + requestPath + body`), `OK-ACCESS-TIMESTAMP`, `OK-ACCESS-PASSPHRASE`.
- Demo trading: same host plus header `x-simulated-trading: 1`.
- Order type: `ordType=market`, `tdMode=cash`. For a market **buy**, the bot sends
  `tgtCcy=quote_ccy` and `sz` in quote currency; for a **sell**, `tgtCcy=base_ccy` and `sz` in
  base currency. This matches OKX spot market-order semantics.
- Instrument filters: `lotSz`, `minSz`; the bot also enforces a configurable minimum notional.
- Client order IDs: `clOrdId` (alphanumeric, at most 32 characters); query by `clOrdId`.

The Binance Spot Testnet web console is an API-key management page, not a full exchange UI;
use the read-only `--account` view and the testnet-only `--flatten-testnet` helper instead of
looking for a wallet page.

### 3.3 Paper venue

`PaperExchange` wraps the Binance public candle feed and maintains a local quote/base balance.
Market orders fill at the latest closed-candle close with configurable commission and slippage.
It implements the same `ExchangeClient` interface, so the engine, risk checks, and journal are
identical in paper and live modes.

## 4. Signal and execution mapping

1. Poll the venue for the latest **closed** candles (buffer of ~2,500 bars for the 1500-hour
   trend filter and 720-hour volatility lookback).
2. If the newest closed timestamp is not newer than `state.last_processed_ts`, no action.
3. Build the strategy and call `generate_signals(df)` on the buffer.
4. Read the signal on the newest closed bar:
   - `+1` and flat: call `generate_order()` with the current live portfolio state to obtain the
     volatility-target quantity; round to the venue step size; apply risk checks; buy.
   - `-1` and long: sell the entire base position.
   - `0`: no action.
5. Evaluate the protective stop on every poll, even when no new bar exists. The price is the
   latest closed candle close. If `price <= entry * (1 - stop_loss_pct)`, force a full exit.
6. Persist state and append a journal record after every action.

For plumbing tests, `fast_test: true` with a 1m interval uses short lookbacks (120 bars) and a
relaxed 0.3% ROC threshold. This is not the validated strategy; it exists to exercise orders,
state, stops, and journals quickly. `fast_test` is rejected in live mode.

The backtest fills at the **next bar open**. The live bot places a market order immediately after
the bar closes, which is the closest practical approximation. Slippage and timing differences are
tracked in the journal and should be reviewed during the paper/testnet phases.

Signals are **not replayed** after downtime. If the bot misses a bar, it processes only the newest
closed bar and records the gap. This avoids entering on stale signals.

## 5. Risk and safety controls

All limits are checked before an order reaches the venue:

| Control | Default | Action |
|---|---:|---|
| Maximum position | 95% of equity | Truncate or reject the buy |
| Per-trade stop | 5% below average entry | Full market exit |
| Daily loss limit | 3% of day-start equity | Flatten, halt for the UTC day |
| Maximum drawdown | 20% from peak | Flatten, halt permanently |
| Minimum notional | Venue minimum, at least $5 | Reject |
| Stale data | 2 × interval | Do not trade; log |
| Kill switch file | `data/live/KILL` | Flatten and stop |
| Live gate | `--confirm-live` + `LIVE_TRADING_ENABLED=1` | Refuse to start otherwise |

Additional safety properties:

- API keys must have **spot trading only**, no withdrawal permission, and an IP allowlist.
- Keys are read from environment variables and are never written to config, logs, or state.
- The default mode is `paper`; `testnet` is the next step; `live` is explicit.
- The bot refuses to start live if state is missing an existing position's entry price; it never
  guesses cost basis.
- Client order IDs are deterministic per (`symbol`, `side`, `bar timestamp`) and are reconciled
  before retrying a placement, preventing duplicate fills after a timeout.
- On startup, balances are fetched from the venue and compared with state. A mismatch halts live
  trading until resolved.
- A JSONL journal records signal, order request, order response, balances, and halt reason.

## 6. State and recovery

State is a small JSON document written atomically:

```json
{
  "last_processed_ts": "2026-12-12T11:00:00+00:00",
  "quote_free": 10000.0,
  "base_free": 0.0,
  "avg_entry": 0.0,
  "entry_ts": null,
  "peak_equity": 10000.0,
  "day": "2026-12-12",
  "day_start_equity": 10000.0,
  "halted": false,
  "halt_reason": ""
}
```

For live/testnet modes, balances are authoritative from the exchange. Local state supplies the
entry price, peak equity, day anchor, and halt flags. The bot reconciles on startup and refuses to
continue if it cannot explain the exchange position.

## 7. Configuration and secrets

Example `config/live.example.yaml`:

```yaml
exchange: binance          # binance | okx
mode: paper                # paper | testnet | live
coin: btc
interval: 1h
initial_capital: 10000
candle_buffer: 2500
poll_seconds: 30
state_path: data/live/state.json
journal_path: logs/live_momentum.jsonl

risk:
  max_position_pct: 0.95
  stop_loss_pct: 0.05
  daily_loss_pct: 0.03
  max_drawdown_pct: 0.20
  min_notional: 5.0
  kill_switch_path: data/live/KILL
  stale_data_multiplier: 2.0

paper:
  commission_rate: 0.001
  slippage: 0.001
```

Environment variables:

```bash
# Binance
export BINANCE_API_KEY=...
export BINANCE_API_SECRET=...

# OKX
export OKX_API_KEY=...
export OKX_API_SECRET=...
export OKX_API_PASSPHRASE=...

# Required for live mode
export LIVE_TRADING_ENABLED=1
```

`config/live.yaml` is gitignored; only the example is committed.

## 8. Deployment and operations

- Run `--check` first: it reads balances, instrument filters, and the latest closed candle and
  never builds the engine or places an order. `--account` additionally lists open orders and
  recent fills, also read-only.
- Run as a long-lived process (systemd, Docker, or a supervised shell).
- One process per symbol/strategy. Do not run two bots on the same account and symbol.
- Keep the host clock synchronized (NTP); signed requests are timestamp-sensitive.
- Log to stdout and `logs/live_momentum.jsonl`; ship logs to a durable store.
- Alert on: process restart, stale data, order rejection, reconciliation mismatch, kill switch,
  daily loss halt, and drawdown halt.
- Back up the state file and journal before upgrading.
- Stop the process with SIGINT/SIGTERM; the loop finishes the current cycle and exits. It does not
  flatten automatically on exit; the kill switch is the explicit flatten mechanism.

## 9. Rollout plan

1. **Paper (2–4 weeks):** run on live public candles, compare fills and signals with the
   backtest; verify journal, restart recovery, and stale-data behavior.
2. **Testnet/demo (2–4 weeks):** use exchange sandbox keys; verify order filters, precision,
   client IDs, rejection handling, and reconciliation. Binance testnet and OKX demo behave
   differently from production; record differences.
3. **Live, minimum size (weeks):** start with the smallest allowed notional, keep withdrawal
   disabled, monitor every fill manually. Scale only after the journal matches expectations for
   at least one month.
4. **Review:** stop if live slippage, rejection rate, or signal timing differs materially from
   paper. The strategy's five-year evidence is retrospective; live results are the real test.

## 10. Known limitations and open questions

- The live stop is evaluated at poll granularity, not tick-by-tick; gaps can exceed the stop.
- Market orders can slip during volatile opens; the backtest's 0.1% slippage is an assumption.
- OKX spot market-buy size semantics differ from Binance and must be verified on demo before live.
- Exchange maintenance, API changes, and geo-restrictions can interrupt the bot.
- The bot does not model taxes, funding (spot has none), or fiat conversion.
- A production system should add WebSocket order updates, exchange-side stop orders, multi-symbol
  portfolio risk, and secret management.
