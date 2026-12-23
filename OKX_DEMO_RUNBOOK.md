# OKX 13-Factor Demo Runbook

All commands run from the repository root. This lane trades only OKX Demo Trading and is
independent of the Binance testnet exchange clients.

## 1. Credentials and account prerequisites

Put these in the project-root `.env` (gitignored):

```dotenv
OKX_DEMO_API_KEY=...
OKX_DEMO_API_SECRET=...
OKX_DEMO_API_PASSPHRASE=...
# Optional regional REST host; default https://openapi.okx.com
# OKX_DEMO_BASE_URL=https://us.okx.com
```

The API key must be created inside **Demo Trading** with **Read + Trade** permission.
The demo account also needs:

- account mode **Futures mode** or **Multi-currency margin mode** (not Spot mode);
- position mode **net_mode / 单向持仓 / 买卖模式**;
- free USDT if the spot carry leg is enabled (it is on by default).

Quick read-only check (verifies the key, account mode, targets and plan):

```bash
python scripts/run_factor_okx_demo.py --check
```

## 2. One-command launch (recommended)

```bash
python scripts/run_okx_demo_stack.py
```

This single foreground command starts all three components in the right order:

1. `run_factor_live_scheduler.py` — shared data/target refresh (also drives Binance testnet),
2. `run_factor_okx_demo_scheduler.py` — OKX demo execution on target changes,
3. `run_factor_okx_demo_dashboard.py` — read-only dashboard at http://127.0.0.1:8766/.

Ctrl-C stops all three. It refuses to start if the stack is already running or the
dashboard port/old scheduler locks are held, and manages the PID files for you. Options:
`--no-dashboard`, `--port 8766`, `--no-shared-scheduler` (special setups only),
`--dry-run` (print child commands). Logs go to `logs/factor13_scheduler.out`,
`logs/factor13_okx_demo_scheduler.out`, `logs/factor13_okx_demo_dashboard.out` and
`logs/factor13_okx_demo_stack.log`.

The individual commands below remain available for debugging.

## 3. Command cheat sheet

```bash
# Read-only: account, targets, latest plan. No orders.
python scripts/run_factor_okx_demo.py --check

# Plan only (dry run): writes okx_demo_last_plan.json, prints "Dry run only".
python scripts/run_factor_okx_demo.py --once

# One rebalance cycle: submit the needed OKX demo orders, then exit.
python scripts/run_factor_okx_demo.py --once --execute

# Read-only check without the spot carry leg.
python scripts/run_factor_okx_demo.py --check --no-spot-carry

# Read-only dashboard at http://127.0.0.1:8766/ (port 8765 is Binance's).
python scripts/run_factor_okx_demo_dashboard.py

# Continuous scheduler: watches the shared target and runs --once --execute on change.
python scripts/run_factor_okx_demo_scheduler.py

# Scheduler one-shot check (cron / smoke test, not the executor).
python scripts/run_factor_okx_demo_scheduler.py --once
```

`--once` is one cycle and exits. `run_factor_okx_demo_scheduler.py` without `--once` is
the long-running process.

## 4. Normal operating sequence

1. `--check` must pass.
2. `--once` to inspect the dry-run plan.
3. Run `--once --execute` once, or start the scheduler and let it execute on target
   refreshes.
4. Start the read-only dashboard to monitor.
5. Do not run a manual `--once --execute` while the scheduler is running.

The scheduler follows the shared 13-factor target pipeline. It does **not** download data
or recompute the strategy; the existing factor scheduler still produces
`data/live/factor13_shadow/state.json` and `symbol_targets/target_<date>.csv`. The OKX
scheduler only consumes those files and calls the OKX executor. It places no Binance
orders and imports no Binance exchange client.

## 5. Optional flags

Executor:

```bash
python scripts/run_factor_okx_demo.py --once \
  --leverage 5 --max-gross 4.0 --no-spot-carry \
  --state-dir data/live/factor13_okx_demo \
  --shadow-dir data/live/factor13_shadow
```

- `--include-momentum` / `--no-include-momentum`, `--include-event` / `--no-include-event`
  and `--include-spot-carry` / `--no-spot-carry` control target re-expansion options.
- `--skip-target-expansion` uses an existing target CSV; `--target-csv PATH` overrides it.
- `--leverage` (default 5) is set per SWAP symbol before ordering; `--max-gross`
  (default 4.0) caps the target gross weight uniformly.
- `--fill-missing` (default true) fills missing p_top30 slots from the next same-side
  candidate in the p_top30 top-30 ADV universe, at the ranking date that formed the held
  bucket. `--no-fill-missing` restores the old "leave the weight in cash" behaviour.

Dashboard:

```bash
python scripts/run_factor_okx_demo_dashboard.py --port 8766 --refresh 10
```

Scheduler:

```bash
python scripts/run_factor_okx_demo_scheduler.py --interval 30 --retry 300
```

## 6. Files and logs

OKX demo runtime files live in `data/live/factor13_okx_demo/`:

| File | Purpose |
|---|---|
| `okx_demo_last_plan.json` | Latest plan, positions vs target and skipped targets |
| `okx_demo_orders.jsonl` | Append-only submitted order log |
| `equity_baseline.json` | Dashboard PnL baseline |
| `equity_history.csv` | Dashboard equity/PnL points |
| `scheduler_state.json` | Last processed target signature and last execution time |
| `scheduler.lock` | Scheduler single-instance lock |

Logs:

- `logs/factor13_okx_demo_scheduler.log`
- `logs/factor13_okx_demo_executor.log`

Reset the dashboard PnL baseline: stop the dashboard, delete
`data/live/factor13_okx_demo/equity_baseline.json` and
`data/live/factor13_okx_demo/equity_history.csv`, then reopen the page. The baseline is
re-created from the last plan equity (or current `totalEq`).

Re-run the current target: stop the scheduler, delete
`data/live/factor13_okx_demo/scheduler_state.json`, then start it again. Without that file
the scheduler treats the current target as new and runs the executor once.

## 7. Safety behavior

- The client always sends `x-simulated-trading: 1`; there is no live switch.
- Execution refuses on the wrong account/position mode, open OKX orders, or insufficient
  free USDT for the spot BUY leg.
- Orders use `clOrdId` idempotency (`f13okx<date><digest>` / `f13okxs<date><digest>`) and
  are not retried automatically after an ambiguous network error.
- OKX demo lists fewer SWAPs than live (currently 193 vs 571). Missing **p_top30** slots
  are filled by default from the next same-side candidate in the same top-30 ADV ranking
  (subject to the three-day hold); the mapping and moved weight are written to the
  `substitutions` field of `okx_demo_last_plan.json` and shown on the dashboard.
  Targets from other sleeves (for example `triple_reversion_flow`) remain
  `unavailable_in_demo` and their weight stays in cash. The rest of the plan is not
  renormalized. Use `--no-fill-missing` to disable the substitution.
- The spot carry leg is optional but default-on: `--no-spot-carry` sends SWAP legs only.

## 8. Common errors

| Message / code | Meaning and action |
|---|---|
| `50101 APIKey does not match current environment` | Use a Demo Trading key and the x-simulated-trading header (the client adds it). |
| `50105 ...PASSPHRASE incorrect` | `OKX_DEMO_API_PASSPHRASE` is not the passphrase chosen when creating the key. |
| `50113 Invalid Sign` | Signature rejected. The API key exists, so re-copy the 32-char Secret Key or delete/recreate the demo key. |
| `50119 API key doesn't exist` | Wrong OKX site domain: set `OKX_DEMO_BASE_URL` (`us.okx.com`, `eea.okx.com`, ...). |
| `50123 no permission to trade` | Demo API key lacks Trade permission. |
| `must be in net position mode` | Switch OKX account position mode to net_mode (单向持仓/买卖模式). Close positions and cancel orders first if the switch is blocked. |
| `Spot mode (acctLv=1)` | Switch the demo account to Futures mode / Multi-currency margin. |
| `spot BUY orders need ... USDT` | Add USDT to the demo account or run with `--no-spot-carry`. |
| `refusing execution: open OKX SWAP orders exist` | Cancel/reconcile pending orders first; the runner will not stack orders. |
| `no pending shadow target` | The shared factor target does not exist yet; run the existing factor pipeline (`run_factor_shadow.py --once` / `run_factor_targets.py --json`). |
| `unavailable_in_demo` in `skipped` | OKX demo has no SWAP for that target; p_top30 slots are substituted by default, other sleeves stay in cash. |
| `Dashboard fetch error: ...` | Verify `.env` credentials, then rerun `--check`; check the dashboard is on port 8766 and the scheduler is not needed for the page. |
