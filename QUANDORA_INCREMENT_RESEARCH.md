# Quandora Follow-up: P Baseline with Funding and Open-Interest Increments

Status: follow-up to `QUANDORA_FACTOR_RESEARCH.md`. Research only, not an
investment recommendation. The P component is kept as the baseline; Funding,
Open Interest (OI), and Funding x OI are tested as incremental rank signals.
All reported portfolios include realistic trading costs and daily funding P&L.

## 1. Verdict

- **P remains the only component with a meaningful signal in this setup.** It
  is not a new discovery (the prior report already identified participation as
  the strongest piece); the new work is the incremental tests and stricter
  out-of-sample protocol.
- **None of the three increments is robustly additive.**
  - P + Funding selected a nonzero weight in only 1 of 9 walk-forward folds
    under the crowding-penalty sign constraint. A sign-free variant improved
    the top-30 result but failed the top-50 robustness check and changed sign
    across folds.
  - P + OI added no stable IC and hurt the 2025-2026 holdout.
  - P + Funding x OI was approximately neutral in the sign-constrained test
    and worse in the sign-free test.
- **Funding costs must be modeled explicitly.** For the top-30 P baseline,
  funding was a large *income* contributor in 2022H2-2023 (about +15% per year
  annualized) and a small drag in the 2025-2026 holdout. It can be a tailwind
  or a cost depending on which leg carries higher funding.
- **Point-in-time universe construction is first-order.** P performance is
  materially different between the top-30 and top-50 universes, especially in
  the holdout. The current candidate list is broader than the first study but
  still not a complete list of every historical Binance perpetual.
- **The true large-order data gap remains.** The old L proxy is not used in
  this follow-up; the test above is about funding and OI, not trade-level
  large-order data.

## 2. Data and protocol

| Item | Choice |
|---|---|
| Price data | Binance USDⓈ-M 1h klines from `data.binance.vision`, 2020-06-01 to 2026-11-30 |
| Candidate list | 139 symbols (the original 87 plus delisted/1000x names); 138 had kline data |
| Universe | Point-in-time top 30 or top 50 by trailing 30-day quote volume, refreshed every 30 days |
| Funding / OI | `ismatsamadov/binance-usdt-archive` on Hugging Face (Binance Vision derived, CC BY-NC-SA 4.0), 137 symbols; see https://huggingface.co/datasets/ismatsamadov/binance-usdt-archive |
| Funding aggregation | Sum of 8h funding settlements per UTC day; funding P&L = `-sum(weight_lag * daily_funding)` |
| OI aggregation | Last 5-minute OI notional observation of each UTC day from the metrics files |
| Common eligibility | Universe membership and non-null P, funding crowding, OI crowding, and close |
| Average eligible names | 29.7 (top 30) and 49.5 (top 50); top-30 range 22-30 |
| P signal | Participation from the original reconstruction, converted to a daily cross-sectional percentile rank |
| Crowding signals | `tanh` of 30-day z-scores of daily funding, daily OI percentage change, and their product |
| Combination | `composite = rank(P) - lambda * rank(crowding)` |
| Validation | Walk-forward: 12-month train, 6-month test, 6-month step; first test 2022-07-01 (OI history starts 2021-12 for most symbols) |
| Lambda selection | Chosen on the training window by mean 7-day rank IC; only returns realized by the test boundary are used |
| Test period | 2022-07-01 to 2026-09-30; 9 folds, last fold partial (2026-07 to 2026-09) |
| Final holdout | 2025-01-01 to 2026-09-30, untouched by increment selection |
| Portfolio | Long top 20% / short bottom 20%, dollar-neutral, equal-weight, gross exposure 1.0, daily rebalance |
| Costs | 7 bps per side; daily funding P&L included in "net"; gross and trading-cost-only reported separately |

Two lambda modes are reported because the sign of a crowding variable is not
known a priori:

- **crowding**: lambda in `{0, 0.25, 0.5, 0.75, 1, 1.5, 2}` (a positive lambda
  penalizes high crowding);
- **symmetric**: the same grid with negative values, allowing high funding or
  high OI growth to be rewarded if the training window supports it.

Note on the sample: 2025-2026 is the later period flagged in the repository's
research notes as extended data in this environment; it should not be treated
as prospective live evidence.

## 3. Results

### 3.1 P baseline (net of 7 bps/side and funding)

| Universe | Period | Sharpe | CAGR | Max DD | Rank IC (7D) | ICIR | IC Win |
|---|---|---:|---:|---:|---:|---:|---:|
| Top 30 | 2022H2-2023 | 1.770 | 49.44% | -10.70% | 7.08% | 0.375 | 65.6% |
| Top 30 | 2024 | 0.958 | 24.29% | -15.48% | 4.68% | 0.196 | 56.0% |
| Top 30 | 2025-2026 holdout | 0.674 | 13.29% | -14.13% | 6.72% | 0.314 | 63.5% |
| Top 30 | Full | 1.140 | 27.70% | -18.90% | 6.37% | 0.300 | 62.5% |
| Top 50 | 2022H2-2023 | 2.580 | 64.18% | -8.27% | 7.88% | 0.481 | n/a |
| Top 50 | 2024 | -0.486 | -11.76% | -30.37% | 0.69% | 0.037 | n/a |
| Top 50 | 2025-2026 holdout | 0.065 | -0.34% | -16.35% | 4.66% | 0.292 | n/a |
| Top 50 | Full | 0.849 | 15.53% | -30.37% | 4.87% | 0.287 | n/a |

The top-30 P baseline was strong in 2022H2-2023, but the top-50 P baseline was
flat in the holdout and lost 11.76% in 2024. P is therefore regime- and
universe-sensitive. This is not a completely fresh out-of-sample result for P:
the participation component was already selected in the prior study. The
walk-forward protocol is a fresh out-of-sample test for the incremental
signals.

### 3.2 Increments under the crowding-penalty sign (lambda >= 0)

Net Sharpe (7 bps/side plus funding):

| Variant | Top 30 2022H2-2023 | Top 30 2024 | Top 30 holdout | Top 30 full | Top 50 full | Top 50 holdout |
|---|---:|---:|---:|---:|---:|---:|
| P | 1.770 | 0.958 | 0.674 | 1.140 | 0.849 | 0.065 |
| P + Funding | 1.770 | 0.958 | 0.859 | 1.212 | 0.562 | -0.359 |
| P + OI | 1.770 | 0.958 | -0.166 | 0.818 | 0.460 | -0.957 |
| P + Funding x OI | 1.759 | 0.958 | 0.674 | 1.135 | 0.787 | 0.065 |

Selected lambdas show why the results are mostly identical to P:

| Variant (top 30) | Selected lambdas by fold 0..8 |
|---|---|
| P + Funding | 0, 0, 0, 0, 0, 0, 0.25, 0, 0 |
| P + OI | 0, 0, 0, 0, 0, 0, 0.5, 0, 0 |
| P + Funding x OI | 0.25, 0.25, 0, 0, 0, 0, 0, 0, 0 |

The top-30 holdout improvement of P + Funding comes from a single nonzero
fold (2025-07 to 2026-01), and the top-50 test reverses the sign of the
conclusion. The OI increment hurts the top-30 holdout and the top-50 full
sample.

### 3.3 Sign-free lambda sensitivity

With negative lambdas allowed, the training window sometimes rewards high
funding instead of penalizing it. Net Sharpe:

| Universe | Variant | 2022H2-2023 | 2024 | Holdout | Full | Full Max DD |
|---|---|---:|---:|---:|---:|---:|
| Top 30 | P | 1.770 | 0.958 | 0.674 | 1.140 | -18.90% |
| Top 30 | P + Funding | 2.116 | 1.207 | 0.859 | 1.389 | -15.86% |
| Top 30 | P + OI | 1.332 | 0.962 | -0.096 | 0.684 | -32.25% |
| Top 30 | P + Funding x OI | 1.759 | 0.958 | 0.378 | 1.023 | -18.90% |
| Top 50 | P | 2.580 | -0.486 | 0.065 | 0.849 | -30.37% |
| Top 50 | P + Funding | 1.871 | -0.595 | -0.359 | 0.420 | -32.88% |
| Top 50 | P + OI | 1.985 | -0.519 | -1.080 | 0.180 | -46.12% |
| Top 50 | P + Funding x OI | 2.402 | -0.651 | 0.228 | 0.803 | -31.50% |

The top-30 sign-free Funding variant is the only positive lead: full Sharpe
increases from 1.140 to 1.389 and max drawdown improves from -18.90% to
-15.86%. But its selected lambdas are
`[-0.25, -0.25, -0.5, 0, -0.25, 0, 0.25, 0, 0]` - the sign flips over time, and
the top-50 universe shows a clear deterioration. This is not enough evidence
to promote funding as a standalone increment.

### 3.4 Incremental rank IC after controlling for P

Residual IC of each crowding variable after cross-sectional rank
residualization against P; parenthesized value is the Newey-West t-statistic
with a 6-day lag for the overlapping 7-day horizon.

| Crowding variable (top 30) | 2022H2-2023 | 2024 | 2025-2026 holdout | Full |
|---|---:|---:|---:|---:|
| Funding | 2.06% (t=1.61) | 1.55% (t=0.88) | -1.29% (t=-1.07) | 0.57% (t=0.71) |
| OI growth | 0.88% (t=1.02) | -0.50% (t=-0.48) | 1.00% (t=1.26) | 0.60% (t=1.18) |
| Funding x OI | -0.35% (t=-0.46) | 0.23% (t=0.25) | 1.02% (t=1.19) | 0.35% (t=0.69) |

None of the residual ICs is statistically significant at conventional levels
in the full or holdout periods, and the funding sign flips. This is the
cleanest answer to the "incremental IC" question: the added variables do not
show a stable incremental signal after P.

### 3.5 Funding P&L on the P baseline

P baseline top-30, trading-cost-only Sharpe vs net-of-funding Sharpe:

| Period | Trading-cost-only Sharpe | Net Sharpe (with funding) | Annual funding P&L | Annual trading cost |
|---|---:|---:|---:|---:|
| 2022H2-2023 | 1.163 | 1.770 | +14.99% | -5.47% |
| 2024 | 0.936 | 0.958 | +0.55% | -6.00% |
| 2025-2026 holdout | 0.721 | 0.674 | -0.94% | -5.77% |
| Full | 0.934 | 1.140 | +5.04% | -5.72% |

Top-50 P baseline: annual funding P&L was +10.41% (2022H2-2023), +1.21%
(2024), -1.26% (holdout), +3.45% (full). Funding is not inherently a cost for
a dollar-neutral long-short book; the sign depends on the funding rates of the
long and short legs. This makes it important to model rather than ignore, but
also means a funding tailwind observed in one period can disappear.

### 3.6 Fund-level diagnostics

- Average cross-sectional rank correlation of crowding variables with P:
  Funding 0.042, OI 0.011, Funding x OI 0.002.
- Average rank correlation with 30-day momentum: Funding -0.016, OI -0.068,
  Funding x OI 0.002.
- P baseline IC increases at longer horizons in the original reconstruction,
  so the signal is slow rather than a high-frequency alpha. The same overlap
  caution applies to all 7-day IC numbers: adjacent 7-day returns share 6 days.
- The P baseline's 7-day IC in the new top-30 sample is 6.37% over the full
  2022H2-2026 period, which is close in magnitude to the advertised 5.72% IC.
  P is therefore a plausible source of the original factor's advertised IC,
  but it is a previously discovered component and not a new independent
  confirmation.

## 4. Limitations

1. **True large-order data is still missing.** The L component was removed
   from this follow-up. The test says nothing about whether trade-level
   large-order crowding would add value.
2. **Universe is still incomplete.** It has grown from 83 to 138 available
   symbols and includes several delisted contracts, but it is not the complete
   set of historical Binance perpetuals. The top-30 vs top-50 difference shows
   how much this matters.
3. **OI history is short.** Most OI series start 2021-12-01, so the first
   walk-forward test starts 2022-07-01. Only 9 folds (last partial) are
   available through 2026-09-30.
4. **The P baseline is not a new out-of-sample discovery.** P was identified
   in the previous study. The final 2025-2026 holdout is clean for the
   incremental lambda selection, but the factor definitions themselves were
   informed by earlier analysis.
5. **Multiple tests.** Three increments, two sign modes, two universes, and
   multiple lambda values were examined. The top-30 sign-free Funding improvement
   should be treated as a hypothesis, not a validated result.
6. **Data license/source.** OI/funding come from the Hugging Face dataset
   `ismatsamadov/binance-usdt-archive` (CC BY-NC-SA 4.0), derived from Binance
   Vision. Funding values were checked against official Binance monthly funding
   files for BTCUSDT and matched. OI uses the last 5-minute snapshot of each
   UTC day, whereas Binance's daily metrics zip is a single daily snapshot.
7. **No funding stress or capacity model.** Funding is charged at the
   historical daily sum; we do not model funding regime shifts, liquidation,
   basis risk, or market impact.
8. **2025-2026** is the extended-data period noted in the repository's earlier
   research documents; the holdout should not be read as prospective live
   evidence.

## 5. Metric definitions

- **Sharpe Ratio**: annualized `mean(r) / std(r) * sqrt(365)` of daily
  portfolio returns `r` (no risk-free subtraction). It measures return per
  unit of volatility. It is sensitive to return frequency, costs, and sample
  period, and says little about skew or tail risk.
- **Max Drawdown**: the largest peak-to-trough decline of cumulative equity,
  shown as a negative percentage. It measures path pain, not volatility.
- **Rank IC**: each day, the Spearman rank correlation between factor scores
  and subsequent 7-day returns across the universe, averaged over time. A
  value of 5.72% means a 0.0572 rank correlation on average, not a 5.72%
  return. It measures ranking power, not profitability.
- **Rank ICIR**: `mean(IC) / std(IC)` across the daily IC observations, not
  annualized in this report. Higher is more consistent. Compare only when the
  same IC frequency and definition are used.
- **IC Win Rate**: percentage of observations with positive Rank IC. It does
  not capture the size of wins or losses.
- **Autocorrelation**: lag-1 persistence of the factor (or its ranks). About
  0.97 means the cross-sectional ordering changes slowly. It is not a return
  metric; the moving-average windows make high persistence mechanical, and it
  also makes overlapping forward returns harder to interpret statistically.
- **Forward Period 7D / Rebalance 1D**: the signal is evaluated against the
  next 7 days of return, while the portfolio is rebalanced daily. The 7-day
  return windows overlap heavily. If overlapping returns are treated as
  independent daily observations, Sharpe/t-statistics can be inflated. This
  report uses Newey-West t-statistics for IC and also reports daily-rebalanced
  portfolio returns.

## 6. Reproduce

```bash
# Price data (2020-06 is needed for the first training window)
python scripts/fetch_quandora_data.py --start 2020-06 --end 2026-11

# Funding and OI (large download; cached under data/quandora/)
python scripts/fetch_quandora_aux.py

# Main P baseline + Funding/OI walk-forward, top 30
python scripts/run_quandora_increments.py --universe-size 30 --save-plots

# Sign-free sensitivity
python scripts/run_quandora_increments.py --universe-size 30 \
  --lambda-mode symmetric --output-prefix results/quandora_increments_symmetric

# Top-50 robustness
python scripts/run_quandora_increments.py --universe-size 50 \
  --output-prefix results/quandora_increments_u50

# Tests
pytest tests/test_quandora_factor.py tests/test_quandora_increments.py -q
```

Generated evidence under `results/` is gitignored: JSON summaries, daily
returns/equity/IC, lambda-selection logs, fold tables, and equity plots.

## 7. Suggested next steps

1. Test funding as a conditional or regime variable (for example, only at
   extreme funding, or interacting with price trend) rather than a simple
   additive crowding rank.
2. Implement the price/OI interaction and separate long- and short-crowding
   measures described in the original factor note.
3. Fetch a complete historical listing/delisting universe (the Hugging Face
   archive has 915 symbols) before drawing conclusions about the P baseline.
4. Use trade-level aggTrades or the top-trader position metrics in the same
   dataset to build a defensible large-order crowding measure.
5. Add purged/embargoed walk-forward validation, block bootstrap, and multiple
   testing adjustments before promoting any variant.
