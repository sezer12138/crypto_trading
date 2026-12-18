# Multi-Factor Portfolio Construction — Method Review

Date: 2026-12-18. This note reviews practical ways to combine the ten factor
sleeves (Turtle + the nine factor-zoo factors), with a small diagnostic
backtest on the current daily factor returns.

> **Historical note:** this memo was written before the cluster/walk-forward
> optimizer was promoted. "Current default" in the diagnostic table refers to
> the legacy ten-factor static baseline. The current default is now the
> optimized eleven-factor strategy in `FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md`.

## Bottom line

There is no single "best" method independent of the objective. For this
factor set:

1. **Do not use unconstrained mean-variance / OLS as a default.** It is
   dominated by the daily-marked `spot_perp_carry` sleeve: 97.4% weight,
   full-sample Sharpe 8.72, but it is effectively one carry bet.
2. **Use a risk-based method as the robustness anchor**: inverse-volatility,
   equal risk contribution (ERC), minimum variance, maximum diversification,
   or hierarchical risk parity (HRP). They do not require expected-return
   forecasts and are less sensitive to noisy alpha estimates.
3. **If using expected returns**, shrink covariance, constrain weights, penalise
   turnover, and average across bootstrap/resampled optimizations.
4. **Treat factor timing as a separate, high-hurdle decision.** The evidence
   for tactical factor timing is mixed and easy to overfit. Volatility
   targeting of the whole portfolio is a more defensible overlay.
5. **Judge with walk-forward and multiple-testing-aware statistics**, not one
   static holdout. The ten factors themselves were heavily screened.

## Quick diagnostic on the current ten factors

All methods were fitted on 2020-01-01 → 2023-12-31 using the daily factor
returns; weights were frozen for 2024-01-01 → 2026-11-30. Returns are
daily-rebalanced with the same 5 bps allocation-turnover charge. This is a
quick diagnostic, not a tuned production study. The final column is the
`spot_perp_carry` weight.

| Method | Full Sharpe | OOS Sharpe | 5y Sharpe | Full vol | Full max DD | Carry weight |
|---|---:|---:|---:|---:|---:|---:|
| Equal weight (1/N) | 1.96 | 0.93 | 1.08 | 39.0% | -30.6% | 10% |
| Inverse volatility | 3.16 | 1.76 | 1.84 | 8.4% | -4.1% | 74% |
| Minimum variance (long-only) | 8.53 | 11.82 | 10.12 | 1.5% | -1.0% | 99.5% |
| Equal risk contribution (ERC) | 4.18 | 2.55 | 2.57 | 4.9% | -2.5% | 83.9% |
| Maximum diversification | 6.09 | 4.47 | 4.38 | 2.8% | -1.5% | 89.9% |
| Hierarchical risk parity (HRP) | 8.57 | 11.64 | 10.11 | 1.5% | -0.9% | 99% |
| **Current default: max Sharpe, 1%-50% box** | **2.84** | **1.66** | **1.73** | **11.9%** | **-6.6%** | **50%** |
| OLS unconstrained max Sharpe | 8.72 | 10.11 | 9.07 | 1.5% | -0.9% | 97.4% |

Reading:

- Inverse volatility, ERC, minimum variance, max diversification and HRP all
  score better than the current capped max-Sharpe blend — **because they load
  74%-99.5% into the low-volatility carry sleeve**. That is not broad
  diversification; it is mostly recovering carry.
- The 1%-50% cap is the only thing keeping the current default meaningfully
  multi-factor. Removing the cap / expected-return estimation pushes toward
  carry.
- The absolute numbers for carry-heavy methods inherit the daily-marking
  optimism discussed earlier: HF's carry Sharpe is much lower when marked
  hourly. Do not treat these daily Sharpes as live expectations.
- HRP/min-variance's near-100% carry weight is a warning: a low-correlation,
  low-volatility sleeve can dominate risk-based allocation even when it is a
  single economic source.

## Method families

### 1. Simple diversification: 1/N and inverse volatility

The 1/N portfolio is a hard-to-beat baseline. DeMiguel, Garlappi and Uppal
(2009) evaluate 14 sample-based mean-variance models on seven datasets and find
that none consistently beats 1/N after estimation error and costs. Inverse
volatility is the simplest risk-based extension: `w_i ∝ 1/σ_i`. It ignores
correlation, so it is not true risk parity, but it is transparent and cheap.

**Use for:** benchmark, sanity check, fallback if optimization is unstable.

### 2. Covariance-based allocation: minimum variance, ERC, maximum diversification

These avoid expected-return forecasts and use only the covariance matrix.

- **Minimum variance:** `min wᵀΣw`, typically with long-only constraints.
- **Equal risk contribution (ERC):** choose `w_i (Σw)_i` equal for all factors.
  Maillard, Roncalli and Teïletche (2010) formalise ERC as a way to equalise
  risk contributions and avoid relying on expected returns.
- **Maximum diversification:** maximise the diversification ratio
  `(wᵀσ) / sqrt(wᵀΣw)` (Choueifaty & Coignard, 2008).

**Use for:** a diversified allocation with no alpha forecast. Be careful:
ERC/min-variance will still give a huge weight to a very low-vol factor (here
carry), and maximum diversification can also be dominated by low-vol sleeves.
For a genuine multi-factor budget, add **risk-budget constraints by cluster**
(e.g. cap the trend cluster, cap carry, or cap marginal risk contribution).

### 3. Hierarchical risk parity (HRP) and nested clustered optimization

HRP (López de Prado, 2016) clusters correlated factors, reorders the covariance
matrix, then allocates by recursive bisection. It avoids inverting the
covariance matrix and is designed for unstable/concentrated quadratic
optimizers. **Nested clustered optimization (NCO)** is a later extension that
optimizes within and across clusters.

**Use for:** correlation-clustered factor sets such as ours (trend variants
correlate up to 0.88). Add cluster-level constraints; otherwise HRP still puts
~99% in carry in the quick test above.

### 4. Mean-variance / regression with shrinkage and constraints

Our current OLS with a constant target is the regression form of max Sharpe:
`w ∝ (X'X)^-1 X'1`. It is mathematically elegant but sensitive to expected
returns and covariance. Standard fixes:

- **Covariance shrinkage**: Ledoit-Wolf linear/nonlinear shrinkage toward a
  structured target (Ledoit & Wolf, 2004, 2017); use exponential-weight
  covariance or a factor model if history is short.
- **Expected-return shrinkage**: shrink factor means toward zero or toward a
  prior; use ridge regression.
- **Constraints**: long-only, per-factor caps, cluster caps, gross/net limits,
  turnover penalty. Constraints are part of the strategy, not an
  afterthought.
- **Resampled / robust optimization**: bootstrap return histories or perturb
  means/covariances, re-optimize, average the weights (Michaud, 1989). This is
  often more useful than a single point-estimate covariance matrix.
- **Turnover-aware objective**: subtract expected transaction cost from the
  objective and use a no-trade band. Rebalance monthly/weekly rather than
  daily unless the signal truly changes daily.

**Use for:** a mean-variance implementation when you have a defensible
expected-return forecast. Do not run raw OLS on noisy daily alpha estimates
without shrinkage and constraints.

### 5. Bayesian / Black-Litterman

Black-Litterman (1992) starts from a market/equilibrium prior and blends it
with explicit views with uncertainty. In a factor portfolio, the prior could
be equal-risk or inverse-volatility weights and the "views" could be shrunk
factor alphas. The main benefit is reducing sensitivity to point estimates;
the danger is that the views are themselves noisy backtests.

**Use for:** expressing informed tilts from a robust prior, not as a magic
fix for weak alpha forecasts.

### 6. Dynamic weighting and volatility targeting

- **Volatility-managed portfolios** (Moreira & Muir, 2017): scale exposure
  inversely with recent volatility. The paper finds higher Sharpe and utility
  across many factors. It can be applied to the *whole* portfolio rather than
  choosing among factors.
- **Rolling regression / online learning**: refit weights monthly or
  quarterly on an expanding window, with ridge/regularisation and turnover
  penalties.
- **Regime conditioning**: risk-on/off or macro/trend regimes; use with
  skepticism and walk-forward validation.
- **Tactical factor timing**: Asness, Chandra, Ilmanen and Israel (2017)
  document that factor timing based on value spreads is deceptively difficult
  and can underperform static exposure. The evidence is not strong enough to
  make it the core allocation engine.

**Use for:** an overlay on a diversified base; not for unconstrained
end-to-end timing.

### 7. Model / method averaging

Instead of choosing one optimizer, average the weights from several
reasonable methods (e.g. 1/N, ERC, HRP, constrained max Sharpe with shrinkage),
or use Bayesian model averaging over return models. This reduces the chance
that one covariance/mean estimate drives the entire portfolio. It is often
more robust than the "best" in-sample method.

**Use for:** production robustness; cheap to implement and easy to explain.

## What I would do for this portfolio

### Recommended next iteration (priority order)

1. **Keep a hard economic risk budget.** Current 1%-50% box is a start, but
   better is a *cluster* cap:
   - carry sleeve cap (e.g. 30%-50%),
   - trend cluster (Turtle, multi-horizon, Keltner, quality momentum,
     regime blend, dual momentum, range expansion) cap,
   - reversion/flow cluster cap,
   - low-beta cluster cap.
   This prevents the optimizer from calling 50% carry "diversified".
2. **Try inverse-volatility and ERC with the same cluster caps.** They are
   simple, need no alpha forecasts, and give a strong robustness benchmark.
3. **Use a shrunk covariance and resampled max-Sharpe.** Estimate covariance
   with Ledoit-Wolf or an exponentially weighted covariance; bootstrap
   histories, average weights, then apply caps and a turnover penalty.
4. **Try HRP / NCO on correlation clusters** and compare to ERC. Do not accept
   a 99% carry weight just because the algorithm produced it.
5. **Add total-portfolio volatility targeting** (e.g. 10%-12% annual target)
   with a causal 30-60 day realized-vol estimate; measure its effect after
   turnover costs.
6. **Use walk-forward + deflated Sharpe / CPCV** for selection. A single 2024-
   2026 holdout is no longer clean after we have inspected it.

### What not to do

- Do not use unconstrained OLS/max-Sharpe as the live default: it is 97%
  carry and fragile.
- Do not drop the 1% floor just to call an 11-factor variant "better"; the
  apparent gain comes from replacing three factors with a carry-heavy
  allocation.
- Do not add many correlated trend variants as if they were independent bets.
- Do not tune factor timing on the same holdout after seeing the results.

## Key references

- DeMiguel, Garlappi & Uppal (2009), *Optimal Versus Naive Diversification*:
  [Review of Financial Studies](https://academic.oup.com/rfs/article-abstract/22/5/1915/1592901)
- Maillard, Roncalli & Teïletche (2010), *The Properties of Equally Weighted
  Risk Contribution Portfolios*: [ERC slides](http://www.thierry-roncalli.com/download/erc-slides.pdf)
- Ledoit & Wolf (2004), *Honey, I Shrunk the Sample Covariance Matrix*:
  [Journal of Portfolio Management](https://doi.org/10.3905/jpm.2004.110)
- Ledoit & Wolf (2017), *Nonlinear Shrinkage of the Covariance Matrix for
  Portfolio Selection*: [Review of Financial Studies](https://academic.oup.com/rfs/article-abstract/30/12/4349/3863121)
- López de Prado (2016), *Building Diversified Portfolios that Outperform Out
  of Sample* (HRP): [Journal of Portfolio Management search](https://www.pm-research.com/search?query=Building%20Diversified%20Portfolios%20that%20Outperform%20Out%20of%20Sample)
- Black & Litterman (1992), *Global Portfolio Optimization*:
  [Financial Analysts Journal](https://doi.org/10.2469/faj.v48.n5.28)
- Moreira & Muir (2017), *Volatility-Managed Portfolios*:
  [NBER working paper](https://www.nber.org/papers/w22208)
- Asness, Chandra, Ilmanen & Israel (2017), *Contrarian Factor Timing is
  Deceptively Difficult*: [Journal of Portfolio Management search](https://www.pm-research.com/search?query=Contrarian%20Factor%20Timing%20is%20Deceptively%20Difficult)
- Bailey & López de Prado, *The Probability of Backtest Overfitting*:
  [presentation PDF](http://www.davidhbailey.com/dhbtalks/battle-quants.pdf)
