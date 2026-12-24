# OKX Data Source Review — 2026-12-22

## Status

The full 13-factor OKX backtest was **not completed**. The OKX public REST API
and `static.okx.com` are unreachable from the research environment, and the
accessible OKX data is not sufficient for a continuous 13-factor replication.
No OKX performance number is reported here because it would not be comparable
to the Binance result.

## What was fetched

Two independent OKX data paths were found:

1. The OKX static archive behind the CloudFront distribution
   `dfccd2aelcoyz.cloudfront.net` is reachable. Funding-rate archives were
   fetched for all 20 core perps for November 2026.
2. Tardis.dev's free OKX sample data is reachable. The 2026-07-01
   `BTC-USDT-SWAP` trades file was downloaded (4,066,397 trades) and
   aggregated into 24 hourly bars.

The raw OKX public API (`www.okx.com`) and the `static.okx.com` hostname time
out from this environment. The CloudFront distribution is the usable path.

## Price comparison — one full sample day

Sample: 2026-07-01, OKX `BTC-USDT-SWAP` trades aggregated to 1h vs Binance
`BTCUSDT` perpetual 1h.

| Metric | Value |
|---|---:|
| Bars | 24 |
| Hourly close-return correlation | **0.9997** |
| Mean absolute close difference | **0.82 bp** |
| Max absolute close difference | 1.84 bp |
| Mean absolute high difference | 1.19 bp |
| Mean absolute low difference | 1.01 bp |
| Volume correlation | 0.976 |

For a liquid major on this day, the two venues' hourly price paths are almost
identical. The difference is small relative to typical strategy returns.

## Funding comparison — November 2026

OKX monthly funding archives vs Binance funding for all 20 core perps:

| Metric | Value |
|---|---:|
| Symbols | 20 |
| Mean OKX-minus-Binance monthly funding sum | **-0.0797 percentage points** |
| Median difference | **-0.0676 percentage points** |
| Mean funding correlation | **0.661** |
| Range of differences | -0.356 to +0.172 pp |

Selected majors:

| Asset | OKX sum | Binance sum | Difference |
|---|---:|---:|---:|
| BTC | 0.3787% | 0.4977% | -0.1190 pp |
| ETH | 0.1071% | 0.2761% | -0.1691 pp |
| SOL | 0.1715% | 0.2136% | -0.0421 pp |

Funding is materially different across venues, even though hourly prices are
very close. The carry sleeve would be the most sensitive to the data source.

## Why a full 13-factor OKX run is not possible from accessible data

1. **No continuous OKX price/funding history.** Tardis' free sample covers only
   the first day of each month. The CloudFront archive has funding files but
   the kline archive path was not found and the OKX API is unreachable.
2. **OKX candles do not include per-symbol taker-buy volume.** The OKX
   `history-candles` response has `[ts, o, h, l, c, vol, volCcy, volCcyQuote,
   confirm]`, with no taker-buy field. `p_top30` and the 47% taker-flow leg of
   `triple_reversion_flow` both require per-symbol taker-buy flow.
3. Reconstructing taker-buy from tick trades would require full trade history
   for 138 symbols over four years. Tardis' free samples are not sufficient.
4. OKX funding history exists, but without continuous OKX prices and taker flow
   it cannot produce the same 13 sleeve return panel as Binance.

## Expected direction of the difference

The evidence suggests:

- price-only sleeves would be close to Binance for liquid majors;
- the **carry sleeve** would be materially different because funding differs;
- `p_top30` and `triple_reversion_flow` cannot be reproduced identically
  without per-symbol taker-buy data;
- an OKX "13-factor" result would therefore be a different data universe, not
  a clean venue A/B test.

## Artifacts

- `artifacts/okx_data_check_20261222/summary.json`
- `artifacts/okx_data_check_20261222/okx_BTC-USDT-SWAP_1h_2026-07-01.csv`
- `artifacts/okx_data_check_20261222/binance_BTCUSDT_1h_2026-07-01.csv`
- `artifacts/okx_data_check_20261222/funding_2026_11_comparison.csv`
- `artifacts/okx_data_check_20261222/funding_2026_11_all20.csv`
