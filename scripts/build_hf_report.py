#!/usr/bin/env python3
"""Build the interactive HTML report for the carry-anchored event strategy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import plotly.offline as po
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.data import CANDIDATES, load_full  # noqa: E402
from hf.portfolio import series_metrics  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
PREFIX = RESULTS / "hf_event_carry"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def pct(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}%"


def make_plotly(fig: go.Figure, height: int = 520, hovermode: str = "x unified") -> str:
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=dict(l=50, r=20, t=40, b=40),
        hovermode=hovermode,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, config={"displaylogo": False})


def main() -> int:
    daily = pd.read_csv(PREFIX.with_name("hf_event_carry_daily.csv"), index_col=0, parse_dates=True)
    daily.index = pd.to_datetime(daily.index, utc=True)
    payload = load_json(PREFIX.with_name("hf_event_carry_config.json"))
    folds = pd.read_csv(PREFIX.with_name("hf_event_carry_folds.csv"))
    trades = pd.read_csv(
        PREFIX.with_name("hf_event_carry_trades.csv"), parse_dates=["entry_time", "exit_time"]
    )
    trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
    trades["exit_time"] = pd.to_datetime(trades["exit_time"], utc=True)

    existing_eq = pd.read_csv(
        RESULTS / "portfolio_dynamic_equity.csv", index_col=0, parse_dates=True
    )["equity"]
    existing_eq.index = pd.to_datetime(existing_eq.index, utc=True)
    existing_ret = existing_eq.pct_change().dropna()

    oos_start, oos_end = daily.index.min(), daily.index.max()
    last2y_start = oos_end - pd.DateOffset(years=2)

    def block_metrics(frame: pd.DataFrame, start, end) -> dict:
        r = frame.loc[start:end, "combined"]
        return series_metrics(r)

    new_oos = payload["oos"]["combined"]
    new_last2y = payload["last2y"]["combined"]
    new_2x = payload["cost_2x_oos"]
    new_1h = payload["oos_1h_marked"]["combined"]
    new_last2y_1h = payload["last2y_1h_marked"]["combined"]
    carry_oos = payload["oos"]["carry"]
    event_oos = payload["oos"]["event"]
    event_metrics = payload["event_oos_metrics"]
    activity = payload["event_activity"]

    ex_oos = series_metrics(existing_ret.loc[oos_start:oos_end])
    ex_last2y = series_metrics(existing_ret.loc[last2y_start:oos_end])

    # ---------------------------------------------------------------- variants
    variant_specs = [
        ("Default (70/30, carry gross 1.67)", "hf_event_carry", "base"),
        ("2x cost stress", "hf_event_carry", "2x"),
        ("1-bar entry delay", "hf_event_carry_delay1", "base"),
        ("No-margin carry (80/20, gross 1.0)", "hf_event_carry_nolev", "base"),
        ("Balanced (60/40, gross 1.67)", "hf_event_carry_60_40", "base"),
        ("24m train / 6m val / 6m test", "hf_event_carry_24m", "base"),
        ("+ 20% existing core (50/30/20)", "hf_event_carry_core", "base"),
    ]
    variant_rows = []
    for label, name, key in variant_specs:
        p = load_json(RESULTS / f"{name}_config.json")
        if not p:
            continue
        if key == "2x":
            m = p.get("cost_2x_oos", {})
            period = f"OOS {str(p.get('config', {}).get('oos_start', ''))[:10]}.."
        else:
            m = p.get("oos", {}).get("combined", {})
            period = f"OOS {str(p.get('config', {}).get('oos_start', ''))[:10]}..{str(p.get('config', {}).get('oos_end', ''))[:10]}"
        variant_rows.append(
            [
                label,
                period,
                f"{m.get('sharpe', float('nan')):.2f}",
                pct(m.get("cagr_pct", float("nan"))),
                pct(m.get("annual_vol_pct", float("nan"))),
                pct(m.get("max_drawdown_pct", float("nan"))),
            ]
        )

    perf_rows = [
        [
            "New strategy — OOS (daily marked)",
            f"{oos_start.date()}..{oos_end.date()}",
            f"{new_oos['sharpe']:.2f}",
            pct(new_oos["cagr_pct"]),
            pct(new_oos["annual_vol_pct"]),
            pct(new_oos["max_drawdown_pct"]),
        ],
        [
            "New strategy — last 2 years (daily)",
            f"{last2y_start.date()}..{oos_end.date()}",
            f"{new_last2y['sharpe']:.2f}",
            pct(new_last2y["cagr_pct"]),
            pct(new_last2y["annual_vol_pct"]),
            pct(new_last2y["max_drawdown_pct"]),
        ],
        [
            "New strategy — OOS (1h marked, conservative)",
            f"{oos_start.date()}..{oos_end.date()}",
            f"{new_1h['sharpe']:.2f}",
            pct(new_1h["cagr_pct"]),
            pct(new_1h["annual_vol_pct"]),
            pct(new_1h["max_drawdown_pct"]),
        ],
        [
            "New strategy — 2x cost stress",
            f"{oos_start.date()}..{oos_end.date()}",
            f"{new_2x['sharpe']:.2f}",
            pct(new_2x["cagr_pct"]),
            pct(new_2x["annual_vol_pct"]),
            pct(new_2x["max_drawdown_pct"]),
        ],
        [
            "Existing 40/60 momentum portfolio — OOS",
            f"{oos_start.date()}..{oos_end.date()}",
            f"{ex_oos['sharpe']:.2f}",
            pct(ex_oos["cagr_pct"]),
            pct(ex_oos["annual_vol_pct"]),
            pct(ex_oos["max_drawdown_pct"]),
        ],
        [
            "Existing 40/60 momentum portfolio — last 2 years",
            f"{last2y_start.date()}..{oos_end.date()}",
            f"{ex_last2y['sharpe']:.2f}",
            pct(ex_last2y["cagr_pct"]),
            pct(ex_last2y["annual_vol_pct"]),
            pct(ex_last2y["max_drawdown_pct"]),
        ],
    ]
    perf_html = pd.DataFrame(
        perf_rows, columns=["Strategy / period", "Window", "Sharpe", "CAGR", "Vol", "Max DD"]
    ).to_html(index=False, classes="table", border=0)
    variant_html = pd.DataFrame(
        variant_rows, columns=["Variant", "Window", "Sharpe", "CAGR", "Vol", "Max DD"]
    ).to_html(index=False, classes="table", border=0)

    # ------------------------------------------------------------------ equity
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.7, 0.3]
    )
    series = {
        "Combined": daily["equity"],
        "Carry sleeve": (1.0 + daily["carry"]).cumprod(),
        "Event sleeve": (1.0 + daily["event"]).cumprod(),
    }
    existing_aligned = existing_eq.reindex(daily.index).ffill()
    existing_aligned = existing_aligned / existing_aligned.dropna().iloc[0]
    series["Existing 40/60"] = existing_aligned
    colors = {
        "Combined": "#111111",
        "Carry sleeve": "#1f77b4",
        "Event sleeve": "#d62728",
        "Existing 40/60": "#7f7f7f",
    }
    for name, eq in series.items():
        fig.add_trace(
            go.Scatter(
                x=eq.index,
                y=eq * 10_000.0,
                name=name,
                line=dict(color=colors[name], width=2 if name == "Combined" else 1.2),
            ),
            row=1,
            col=1,
        )
        dd = eq / eq.cummax() - 1.0
        fig.add_trace(
            go.Scatter(
                x=dd.index,
                y=dd * 100.0,
                name=name,
                line=dict(color=colors[name], width=1.2),
                showlegend=False,
            ),
            row=2,
            col=1,
        )
    fig.update_yaxes(title_text="Equity (USDT, rebased 10,000)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    equity_chart = make_plotly(fig, height=620)

    # --------------------------------------------------------- monthly & yearly
    monthly = payload.get("monthly", {})
    monthly_series = daily["combined"].resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)
    fig_m = go.Figure()
    fig_m.add_trace(
        go.Bar(
            x=monthly_series.index,
            y=monthly_series.values * 100.0,
            marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in monthly_series.values],
            name="Combined monthly return",
        )
    )
    fig_m.update_layout(yaxis_title="Monthly return (%)", xaxis_title="Month")
    monthly_chart = make_plotly(fig_m, height=360)

    # ------------------------------------------------------------- event stats
    returns_pct = trades["return_pct"] / 100.0
    wins = returns_pct[returns_pct > 0]
    losses = returns_pct[returns_pct < 0]
    profit_factor = (
        float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else float("inf")
    )
    event_summary = {
        "Event entries": f"{len(trades):,}",
        "Entries / day": f"{activity.get('entries_per_day', 0):.2f}",
        "Entries / month": f"{activity.get('entries_per_month', 0):.1f}",
        "Median hold": f"{activity.get('median_hold_hours', 0):.1f}h",
        "Mean hold": f"{activity.get('mean_hold_hours', 0):.1f}h",
        "Event win rate": f"{(returns_pct > 0).mean() * 100:.1f}%",
        "Mean event return": f"{returns_pct.mean() * 100:.2f}%",
        "Median event return": f"{returns_pct.median() * 100:.2f}%",
        "Event profit factor": f"{profit_factor:.2f}",
        "Symbols traded": f"{trades['symbol'].nunique()}",
    }
    event_cards = "".join(
        f'<div class="card">{k}<b>{v}</b></div>' for k, v in event_summary.items()
    )

    by_symbol = (
        trades.groupby("symbol")
        .agg(
            entries=("return_pct", "size"),
            mean_return=("return_pct", "mean"),
            win_rate=("return_pct", lambda x: (x > 0).mean() * 100),
        )
        .sort_values("entries", ascending=False)
    )
    by_symbol["mean_return"] = by_symbol["mean_return"].map(lambda x: f"{x:.2f}%")
    by_symbol["win_rate"] = by_symbol["win_rate"].map(lambda x: f"{x:.1f}%")
    by_symbol_html = by_symbol.reset_index().to_html(index=False, classes="table", border=0)

    by_year = (
        trades.assign(year=trades["entry_time"].dt.year)
        .groupby("year")
        .agg(
            entries=("return_pct", "size"),
            mean_return=("return_pct", "mean"),
            win_rate=("return_pct", lambda x: (x > 0).mean() * 100),
        )
    )
    by_year["mean_return"] = by_year["mean_return"].map(lambda x: f"{x:.2f}%")
    by_year["win_rate"] = by_year["win_rate"].map(lambda x: f"{x:.1f}%")
    by_year_html = by_year.reset_index().to_html(index=False, classes="table", border=0)

    # --------------------------------------------------- per-symbol price charts
    price_charts: list[tuple[str, str]] = []
    for symbol in CANDIDATES:
        frame = load_full(symbol, "1h", 3650, "perp")
        daily_close = frame["close"].resample("1D").last().dropna()
        sub_trades = trades[trades["symbol"] == symbol]
        fig_s = go.Figure()
        fig_s.add_trace(
            go.Scatter(
                x=daily_close.index,
                y=daily_close,
                name=f"{symbol} close",
                line=dict(color="#1f77b4", width=1),
                hovertemplate="%{x|%Y-%m-%d %H:%M}<br>close=%{y:.4f}<extra></extra>",
            )
        )
        if len(sub_trades):
            hover = (
                sub_trades["config"]
                + "<br>entry "
                + sub_trades["entry_time"].dt.strftime("%Y-%m-%d %H:%M")
                + "<br>exit "
                + sub_trades["exit_time"].dt.strftime("%Y-%m-%d %H:%M")
                + "<br>return "
                + sub_trades["return_pct"].map(lambda x: f"{x:.2f}%")
            )
            fig_s.add_trace(
                go.Scatter(
                    x=sub_trades["entry_time"],
                    y=sub_trades["entry_price"],
                    mode="markers",
                    name="event entry",
                    marker=dict(symbol="triangle-up", size=7, color="#2ca02c", opacity=0.75),
                    text=hover,
                    hovertemplate="%{text}<extra></extra>",
                )
            )
            fig_s.add_trace(
                go.Scatter(
                    x=sub_trades["exit_time"],
                    y=sub_trades["exit_price"],
                    mode="markers",
                    name="event exit",
                    marker=dict(symbol="triangle-down", size=6, color="#d62728", opacity=0.55),
                    text=hover,
                    hovertemplate="%{text}<extra></extra>",
                )
            )
        fig_s.update_layout(
            title=dict(
                text=f"{symbol} — price and event entries ({len(sub_trades):,})", font=dict(size=14)
            ),
            xaxis=dict(
                rangeslider=dict(visible=True),
                rangeselector=dict(
                    buttons=[
                        dict(count=90, label="90D", step="day", stepmode="backward"),
                        dict(count=1, label="1Y", step="year", stepmode="backward"),
                        dict(step="all", label="ALL"),
                    ]
                ),
            ),
            yaxis_title="Price",
        )
        price_charts.append((symbol, make_plotly(fig_s, height=330, hovermode="closest")))

    # -------------------------------------------------------- rolling & weights
    roll_win = 90
    roll_sharpe = (
        daily["combined"].rolling(roll_win).mean()
        / daily["combined"].rolling(roll_win).std()
        * np.sqrt(365)
    )
    fig_r = go.Figure()
    fig_r.add_trace(
        go.Scatter(
            x=roll_sharpe.index,
            y=roll_sharpe.values,
            name="90-day rolling Sharpe (daily)",
            line=dict(color="#111111"),
        )
    )
    fig_r.add_hline(y=2.0, line_dash="dash", line_color="#2ca02c", annotation_text="Sharpe 2.0")
    fig_r.add_hline(y=0.0, line_color="#999999")
    fig_r.update_layout(yaxis_title="Rolling Sharpe")
    rolling_chart = make_plotly(fig_r, height=360)

    # ---------------------------------------------------------------- trades tbl
    trade_view = trades.copy()
    trade_view = trade_view.sort_values("entry_time")
    trade_view["entry_time"] = trade_view["entry_time"].dt.strftime("%Y-%m-%d %H:%M")
    trade_view["exit_time"] = trade_view["exit_time"].dt.strftime("%Y-%m-%d %H:%M")
    trade_view["threshold"] = (trade_view["threshold"] * 100).map(lambda x: f"{x:.1f}%")
    trade_view["return_pct"] = trade_view["return_pct"].map(lambda x: f"{x:.2f}%")
    trade_view["entry_price"] = trade_view["entry_price"].map(lambda x: f"{x:.4f}")
    trade_view["exit_price"] = trade_view["exit_price"].map(lambda x: f"{x:.4f}")
    trades_html = trade_view[
        [
            "fold",
            "config",
            "symbol",
            "entry_time",
            "exit_time",
            "hold_bars",
            "entry_price",
            "exit_price",
            "return_pct",
        ]
    ].to_html(index=False, classes="table", border=0)

    folds_view = folds.copy()
    folds_view["val_start"] = pd.to_datetime(folds_view["val_start"]).dt.strftime("%Y-%m-%d")
    folds_view["test_start"] = pd.to_datetime(folds_view["test_start"]).dt.strftime("%Y-%m-%d")
    folds_view["test_end"] = pd.to_datetime(folds_view["test_end"]).dt.strftime("%Y-%m-%d")
    folds_view["val_sharpe_best"] = folds_view["val_sharpe_best"].map(lambda x: f"{x:.2f}")
    folds_view["test_sharpe"] = folds_view["test_sharpe"].map(lambda x: f"{x:.2f}")
    folds_html = folds_view[
        [
            "fold",
            "val_start",
            "test_start",
            "test_end",
            "val_sharpe_best",
            "test_sharpe",
            "selected",
        ]
    ].to_html(index=False, classes="table", border=0)

    # --------------------------------------------------------------- html build
    plotly_js = po.get_plotlyjs()
    cfg = payload.get("config", {})
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Carry-Anchored Event Strategy Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #222; max-width: 1500px; }}
h1 {{ margin-bottom: 4px; }}
h2 {{ margin-top: 36px; border-bottom: 1px solid #eee; padding-bottom: 6px; }}
.note {{ background: #fff8e1; padding: 12px 14px; border-left: 4px solid #f0ad4e; margin: 16px 0; font-size: 13px; }}
.warn {{ background: #fdecea; border-left-color: #d9534f; }}
.cards {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 14px 0; }}
.card {{ border: 1px solid #ddd; border-radius: 8px; padding: 10px 14px; min-width: 155px; font-size: 12px; color: #555; }}
.card b {{ display: block; font-size: 21px; color: #111; margin-top: 3px; }}
.table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 12px; }}
.table th, .table td {{ border-bottom: 1px solid #eee; padding: 5px 7px; text-align: right; }}
.table th {{ background: #f5f5f5; }}
.table td:first-child, .table th:first-child {{ text-align: left; }}
img {{ max-width: 100%; }}
.price-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }}
.price-grid h4 {{ margin: 0 0 4px 0; }}
code {{ background: #f5f5f5; padding: 1px 4px; border-radius: 3px; }}
@media (max-width: 1100px) {{ .price-grid {{ grid-template-columns: 1fr; }} }}
</style>
<script type="text/javascript">{plotly_js}</script>
</head><body>
<h1>Carry-Anchored Medium/High-Frequency Event Strategy</h1>
<p>70% BTC+ETH delta-neutral funding carry + 30% walk-forward VWAP-dip event ensemble.
OOS period: <b>{oos_start.date()} → {oos_end.date()}</b> (rolling 12m train / 6m validation / 6m test,
parameters selected on validation only). All returns are net of costs and funding.</p>
<div class="note">
<b>What the strategy does.</b> The <b>carry sleeve</b> is always-on delta-neutral: long spot and short
perp on BTC and ETH, fully collateralised with a 20% margin assumption on the short-perp leg
(gross 1.67). It earns the funding rate and has tiny basis risk. The <b>event sleeve</b> buys
short-horizon VWAP-dip oversold events (2h/4h VWAP deviation below −2% to −4%) and holds for
4/12/24 hours; it runs an equal-weight ensemble of the top-8 configurations re-selected on each
rolling validation window, filtered by a BTC 100-day EMA regime (no dip entries while BTC is below
the regime line). Event positions are long-only, capped at 25–50% per name, and share gross equally.
Costs: perp 0.05% fee + 0.02% slippage per side; spot 0.10% + 0.02% per side; historical funding included.
</div>
<div class="cards">
<div class="card">OOS Sharpe (daily)<b>{new_oos['sharpe']:.2f}</b></div>
<div class="card">OOS Sharpe (1h marked)<b>{new_1h['sharpe']:.2f}</b></div>
<div class="card">OOS CAGR<b>{new_oos['cagr_pct']:.1f}%</b></div>
<div class="card">OOS Vol<b>{new_oos['annual_vol_pct']:.1f}%</b></div>
<div class="card">OOS Max DD<b>{new_oos['max_drawdown_pct']:.1f}%</b></div>
<div class="card">2x-Cost Sharpe<b>{new_2x['sharpe']:.2f}</b></div>
<div class="card">Last-2y Sharpe<b>{new_last2y['sharpe']:.2f}</b></div>
<div class="card">Last-2y CAGR<b>{new_last2y['cagr_pct']:.1f}%</b></div>
<div class="card">Event entries/day<b>{activity.get('entries_per_day', 0):.2f}</b></div>
<div class="card">Median event hold<b>{activity.get('median_hold_hours', 0):.0f}h</b></div>
<div class="card">OOS total return<b>{new_oos['total_return_pct']:.1f}%</b></div>
</div>
<div class="note warn">
<b>Read this first.</b> The OOS window starts 2022-04-16 because the event ensemble needs a 12-month
training and 6-month validation window. The event sleeve is a crash-rebound strategy: returns are
concentrated in a small number of sharp-rebound days, and the sleeve is long-only. The carry anchor
is what turns a mid-Sharpe event sleeve into a portfolio Sharpe above 2.0; most of the return in
2024–2026 comes from the event sleeve, while the carry sleeve supplies stable, low-volatility
carry and keeps portfolio drawdowns small. This is research-only; there is no live execution layer
for this strategy yet, and margin/liquidation, maker fills and capacity are not fully modelled.
</div>

<h2>Performance</h2>
{perf_html}
<h2>Stress and Sensitivity</h2>
{variant_html}
<div class="note">
<b>How to read the variants.</b> “2x cost stress” doubles fees, slippage and funding costs for both sleeves.
“1-bar entry delay” enters at the next bar close instead of the event bar close. “No-margin carry”
uses gross-1 carry (0.5 spot + 0.5 short perp; no margin deployment) and an 80/20 allocation.
“24m train” uses a longer training window, so OOS starts 2023-04-16. “+20% existing core” blends
20% of the existing 40/60 momentum portfolio into the portfolio. All rows are net of costs.
</div>
<h2>Equity and Drawdown</h2>
{equity_chart}
<h2>Monthly Returns</h2>
{monthly_chart}
<h2>90-Day Rolling Sharpe</h2>
{rolling_chart}
<h2>Event Activity and Trade Statistics</h2>
<div class="cards">{event_cards}</div>
<h3>By year</h3>
{by_year_html}
<h3>By symbol</h3>
{by_symbol_html}
<h2>Walk-Forward Folds</h2>
{folds_html}
<p>Each fold selects the top-8 configurations by validation Sharpe; the test window is never used
for selection. The selected configurations vary across folds — this is intended ensemble smoothing.</p>
<h2>Per-Symbol Prices and Event Entries</h2>
<div class="note">
Green up triangles = event entry; red down triangles = exit after the holding period. Multiple
markers at the same timestamp are different ensemble sleeves (each sleeve is a separate sub-account).
Use 90D / 1Y / ALL, drag to pan, scroll to zoom, and hover for the configuration, timestamps and
event return. These are event-level returns, before ensemble weighting; portfolio PnL is in the
equity curve above.
</div>
<div class="price-grid">
{''.join(f'<div><h4>{symbol}</h4>{chart}</div>' for symbol, chart in price_charts)}
</div>
<h2>Event Trades ({len(trades):,})</h2>
{trades_html}
<h2>Methodology, Caveats and Reproduction</h2>
<ul>
<li><b>OOS protocol:</b> rolling 12-month train / 6-month validation / 6-month test, step 6 months;
top-8 event configurations are selected by validation Sharpe only. The 20-perp universe is the
fixed 20-candidate list from the existing research (BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK,
DOT, LTC, TRX, BCH, ETC, XLM, ATOM, FIL, NEAR, UNI, AAVE); fixed universe carries survivorship bias.</li>
<li><b>Execution:</b> signals use closed 1h bars; entries are assumed filled at the event bar close
with 7bps per-side taker cost. A 1-bar delay variant is shown above. Crash-time spreads/slippage can
be worse than 7bps; 2x and 3x/5x cost stresses are documented in the research scripts/artifacts.</li>
<li><b>Event concentration:</b> returns are concentrated in sharp rebounds after crashes (2024-11,
2024-12, 2025-11 etc.). The event sleeve is not a steady monthly income stream; the carry sleeve
smooths it. See the event-sleeve summary for top-day and concentration tables.</li>
<li><b>Carry risks:</b> delta-neutral carry still bears basis risk, exchange/custody risk, funding
regime change, and margin/liquidation risk not explicitly modelled. BTC+ETH were selected for
their low basis volatility; alt carry was rejected because basis risk grew faster than funding.</li>
<li><b>Other streams tested and rejected:</b> pure order-flow/microstructure signals, lead-lag/pairs,
intraday seasonality (short-Thursday), and cross-sectional residual/PCA stat-arb all failed net
OOS tests; see <code>results/hf_orderflow_summary.md</code>, <code>hf_leadlag_summary.md</code>,
<code>hf_reversal_summary.md</code>, and <code>hf_carry_summary.md</code>.</li>
<li><b>Reproduce:</b>
<code>python scripts/hf_event_carry.py --carry-weight 0.70 --event-weight 0.30 --carry-gross 1.6667 --trend-filter ema2400 --train-months 12 --top-k 8</code>
and <code>python scripts/build_hf_report.py</code>.</li>
</ul>
<p>Files: <a href="hf_event_carry_daily.csv">daily equity/returns CSV</a> ·
<a href="hf_event_carry_config.json">config &amp; metrics JSON</a> ·
<a href="hf_event_carry_trades.csv">event trades CSV</a> ·
<a href="hf_event_carry_folds.csv">fold selections CSV</a> ·
<a href="hf_event_carry_yearly.csv">yearly CSV</a> ·
<a href="hf_event_carry_monthly.csv">monthly CSV</a></p>
</body></html>"""
    path = RESULTS / "hf_strategy_report.html"
    path.write_text(html, encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
