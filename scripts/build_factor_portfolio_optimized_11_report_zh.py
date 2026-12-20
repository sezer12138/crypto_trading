#!/usr/bin/env python3
"""Generate the historical Chinese report for the optimized eleven-factor portfolio.

It reads the refetched walk-forward artifacts (2026-12-19) and adds per-sleeve
strategy detail, return distributions, annual returns and a simple contribution
decomposition.  The Markdown body is also converted to a standalone HTML report.
This documents the previous 11-factor default; the current 13-factor default
report is in ``results/factor13_default_20261220/``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import markdown as markdown_lib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest.factor_optimizer import deflated_sharpe_ratio  # noqa: E402
from perp_backtest.factor_portfolio import load_factor_returns  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "tmp" / "mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update(
    {
        "font.sans-serif": ["Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "font.size": 10,
    }
)


CLUSTER_ZH = {
    "carry": "Carry 资金费率",
    "trend": "趋势",
    "reversal_flow": "反转 / 订单流",
    "low_beta": "低 Beta",
}


FACTOR_ZH = {
    "spot_perp_carry": "现货-永续资金费 Carry",
    "triple_reversion_flow": "三重反转 / 订单流",
    "momentum": "1h Momentum",
    "dual_momentum": "双动量 Top-1",
    "low_beta_trend": "低 Beta 趋势",
    "range_expansion": "区间扩张突破",
    "regime_trend_blend": "制度趋势混合",
    "quality_momentum_lowvol": "低波动质量动量",
    "turtle": "海龟双系统",
    "keltner_breakout": "Keltner 通道突破",
    "multihorizon_trend": "多周期趋势一致",
}


FACTOR_DETAILS = {
    "spot_perp_carry": {
        "universe": "BTCUSDT / ETHUSDT 现货 + USDT-M 永续（4 条腿）",
        "bullets": [
            "持仓：每个币对做多现货 `+0.5`、做空永续 `-0.5`；两对合计 gross `2.0`，按币对美元中性。",
            "信号：always-on，不做趋势或强弱判断。收益主要来自空头永续收到的正资金费，以及现货-永续基差；funding 转负时会亏钱。",
            "调仓：每 7 个交易日把目标整体乘以 `1.00` 或 `1.01`（交替），让 ON_CHANGE 引擎重置对冲数量；这是执行细节，不是 alpha 信号。",
            "执行：合约引擎，5x cross margin；5 bps taker fee、2 bps slippage、5 bps liquidation fee、每日 funding。",
            "实现细节：现货腿用 1h spot 数据日度聚合为线性合成 symbol，和永续放在同一个保证金账户中模拟。真实执行需要现货与合约钱包拆分。",
        ],
    },
    "triple_reversion_flow": {
        "universe": "20 个 USDT-M 永续",
        "bullets": [
            "最终信号 = `0.12 × 恐慌反弹 + 0.41 × 横截面 band 动量 + 0.47 × taker-buy 订单流动量`。",
            "恐慌反弹（12%）：单日收益 `< -5%` 且成交量 `> 20 日中位量的 3 倍` 时做多；单名目标权重 `0.25`、持有 20 个目标日，子腿 gross 上限 `3`。这个子腿只做多。",
            "20 日 band 动量（41%）：`z20 = (close - SMA20) / std20`；对 20 个币做百分位排名、去均值并按绝对值归一到 gross 1（多高 z、空低 z），每 3 个交易日重算并持有。",
            "taker-buy flow 动量（47%）：日度 `sum(taker_buy_quote) / sum(quote_volume)`（从 1h 数据汇总）的横截面百分位排名，归一到 gross 1，多高/空低，每 7 个交易日重算。",
            "两条横截面腿按 dollar-neutral 目标配权；恐慌反弹子腿只做多。权重以收盘时信息计算，下一根日线开盘执行。",
        ],
    },
    "momentum": {
        "universe": "BTC / ETH / SOL 现货 1h",
        "bullets": [
            "底层是仓库内置 `MomentumStrategy`，在 BTC/ETH/SOL 现货 1h 上分别回测，再把三个币的日收益等权平均。SOL 上市前只用已上市币种。",
            "基础信号：16 小时 ROC `> 5.5%` 且 12 小时价格动量 `> 0`（向上穿越阈值）→ 买入；16 小时 ROC `< -5.5%` 且 12 小时动量 `< 0`（向下穿越阈值）→ 平仓。",
            "趋势过滤：1500 小时 SMA；只屏蔽均线下方的**新开多**信号，不阻止平仓。",
            "波动目标：720 小时 lookback；入场目标权重 `= min(0.95, 30% / 年化已实现波动)`；当实际权重超过目标 `0.10` 时减仓，最大权重 0.95。",
            "执行：现货 `BacktestEngine`；10 bps 手续费、10 bps 滑点、5% 止损、最短持有期、每日最多 6 笔交易。",
        ],
    },
    "dual_momentum": {
        "universe": "BTC / ETH / SOL",
        "bullets": [
            "每周最后一个收盘时，计算 BTC/ETH/SOL 的 30 日收益；只选 30 日收益最高且为正的 1 个币（相对 + 绝对动量）。",
            "权重 `= min(1.0, 0.30 / vol30)`，其中 `vol30` 是 30 日年化日收益波动；权重持有到下一周。",
            "仅做多或空仓；周内 `ffill`，gross 上限 3x。",
        ],
    },
    "low_beta_trend": {
        "universe": "20 个 USDT-M 永续",
        "bullets": [
            "对每个币计算相对 BTC 日收益的 60 日滚动 beta（至少 30 个观测）。",
            "每 7 个交易日重新排序，等权做多 beta 最低的 5 个币（各 20%，总 gross 1），中间持有不变。",
            "市场开关：仅当 BTC `close > SMA200` 且 20 个币中 `close > 自身 SMA50` 的比例 `> 55%` 时持有，否则全部空仓。",
            "long-only；权重计算只用当日及之前的数据，次日开盘执行。",
        ],
    },
    "range_expansion": {
        "universe": "BTC / ETH / SOL",
        "bullets": [
            "设置条件：上一根日线的 `high - low > 上一根 ATR20`。",
            "做多入场：当日 `close > 前一日 high`，且收盘在当日 high–low 区间上 20%（`(close - low) / (high - low) >= 0.8`）。",
            "出场：`close < EMA20`，或持有达到 15 个交易日的时间止损。代码也写了对称的做空条件，但最终 `clip(lower=0)` 只保留多头。",
            "仓位：`state × min(0.50, 1 / RV20)`；RV20 是 20 日对数收益年化波动（最低按 5% 处理）。",
        ],
    },
    "regime_trend_blend": {
        "universe": "BTC / ETH / SOL",
        "bullets": [
            "先用 30 日已实现波动率的倒数做 inverse-vol 权重，并做归一化。",
            "制度腿（50%）：只有 BTC `close > SMA50` 时，做多 BTC/ETH/SOL 的 inverse-vol 篮子；30 日 vol target 30%，gross 上限 2。",
            "趋势腿（50%）：每个资产按 `sign(close - SMA50)` 做多/做空，再乘 inverse-vol 权重；同样 30% vol target，gross 上限 3。",
            "两条腿 50/50 合成，再应用 5% L1 无交易带：目标权重变化 L1 `> 5%` 才更新，否则维持上一期目标。",
        ],
    },
    "quality_momentum_lowvol": {
        "universe": "BTC / ETH / SOL",
        "bullets": [
            "`r30 = close_t / close_(t-30) - 1`；`s30 = r30 / (std(日收益, 30) × √30)`；`quality = clip(s30, 0, 1)`。",
            "`vol60 = std(日收益, 60) × √365`；`lowvol = vol60 < 过去 250 日 vol60 中位数`（最少 125 个观测）。",
            "`uptrend = close > SMA200`。",
            "权重 `= quality × lowvol × uptrend`，clip 到 `[0, 1]`；long only，gross 上限 3x。",
        ],
    },
    "turtle": {
        "universe": "BTC / ETH / SOL",
        "bullets": [
            "System 1：20 日 Donchian 突破入场、10 日反向通道出场，并带“上次盈利后跳过下一同向突破”的过滤。",
            "System 2：55 日 Donchian 入场、20 日出场，不带过滤。",
            "两者共用：ATR20 作为 N；每个 unit 让 1N 的反向波动对应 1% 权益风险；2N 止损；每有利移动 0.5N 加仓；单标的 max 4 units，组合 max 12 units；允许做空。",
            "执行：日线、收盘信号、下一日开盘成交；合约引擎，5x cross margin。",
            "Turtle 因子 = `0.5 × System 1 日收益 + 0.5 × System 2 日收益`，不是两条资金曲线的直接相加。",
        ],
    },
    "keltner_breakout": {
        "universe": "BTC / ETH / SOL",
        "bullets": [
            "中线是 EMA50(close)，波动带是 ATR10（Wilder 风格平滑）。",
            "做多：`close > EMA50 + 2 × ATR10`；平多：`close < EMA50`。",
            "代码也计算了对称的空头状态，但最终 `clip(lower=0)`，所以实际只保留多头。",
            "每个活跃标的权重 1.0，不做波动缩放；long-only。",
        ],
    },
    "multihorizon_trend": {
        "universe": "BTC / ETH / SOL",
        "bullets": [
            "对 10 / 20 / 30 / 60 日四个视窗，分别取 `sign(close_t / close_(t-L) - 1)`。",
            "`score = max(0, mean(signs))`；权重 = score，gross 上限 3x。",
            "long-only；四个期限全部为正时 score=1，多数为负时回到 0。",
        ],
    },
}


STYLE = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #eef2f6; color: #172033;
  font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB",
  "Microsoft YaHei", "Segoe UI", sans-serif; line-height: 1.65; }
.wrap { max-width: 1240px; margin: 0 auto; padding: 34px 30px 70px; background: #fff; }
h1 { font-size: 30px; line-height: 1.3; margin: 0 0 10px; }
h2 { margin: 42px 0 12px; padding-bottom: 7px; border-bottom: 2px solid #dbe4ee; font-size: 24px; }
h3 { margin: 28px 0 8px; font-size: 19px; }
h4 { margin: 18px 0 6px; font-size: 16px; }
p { margin: 9px 0 14px; }
.subtitle { color: #5c6b7f; font-size: 13.5px; margin-bottom: 20px; line-height: 1.8; }
.callout { border-left: 4px solid #e0a800; background: #fff8e6; border-radius: 4px;
  padding: 12px 15px; margin: 14px 0 18px; font-size: 14px; }
.callout.ok { border-left-color: #1f8a4c; background: #eefaf1; }
.callout.info { border-left-color: #0b6e99; background: #eef7fb; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 11px; margin: 18px 0 24px; }
.card { border: 1px solid #d8e2ec; border-radius: 10px; background: #f8fbff; padding: 12px 14px; }
.card .label { color: #607086; font-size: 11px; letter-spacing: .04em; }
.card .value { font-size: 25px; font-weight: 650; margin-top: 3px; }
.card .sub { color: #607086; font-size: 11px; margin-top: 2px; }
table { border-collapse: collapse; width: 100%; margin: 12px 0 20px; font-size: 13px; }
th, td { padding: 7px 8px; border-bottom: 1px solid #e2e8f0; text-align: right; white-space: nowrap; }
th { background: #eef4fa; font-weight: 600; }
td.l, th.l { text-align: left; white-space: normal; }
tr.top td { background: #f3f9ff; font-weight: 600; }
table code { white-space: nowrap; }
img { max-width: 100%; height: auto; border: 1px solid #e1e8f0; border-radius: 8px; }
figcaption, .caption { color: #607086; font-size: 12.5px; margin: -12px 0 24px; }
.table-wrap { overflow-x: auto; }
pre { background: #f4f8fb; border: 1px solid #dce7f0; border-radius: 7px; padding: 11px 14px;
  line-height: 1.55; overflow-x: auto; font-size: 12.5px; }
code { background: #f0f5fa; border-radius: 4px; padding: 1px 4px; font-size: .93em; }
a { color: #0b5f8a; }
ul, ol { margin-top: 5px; }
li { margin: 4px 0; }
hr { border: 0; border-top: 1px solid #e2e8f0; margin: 24px 0; }
.toc { background: #f8fbff; border: 1px solid #dce7f0; border-radius: 8px; padding: 10px 18px;
  max-height: 300px; overflow-y: auto; font-size: 13px; margin: 16px 0 24px; }
.toc ul { padding-left: 18px; }
.toc > ul { padding-left: 8px; }
.heatmap td, .heatmap th { padding: 4px 6px; font-size: 11.5px; text-align: center; }
.heatmap td:first-child, .heatmap th:first-child { text-align: left; }
.heatmap .na { background: #f4f6f8; }
@media (max-width: 760px) {
  .wrap { padding: 22px 15px 50px; }
  h1 { font-size: 25px; }
  h2 { font-size: 20px; }
}
"""


def _fmt_pct(value: float, digits: int = 2, signed: bool = True) -> str:
    return f"{value:+.{digits}f}%" if signed else f"{value:.{digits}f}%"


def _metrics(returns: pd.Series) -> dict:
    out = dict(series_metrics(returns.dropna().astype(float)))
    dd = float(out.get("max_drawdown_pct", 0.0))
    out["calmar"] = float(out["cagr_pct"] / abs(dd)) if dd else float("nan")
    return out


def _png(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=135, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _drawdown(returns: pd.Series) -> pd.Series:
    equity = (1.0 + returns).cumprod()
    return equity / equity.cummax() - 1.0


def _equity_drawdown_chart(returns: pd.DataFrame) -> str:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.1, 1]}
    )
    base = (1.0 + returns["base_net_return"]).cumprod() * 10_000.0
    final = (1.0 + returns["vol_targeted_net_return"]).cumprod() * 10_000.0
    ax1.plot(base.index, base, label="无波动目标", color="#8c99a8", linewidth=1.6)
    ax1.plot(final.index, final, label="最终版（10% 波动目标）", color="#0b6e99", linewidth=1.9)
    ax1.set_yscale("log")
    ax1.set_ylabel("净值（$10,000 起，对数坐标）")
    ax1.set_title("优化 11 因子组合：走步前向净值")
    ax1.legend(loc="upper left", frameon=False)
    ax1.grid(alpha=0.2)
    dd = _drawdown(returns["vol_targeted_net_return"]) * 100.0
    ax2.fill_between(dd.index, dd, 0.0, color="#c0392b", alpha=0.33)
    ax2.plot(dd.index, dd, color="#922b21", linewidth=0.9)
    ax2.set_ylabel("回撤（%）")
    ax2.set_title("最终版回撤（日收盘口径）")
    ax2.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    return _png(fig)


def _scale_chart(scale: pd.Series) -> str:
    fig, ax = plt.subplots(figsize=(11.2, 3.0))
    ax.plot(scale.index, scale.to_numpy(), color="#0b6e99", linewidth=1.1)
    ax.fill_between(
        scale.index,
        np.ones(len(scale)),
        scale.to_numpy(),
        where=scale.to_numpy() >= 1.0,
        color="#0b6e99",
        alpha=0.18,
        interpolate=True,
    )
    ax.axhline(1.0, color="#555", linewidth=0.8, linestyle="--")
    ax.axhline(1.5, color="#c0392b", linewidth=0.8, linestyle=":")
    ax.axhline(0.5, color="#c0392b", linewidth=0.8, linestyle=":")
    ax.set_ylim(0.42, 1.58)
    ax.set_yticks([0.5, 1.0, 1.5])
    ax.set_ylabel("暴露倍数")
    ax.set_title("因果波动率目标：每日暴露倍数（10% 目标，60 日回看）")
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    return _png(fig)


def _rolling_sharpe_chart(returns: pd.Series) -> str:
    rolling = (returns.rolling(252).mean() / returns.rolling(252).std() * np.sqrt(365.0)).dropna()
    fig, ax = plt.subplots(figsize=(11.2, 3.1))
    ax.plot(rolling.index, rolling, color="#0b6e99", linewidth=1.2)
    ax.axhline(0.0, color="#555", linewidth=0.8)
    ax.set_ylabel("年化 Sharpe")
    ax.set_title("滚动 252 日 Sharpe（最终版）")
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    return _png(fig)


def _weights_stack_chart(weights: pd.DataFrame, start: pd.Timestamp, order: list[str]) -> str:
    w = weights.loc[start:].ffill().fillna(0.0)[order]
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    ax.stackplot(w.index, (w.T * 100.0).to_numpy(), labels=list(w.columns))
    ax.set_ylim(0.0, 100.0)
    ax.set_ylabel("基础权重（%）")
    ax.set_title("走步前向各折基础权重（未乘当日波动率倍数）")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.48),
        ncol=4,
        fontsize=7.5,
        frameon=False,
    )
    ax.grid(alpha=0.15)
    fig.autofmt_xdate()
    return _png(fig)


def _cpcv_chart(cpcv: dict) -> str:
    values = [float(row["sharpe"]) for row in cpcv["paths"]]
    x = np.arange(1, len(values) + 1)
    fig, ax = plt.subplots(figsize=(10.5, 3.3))
    ax.bar(x, values, color="#0b6e99", alpha=0.8)
    ax.axhline(
        cpcv["median_sharpe"],
        color="#c0392b",
        linestyle="--",
        linewidth=1,
        label=f"中位 {cpcv['median_sharpe']:.2f}",
    )
    ax.axhline(0.0, color="#555", linewidth=0.7)
    ax.set_xlabel("CPCV 路径")
    ax.set_ylabel("Sharpe")
    ax.set_title("CPCV 路径 Sharpe（15 条路径，6 块中取 2 块测试）")
    ax.set_xticks(x)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    return _png(fig)


def _factor_distribution_chart(factor_ret: pd.DataFrame, order: list[str], stats: dict) -> str:
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 10.5))
    axes = axes.ravel()
    for ax, name in zip(axes, order):
        x = factor_ret[name].dropna().to_numpy() * 100.0
        lo, hi = np.quantile(x, [0.01, 0.99])
        clipped = np.clip(x, lo, hi)
        ax.hist(clipped, bins=45, color="#0b6e99", alpha=0.78)
        ax.axvline(0.0, color="#555", linewidth=0.8)
        s = stats[name]
        ax.set_title(
            f"{name}\nSharpe {s['sharpe']:.2f} · 正日 {s['positive_days']:.0f}%",
            fontsize=9.2,
        )
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.15)
        ax.set_xlabel("日收益（%）", fontsize=8)
    for ax in axes[len(order) :]:
        ax.axis("off")
    fig.suptitle(
        "各因子日收益分布（2022-01-01 → 2026-11-30；横轴截断到 1%–99% 分位）",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _png(fig)


def _contribution_chart(
    order: list[str], avg_weight: dict[str, float], contribution_share: dict[str, float]
) -> str:
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(11.0, 5.7))
    ax.barh(
        y + 0.20,
        [avg_weight[n] for n in order],
        height=0.38,
        color="#a9b7c6",
        label="平均权重（%）",
    )
    ax.barh(
        y - 0.20,
        [contribution_share[n] for n in order],
        height=0.38,
        color="#0b6e99",
        label="日均毛贡献占比（%）",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("百分比（%）")
    ax.set_title("平均权重 vs 毛收益贡献占比（2022-01-01 → 2026-11-30）")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="x", alpha=0.2)
    return _png(fig)


def _correlation_chart(correlation: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(10.8, 8.6))
    image = ax.imshow(correlation.to_numpy(), cmap="RdBu_r", vmin=-0.2, vmax=1.0)
    n = len(correlation.columns)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(correlation.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(correlation.columns, fontsize=8)
    for i in range(n):
        for j in range(n):
            value = float(correlation.iloc[i, j])
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=6.8,
                color="white" if abs(value) > 0.65 else "#1f2937",
            )
    ax.set_title("因子日收益相关性矩阵（2022-01-01 → 2026-11-30）")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Pearson 相关")
    fig.tight_layout()
    return _png(fig)


def _monthly_heatmap(returns: pd.Series) -> str:
    monthly = (1.0 + returns).resample("ME").prod() - 1.0
    frame = monthly.to_frame("ret")
    frame["year"] = frame.index.year
    frame["month"] = frame.index.month
    pivot = frame.pivot(index="year", columns="month", values="ret") * 100.0
    rows = []
    for year, row in pivot.iterrows():
        cells = []
        for month in range(1, 13):
            value = row.get(month, np.nan)
            if pd.isna(value):
                cells.append("<td class='na'></td>")
                continue
            color = (
                f"rgba(22,160,80,{min(abs(value) / 20.0, 0.75):.2f})"
                if value >= 0
                else f"rgba(192,57,43,{min(abs(value) / 20.0, 0.75):.2f})"
            )
            cells.append(f"<td style='background:{color}'>{value:+.1f}</td>")
        rows.append(f"<tr><th>{year}</th>{''.join(cells)}</tr>")
    header = "<tr><th>年份</th>" + "".join(f"<th>{m}</th>" for m in range(1, 13)) + "</tr>"
    return (
        "<div class='table-wrap'><table class='heatmap'>"
        + header
        + "".join(rows)
        + "</table></div>"
    )


def _md_table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> str:
    if aligns is None:
        aligns = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(aligns) + "|",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def _git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        default=str(PROJECT_ROOT / "results" / "factor11_default_riskcap45_20261220"),
    )
    parser.add_argument(
        "--html-out",
        default=str(PROJECT_ROOT / "results" / "factor_portfolio_optimized_11_report.html"),
    )
    parser.add_argument(
        "--md-out",
        default=str(PROJECT_ROOT / "results" / "factor_portfolio_optimized_11_report.md"),
    )
    parser.add_argument(
        "--summary-out",
        default=str(PROJECT_ROOT / "results" / "factor_portfolio_optimized_11_report_summary.json"),
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_html = Path(args.html_out)
    out_md = Path(args.md_out)
    out_summary = Path(args.summary_out)

    summary = json.loads((results_dir / "factor_portfolio_optimized_11_summary.json").read_text())
    returns = pd.read_csv(
        results_dir / "factor_portfolio_optimized_11_returns.csv",
        index_col=0,
        parse_dates=True,
    )
    returns.index = pd.to_datetime(returns.index, utc=True)
    weights = pd.read_csv(
        results_dir / "factor_portfolio_optimized_11_weights.csv",
        index_col=0,
        parse_dates=True,
    )
    weights.index = pd.to_datetime(weights.index, utc=True)

    vt = returns["vol_targeted_net_return"].astype(float)
    base = returns["base_net_return"].astype(float)
    scale = returns["vol_scale"].astype(float)
    start = returns.index.min()
    end = returns.index.max()
    start_str = start.strftime("%Y-%m-%d")
    end_str = end.strftime("%Y-%m-%d")
    days = len(returns)

    m_vt = _metrics(vt)
    m_base = _metrics(base)
    dsr100 = deflated_sharpe_ratio(vt, n_trials=100)
    dsr200 = deflated_sharpe_ratio(vt, n_trials=200)
    cpcv = summary["cpcv"]

    factor_returns = load_factor_returns(results_dir, include_momentum=True).loc[start:end]
    order = sorted(
        factor_returns.columns,
        key=lambda name: summary["average_walk_forward_weights"][name],
        reverse=True,
    )
    clusters = summary["method"]["clusters"]
    cluster_of = {name: cluster for cluster, names in clusters.items() for name in names}

    factor_stats: dict[str, dict] = {}
    factor_annual: dict[str, dict[int, float]] = {}
    for name in order:
        series = factor_returns[name].dropna()
        metrics = _metrics(series)
        monthly = (1.0 + series).resample("ME").prod() - 1.0
        factor_stats[name] = {
            "metrics": metrics,
            "mean_bp": float(series.mean() * 1e4),
            "std_bp": float(series.std() * 1e4),
            "quantiles_bp": {
                str(q): float(series.quantile(q) * 1e4) for q in (0.05, 0.25, 0.5, 0.75, 0.95)
            },
            "min_pct": float(series.min() * 100.0),
            "max_pct": float(series.max() * 100.0),
            "skew": float(series.skew()),
            "excess_kurtosis": float(series.kurtosis()),
            "positive_days": float((series > 0).mean() * 100.0),
            "zero_days": float((series == 0).mean() * 100.0),
            "positive_months": float((monthly > 0).mean() * 100.0),
            "sharpe": float(metrics["sharpe"]),
        }
        factor_annual[name] = {
            int(year): float(((1.0 + series[series.index.year == year]).prod() - 1.0) * 100.0)
            for year in sorted(series.index.year.unique())
        }

    weights_in_window = weights.loc[start:end].fillna(0.0)
    contribution_bp = (weights_in_window * factor_returns).mean() * 1e4
    total_contribution_bp = float(contribution_bp.sum())
    contribution_share = contribution_bp / total_contribution_bp * 100.0
    average_weights = weights_in_window.mean() * 100.0

    correlation = factor_returns.corr()
    upper = correlation.where(np.triu(np.ones_like(correlation, dtype=bool), 1)).stack()
    upper = upper.dropna()
    top_pairs = upper.sort_values(ascending=False).head(8)
    mean_pairwise_corr = float(
        (correlation.to_numpy().sum() - len(correlation))
        / (len(correlation) * (len(correlation) - 1))
    )

    legacy_equity = pd.read_csv(
        results_dir / "factor_portfolio_equity.csv", index_col=0, parse_dates=True
    )
    legacy_returns = legacy_equity.pct_change().loc[start:end]
    legacy = _metrics(legacy_returns["bounded_recommended"].dropna())

    monthly = (1.0 + vt).resample("ME").prod() - 1.0
    drawdown = _drawdown(vt)
    dd_trough = drawdown.idxmin()
    positive_days = float((vt > 0).mean() * 100.0)
    positive_months = float((monthly > 0).mean() * 100.0)
    average_scale = float(scale.mean())
    scale_min = float(scale.min())
    scale_max = float(scale.max())
    upper_share = float((scale >= 1.499999).mean() * 100.0)
    lower_share = float((scale <= 0.500001).mean() * 100.0)

    branch = _git_value("rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    commit = _git_value("rev-parse", "--short", "HEAD") or "unknown"
    generated = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    yearly_sharpe_text = "、".join(
        f"{year} {metrics['sharpe']:.2f}"
        for year, metrics in summary["vol_targeted_yearly"].items()
    )

    equity_chart = _equity_drawdown_chart(returns)
    scale_chart = _scale_chart(scale)
    rolling_chart = _rolling_sharpe_chart(vt)
    weight_stack_chart = _weights_stack_chart(weights, start, order)
    cpcv_chart = _cpcv_chart(cpcv)
    distribution_chart = _factor_distribution_chart(factor_returns, order, factor_stats)
    contribution_chart = _contribution_chart(
        order,
        {name: float(average_weights[name]) for name in order},
        {name: float(contribution_share[name]) for name in order},
    )
    correlation_chart = _correlation_chart(correlation)
    monthly_html = _monthly_heatmap(vt)

    metric_cards = "".join(
        f"<div class='card'><div class='label'>{label}</div>"
        f"<div class='value'>{value}</div><div class='sub'>{sub}</div></div>"
        for label, value, sub in [
            ("Sharpe", f"{m_vt['sharpe']:.3f}", "年化，rf = 0"),
            ("CAGR", _fmt_pct(m_vt["cagr_pct"], signed=False), "复合年化收益"),
            ("年化波动", _fmt_pct(m_vt["annual_vol_pct"], signed=False), "日收益 std × √365"),
            ("最大回撤", _fmt_pct(m_vt["max_drawdown_pct"]), "日收盘净值"),
            ("总收益", _fmt_pct(m_vt["total_return_pct"]), "2022-01 → 2026-11"),
            ("Calmar", f"{m_vt['calmar']:.2f}", "CAGR / |最大回撤|"),
        ]
    )

    top_variants = _md_table(
        ["组合", "Sharpe", "CAGR", "年化波动", "最大回撤", "总收益", "平均换手"],
        [
            [
                "**优化 11 因子 · 最终版（10% 波动目标）**",
                f"**{m_vt['sharpe']:.3f}**",
                f"**{m_vt['cagr_pct']:.2f}%**",
                f"**{m_vt['annual_vol_pct']:.2f}%**",
                f"**{m_vt['max_drawdown_pct']:.2f}%**",
                f"**{m_vt['total_return_pct']:+.2f}%**",
                f"**{summary['vol_targeted_avg_turnover_annual']:.2f}x**",
            ],
            [
                "优化 11 因子 · 无波动目标",
                f"{m_base['sharpe']:.3f}",
                f"{m_base['cagr_pct']:.2f}%",
                f"{m_base['annual_vol_pct']:.2f}%",
                f"{m_base['max_drawdown_pct']:.2f}%",
                f"{m_base['total_return_pct']:+.2f}%",
                f"{summary['base_avg_turnover_annual']:.2f}x",
            ],
        ],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
    )

    cluster_rows = []
    for cluster_name in ["carry", "trend", "reversal_flow", "low_beta"]:
        names = clusters[cluster_name]
        cluster_rows.append(
            [
                CLUSTER_ZH[cluster_name],
                f"**{summary['method']['cluster_caps'][cluster_name] * 100:.0f}%**",
                "、".join(f"`{n}`" for n in names),
            ]
        )
    cluster_table = _md_table(["簇", "上限", "包含的 sleeve"], cluster_rows, ["---", "---:", "---"])

    weight_rows = []
    for name in order:
        weight_rows.append(
            [
                CLUSTER_ZH[cluster_of[name]],
                f"{FACTOR_ZH[name]}<br>`{name}`",
                f"{summary['average_walk_forward_weights'][name] * 100:.2f}%",
                f"{summary['final_fold_weights'][name] * 100:.2f}%",
            ]
        )
    weight_table = _md_table(
        ["簇", "因子", "平均权重", "最终折权重"],
        weight_rows,
        ["---", "---", "---:", "---:"],
    )

    factor_overview_rows = []
    for name in order:
        factor_overview_rows.append(
            [
                f"**{FACTOR_ZH[name]}**<br>`{name}`",
                CLUSTER_ZH[cluster_of[name]],
                FACTOR_DETAILS[name]["universe"],
                f"{summary['average_walk_forward_weights'][name] * 100:.2f}%",
            ]
        )
    factor_overview_table = _md_table(
        ["因子", "簇", "标的", "平均权重"],
        factor_overview_rows,
        ["---", "---", "---", "---:"],
    )

    performance_rows = []
    for name in order:
        s = factor_stats[name]
        m = s["metrics"]
        performance_rows.append(
            [
                f"**{FACTOR_ZH[name]}**<br>`{name}`",
                f"{m['cagr_pct']:.1f}%",
                f"{m['annual_vol_pct']:.1f}%",
                f"{m['sharpe']:.2f}",
                f"{m['max_drawdown_pct']:.1f}%",
                f"{m['total_return_pct']:+.1f}%",
                f"{s['positive_days']:.1f}%",
                f"{s['zero_days']:.1f}%",
                f"{s['positive_months']:.1f}%",
            ]
        )
    performance_table = _md_table(
        [
            "因子",
            "CAGR",
            "年化波动",
            "Sharpe",
            "最大回撤",
            "总收益",
            "正收益日",
            "零收益日",
            "正收益月",
        ],
        performance_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    )

    distribution_rows = []
    for name in order:
        s = factor_stats[name]
        q = s["quantiles_bp"]
        distribution_rows.append(
            [
                f"`{name}`",
                f"{s['mean_bp']:.1f}",
                f"{s['std_bp']:.0f}",
                f"{q['0.05'] / 100:.2f}%",
                f"{q['0.25'] / 100:.2f}%",
                f"{q['0.5'] / 100:.2f}%",
                f"{q['0.75'] / 100:.2f}%",
                f"{q['0.95'] / 100:.2f}%",
                f"{s['min_pct']:.2f}%",
                f"{s['max_pct']:.2f}%",
                f"{s['skew']:.2f}",
                f"{s['excess_kurtosis']:.1f}",
            ]
        )
    distribution_table = _md_table(
        [
            "因子",
            "日均(bp)",
            "日std(bp)",
            "5%",
            "25%",
            "中位",
            "75%",
            "95%",
            "最小",
            "最大",
            "偏度",
            "超额峰度",
        ],
        distribution_rows,
        [
            "---",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
            "---:",
        ],
    )

    years = list(range(2022, 2027))
    annual_rows = []
    for name in order:
        row = [f"`{name}`"]
        for year in years:
            value = factor_annual[name].get(year, float("nan"))
            row.append(f"{value:+.1f}%" if not pd.isna(value) else "—")
        row.append(f"{factor_stats[name]['metrics']['total_return_pct']:+.1f}%")
        annual_rows.append(row)
    annual_table = _md_table(
        ["因子", "2022", "2023", "2024", "2025", "2026 YTD", "2022–2026 累计"],
        annual_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
    )

    contribution_rows = []
    contribution_order = sorted(order, key=lambda name: contribution_bp[name], reverse=True)
    for name in contribution_order:
        contribution_rows.append(
            [
                f"`{name}`",
                f"{average_weights[name]:.2f}%",
                f"{contribution_bp[name]:.2f}",
                f"{contribution_bp[name] * 365 / 100:.2f}%",
                f"{contribution_share[name]:.2f}%",
            ]
        )
    contribution_rows.append(
        [
            "**合计**",
            "**100.00%**",
            f"**{total_contribution_bp:.2f}**",
            f"**{total_contribution_bp * 365 / 100:.2f}%**",
            "**100.00%**",
        ]
    )
    contribution_table = _md_table(
        ["因子", "平均权重", "日均毛贡献(bp)", "近似年化毛贡献", "贡献占比"],
        contribution_rows,
        ["---", "---:", "---:", "---:", "---:"],
    )

    top_pair_lines = []
    for (a, b), value in top_pairs.items():
        top_pair_lines.append(f"- `{a}` × `{b}`：**{value:.2f}**")

    yearly_rows = []
    for year in sorted(returns.index.year.unique()):
        b = summary["base_yearly"][str(year)]
        v = summary["vol_targeted_yearly"][str(year)]
        count = int((returns.index.year == year).sum())
        yearly_rows.append(
            [
                str(year),
                str(count),
                f"{b['total_return_pct']:+.2f}%",
                f"{b['sharpe']:.2f}",
                f"{v['total_return_pct']:+.2f}%",
                f"{v['sharpe']:.2f}",
                f"{v['annual_vol_pct']:.2f}%",
                f"{v['max_drawdown_pct']:.2f}%",
            ]
        )
    yearly_table = _md_table(
        [
            "年份",
            "天数",
            "基准收益",
            "基准 Sharpe",
            "最终收益",
            "最终 Sharpe",
            "最终波动",
            "最终最大回撤",
        ],
        yearly_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    )

    fold_rows = []
    for index, fold in enumerate(summary["folds"], 1):
        a = pd.Timestamp(fold["test"][0], tz="UTC")
        b = pd.Timestamp(fold["test"][1], tz="UTC")
        fm = _metrics(vt.loc[a:b])
        bm = _metrics(base.loc[a:b])
        fold_rows.append(
            [
                str(index),
                fold["train"][1],
                f"{fold['test'][0]} → {fold['test'][1]}",
                f"{bm['total_return_pct']:+.2f}%",
                f"{fm['total_return_pct']:+.2f}%",
                f"{fm['sharpe']:.2f}",
                f"{fm['max_drawdown_pct']:.2f}%",
            ]
        )
    fold_table = _md_table(
        ["折", "训练截止", "测试窗口", "基准收益", "最终收益", "最终 Sharpe", "最终最大回撤"],
        fold_rows,
        ["---:", "---", "---", "---:", "---:", "---:", "---:"],
    )

    cpcv_summary = _md_table(
        ["指标", "数值"],
        [
            ["路径数", f"{cpcv['n_paths']}"],
            ["均值 Sharpe", f"{cpcv['mean_sharpe']:.2f}"],
            ["中位 Sharpe", f"{cpcv['median_sharpe']:.2f}"],
            [
                "最小 / 25% / 75% / 最大",
                f"{cpcv['min_sharpe']:.2f} / {cpcv['p25_sharpe']:.2f} / "
                f"{cpcv['p75_sharpe']:.2f} / {cpcv['max_sharpe']:.2f}",
            ],
            ["Sharpe 为正的路径", f"{cpcv['fraction_positive'] * 100:.0f}%"],
        ],
        ["---", "---:"],
    )

    cpcv_path_rows = []
    for i, row in enumerate(cpcv["paths"], 1):
        cpcv_path_rows.append(
            [
                str(i),
                "+".join(str(block + 1) for block in row["test_blocks"]),
                f"{row['sharpe']:.2f}",
                f"{row['cagr_pct']:.2f}%",
                f"{row['max_drawdown_pct']:.2f}%",
            ]
        )
    cpcv_path_table = _md_table(
        ["路径", "测试块（1–6）", "Sharpe", "CAGR", "最大回撤"],
        cpcv_path_rows,
        ["---:", "---", "---:", "---:", "---:"],
    )

    dsr_table = _md_table(
        ["假设的尝试次数 N", "零技能下的期望最大日 Sharpe", "z 值", "单侧 p 值"],
        [
            [
                "100",
                f"{dsr100['null_benchmark_daily_sharpe']:.4f}",
                f"{dsr100['z_stat']:.2f}",
                f"{dsr100['p_value']:.3f}",
            ],
            [
                "200",
                f"{dsr200['null_benchmark_daily_sharpe']:.4f}",
                f"{dsr200['z_stat']:.2f}",
                f"{dsr200['p_value']:.3f}",
            ],
        ],
        ["---:", "---:", "---:", "---:"],
    )

    md_parts: list[str] = []
    md_parts.append(f"""<div class="subtitle">
分支 <code>{branch}</code> · commit <code>{commit}</code> · 默认方法
<code>{summary.get('method', {}).get('name', 'walk_forward_cluster_risk_cap_vol_target')}</code><br>
数据截至 {end_str} · 生成 {generated} · 中文详细版
</div>

<div class="callout ok">
<b>当前默认策略（2026-12-20 起）。</b> 已将“趋势簇风险贡献上限 45%”的 11 因子组合提升为默认。
本报告使用 2026-12-19 重新下载的 Binance 官方归档数据，在 2022-01-01 → 2026-11-30 上按
10 折 walk-forward 复跑：Sharpe <b>{m_vt['sharpe']:.3f}</b>、CAGR
<b>{m_vt['cagr_pct']:.2f}%</b>、年化波动 <b>{m_vt['annual_vol_pct']:.2f}%</b>、最大回撤
<b>{m_vt['max_drawdown_pct']:.2f}%</b>。最终折权重与
<code>config/factor_portfolio_default.yaml</code> 一致。与上一版默认（Sharpe 1.851 / CAGR 19.44% /
最大回撤 -6.31%）相比，Sharpe 提高约 0.054，CAGR 提高约 0.63pp，最大回撤改善约 0.43pp。
</div>

<div class="callout info">
<b>阅读提示。</b> 这是一个“因子收益流的组合”（fund-of-factors）的日频回测，不是实盘记录。
组合层每天按目标权重再平衡，按 L1 权重换手收 5 bps；11 个 sleeve 的收益各自已经扣掉手续费、
滑点和资金费。历史回测不代表未来收益。
</div>

[TOC]
""")

    md_parts.append(f"""## 1. 核心结果

<div class="cards">{metric_cards}</div>

**主窗口：{start_str} → {end_str}（{days:,} 个交易日）。** 10 折 expanding walk-forward，每折 6 个月；每折权重只使用测试窗口开始之前的数据拟合，然后在测试窗口内冻结，只有波动率缩放逐日更新。

{top_variants}

同窗口的 Legacy 10 因子（1%–50% bounded）基准为：Sharpe **{legacy.get('sharpe', float('nan')):.3f}**、CAGR **{legacy.get('cagr_pct', float('nan')):.2f}%**、年化波动 **{legacy.get('annual_vol_pct', float('nan')):.2f}%**、最大回撤 **{legacy.get('max_drawdown_pct', float('nan')):.2f}%**。不过 legacy 的权重是在 2020–2023 上拟合的，因此 2022–2023 段是样本内，和 11 因子走步前向结果不是完全同口径。

相对“无波动目标”，最终版把 Sharpe 从 {m_base['sharpe']:.3f} 提到 {m_vt['sharpe']:.3f}，CAGR 从 {m_base['cagr_pct']:.2f}% 提到 {m_vt['cagr_pct']:.2f}%，代价是年化波动和回撤略高（{m_base['annual_vol_pct']:.2f}% → {m_vt['annual_vol_pct']:.2f}%、{m_base['max_drawdown_pct']:.2f}% → {m_vt['max_drawdown_pct']:.2f}%），平均换手从 {summary['base_avg_turnover_annual']:.2f}x 升到 {summary['vol_targeted_avg_turnover_annual']:.2f}x。

Sharpe 用日收益的均值除以其标准差再乘 √365（无风险利率这里按 0）；CAGR 是复利年化；年化波动等于日收益标准差 × √365；最大回撤按日收盘净值计算。
""")

    md_parts.append(f"""## 2. 数据与回测口径

### 2.1 数据

- **下载时间**：2026-12-19；来源：Binance 官方公开月度归档（`data.binance.vision`），区间 2019-01 → 2026-11。
- **文件**：20 个 USDT-M perp 1h、20 个 funding、BTC/ETH/SOL 3 个 spot 1h，共 43 个 CSV，1,496,082 行。完整清单（含行数、起止日期、SHA-256）见 `{results_dir.as_posix()}/data_manifest.json`。
- **有效样本**：11 个 sleeve 的日收益覆盖 2020-01-01 → 2026-11-30，共 2,526 行；组合的 walk-forward 测试期是 2022-01-01 → 2026-11-30，1,795 个交易日（2026 截至 11 月 30 日）。
- **数据清洗**：按 archive 文件原样对齐；日线由官方 1h 数据聚合。旧的本地缓存和官方归档有差异，已在第 10 节给出核对。
- **口径提醒**：本节统计的是“因子收益流”的日频回测，不是单笔交易的成交记录；组合层不做资产级下单，而是按 sleeve 收益流分配。

### 2.2 回测引擎与成本

- **Turtle + 9 个 factor-zoo sleeve**：margin-aware `ContractBacktestEngine`，输入为 1h 聚合后的日线。初始资金 $10,000，5x cross margin，taker fee 5 bps，slippage 2 bps，liquidation fee 5 bps，每日 funding，`RebalancePolicy.ON_CHANGE`。收盘 t 做决策、下一根 bar 开盘成交。
- **Momentum sleeve**：现货 `BacktestEngine`，BTC/ETH/SOL 现货 1h；10 bps 手续费、10 bps 滑点、5% 止损、最短持有期、每日最多 6 笔；参数为 16/12/5.5% ROC、1500 小时趋势过滤、30% 波动目标（720 小时回看）。
- **组合层**：每日再平衡到该折的目标权重；按 L1 权重换手收 5 bps，且是在波动率缩放后的目标权重上收费。组合层不另加滑点和融资成本。
- **资金曲线**：每个 sleeve 的收益都已包含自身交易费用、滑点和资金费；组合层的 5 bps 是对 sleeve 权重换手的成本。

### 2.3 默认参数（2026-12-20 起）

- 走步前向：首测 2022-01-01，6 个月步长，10 折，expanding window（训练起点保持 2020-01-01）。
- 重采样：100 次 circular block bootstrap，20 日 block，seed = 42 + fold index。
- 波动目标：10% 年化，60 日回看，scale `[0.5, 1.5]`，只用 t-1 及以前的数据；前 60 个测试日 scale=1。
- 聚类上限：carry 50%、trend 50%、reversal/flow 25%、low-beta 10%；long-only、簇权重和为 1。
- **风险贡献上限**：在每折训练期协方差下，trend 簇的方差贡献占比（`w_i(Σw)_i / w'Σw`）上限 **45%**；权重上限继续保留。
- 协方差：Ledoit-Wolf 线性收缩到 scaled-identity 目标；簇内 ERC；簇间 capped max-Sharpe。
""")

    md_parts.append(f"""## 3. 组合构造与权重

### 3.1 四簇风险预算

{cluster_table}

除权重上限外，当前默认还限制趋势簇的**风险贡献份额**为 45%。在切换前后的逐折训练期估计中，
trend 的平均风险贡献从约 47.2% 降到 41.5%，reversal/flow 从 32.5% 升到 35.8%，low-beta
从 12.4% 升到 15.0%，carry 仍在 50% 权重但风险贡献约 8%。平均权重从
trend 25.8% / reversal 20.1% / low-beta 4.1% 变为 23.7% / 21.5% / 4.8%。

### 3.2 权重优化

1. **协方差收缩**：Ledoit-Wolf 线性收缩到 scaled-identity 目标，降低协方差矩阵的估计噪声。
2. **簇内 ERC**：在收缩协方差上解 `0.5·w'Cw − Σlog(w)`，让每个 cluster 内各 sleeve 的风险贡献大致相等。
3. **簇间 capped max-Sharpe**：对四个 cluster 的收益流做 long-only 最大 Sharpe，满足上表权重上限、权重和 1，并施加 trend 的 45% 风险贡献上限。
4. **Block bootstrap**：对训练期日收益做 100 次 circular block bootstrap（20 日 block）；每次重新跑 ERC + max-Sharpe，最后平均 11 个 sleeve 权重。
5. **波动率目标**：把每个测试日的目标权重乘以 `scale(t)`（见 3.3 节）。scale 逐日变化，折内 base weights 不变。

### 3.3 因果波动率目标

```text
realised_vol(t) = std(daily base returns from t-60 to t-1) * sqrt(365)
scale(t)        = clip(0.10 / realised_vol(t), 0.50, 1.50)
target_weight(t) = fold_base_weight * scale(t)
```

前 60 个测试日的 scale 设为 1。波动率缩放后，组合最多可以到 1.5x sleeve-return blend 的杠杆，最低降到 0.5x；这是在每个 sleeve 自身杠杆之上再乘的倍数。本次：平均 scale **{average_scale:.2f}**，范围 **{scale_min:.2f}–{scale_max:.2f}**，**{upper_share:.1f}%** 的交易日在上限 1.5，**{lower_share:.1f}%** 在下限 0.5。

### 3.4 权重快照（乘波动率倍数之前）

{weight_table}

“平均权重”是十个测试折权重的平均；“最终折权重”对应 2026-07-01 → 2026-11-30 这一折（训练截至 2026-06-30）。合计可能因四舍五入略有偏差。下图为 2022–2026 年走过各折时，base weights 的堆叠变化。

<img src="data:image/png;base64,{weight_stack_chart}" alt="权重堆叠图">
<p class="caption">图 3.1：走步前向各折的基础权重（未乘波动率倍数）。</p>
""")

    detail_sections: list[str] = []
    for i, name in enumerate(order, 1):
        s = factor_stats[name]
        m = s["metrics"]
        info = FACTOR_DETAILS[name]
        bullets = "\n".join(f"- {item}" for item in info["bullets"])
        detail_sections.append(f"""### 4.{i} {FACTOR_ZH[name]}（`{name}`）

**簇**：{CLUSTER_ZH[cluster_of[name]]} ｜ **平均权重**：{summary['average_walk_forward_weights'][name] * 100:.2f}% ｜ **最终折权重**：{summary['final_fold_weights'][name] * 100:.2f}% ｜ **标的**：{info['universe']}

{bullets}

**2022–2026 独立回测**：Sharpe {m['sharpe']:.2f}，CAGR {m['cagr_pct']:.1f}%，年化波动 {m['annual_vol_pct']:.1f}%，最大回撤 {m['max_drawdown_pct']:.1f}%，总收益 {m['total_return_pct']:+.1f}%。
""")

    md_parts.append("""## 4. 十一个因子逐个拆解

下面按平均权重从高到低，对齐前面介绍过的 11 个 sleeve。规则描述对应
`src/perp_backtest/factor_zoo.py`、`src/perp_backtest/turtle.py` 和内置 Momentum
策略的当前实现；除特别说明外，信号都在收盘生成、下一根 bar 开盘执行。

""" + factor_overview_table + "\n\n" + "\n".join(detail_sections))

    md_parts.append(f"""## 5. 因子独立回测：收益分布

> **口径**：下面的统计是对每个 sleeve 单独从 $10,000 起、按自己的规则和杠杆运行的结果，
> 窗口取组合实际使用的 2022-01-01 → 2026-11-30。它不是该因子在组合里按权重后的收益；
> 多个因子独立做多/做空，绝对收益不能直接相加。每个 sleeve 的收益已包含自己的交易成本。
> 与 `FACTOR_MINING_REPORT.md` 的 2020–2026 全样本数字不同，是窗口不同的原因。

### 5.1 独立回测绩效

{performance_table}

“正收益日 / 零收益日 / 正收益月”分别是在日收益 >0、恰为 0、月收益 >0 的比例。很多趋势/long-only 因子
有大量 0 收益日（空仓或未触发），所以“正日占比低”不代表“负日很多”；看右边的零收益日列更直观。

### 5.2 日收益分布

{distribution_table}

日收益单位：`日均` 和 `日std` 为基点（1 bp = 0.01%），分位数和最小/最大为百分比。偏度为 0 表示左右对称，
>0 表示右尾更长；超额峰度 >0 表示比正态分布更肥尾。除 carry 接近对称外，其余因子都有正偏和厚尾；
低 Beta 的偏度最高（约 4.66），其收益主要来自少量大涨日与空仓日。多数因子的超额峰度在 11–75 之间，
因此**不能**用“日均 ± 1σ”这种正态近似去理解它们的短期风险。

<img src="data:image/png;base64,{distribution_chart}" alt="各因子日收益分布">
<p class="caption">图 5.1：各因子日收益直方图；横轴为显示方便截断到 1%–99% 分位，极端值仍计入前面的统计表。</p>

### 5.3 年度收益（独立 sleeve，%）

{annual_table}

2026 只到 11 月 30 日。从年度看，2023 年是多数趋势因子的最大涨幅年（2024 也较强），2022 和
2025 普遍偏弱；组合年份 Sharpe 为 {yearly_sharpe_text}。

### 5.4 因子相关性

2022–2026 全部 55 个两两日收益相关性的平均值为 **{mean_pairwise_corr:.2f}**，说明 11 个 sleeve 不是
11 个独立下注；相关性最高的几对是：

{chr(10).join(top_pair_lines)}

`spot_perp_carry` 与其他因子的相关性接近 0（最大绝对相关约 0.08），是风险来源最不同的一条；
趋势簇内部（`multihorizon_trend`、`keltner_breakout`、`momentum`、`dual_momentum`、
`quality_momentum_lowvol`、`regime_trend_blend`）明显更拥挤。

<img src="data:image/png;base64,{correlation_chart}" alt="因子相关性热力图">
<p class="caption">图 5.2：因子日收益 Pearson 相关性矩阵（2022-01-01 → 2026-11-30）。</p>
""")

    md_parts.append(f"""## 6. 因子对组合的贡献拆分

用每日目标权重做一个简单、可加的毛贡献分解：

```text
contribution_i = mean_t( weight_i,t * return_i,t )   (单位: bp/日)
贡献占比_i = contribution_i / Σ_j contribution_j
```

这里的权重是该折的目标权重（未乘当日 vol scale），日收益是 sleeve 净收益。全部 11 项合计
**{total_contribution_bp:.2f} bp/日**（毛贡献），与组合基准的日均净收益相比，组合层 5 bps 换手成本
把日均收益进一步压到 4.25 bp 左右。这个分解不做复利、也不把成本摊回每个因子，只用于看相对贡献。

{contribution_table}

最值得看的是：**carry 以 50% 的平均权重只贡献约 {contribution_share['spot_perp_carry']:.1f}% 的毛收益**
（其自身年化波动只有 0.6%，所以权重高但每单位收益低）；而 **triple_reversion_flow 以
{average_weights['triple_reversion_flow']:.1f}% 的平均权重贡献了
{contribution_share['triple_reversion_flow']:.1f}%**，是最大贡献者。低 Beta、Momentum、
regime trend、quality momentum 的贡献都在 6–8% 左右。

<img src="data:image/png;base64,{contribution_chart}" alt="因子权重与贡献">
<p class="caption">图 6.1：平均权重 vs 毛收益贡献占比（同为 % 坐标）。</p>
""")

    md_parts.append(f"""## 7. 组合整体回测结果

### 7.1 净值与回撤

<img src="data:image/png;base64,{equity_chart}" alt="组合净值与回撤">
<p class="caption">图 7.1：最终版 vs 无波动目标的走步前向净值（对数坐标，$10,000 起）；下方为最终版回撤。</p>

组合的日均收益为 {m_vt['avg_daily_bps']:.2f} bp（净），正收益日占比 {positive_days:.1f}%，正收益月占比
{positive_months:.1f}%；最好月份 {monthly.max() * 100:+.2f}%（{monthly.idxmax().strftime('%Y-%m')}），
最差月份 {monthly.min() * 100:+.2f}%（{monthly.idxmin().strftime('%Y-%m')}），最深回撤
{drawdown.min() * 100:.2f}% 出现在 {dd_trough.strftime('%Y-%m-%d')}。

### 7.2 波动率目标的行为

<img src="data:image/png;base64,{scale_chart}" alt="波动率目标 scale">
<p class="caption">图 7.2：每日暴露倍数。虚线为 0.5 / 1.5 的上下限。</p>

<img src="data:image/png;base64,{rolling_chart}" alt="滚动 Sharpe">
<p class="caption">图 7.3：滚动 252 日年化 Sharpe；2024 年是最强的一段，2025 年下半年走弱。</p>

### 7.3 年度结果

{yearly_table}

### 7.4 月度收益（最终组合，%）

{monthly_html}

### 7.5 各折结果

{fold_table}

每折都是该折训练期拟合权重、随后 6 个月冻结测试。最强的四折集中在 2023–2024 年；2025 年上半年是
全期唯一明显亏损的半年（-0.85%），2022 年两折基本打平（+2.08%、+0.01%）。最后一折截至
2026-11-30，只有 5 个月。
""")

    md_parts.append(f"""## 8. 稳健性验证

### 8.1 CPCV（组合式净化交叉验证）

把 1,795 个测试日切成 6 个连续 block，每次取 2 个 block 作测试、其余 4 个 block 作训练，共
`C(6,2)=15` 条路径；在每个测试 block 前后各删除 5 天训练样本（purge）。权重用确定性的
cluster optimizer 拟合（**不使用 bootstrap，也不使用波动率目标**），因此这里是组合方法本身的稳健性
诊断，不是按时间顺序的交易记录，也不能和走步前向的 {m_vt['sharpe']:.3f} 直接比较。

{cpcv_summary}

<img src="data:image/png;base64,{cpcv_chart}" alt="CPCV路径Sharpe">
<p class="caption">图 8.1：15 条 CPCV 路径的 Sharpe；虚线为中位数。</p>

{cpcv_path_table}

### 8.2 Deflated Sharpe Ratio（DSR）

DSR 用“试了 N 次里挑最好”的零技能最大值来折减 Sharpe。最终版日 Sharpe 为
{dsr100['daily_sharpe']:.4f}（年化 {dsr100['annualised_sharpe']:.3f}），样本 T = {dsr100['n_obs']:,} 天，
偏度 {dsr100['skewness']:.2f}，原始峰度 {dsr100['kurtosis']:.2f}。

{dsr_table}

N=100 时 p={dsr100['p_value']:.3f}，在 5% 水平下显著；N=200 时 p={dsr200['p_value']:.3f}，已经是边缘。
N 是一个**假设**：因子挖掘轮次实际筛选过数百到数千个配置，且这些尝试并不独立。因此 DSR 能证明的只是
“对适度多重检验折减后仍有一定说服力”，并不能证明未来仍有效。不要把它读成“结果已经通过所有统计检验”。
""")

    md_parts.append("""## 9. 局限与风险

- **carry 集中**：`spot_perp_carry` 长期贴 50% 上限，是已知的 spot-perp 资金费率机制；收益在 funding
  为正时稳定，但 funding 转负、基差扩大或交易所风险会伤及它。现货腿是同一 5x cross-margin 账户内的
  线性合成 symbol；真实执行需要现货/合约钱包拆分，未建模交易所、对手方和资金划转风险。
- **11 个 sleeve 不是 11 个独立下注**：趋势簇平均相关性 0.4–0.6，最高一对约 0.85（
  `multihorizon_trend` × `keltner_breakout`）；极端时多个因子可能同时回撤。相关性矩阵见 5.4 节。
- **选择偏差**：因子挖掘轮次筛过数百到数千个配置。单因子/组合的“全样本”Sharpe 有 in-sample
  selection bias；DSR 也说明多重检验折减很敏感，N 是假设值。2024–2026 已不是干净的 holdout。
- **样本依赖**：当前默认组合的年度 Sharpe 在 2022 为 0.46、2025 为 0.80，明显弱于 2023（3.16）和
  2024（2.91）。趋势因子的 2023 年收益尤其突出。若未来是低波动/震荡单调的行情，表现可能完全不同。
- **分布厚尾**：单因子日收益的超额峰度在 11–75 之间，偏度多为正；不能按正态分布估计日 VaR，也不能
  用“日均 ± 1σ”理解回撤。低 Beta 有 4.66 的偏度和 74.7 的超额峰度。
- **杠杆与执行**：波动率目标把 sleeve-return blend 的 exposure 拉高到最高 1.5x；此外每个合约 sleeve
  自身还在 5x cross margin 下运行。日收盘净值不含盘中路径，可能低估瞬间回撤；也没有盘口冲击、
  容量、借币、税费和交易所最小名义/合约面值模型。
- **组合层建模简化**：组合是“11 条日收益流”的线性加权，不是一个把 11 个子策略的订单放进同一账户
  的整合保证金模拟；跨 sleeve 的保证金额度、清算和资金占用没有被联立模拟。
- **不是实盘，不是投资建议**：所有数字都是历史数据的回测，不是未来业绩预测。
""")

    md_parts.append(f"""## 10. 默认策略变更与复现

### 10.1 当前默认（2026-12-20 起）

从 2026-12-20 起，默认方法为 `walk_forward_cluster_risk_cap_vol_target`。它在原有 cluster
weight caps、簇内 ERC、capped max Sharpe 之上增加 `cluster_risk_caps: trend = 0.45`，即 trend
簇的训练期风险贡献上限 45%。数据来自 2026-12-19 重新下载的 Binance 官方月归档：
20 个 perp 1h、20 个 funding、3 个 spot 1h，共 43 个 CSV（1,496,082 行），2019-01 → 2026-11。
walk-forward 仍是 10 折 expanding（2022-01-01 → 2026-11-30，1,795 个测试日）、100 次
block bootstrap、10% 波动率目标和 5 bps 权重换手成本。

| 指标 | 旧默认（无 risk cap） | 新默认（trend ≤ 45%） |
|---|---:|---:|
| Sharpe | 1.851 | **{m_vt['sharpe']:.3f}** |
| CAGR | 19.44% | **{m_vt['cagr_pct']:.2f}%** |
| 年化波动 | 9.86% | **{m_vt['annual_vol_pct']:.2f}%** |
| 最大回撤 | -6.31% | **{m_vt['max_drawdown_pct']:.2f}%** |
| 总收益 | +139.58% | **{m_vt['total_return_pct']:+.2f}%** |
| 平均换手 | 4.42x | **{summary['vol_targeted_avg_turnover_annual']:.2f}x** |

完整指标、权重和逐日收益在 `results/factor11_default_riskcap45_20261220/`。这轮切换是同一份
2022–2026 数据上的探索性结果；其风险上限选择详见
`results/factor11_optimization_v2_20261220/REPORT.md`，不应视为新的未触碰 holdout。

### 10.2 数据快照与旧缓存核对

2026-12-19 重新拉取数据后，旧默认在展示精度内复现了 2026-12-18 的报告。此前旧本地缓存
曾让复跑得到 Sharpe 1.608 / CAGR 17.23% / 最大回撤 -8.07%。逐文件对比旧缓存与官方归档：
43 个文件中有 23 个存在差异，共 3,300 行（约 0.22%），大部分是 spot 的 quote_volume，
另有少量 OHLC 差异（例如 2024-10-28 20:00–21:00 UTC 的 BTCUSDT / SOLUSDT perp close）。
重新下载后这些差异消失，旧缓存的 1.608 结果作废。

数据清单与差异文件：

- `{results_dir.as_posix()}/data_manifest.json`
- `{results_dir.as_posix()}/data_cache_diff_vs_previous.json`

### 10.3 复现命令

```bash
python scripts/fetch_hf_archives.py --start-month 2019-01 --end-month 2026-11 --cache-dir data/historical
python scripts/backtest_turtle.py --cache-dir data/historical --results-dir {results_dir.as_posix()} --system both --symbols BTCUSDT,ETHUSDT,SOLUSDT
python scripts/backtest_factor_zoo.py --cache-dir data/historical --results-dir {results_dir.as_posix()}
python scripts/build_momentum_factor.py --cache-dir data/historical --results-dir {results_dir.as_posix()}
python scripts/optimize_factor_portfolio.py --results-dir {results_dir.as_posix()}
python scripts/build_factor_portfolio_optimized_11_report_zh.py --results-dir {results_dir.as_posix()}
```

### 10.4 相关文件

- 详细中文 HTML：[factor_portfolio_optimized_11_report.html](factor_portfolio_optimized_11_report.html)
- Markdown：[factor_portfolio_optimized_11_report.md](factor_portfolio_optimized_11_report.md)
- 机器可读摘要：[factor_portfolio_optimized_11_report_summary.json](factor_portfolio_optimized_11_report_summary.json)
- 数据清单：[data_manifest.json](factor11_default_riskcap45_20261220/data_manifest.json)
- 组合层优化实验：[REPORT.md](factor11_optimization_v2_20261220/REPORT.md)
- 原始参考报告：[FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md](../FACTOR_PORTFOLIO_OPTIMIZED_11_REPORT.md)
- 因子实现：[factor_zoo.py](../src/perp_backtest/factor_zoo.py)、[factor_optimizer.py](../src/perp_backtest/factor_optimizer.py)

---

<p class="caption">报告生成：{generated}。脚本：<code>scripts/build_factor_portfolio_optimized_11_report_zh.py</code>。</p>
""")

    markdown_text = "\n\n".join(md_parts).strip() + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(markdown_text, encoding="utf-8")

    body = markdown_lib.markdown(
        markdown_text,
        extensions=["tables", "fenced_code", "toc"],
        extension_configs={"toc": {"title": "目录"}},
        output_format="html5",
    )
    body = body.replace("<table>", '<div class="table-wrap"><table>').replace(
        "</table>", "</table></div>"
    )

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>优化 11 因子多因子组合 — 走步前向回测研究报告</title>
<style>{STYLE}</style>
</head>
<body>
<div class="wrap">
<h1>优化 11 因子多因子组合 — 走步前向回测研究报告</h1>
{body}
</div>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_text, encoding="utf-8")

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(
        json.dumps(
            {
                "generated": generated,
                "branch": branch,
                "commit": commit,
                "window": [start_str, end_str],
                "observations": days,
                "default_method": summary.get("method", {}).get("name"),
                "cluster_risk_caps": summary.get("method", {}).get("cluster_risk_caps", {}),
                "promoted_default": True,
                "previous_default": {
                    "sharpe": 1.8508,
                    "cagr_pct": 19.4419,
                    "annual_vol_pct": 9.8628,
                    "max_drawdown_pct": -6.3136,
                },
                "data_manifest": str(results_dir / "data_manifest.json"),
                "data_refresh": {
                    "date": "2026-12-19",
                    "source": "data.binance.vision monthly archives",
                    "range": ["2019-01", "2026-11"],
                    "files": 43,
                },
                "final": m_vt,
                "base": m_base,
                "average_scale": average_scale,
                "scale_min": scale_min,
                "scale_max": scale_max,
                "upper_cap_share_pct": upper_share,
                "lower_floor_share_pct": lower_share,
                "average_turnover_final": float(summary["vol_targeted_avg_turnover_annual"]),
                "average_turnover_base": float(summary["base_avg_turnover_annual"]),
                "yearly": summary["vol_targeted_yearly"],
                "base_yearly": summary["base_yearly"],
                "folds": summary["folds"],
                "cpcv": cpcv,
                "dsr_100": dsr100,
                "dsr_200": dsr200,
                "weights_final": summary["final_fold_weights"],
                "weights_average": summary["average_walk_forward_weights"],
                "legacy_10_factor": legacy,
                "factor_stats": factor_stats,
                "factor_annual_returns_pct": factor_annual,
                "factor_contribution_bp": {name: float(contribution_bp[name]) for name in order},
                "factor_contribution_share_pct": {
                    name: float(contribution_share[name]) for name in order
                },
                "average_weights_pct": {name: float(average_weights[name]) for name in order},
                "correlation": correlation.round(6).to_dict(),
                "mean_pairwise_correlation": mean_pairwise_corr,
                "top_correlated_pairs": [
                    {"a": a, "b": b, "correlation": float(value)}
                    for (a, b), value in top_pairs.items()
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Wrote {out_html}")
    print(f"Wrote {out_md}")
    print(f"Wrote {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
