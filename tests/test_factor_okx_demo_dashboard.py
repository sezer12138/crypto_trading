"""Tests for the read-only OKX demo dashboard snapshot builder (no network)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from factor_live.okx_demo_dashboard import (  # noqa: E402
    build_snapshot,
    load_equity_history,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _swap_raw(inst_id: str, ct_val: str, lot: str = "0.1", min_size: str = "0.1") -> dict:
    return {
        "instId": inst_id,
        "state": "live",
        "ctType": "linear",
        "settleCcy": "USDT",
        "ctVal": ct_val,
        "ctValCcy": inst_id.split("-")[0],
        "lotSz": lot,
        "minSz": min_size,
        "tickSz": "0.1",
    }


class FakeOKXDashboardClient:
    """Read-only fake for the dashboard snapshot builder."""

    def __init__(self):
        self.equity = "10000"
        self.usdt_available = "5000"
        self.positions: list[dict] = []

    def get_account_config(self):
        return {"acctLv": "3", "posMode": "net_mode", "perm": "read_only,trade"}

    def get_account_balance(self):
        return {
            "totalEq": self.equity,
            "adjEq": "",
            "imr": "",
            "mmr": "",
            "upl": "12.5",
            "details": [
                {
                    "ccy": "USDT",
                    "eq": self.usdt_available,
                    "cashBal": self.usdt_available,
                    "availBal": self.usdt_available,
                },
                {
                    "ccy": "BTC",
                    "eq": "0.5",
                    "cashBal": "0.5",
                    "availBal": "0.4",
                },
            ],
        }

    def get_positions(self, inst_type="SWAP"):
        return list(self.positions)

    def get_instruments(self, inst_type="SWAP", inst_id=None):
        if inst_type == "SPOT":
            return {}
        return {
            "BTC-USDT-SWAP": _swap_raw("BTC-USDT-SWAP", "0.01"),
            "ETH-USDT-SWAP": _swap_raw("ETH-USDT-SWAP", "0.1"),
        }

    def get_mark_prices(self, inst_type="SWAP"):
        return {"BTC-USDT-SWAP": 100.0, "ETH-USDT-SWAP": 50.0}

    def get_ticker_price(self, inst_id):
        return {"BTC-USDT": 100.0, "ETH-USDT": 50.0}.get(inst_id, 0.0)

    def get_open_orders(self, inst_type="SWAP"):
        return []


def _write_inputs(root: Path, *, last_plan_equity: float = 10000.0) -> None:
    shadow = root / "shadow"
    state_dir = root / "okx"
    (shadow / "symbol_targets").mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    (shadow / "state.json").write_text(
        json.dumps(
            {
                "last_decision_date": "2026-12-19",
                "next_target_date": "2026-12-20",
                "last_scale": 1.0,
                "equity": 10000.0,
            }
        )
    )
    pd.DataFrame(
        {
            "futures_weight": [0.1, -0.05, -0.01],
            "spot_weight": [0.05, 0.0, 0.0],
        },
        index=["BTCUSDT", "ETHUSDT", "APTUSDT"],
    ).to_csv(shadow / "symbol_targets" / "target_2026-12-20.csv")
    (state_dir / "okx_demo_last_plan.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-12-20T12:00:00+00:00",
                "shadow_target_date": "2026-12-20",
                "includes_spot_carry": True,
                "equity": last_plan_equity,
                "risk_scale": 1.0,
                "target_gross": 0.16,
                "plan": {
                    "target_net": 0.04,
                    "n_orders": 1,
                    "unallocated_weight_abs": 0.01,
                    "skipped": [
                        {
                            "symbol": "APT-USDT-SWAP",
                            "reason": "unavailable_in_demo",
                            "target_weight": -0.01,
                        }
                    ],
                    "orders": [
                        {
                            "symbol": "BTC-USDT-SWAP",
                            "side": "BUY",
                            "quantity": 1000.0,
                            "order_notional": 1000.0,
                        }
                    ],
                },
                "spot_plan": {
                    "plan": {
                        "n_orders": 1,
                        "orders": [
                            {
                                "symbol": "BTC-USDT",
                                "side": "BUY",
                                "quantity": 5.0,
                                "order_notional": 500.0,
                            }
                        ],
                    }
                },
            }
        )
    )


def test_snapshot_merges_account_positions_targets_and_plan(tmp_path) -> None:
    _write_inputs(tmp_path)
    client = FakeOKXDashboardClient()
    client.positions = [
        {
            "instId": "BTC-USDT-SWAP",
            "posSide": "net",
            "pos": "200",
            "markPx": "100",
            "upl": "3.5",
            "lever": "5",
            "imr": "20",
            "mmr": "4",
        }
    ]
    snapshot = build_snapshot(
        client,
        state_dir=tmp_path / "okx",
        shadow_dir=tmp_path / "shadow",
    )
    assert snapshot["account"]["equity"] == pytest.approx(10000.0)
    assert snapshot["account"]["position_mode"] == "net_mode"
    assert snapshot["account"]["open_orders"] == 0
    assert snapshot["account"]["initial_margin_usd"] == pytest.approx(20.0)
    assert snapshot["account"]["margin_utilization"] == pytest.approx(0.002)

    by_symbol = {row["symbol"]: row for row in snapshot["positions"]}
    btc = by_symbol["BTC-USDT-SWAP"]
    assert btc["contracts"] == pytest.approx(200.0)
    assert btc["notional"] == pytest.approx(200.0 * 100.0 * 0.01)
    assert btc["actual_weight"] == pytest.approx(0.02)
    assert btc["target_weight"] == pytest.approx(0.1)
    assert btc["unrealized_pnl"] == pytest.approx(3.5)
    assert btc["leverage"] == pytest.approx(5.0)
    assert btc["target_qty"] == pytest.approx(1000.0)
    assert by_symbol["APT-USDT-SWAP"]["status"] == "unavailable_in_demo"
    assert snapshot["targets"]["n_unavailable"] == 1
    assert snapshot["targets"]["unavailable"] == ["APT-USDT-SWAP"]

    spot = snapshot["spot"]["rows"][0]
    assert spot["symbol"] == "BTC-USDT"
    assert spot["qty"] == pytest.approx(0.5)
    assert spot["available"] == pytest.approx(0.4)
    assert spot["target_qty"] == pytest.approx(5.0)
    assert spot["qty_gap"] == pytest.approx(4.5)

    plan = snapshot["last_plan"]
    assert plan["n_orders"] == 1
    assert plan["n_spot_orders"] == 1
    assert [order["venue"] for order in plan["orders"]] == ["swap", "spot"]
    assert plan["skipped"][0]["reason"] == "unavailable_in_demo"


def test_snapshot_creates_baseline_from_last_plan_and_appends_history(tmp_path) -> None:
    _write_inputs(tmp_path, last_plan_equity=9900.0)
    client = FakeOKXDashboardClient()
    client.equity = "10000"
    first = build_snapshot(client, state_dir=tmp_path / "okx", shadow_dir=tmp_path / "shadow")
    baseline_path = tmp_path / "okx" / "equity_baseline.json"
    baseline = json.loads(baseline_path.read_text())
    assert baseline["total_equity_usd"] == pytest.approx(9900.0)
    assert baseline["launched_at"] == "2026-12-20T12:00:00+00:00"
    assert first["pnl"]["since_launch_pnl_usd"] == pytest.approx(100.0)
    assert first["pnl"]["since_launch_pnl_pct"] == pytest.approx(100.0 / 9900.0)

    rows = load_equity_history(tmp_path / "okx")
    assert len(rows) == 2  # baseline anchor + first snapshot
    assert rows[0]["pnl_usd"] == "0.0"
    assert rows[1]["equity_usd"] == "10000.0"

    client.equity = "10100"
    second = build_snapshot(client, state_dir=tmp_path / "okx", shadow_dir=tmp_path / "shadow")
    assert second["pnl"]["baseline_total_equity"] == pytest.approx(9900.0)
    assert second["pnl"]["since_launch_pnl_usd"] == pytest.approx(200.0)
    rows = load_equity_history(tmp_path / "okx")
    assert len(rows) == 3
    assert rows[-1]["equity_usd"] == "10100.0"


def test_snapshot_creates_baseline_from_equity_when_no_plan_exists(tmp_path) -> None:
    shadow = tmp_path / "shadow"
    (shadow / "symbol_targets").mkdir(parents=True)
    (shadow / "state.json").write_text(json.dumps({"next_target_date": "2026-12-20"}))
    client = FakeOKXDashboardClient()
    snapshot = build_snapshot(client, state_dir=tmp_path / "okx", shadow_dir=shadow)
    baseline = json.loads((tmp_path / "okx" / "equity_baseline.json").read_text())
    assert baseline["total_equity_usd"] == pytest.approx(10000.0)
    assert snapshot["pnl"]["since_launch_pnl_usd"] == pytest.approx(0.0)
    assert snapshot["last_plan"]["orders"] == []
    assert snapshot["positions"] == []


def test_dashboard_modules_do_not_import_binance_clients() -> None:
    for relative in (
        "src/factor_live/okx_demo_dashboard.py",
        "scripts/run_factor_okx_demo_dashboard.py",
    ):
        tree = ast.parse((PROJECT_ROOT / relative).read_text())
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        assert not any("binance" in name.lower() for name in imported), relative


def test_snapshot_uses_effective_weights_and_exposes_substitutions(tmp_path) -> None:
    _write_inputs(tmp_path)
    plan_path = tmp_path / "okx" / "okx_demo_last_plan.json"
    payload = json.loads(plan_path.read_text())
    payload["substitutions"] = [
        {
            "missing_symbol": "APTUSDT",
            "substitute_symbol": "SUIUSDT",
            "side": "short",
            "weight": -0.01,
            "rank": 3,
            "ranking_date": "2026-12-20",
        }
    ]
    payload["effective_futures_weights"] = {"BTCUSDT": 0.2, "ETHUSDT": -0.05}
    plan_path.write_text(json.dumps(payload))

    snapshot = build_snapshot(
        FakeOKXDashboardClient(),
        state_dir=tmp_path / "okx",
        shadow_dir=tmp_path / "shadow",
    )
    by_symbol = {row["symbol"]: row for row in snapshot["positions"]}
    assert by_symbol["BTC-USDT-SWAP"]["target_weight"] == pytest.approx(0.2)
    assert "APT-USDT-SWAP" not in by_symbol
    assert snapshot["targets"]["n_unavailable"] == 0
    assert snapshot["last_plan"]["substitutions"][0]["substitute_symbol"] == "SUIUSDT"
