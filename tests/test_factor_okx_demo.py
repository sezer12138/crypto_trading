"""Tests for the OKX demo execution lane (no network)."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from factor_live.okx_demo import (  # noqa: E402
    available_balance,
    net_swap_positions,
    normalize_balance,
    okx_spot_inst_id,
    okx_swap_inst_id,
    plan_spot_rebalance,
    plan_swap_rebalance,
)
from factor_live.okx_demo_client import (  # noqa: E402
    OKXDemoAPIError,
    OKXDemoClient,
    auth_error_hint,
    client_from_env,
    format_size,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_runner():
    path = PROJECT_ROOT / "scripts" / "run_factor_okx_demo.py"
    spec = importlib.util.spec_from_file_location("run_factor_okx_demo", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class RecordingSession:
    def __init__(self, payload=None):
        self.payload = payload or {"code": "0", "data": []}
        self.calls: list[dict] = []

    def request(self, method, url, headers=None, data=None, timeout=None):
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": headers or {},
                "data": data,
                "timeout": timeout,
            }
        )
        return FakeResponse(self.payload)


# ----------------------------------------------------------- client tests
def test_client_signature_matches_okx_known_vector() -> None:
    client = OKXDemoClient(api_key="key", api_secret="secret", passphrase="pass")
    assert (
        client._signature(
            "2020-12-08T09:08:57.715Z",
            "GET",
            "/api/v5/account/balance?ccy=BTC",
            "",
        )
        == "wpDvCwYCprcMQsQkxWJiWy+YADoQE4ep+OEKKLimMoY="
    )


def test_every_request_is_signed_demo_only_and_query_is_signed() -> None:
    session = RecordingSession({"code": "0", "data": [{"totalEq": "1"}]})
    client = OKXDemoClient(api_key="key", api_secret="secret", passphrase="pass", session=session)
    client.get_account_balance()
    call = session.calls[0]
    headers = call["headers"]
    parsed = urlparse(call["url"])
    assert parsed.path == "/api/v5/account/balance"
    assert headers["x-simulated-trading"] == "1"
    assert headers["OK-ACCESS-KEY"] == "key"
    assert headers["OK-ACCESS-PASSPHRASE"] == "pass"
    signed_path = parsed.path + ("?" + parsed.query if parsed.query else "")
    assert headers["OK-ACCESS-SIGN"] == client._signature(
        headers["OK-ACCESS-TIMESTAMP"], "GET", signed_path, ""
    )
    assert call["method"] == "GET"

    session.calls.clear()
    client.get_order("BTC-USDT-SWAP", "cid1")
    parsed = urlparse(session.calls[0]["url"])
    assert parse_qs(parsed.query) == {
        "instId": ["BTC-USDT-SWAP"],
        "clOrdId": ["cid1"],
    }
    assert session.calls[0]["headers"]["OK-ACCESS-SIGN"] == client._signature(
        session.calls[0]["headers"]["OK-ACCESS-TIMESTAMP"],
        "GET",
        parsed.path + "?" + parsed.query,
        "",
    )


def test_swap_market_order_body_is_contract_based_and_signed() -> None:
    session = RecordingSession(
        {"code": "0", "data": [{"ordId": "99", "clOrdId": "cid1", "sCode": "0"}]}
    )
    client = OKXDemoClient(api_key="key", api_secret="secret", passphrase="pass", session=session)
    row = client.place_market_order("BTC-USDT-SWAP", "buy", "3.5", "cid1")
    assert row["ordId"] == "99"
    call = session.calls[0]
    assert call["method"] == "POST"
    assert urlparse(call["url"]).path == "/api/v5/trade/order"
    body = json.loads(call["data"])
    assert body == {
        "instId": "BTC-USDT-SWAP",
        "tdMode": "cross",
        "side": "buy",
        "ordType": "market",
        "sz": "3.5",
        "clOrdId": "cid1",
    }
    assert "posSide" not in body
    assert call["headers"]["OK-ACCESS-SIGN"] == client._signature(
        call["headers"]["OK-ACCESS-TIMESTAMP"], "POST", "/api/v5/trade/order", call["data"]
    )


def test_set_position_mode_body() -> None:
    session = RecordingSession({"code": "0", "data": [{"posMode": "net_mode"}]})
    client = OKXDemoClient(api_key="key", api_secret="secret", passphrase="pass", session=session)
    assert client.set_position_mode("net_mode") == {"posMode": "net_mode"}
    body = json.loads(session.calls[0]["data"])
    assert body == {"posMode": "net_mode"}
    assert urlparse(session.calls[0]["url"]).path == "/api/v5/account/set-position-mode"


def test_spot_market_order_is_explicitly_base_currency() -> None:
    session = RecordingSession({"code": "0", "data": [{"ordId": "1", "sCode": "0"}]})
    client = OKXDemoClient(api_key="key", api_secret="secret", passphrase="pass", session=session)
    client.place_spot_market_order("BTC-USDT", "buy", "0.5", "cid2")
    body = json.loads(session.calls[0]["data"])
    assert body["tgtCcy"] == "base_ccy"
    assert body["tdMode"] == "cash"
    assert body["sz"] == "0.5"


def test_order_rejection_s_code_raises() -> None:
    session = RecordingSession(
        {"code": "0", "data": [{"sCode": "51008", "sMsg": "Order size too small"}]}
    )
    client = OKXDemoClient(api_key="key", api_secret="secret", passphrase="pass", session=session)
    with pytest.raises(OKXDemoAPIError) as error:
        client.place_market_order("BTC-USDT-SWAP", "buy", "1", "cid")
    assert error.value.s_code == "51008"
    assert "51008" in str(error.value)


def test_get_order_returns_none_when_absent() -> None:
    session = RecordingSession({"code": "51603", "msg": "Order does not exist", "data": []})
    client = OKXDemoClient(api_key="key", api_secret="secret", passphrase="pass", session=session)
    assert client.get_order("BTC-USDT-SWAP", "missing") is None


def test_auth_error_hint_names_the_likely_bad_credential() -> None:
    assert "Secret Key" in (auth_error_hint(OKXDemoAPIError("x", code="50113")) or "")
    assert "PASSPHRASE" in (auth_error_hint(OKXDemoAPIError("x", code="50105")) or "")
    assert "OKX_DEMO_BASE_URL" in (auth_error_hint(OKXDemoAPIError("x", code="50119")) or "")
    assert auth_error_hint(OKXDemoAPIError("x", code="50011")) is None


def test_http_401_preserves_okx_error_code_for_auth_hints() -> None:
    session = RecordingSession({"code": "50113", "msg": "Invalid Sign", "data": []})
    client = OKXDemoClient(api_key="key", api_secret="secret", passphrase="pass", session=session)
    original = session.request

    def failing_request(*args, **kwargs):
        response = original(*args, **kwargs)
        response.status_code = 401
        return response

    session.request = failing_request
    with pytest.raises(OKXDemoAPIError) as error:
        client.get_account_config()
    assert error.value.code == "50113"
    assert "Secret Key" in (auth_error_hint(error.value) or "")


def test_client_from_env_reads_only_okx_demo_variables() -> None:
    client = client_from_env(
        {
            "OKX_DEMO_API_KEY": "key",
            "OKX_DEMO_API_SECRET": "secret",
            "OKX_DEMO_API_PASSPHRASE": "pass",
        }
    )
    assert isinstance(client, OKXDemoClient)
    assert client.api_key == "key"
    assert client.base_url == "https://openapi.okx.com"
    with pytest.raises(ValueError, match="OKX_DEMO_API_KEY"):
        client_from_env({"OKX_API_KEY": "not-the-demo-name"})


# ------------------------------------------------------------ pure helpers
def test_symbol_mapping() -> None:
    assert okx_swap_inst_id("BTCUSDT") == "BTC-USDT-SWAP"
    assert okx_swap_inst_id("ETH-USDT-SWAP") == "ETH-USDT-SWAP"
    assert okx_spot_inst_id("BTCUSDT") == "BTC-USDT"
    with pytest.raises(ValueError):
        okx_swap_inst_id("BTCUSD")


def test_normalize_balance_uses_fallbacks_and_available_balance() -> None:
    account = normalize_balance(
        {
            "totalEq": "100.5",
            "adjEq": "90",
            "details": [
                {"ccy": "USDT", "eq": "100.5", "cashBal": "100.5", "availBal": "90"},
                {"ccy": "BTC", "eq": "0.1", "cashBal": "0.1", "availBal": ""},
            ],
        }
    )
    assert account["total_equity_usd"] == pytest.approx(100.5)
    assert account["details"]["USDT"]["available_balance"] == pytest.approx(90.0)
    assert account["details"]["BTC"]["available_balance"] == pytest.approx(0.1)
    assert available_balance(account, "usdt") == pytest.approx(90.0)


def test_net_swap_positions_use_signed_contracts_and_reject_hedge_mode() -> None:
    positions = net_swap_positions(
        [
            {"instId": "BTC-USDT-SWAP", "posSide": "net", "pos": "-3.5"},
            {"instId": "ETH-USDT-SWAP", "posSide": "net", "pos": "0"},
        ]
    )
    assert positions == {"BTC-USDT-SWAP": -3.5}
    with pytest.raises(ValueError, match="net mode"):
        net_swap_positions([{"instId": "BTC-USDT-SWAP", "posSide": "long", "pos": "1"}])


def _swap_raw(
    inst_id: str,
    *,
    ct_val: str = "0.01",
    lot: str = "0.1",
    min_size: str = "0.1",
) -> dict:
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


def test_swap_plan_uses_contract_notional_and_min_size() -> None:
    raw = {"BTC-USDT-SWAP": _swap_raw("BTC-USDT-SWAP")}
    plan, instruments = plan_swap_rebalance(
        {"BTCUSDT": 0.5},
        equity=10_000.0,
        marks={"BTC-USDT-SWAP": 100.0},  # USD per contract = 100 * 0.01 = 1
        raw_instruments=raw,
        current_positions={},
    )
    order = plan.orders[0]
    assert order.symbol == "BTC-USDT-SWAP"
    assert order.side == "BUY"
    assert order.quantity == pytest.approx(5_000.0)  # contracts
    assert order.order_notional == pytest.approx(5_000.0)
    assert instruments["BTC-USDT-SWAP"].step_size == pytest.approx(0.1)
    assert "size" not in plan.to_dict()

    # A delta below the exchange minSz is skipped rather than sent and rejected.
    small, _ = plan_swap_rebalance(
        {"BTCUSDT": 0.000001},
        equity=10_000.0,
        marks={"BTC-USDT-SWAP": 100.0},
        raw_instruments=raw,
        current_positions={},
    )
    assert small.orders == []


def test_swap_plan_closes_positions_not_in_targets() -> None:
    raw = {
        "BTC-USDT-SWAP": _swap_raw("BTC-USDT-SWAP"),
        "ETH-USDT-SWAP": _swap_raw("ETH-USDT-SWAP", ct_val="0.1"),
    }
    plan, _ = plan_swap_rebalance(
        {"BTCUSDT": 0.1},
        equity=10_000.0,
        marks={"BTC-USDT-SWAP": 100.0, "ETH-USDT-SWAP": 50.0},
        raw_instruments=raw,
        current_positions={"ETH-USDT-SWAP": 20.0},
    )
    sides = {order.symbol: order.side for order in plan.orders}
    assert sides == {"BTC-USDT-SWAP": "BUY", "ETH-USDT-SWAP": "SELL"}


def test_swap_plan_skips_symbols_missing_from_demo_universe() -> None:
    raw = {"BTC-USDT-SWAP": _swap_raw("BTC-USDT-SWAP")}
    plan, _ = plan_swap_rebalance(
        {"BTCUSDT": 0.1, "APTUSDT": -0.05},
        equity=10_000.0,
        marks={"BTC-USDT-SWAP": 100.0, "APT-USDT-SWAP": 10.0},
        raw_instruments=raw,
        current_positions={},
    )
    assert [order.symbol for order in plan.orders] == ["BTC-USDT-SWAP"]
    skipped = {item["symbol"]: item["reason"] for item in plan.skipped}
    assert skipped["APT-USDT-SWAP"] == "unavailable_in_demo"
    assert plan.unallocated_weight_abs == pytest.approx(0.05)


def test_swap_plan_refuses_missing_definition_for_held_position() -> None:
    with pytest.raises(ValueError, match="held positions"):
        plan_swap_rebalance(
            {"BTCUSDT": 0.1},
            equity=10_000.0,
            marks={"BTC-USDT-SWAP": 100.0},
            raw_instruments={"BTC-USDT-SWAP": _swap_raw("BTC-USDT-SWAP")},
            current_positions={"APT-USDT-SWAP": 2.0},
        )


def test_spot_plan_is_base_currency_and_uses_available_holdings() -> None:
    raw = {
        "BTC-USDT": {
            "instId": "BTC-USDT",
            "state": "live",
            "baseCcy": "BTC",
            "quoteCcy": "USDT",
            "lotSz": "0.001",
            "minSz": "0.001",
            "tickSz": "0.1",
        }
    }
    plan, instruments = plan_spot_rebalance(
        {"BTCUSDT": 0.05},
        equity=10_000.0,
        marks={"BTC-USDT": 100.0},
        raw_instruments=raw,
        current_positions={"BTC-USDT": 1.0},
    )
    order = plan.orders[0]
    assert order.side == "BUY"
    assert order.quantity == pytest.approx(4.0)
    assert instruments["BTC-USDT"].step_size == pytest.approx(0.001)


def test_format_size_is_decimal_safe() -> None:
    assert format_size(0.3, 0.1) == "0.3"
    assert format_size(5_000.0, 0.1) == "5000"
    with pytest.raises(ValueError):
        format_size(0.31, 0.1)


def test_new_modules_have_no_binance_imports() -> None:
    for relative in (
        "src/factor_live/okx_demo.py",
        "src/factor_live/okx_demo_client.py",
        "scripts/run_factor_okx_demo.py",
    ):
        tree = ast.parse((PROJECT_ROOT / relative).read_text())
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        assert not any("binance" in name.lower() for name in imported), relative


# ------------------------------------------------------ runner integration
class FakeOKXClient:
    """In-memory OKX demo double for the executor runner."""

    def __init__(self, *, usdt_free: float = 10_000.0):
        self.usdt_free = usdt_free
        self.open_swap_orders: list[dict] = []
        self.placed: list[tuple] = []
        self.leverage_calls: list[tuple[str, int]] = []
        self._orders: dict[tuple[str, str], dict] = {}

    def get_account_config(self):
        return {"acctLv": "3", "posMode": "net_mode", "perm": "read,trade"}

    def get_account_balance(self):
        return {
            "totalEq": "10000",
            "adjEq": "10000",
            "details": [
                {
                    "ccy": "USDT",
                    "eq": str(self.usdt_free),
                    "cashBal": str(self.usdt_free),
                    "availBal": str(self.usdt_free),
                },
                {"ccy": "BTC", "eq": "0", "cashBal": "0", "availBal": "0"},
            ],
        }

    def get_positions(self, inst_type="SWAP"):
        return []

    def get_instruments(self, inst_type="SWAP", inst_id=None):
        if inst_type == "SPOT":
            return {
                "BTC-USDT": {
                    "instId": "BTC-USDT",
                    "state": "live",
                    "baseCcy": "BTC",
                    "quoteCcy": "USDT",
                    "lotSz": "0.001",
                    "minSz": "0.001",
                    "tickSz": "0.1",
                }
            }
        return {
            "BTC-USDT-SWAP": _swap_raw("BTC-USDT-SWAP"),
            "ETH-USDT-SWAP": _swap_raw("ETH-USDT-SWAP", ct_val="0.1"),
        }

    def get_mark_prices(self, inst_type="SWAP"):
        return {"BTC-USDT-SWAP": 100.0, "ETH-USDT-SWAP": 50.0}

    def get_ticker_price(self, inst_id):
        return 100.0

    def get_open_orders(self, inst_type="SWAP"):
        return self.open_swap_orders if inst_type == "SWAP" else []

    def get_order(self, inst_id, client_order_id):
        return self._orders.get((inst_id, client_order_id))

    def set_leverage(self, inst_id, leverage, margin_mode="cross"):
        self.leverage_calls.append((inst_id, leverage))
        return {"sCode": "0"}

    def place_market_order(self, inst_id, side, size, client_order_id, *, td_mode="cross"):
        self.placed.append(("swap", inst_id, side, size, client_order_id))
        self._orders[(inst_id, client_order_id)] = {"state": "filled"}
        return {"ordId": f"swap-{len(self.placed)}", "sCode": "0"}

    def place_spot_market_order(self, inst_id, side, size, client_order_id):
        self.placed.append(("spot", inst_id, side, size, client_order_id))
        self._orders[(inst_id, client_order_id)] = {"state": "filled"}
        return {"ordId": f"spot-{len(self.placed)}", "sCode": "0"}


def _write_shadow_inputs(root: Path) -> None:
    (root / "symbol_targets").mkdir(parents=True, exist_ok=True)
    state = {
        "last_decision_date": "2026-12-19",
        "next_target_date": "2026-12-20",
        "target_weights": {"test": 1.0},
    }
    (root / "state.json").write_text(json.dumps(state))
    frame = pd.DataFrame(
        {"futures_weight": [0.1, -0.2, 0.0], "spot_weight": [0.05, 0.0, 0.0]},
        index=["BTCUSDT", "ETHUSDT", "SOLUSDT"],
    )
    frame.to_csv(root / "symbol_targets" / "target_2026-12-20.csv")


def _args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "run_factor_okx_demo.py",
        "--shadow-dir",
        str(tmp_path / "shadow"),
        "--state-dir",
        str(tmp_path / "okx"),
        *extra,
    ]


def test_runner_execute_is_separate_okx_demo_and_idempotent(tmp_path, monkeypatch, capsys):
    runner = _load_runner()
    _write_shadow_inputs(tmp_path / "shadow")
    fake = FakeOKXClient()
    monkeypatch.setattr(runner, "client_from_env", lambda: fake)
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "--once", "--execute"))

    assert runner.main() == 0
    assert [item[0] for item in fake.placed] == ["swap", "swap", "spot"]
    by_key = {(item[0], item[1]): item for item in fake.placed}
    assert by_key[("swap", "BTC-USDT-SWAP")][2:4] == ("buy", "1000")
    assert by_key[("swap", "ETH-USDT-SWAP")][2:4] == ("sell", "400")
    assert by_key[("spot", "BTC-USDT")][2:4] == ("buy", "5")
    assert ("BTC-USDT-SWAP", 5) in fake.leverage_calls
    assert (tmp_path / "okx" / "okx_demo_last_plan.json").exists()
    lines = (tmp_path / "okx" / "okx_demo_orders.jsonl").read_text().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["venue"] == "okx_demo_swap"

    # A rerun with the same quantities reuses the same clOrdIds and skips.
    fake.placed.clear()
    assert runner.main() == 0
    assert fake.placed == []


def test_runner_check_does_not_submit(tmp_path, monkeypatch, capsys):
    runner = _load_runner()
    _write_shadow_inputs(tmp_path / "shadow")
    fake = FakeOKXClient()
    monkeypatch.setattr(runner, "client_from_env", lambda: fake)
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "--check"))
    assert runner.main() == 0
    assert fake.placed == []
    payload = json.loads((tmp_path / "okx" / "okx_demo_last_plan.json").read_text())
    assert payload["mode"] == "okx_demo"
    assert payload["plan"]["n_orders"] == 2


def test_runner_refuses_spot_mode_account(tmp_path, monkeypatch):
    runner = _load_runner()
    _write_shadow_inputs(tmp_path / "shadow")
    fake = FakeOKXClient()
    fake.get_account_config = lambda: {
        "acctLv": "1",
        "posMode": "net_mode",
        "perm": "trade",
    }
    monkeypatch.setattr(runner, "client_from_env", lambda: fake)
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "--check"))
    with pytest.raises(SystemExit, match="Spot mode"):
        runner.main()


def test_runner_refuses_when_spot_usdt_is_insufficient(tmp_path, monkeypatch):
    runner = _load_runner()
    _write_shadow_inputs(tmp_path / "shadow")
    fake = FakeOKXClient(usdt_free=100.0)
    monkeypatch.setattr(runner, "client_from_env", lambda: fake)
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "--once", "--execute"))
    with pytest.raises(SystemExit, match="spot BUY orders need"):
        runner.main()
    assert fake.placed == []


def test_runner_refuses_when_open_swap_orders_exist(tmp_path, monkeypatch):
    runner = _load_runner()
    _write_shadow_inputs(tmp_path / "shadow")
    fake = FakeOKXClient()
    fake.open_swap_orders = [{"instId": "BTC-USDT-SWAP", "state": "live"}]
    monkeypatch.setattr(runner, "client_from_env", lambda: fake)
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "--once", "--execute"))
    with pytest.raises(SystemExit, match="open OKX SWAP orders"):
        runner.main()
    assert fake.placed == []
