"""Integration tests for the local Quant Workbench HTTP server and JSON API."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quant_workbench.server import create_server


class TestQuantWorkbenchServer(unittest.TestCase):
    """End-to-end HTTP tests against an ephemeral localhost server."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.base_dir = Path(self._tmpdir.name)
        self.db_path = str(self.base_dir / "quant.db")
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.db_path,
            base_dir=str(self.base_dir),
        )
        host, port = self.server.server_address[:2]
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3)
        self._tmpdir.cleanup()

    def _get(self, path: str) -> tuple[int, dict[str, str], bytes]:
        url = self.base_url + path
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, dict(exc.headers.items()), exc.read()
            finally:
                exc.close()

    def _post(self, path: str, payload: dict | bytes | None = None) -> tuple[int, dict[str, str], bytes]:
        url = self.base_url + path
        if isinstance(payload, bytes):
            raw = payload
        elif payload is None:
            raw = b"{}"
        else:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, dict(exc.headers.items()), exc.read()
            finally:
                exc.close()

    def test_index_serves_html(self) -> None:
        status, headers, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        text = body.decode("utf-8")
        self.assertIn("个人量化趋势研究工作台", text)
        self.assertIn("lightweight-charts", text)
        self.assertIn("今日真实数据信号", text)
        self.assertIn("美股板块池", text)
        self.assertIn("单笔硬止损线", text)
        self.assertIn("第一步：点选你想看的板块", text)
        self.assertIn("明日市场各方心理沙盘推演", text)
        self.assertIn("展开专业量化体检细节与手动调参", text)

    def test_static_path_traversal_blocked(self) -> None:
        status, _, _ = self._get("/../pyproject.toml")
        self.assertIn(status, (403, 404))

    def test_api_health(self) -> None:
        status, headers, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers.get("Content-Type", ""))
        data = json.loads(body.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertEqual(data["mode"], "paper-only")

    def test_api_backtest_trend_ma(self) -> None:
        status, _, body = self._get(
            "/api/backtest?strategy=trend_ma&symbol=QQQ&symbols=QQQ,SPY,GLD,TLT&source=demo&capital=1000&min_fee=0&inverse=0&fast=20&slow=60"
        )
        self.assertEqual(status, 200, body.decode("utf-8", errors="replace"))
        data = json.loads(body.decode("utf-8"))

        self.assertEqual(data["strategy"], "trend_ma")
        self.assertEqual(data["symbol"], "QQQ")
        self.assertIsInstance(data["bars"], list)
        self.assertGreater(len(data["bars"]), 100)
        self.assertIsInstance(data["equity_curve"], list)
        self.assertGreater(len(data["equity_curve"]), 100)
        self.assertIn("metrics", data)
        self.assertIn("total_return", data["metrics"])
        self.assertIsNotNone(data["metrics"]["alpha"])
        self.assertIsNotNone(data["metrics"]["benchmark_max_drawdown"])
        self.assertIn("audit", data)
        self.assertIn("train", data["audit"])
        self.assertIn("test", data["audit"])
        self.assertIn("correlation", data)
        self.assertIn("symbols", data["correlation"])
        self.assertIn("matrix", data["correlation"])
        self.assertIn("risk", data)
        self.assertIn("decision", data["risk"])

    def test_api_backtest_dual_momentum(self) -> None:
        status, _, body = self._get(
            "/api/backtest?strategy=dual_momentum&symbols=QQQ,SPY,GLD,TLT&source=demo&capital=1000&min_fee=5"
        )
        self.assertEqual(status, 200, body.decode("utf-8", errors="replace"))
        data = json.loads(body.decode("utf-8"))

        self.assertEqual(data["strategy"], "dual_momentum")
        self.assertGreater(len(data["equity_curve"]), 50)
        self.assertIn("train", data["audit"])
        self.assertIn("test", data["audit"])
        self.assertIn("correlation", data)
        self.assertIn("risk", data)

    def test_api_backtest_stop_loss_and_action_plan(self) -> None:
        status, _, body = self._get(
            "/api/backtest?strategy=trend_ma&symbol=QQQ&symbols=QQQ,SPY,GLD,TLT&source=demo&capital=1000&stop_loss=0.06"
        )
        self.assertEqual(status, 200, body.decode("utf-8", errors="replace"))
        data = json.loads(body.decode("utf-8"))
        self.assertAlmostEqual(data["params"]["stop_loss"], 0.06, places=4)
        self.assertIn("action_plan", data)
        ap = data["action_plan"]
        for key in (
            "as_of_date",
            "trend_label",
            "action_label",
            "target_symbol",
            "latest_price",
            "suggested_amount",
            "suggested_shares",
            "stop_loss_price",
            "plain_reason",
            "disclaimer",
        ):
            self.assertIn(key, ap)
        self.assertTrue(ap["as_of_date"])
        self.assertTrue(ap["plain_reason"])
        self.assertIn("不构成任何投资建议", ap["disclaimer"])

        # Also test dual_momentum with sector preset symbols
        status2, _, body2 = self._get(
            "/api/backtest?strategy=dual_momentum&symbols=SMH,XLE,GLD,TLT&source=demo&capital=2000&stop_loss=0.06"
        )
        self.assertEqual(status2, 200, body2.decode("utf-8", errors="replace"))
        data2 = json.loads(body2.decode("utf-8"))
        self.assertAlmostEqual(data2["params"]["stop_loss"], 0.06, places=4)
        self.assertIn("action_plan", data2)
        self.assertTrue(data2["action_plan"]["as_of_date"])
        self.assertIn("impact_model", data2)
        self.assertIn("capital_sandbox", data2)
        self.assertIn("macro_snapshot", data2)
        self.assertIn("realtime_quotes", data2)
        self.assertEqual(len(data2["impact_model"]["factors"]), 24)
        self.assertEqual(len(data2["capital_sandbox"]["participants"]), 5)

    def test_api_auto_sector_and_invalid_sector_400(self) -> None:
        for sector_id in ("us_core", "cn_etf", "us_sector"):
            status, _, body = self._get(
                f"/api/auto-sector?sector={sector_id}&capital=1000&min_fee=0&source=demo"
            )
            self.assertEqual(status, 200, body.decode("utf-8", errors="replace"))
            data = json.loads(body.decode("utf-8"))
            self.assertEqual(data["sector_id"], sector_id)
            self.assertIn("final_plan", data)
            self.assertIn("crowd_simulation", data)
            self.assertIn("candidates_summary", data)
            self.assertEqual(len(data["candidates_summary"]), 3)
            self.assertIn("best_backtest", data)
            self.assertIn("best_audit", data)
            self.assertIn("correlation", data)
            self.assertIn("risk", data)
            self.assertIn("impact_model", data)
            self.assertIn("capital_sandbox", data)
            self.assertIn("macro_snapshot", data)
            self.assertIn("decision_chain", data)
            self.assertIn("realtime_quotes", data)
            self.assertIn("news_pulse", data)
            self.assertIn("strategy_trace", data)
            self.assertGreaterEqual(len(data["news_pulse"]), 4)
            self.assertGreaterEqual(len(data["strategy_trace"]["rows"]), 24)
            self.assertTrue(data["strategy_trace"]["trace_summary_plain"])
            self.assertEqual(len(data["impact_model"]["factors"]), 24)
            self.assertEqual(len(data["impact_model"]["dimensions_summary"]), 5)
            self.assertEqual(len(data["capital_sandbox"]["participants"]), 5)
            self.assertEqual(len(data["decision_chain"]), 4)
            self.assertGreaterEqual(data["crowd_simulation"]["position_multiplier"], 0.5)
            self.assertLessEqual(data["crowd_simulation"]["position_multiplier"], 1.0)
            self.assertGreaterEqual(data["capital_sandbox"]["position_multiplier"], 0.45)
            self.assertLessEqual(data["capital_sandbox"]["position_multiplier"], 1.0)

        # Verify external events query parameter flows through to factor 24 and decision chain
        status_ev, _, body_ev = self._get(
            "/api/auto-sector?sector=cn_etf&source=demo&events=tariff_geopolitics"
        )
        self.assertEqual(status_ev, 200, body_ev.decode("utf-8", errors="replace"))
        data_ev = json.loads(body_ev.decode("utf-8"))
        self.assertEqual(len(data_ev["impact_model"]["factors"]), 24)
        self.assertEqual(len(data_ev["capital_sandbox"]["participants"]), 5)
        self.assertEqual(len(data_ev["decision_chain"]), 4)
        ev_fac = next(
            f for f in data_ev["impact_model"]["factors"] if f["id"] == "external_macro_events"
        )
        self.assertLess(ev_fac["score"], 0.0)
        self.assertEqual(data_ev["params"]["external_events"], ["tariff_geopolitics"])

        status_bad, _, body_bad = self._get("/api/auto-sector?sector=invalid_sector&source=demo")
        self.assertEqual(status_bad, 400)
        err_data = json.loads(body_bad.decode("utf-8"))
        self.assertIn("error", err_data)

    def test_api_backtest_invalid_strategy_returns_400(self) -> None:
        status, _, body = self._get("/api/backtest?strategy=unknown_strat&source=demo")
        self.assertEqual(status, 400)
        data = json.loads(body.decode("utf-8"))
        self.assertIn("error", data)

    def test_api_risk_and_kill_switch(self) -> None:
        status, _, body = self._get("/api/risk")
        self.assertEqual(status, 200, body.decode("utf-8", errors="replace"))
        data = json.loads(body.decode("utf-8"))
        self.assertFalse(data["kill_switch_active"])
        self.assertEqual(data["decision"], "GO")

        # Activate physical KILL file and confirm immediate HALT
        kill_file = self.base_dir / "KILL"
        kill_file.write_text("halt", encoding="utf-8")
        try:
            status2, _, body2 = self._get("/api/risk")
            self.assertEqual(status2, 200)
            data2 = json.loads(body2.decode("utf-8"))
            self.assertTrue(data2["kill_switch_active"])
            self.assertEqual(data2["decision"], "HALT")
            self.assertFalse(data2["allowed"])
        finally:
            kill_file.unlink(missing_ok=True)

    def test_api_realtime(self) -> None:
        status, _, body = self._get("/api/realtime?sector=us_core&source=demo")
        self.assertEqual(status, 200, body.decode("utf-8", errors="replace"))
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["sector"], "us_core")
        self.assertEqual(data["source"], "demo")
        self.assertIn("quotes", data)
        self.assertEqual(set(data["quotes"].keys()), {"QQQ", "SPY", "GLD", "TLT"})

        status_sym, _, body_sym = self._get("/api/realtime?symbols=QQQ,513100.SS&source=demo")
        self.assertEqual(status_sym, 200)
        data_sym = json.loads(body_sym.decode("utf-8"))
        self.assertEqual(set(data_sym["quotes"].keys()), {"QQQ", "513100.SS"})

        status_bad, _, _ = self._get("/api/realtime?sector=bad_sector&source=demo")
        self.assertEqual(status_bad, 400)

    def test_api_paper(self) -> None:
        status, _, body = self._get("/api/paper")
        self.assertEqual(status, 200, body.decode("utf-8", errors="replace"))
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["mode"], "paper-only")
        self.assertIn("status", data)
        self.assertIn("orders", data)
        self.assertIsInstance(data["orders"], list)

    def test_api_paper_order_post_and_validation_400(self) -> None:
        # Valid BUY
        st_buy, _, body_buy = self._post(
            "/api/paper/order",
            {"symbol": "QQQ", "side": "BUY", "price": 100.0, "shares": 4.0, "fee": 1.0, "note": "entry"},
        )
        self.assertEqual(st_buy, 200, body_buy.decode("utf-8", errors="replace"))
        buy_data = json.loads(body_buy.decode("utf-8"))
        self.assertTrue(buy_data["ok"])
        self.assertEqual(buy_data["order"]["symbol"], "QQQ")
        self.assertEqual(buy_data["order"]["side"], "BUY")
        self.assertAlmostEqual(buy_data["status"]["cash"], 599.0, places=2)
        self.assertEqual(len(buy_data["history"]), 1)

        # Valid SELL
        st_sell, _, body_sell = self._post(
            "/api/paper/order",
            {"symbol": "QQQ", "side": "SELL", "price": 110.0, "shares": 2.0, "fee": 1.0, "note": "trim"},
        )
        self.assertEqual(st_sell, 200, body_sell.decode("utf-8", errors="replace"))
        sell_data = json.loads(body_sell.decode("utf-8"))
        self.assertTrue(sell_data["ok"])
        self.assertAlmostEqual(sell_data["status"]["cash"], 818.0, places=2)
        self.assertEqual(len(sell_data["history"]), 2)

        # Invalid cases must return 400
        bad_payloads = [
            {"symbol": "", "side": "BUY", "price": 100.0, "shares": 1.0},
            {"symbol": "QQQ", "side": "SHORT", "price": 100.0, "shares": 1.0},
            {"symbol": "QQQ", "side": "BUY", "price": -10.0, "shares": 1.0},
            {"symbol": "QQQ", "side": "BUY", "price": 100.0, "shares": 0.0},
            {"symbol": "QQQ", "side": "BUY", "price": 100.0, "shares": 1.0, "fee": -1.0},
            {"symbol": "QQQ", "side": "BUY", "price": 5000.0, "shares": 1.0},
            {"symbol": "QQQ", "side": "SELL", "price": 100.0, "shares": 99.0},
            b"{invalid json",
        ]
        for bad in bad_payloads:
            st_bad, _, body_bad = self._post("/api/paper/order", bad)
            self.assertEqual(st_bad, 400, f"Expected 400 for {bad!r}, got {st_bad}: {body_bad!r}")
            err = json.loads(body_bad.decode("utf-8"))
            self.assertFalse(err.get("ok", True))
            self.assertIn("error", err)

    def test_api_notify_feishu_dry_run_and_validation(self) -> None:
        st, _, body = self._post(
            "/api/notify/feishu",
            {
                "sector": "cn_etf",
                "capital": 1000.0,
                "min_fee": 0.0,
                "source": "demo",
                "events": ["tariff_geopolitics"],
                "dry_run": True,
            },
        )
        self.assertEqual(st, 200, body.decode("utf-8", errors="replace"))
        data = json.loads(body.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertFalse(data["sent"])
        self.assertTrue(data["dry_run"])
        self.assertTrue(data["message"])
        self.assertIn("card", data)
        self.assertEqual(data["sector_id"], "cn_etf")

        # Invalid sector -> 400
        st_bad, _, body_bad = self._post(
            "/api/notify/feishu",
            {"sector": "bad_sector", "source": "demo", "dry_run": True},
        )
        self.assertEqual(st_bad, 400)
        self.assertIn("error", json.loads(body_bad.decode("utf-8")))


if __name__ == "__main__":
    unittest.main()
