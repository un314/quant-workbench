"""Unit tests for Quant Workbench core engine (100% stdlib unittest)."""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cli
import quant_workbench
from quant_workbench.advisor import (
    SECTOR_PRESETS,
    auto_recommend_for_sector,
    build_strategy_traceability,
    simulate_tomorrow_crowd,
)
from quant_workbench.audit import (
    compute_alpha_beta,
    compute_kelly,
    correlation_matrix,
    walk_forward_audit,
)
from quant_workbench.backtest import (
    EXECUTION_LAG_DAYS,
    build_today_action_plan,
    run_dual_momentum_backtest,
    run_trend_ma_backtest,
)
from quant_workbench.data import (
    DEFAULT_UNIVERSE,
    MACRO_BAROMETER_SYMBOLS,
    _save_realtime_quote,
    detect_anomalies,
    fetch_market_news_pulse,
    fetch_realtime_quotes,
    generate_demo_bars,
    load_bars,
    load_macro_context,
    load_universe,
    merge_realtime_bar,
)
from quant_workbench.factors import FACTOR_REGISTRY, evaluate_comprehensive_impact
from quant_workbench.notify import send_feishu_quant_report
from quant_workbench.paper import PaperLedger
from quant_workbench.risk import RiskConfig, evaluate_risk_gate
from quant_workbench.sandbox import simulate_capital_game


class TestDataLayer(unittest.TestCase):
    def test_demo_bars_deterministic_and_valid(self) -> None:
        b1 = generate_demo_bars("QQQ", days=300)
        b2 = generate_demo_bars("QQQ", days=300)
        self.assertEqual(b1, b2)
        self.assertEqual(len(b1), 300)
        self.assertEqual(detect_anomalies(b1), [])

    def test_detect_anomalies_split_and_zero_price(self) -> None:
        bars = [
            {"date": "2026-01-02", "open": 100.0, "high": 102.0, "low": 99.0, "close": 100.0, "volume": 1000.0},
            {"date": "2026-01-03", "open": 50.0, "high": 52.0, "low": 49.0, "close": 50.0, "volume": 2000.0},
            {"date": "2026-01-04", "open": 0.0, "high": 51.0, "low": 0.0, "close": 50.0, "volume": 500.0},
        ]
        anomalies = detect_anomalies(bars)
        types = [a["type"] for a in anomalies]
        self.assertIn("possible_unadjusted_split", types)
        self.assertIn("invalid_price", types)

    def test_load_universe_aligns_dates(self) -> None:
        univ = load_universe(DEFAULT_UNIVERSE, source="demo")
        self.assertEqual(set(univ.keys()), set(DEFAULT_UNIVERSE))
        lengths = {len(v["bars"]) for v in univ.values()}
        self.assertEqual(len(lengths), 1)
        dates_qqq = [b["date"] for b in univ["QQQ"]["bars"]]
        dates_tlt = [b["date"] for b in univ["TLT"]["bars"]]
        self.assertEqual(dates_qqq, dates_tlt)


class TestBacktestEngine(unittest.TestCase):
    def test_execution_lag_constant(self) -> None:
        self.assertEqual(EXECUTION_LAG_DAYS, 1)

    def test_zero_lookahead_bias_trend_ma(self) -> None:
        """Mutating all bars strictly after day T must NOT alter trades or equity up to day T."""
        bars_orig = generate_demo_bars("QQQ", days=400)
        bars_mut = copy.deepcopy(bars_orig)
        cutoff = 250
        cutoff_date = bars_orig[cutoff]["date"]

        # Corrupt every bar AFTER cutoff with extreme crashes and spikes
        for i in range(cutoff + 1, len(bars_mut)):
            mult = 5.0 if i % 2 == 0 else 0.1
            bars_mut[i]["open"] *= mult
            bars_mut[i]["high"] *= mult
            bars_mut[i]["low"] *= mult
            bars_mut[i]["close"] *= mult

        res_orig = run_trend_ma_backtest(bars_orig, fast_window=15, slow_window=45, allow_inverse=True)
        res_mut = run_trend_ma_backtest(bars_mut, fast_window=15, slow_window=45, allow_inverse=True)

        self.assertEqual(res_orig["equity_curve"][: cutoff + 1], res_mut["equity_curve"][: cutoff + 1])
        trades_orig_pre = [t for t in res_orig["trades"] if t["date"] <= cutoff_date]
        trades_mut_pre = [t for t in res_mut["trades"] if t["date"] <= cutoff_date]
        self.assertEqual(trades_orig_pre, trades_mut_pre)
        self.assertGreater(len(trades_orig_pre), 0)

    def test_zero_lookahead_bias_dual_momentum(self) -> None:
        """Mutating universe bars strictly after day T must NOT alter trades or equity up to day T."""
        univ_orig = load_universe(["QQQ", "SPY", "GLD", "TLT"], source="demo")
        univ_mut = copy.deepcopy(univ_orig)
        cutoff = 300
        cutoff_date = univ_orig["QQQ"]["bars"][cutoff]["date"]

        for sym in univ_mut:
            for i in range(cutoff + 1, len(univ_mut[sym]["bars"])):
                mult = 0.05 if sym == "QQQ" else 8.0
                univ_mut[sym]["bars"][i]["open"] *= mult
                univ_mut[sym]["bars"][i]["high"] *= mult
                univ_mut[sym]["bars"][i]["low"] *= mult
                univ_mut[sym]["bars"][i]["close"] *= mult

        res_orig = run_dual_momentum_backtest(univ_orig, lookback=40, rebalance_days=15)
        res_mut = run_dual_momentum_backtest(univ_mut, lookback=40, rebalance_days=15)

        self.assertEqual(res_orig["equity_curve"][: cutoff + 1], res_mut["equity_curve"][: cutoff + 1])
        trades_orig_pre = [t for t in res_orig["trades"] if t["date"] <= cutoff_date]
        trades_mut_pre = [t for t in res_mut["trades"] if t["date"] <= cutoff_date]
        self.assertEqual(trades_orig_pre, trades_mut_pre)
        self.assertGreater(len(trades_orig_pre), 0)

    def test_min_commission_fee_trap_math(self) -> None:
        """1000 RMB capital with min_commission=5.0 vs 0.0 must clearly expose fee drag."""
        bars = generate_demo_bars("QQQ", days=500)
        res_free = run_trend_ma_backtest(
            bars, fast_window=10, slow_window=30, initial_capital=1000.0, commission_bps=1.0, min_commission=0.0
        )
        res_trap = run_trend_ma_backtest(
            bars, fast_window=10, slow_window=30, initial_capital=1000.0, commission_bps=1.0, min_commission=5.0
        )

        self.assertGreater(res_trap["metrics"]["trade_count"], 2)
        self.assertGreater(res_trap["metrics"]["total_fees"], res_free["metrics"]["total_fees"] * 5.0)
        self.assertLess(res_trap["equity_curve"][-1]["equity"], res_free["equity_curve"][-1]["equity"])
        for t in res_trap["trades"]:
            self.assertGreaterEqual(t["fee"], 5.0)

    def test_stop_loss_triggers_cleanly_and_zero_lookahead_trend_ma(self) -> None:
        """Hard stop-loss triggers pessimistically at min(open, stop_price) with zero look-ahead."""
        # Build synthetic uptrend so MA(2) > MA(4)*(1+0.01) triggers BUY, then a sharp -10% drop
        prices = [100.0, 100.0, 100.0, 105.0, 110.0, 112.0, 112.0, 100.0, 99.0, 98.0]
        bars = []
        for idx, p in enumerate(prices):
            dt = f"2026-01-{idx + 1:02d}"
            if idx == 7:
                # Gap down open=101.0 (below 6% stop of ~105.3), low=98.0 -> pessimistic exit at open=101.0
                bars.append({"date": dt, "open": 101.0, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 1000.0})
            else:
                bars.append({"date": dt, "open": p, "high": p * 1.01, "low": p * 0.99, "close": p, "volume": 1000.0})

        res = run_trend_ma_backtest(
            bars,
            fast_window=2,
            slow_window=4,
            buffer_pct=0.01,
            initial_capital=1000.0,
            commission_bps=1.0,
            slippage_bps=2.0,
            stop_loss_pct=0.06,
            symbol="QQQ",
        )
        stop_trades = [t for t in res["trades"] if t["reason"] == "硬止损触发"]
        self.assertGreaterEqual(len(stop_trades), 1)
        self.assertEqual(stop_trades[0]["action"], "SELL")
        self.assertEqual(stop_trades[0]["date"], "2026-01-08")
        # Pessimistic exit at min(open=101.0, stop_price~105.3) * (1 - 0.0002)
        self.assertLessEqual(stop_trades[0]["price"], 101.0)
        self.assertGreater(stop_trades[0]["fee"], 0.0)

        # Verify zero look-ahead with stop_loss_pct enabled on full demo bars
        bars_orig = generate_demo_bars("QQQ", days=350)
        bars_mut = copy.deepcopy(bars_orig)
        cutoff = 200
        cutoff_date = bars_orig[cutoff]["date"]
        for i in range(cutoff + 1, len(bars_mut)):
            mult = 0.2 if i % 2 == 0 else 4.0
            for k in ("open", "high", "low", "close"):
                bars_mut[i][k] *= mult
        r1 = run_trend_ma_backtest(bars_orig, fast_window=15, slow_window=45, stop_loss_pct=0.06, allow_inverse=True)
        r2 = run_trend_ma_backtest(bars_mut, fast_window=15, slow_window=45, stop_loss_pct=0.06, allow_inverse=True)
        self.assertEqual(r1["equity_curve"][: cutoff + 1], r2["equity_curve"][: cutoff + 1])
        self.assertEqual(
            [t for t in r1["trades"] if t["date"] <= cutoff_date],
            [t for t in r2["trades"] if t["date"] <= cutoff_date],
        )

    def test_stop_loss_triggers_cleanly_dual_momentum(self) -> None:
        """Dual momentum backtest enforces hard stop-loss cleanly without look-ahead."""
        univ_orig = load_universe(["QQQ", "SPY", "GLD", "TLT"], source="demo")
        res = run_dual_momentum_backtest(univ_orig, lookback=30, rebalance_days=15, stop_loss_pct=0.06)
        self.assertEqual(res["params"]["stop_loss_pct"], 0.06)
        stop_trades = [t for t in res["trades"] if t["reason"] == "硬止损触发"]
        self.assertGreaterEqual(len(stop_trades), 1)
        for t in stop_trades:
            self.assertEqual(t["action"], "SELL")
            self.assertGreater(t["fee"], 0.0)

    def test_build_today_action_plan(self) -> None:
        """build_today_action_plan returns beginner-friendly plain Chinese plan respecting risk gate."""
        # Uptrend bars for trend_ma
        bars = [
            {
                "date": f"2026-02-{i + 1:02d}" if i < 28 else f"2026-03-{i - 27:02d}",
                "open": 100.0 + i * 1.5,
                "high": 101.0 + i * 1.5,
                "low": 99.0 + i * 1.5,
                "close": 100.0 + i * 1.5,
                "volume": 10000.0,
            }
            for i in range(40)
        ]
        bt = run_trend_ma_backtest(bars, fast_window=5, slow_window=15, initial_capital=1000.0, stop_loss_pct=0.06, symbol="QQQ")
        plan_go = build_today_action_plan(
            bt,
            bars,
            capital=1000.0,
            stop_loss_pct=0.06,
            risk_gate={"decision": "GO_SMALLER", "allowed_position_pct": 0.25, "kill_switch_active": False},
            strategy="trend_ma",
            target_symbol="QQQ",
        )
        required_keys = {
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
        }
        self.assertTrue(required_keys.issubset(plan_go.keys()))
        self.assertEqual(plan_go["as_of_date"], bars[-1]["date"])
        self.assertEqual(plan_go["trend_label"], "上升趋势 · 偏多")
        self.assertEqual(plan_go["action_label"], "做多持有")
        self.assertEqual(plan_go["target_symbol"], "QQQ")
        self.assertAlmostEqual(plan_go["suggested_amount"], 250.0, places=2)
        self.assertGreater(plan_go["suggested_shares"], 0.0)
        self.assertAlmostEqual(plan_go["stop_loss_price"], round(bars[-1]["close"] * 0.94, 2), places=2)
        self.assertIn("不构成任何投资建议", plan_go["disclaimer"])

        # Risk gate HALT forces CASH / 0 amount
        plan_halt = build_today_action_plan(
            bt,
            bars,
            capital=1000.0,
            stop_loss_pct=0.06,
            risk_gate={"decision": "HALT", "allowed_position_pct": 0.0, "kill_switch_active": True},
            strategy="trend_ma",
            target_symbol="QQQ",
        )
        self.assertEqual(plan_halt["action_label"], "空仓观望")
        self.assertEqual(plan_halt["target_symbol"], "CASH")
        self.assertEqual(plan_halt["suggested_amount"], 0.0)
        self.assertIsNone(plan_halt["stop_loss_price"])

        # Dual momentum action plan
        univ = load_universe(["QQQ", "SPY", "GLD", "TLT"], source="demo")
        dm_bt = run_dual_momentum_backtest(univ, stop_loss_pct=0.06)
        dm_plan = build_today_action_plan(
            dm_bt,
            univ,
            capital=1000.0,
            stop_loss_pct=0.06,
            risk_gate={"decision": "GO", "allowed_position_pct": 0.25, "kill_switch_active": False},
            strategy="dual_momentum",
            target_symbol="QQQ",
        )
        self.assertTrue(required_keys.issubset(dm_plan.keys()))
        self.assertTrue(dm_plan["as_of_date"])
        self.assertTrue(dm_plan["plain_reason"])


class TestAuditModule(unittest.TestCase):
    def test_compute_alpha_beta_exact_linear(self) -> None:
        bench = [0.01, -0.02, 0.015, -0.005, 0.02, -0.01, 0.008, -0.012]
        # strategy = 0.001 + 1.5 * bench
        strat = [0.001 + 1.5 * b for b in bench]
        ab = compute_alpha_beta(strat, bench)
        self.assertAlmostEqual(ab["beta"], 1.5, places=5)
        self.assertAlmostEqual(ab["alpha_annual"], 0.001 * 252.0, places=4)

    def test_compute_kelly_and_clamping(self) -> None:
        k = compute_kelly(win_rate=0.6, avg_win=0.02, avg_loss=0.01)
        # f* = 0.6 - 0.4 / 2.0 = 0.4
        self.assertAlmostEqual(k["full_kelly"], 0.4, places=5)
        self.assertAlmostEqual(k["half_kelly"], 0.2, places=5)
        self.assertAlmostEqual(k["quarter_kelly"], 0.1, places=5)

        k_neg = compute_kelly(win_rate=0.2, avg_win=0.01, avg_loss=0.02)
        self.assertEqual(k_neg["full_kelly"], 0.0)
        self.assertEqual(k_neg["quarter_kelly"], 0.0)

    def test_walk_forward_audit_and_bonferroni(self) -> None:
        bars = generate_demo_bars("QQQ", days=600)
        wf = walk_forward_audit(bars, strategy="trend_ma", train_ratio=0.7, trials_tested=12)
        self.assertEqual(wf["train_period"]["bars"], 420)
        self.assertEqual(wf["test_period"]["bars"], 180)
        self.assertLess(wf["train_period"]["end"], wf["test_period"]["start"])
        self.assertIsNotNone(wf["bonferroni_warning"])
        self.assertTrue(wf["overfit_warning"])  # trials_tested=12 triggers overfit warning
        self.assertIn("alpha_annual", wf["alpha_beta"])
        self.assertIn("quarter_kelly", wf["kelly"])

    def test_correlation_matrix_pseudo_diversification_warning(self) -> None:
        univ = load_universe(["QQQ", "SPY", "GLD", "TLT", "SH"], source="demo")
        cm = correlation_matrix(univ)
        self.assertEqual(cm["symbols"], ["QQQ", "SPY", "GLD", "TLT", "SH"])
        idx = {s: i for i, s in enumerate(cm["symbols"])}
        corr_qqq_spy = cm["matrix"][idx["QQQ"]][idx["SPY"]]
        corr_spy_sh = cm["matrix"][idx["SPY"]][idx["SH"]]
        corr_qqq_tlt = cm["matrix"][idx["QQQ"]][idx["TLT"]]

        self.assertGreaterEqual(corr_qqq_spy, 0.75)
        self.assertLessEqual(corr_spy_sh, -0.75)
        self.assertLess(abs(corr_qqq_tlt), 0.75)
        self.assertTrue(any("伪分散提醒" in w and "QQQ" in w and "SPY" in w for w in cm["warnings"]))


class TestRiskGate(unittest.TestCase):
    def test_risk_gate_kill_drawdown_cooloff_and_clamp(self) -> None:
        cfg = RiskConfig(
            max_risk_per_trade_pct=0.01,
            max_position_pct=0.25,
            max_drawdown_halt_pct=0.15,
            cooloff_losses=3,
            kill_switch_file="KILL",
        )
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Clean GO
            r_go = evaluate_risk_gate(cfg, equity=1000.0, peak_equity=1000.0, proposed_position_pct=0.20, base_dir=tmp)
            self.assertEqual(r_go["decision"], "GO")
            self.assertAlmostEqual(r_go["allowed_position_pct"], 0.20)

            # 2. Position clamp -> GO_SMALLER
            r_small = evaluate_risk_gate(cfg, equity=980.0, peak_equity=1000.0, proposed_position_pct=0.50, base_dir=tmp)
            self.assertEqual(r_small["decision"], "GO_SMALLER")
            self.assertAlmostEqual(r_small["allowed_position_pct"], 0.25)

            # 3. 3 consecutive losses -> HALT
            r_cool = evaluate_risk_gate(
                cfg, equity=980.0, peak_equity=1000.0, proposed_position_pct=0.10, consecutive_losses=3, base_dir=tmp
            )
            self.assertEqual(r_cool["decision"], "HALT")
            self.assertEqual(r_cool["allowed_position_pct"], 0.0)

            # 4. Drawdown >= 15% -> HALT
            r_dd = evaluate_risk_gate(cfg, equity=840.0, peak_equity=1000.0, proposed_position_pct=0.10, base_dir=tmp)
            self.assertEqual(r_dd["decision"], "HALT")
            self.assertEqual(r_dd["allowed_position_pct"], 0.0)

            # 5. Physical KILL file -> HALT (even with 0 drawdown and 0 losses)
            (Path(tmp) / "KILL").write_text("STOP", encoding="utf-8")
            r_kill = evaluate_risk_gate(cfg, equity=1000.0, peak_equity=1000.0, proposed_position_pct=0.10, base_dir=tmp)
            self.assertEqual(r_kill["decision"], "HALT")
            self.assertTrue(r_kill["kill_switch_active"])
            self.assertEqual(r_kill["allowed_position_pct"], 0.0)


class TestPaperLedger(unittest.TestCase):
    def test_sqlite_persistence_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "paper_test.db")
            ledger1 = PaperLedger(db_path=db_path, initial_capital=1000.0)
            o1 = ledger1.record_order("QQQ", "BUY", price=100.0, shares=5.0, fee=1.0, note="entry")
            self.assertAlmostEqual(o1["cash_after"], 499.0)

            o2 = ledger1.record_order("QQQ", "SELL", price=110.0, shares=2.0, fee=1.0, note="trim")
            self.assertAlmostEqual(o2["cash_after"], 718.0)

            # Reopen fresh instance pointing to the same SQLite DB
            ledger2 = PaperLedger(db_path=db_path, initial_capital=1000.0)
            st = ledger2.status()
            self.assertAlmostEqual(st["cash"], 718.0)
            self.assertEqual(st["total_orders"], 2)
            self.assertAlmostEqual(st["total_fees"], 2.0)
            self.assertIn("QQQ", st["positions"])
            self.assertAlmostEqual(st["positions"]["QQQ"]["shares"], 3.0)

            hist = ledger2.history(limit=10)
            self.assertEqual(len(hist), 2)
            self.assertEqual(hist[0]["side"], "SELL")
            self.assertEqual(hist[1]["side"], "BUY")


class TestAdvisorModule(unittest.TestCase):
    def _make_bars(self, closes: list[float], volumes: list[float] | None = None) -> list[dict[str, float | str]]:
        bars = []
        for idx, c in enumerate(closes):
            vol = volumes[idx] if volumes is not None else 1_000_000.0
            bars.append(
                {
                    "date": f"2026-01-{idx + 1:02d}" if idx < 31 else f"2026-02-{idx - 30:02d}",
                    "open": c,
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                    "volume": vol,
                }
            )
        return bars

    def test_simulate_tomorrow_crowd_states_and_strict_tightening(self) -> None:
        valid_heats = {"冷清观望", "温和偏暖", "拥挤过热", "恐慌抛售"}
        expected_groups = ["追涨与趋势资金", "获利盘与止损抛压", "避险与观望资金"]

        # Overheated series: sharp recent surge above MA20
        hot_closes = [100.0] * 25 + [102.0, 104.5, 107.0, 110.0, 113.5]
        hot_vols = [1_000_000.0] * 29 + [2_000_000.0]
        res_hot = simulate_tomorrow_crowd(self._make_bars(hot_closes, hot_vols))
        self.assertEqual(res_hot["crowd_heat"], "拥挤过热")
        self.assertGreaterEqual(res_hot["position_multiplier"], 0.5)
        self.assertLess(res_hot["position_multiplier"], 1.0)
        self.assertEqual([p["group"] for p in res_hot["participants"]], expected_groups)
        for k in ("ret_5d", "ret_20d", "ma20_dist", "vol_ratio", "streak"):
            self.assertIn(k, res_hot["signals"])

        # Panic selloff series: sharp recent drop below MA20
        panic_closes = [100.0] * 25 + [98.0, 95.5, 93.0, 90.0, 87.0]
        panic_vols = [1_000_000.0] * 29 + [2_200_000.0]
        res_panic = simulate_tomorrow_crowd(self._make_bars(panic_closes, panic_vols))
        self.assertEqual(res_panic["crowd_heat"], "恐慌抛售")
        self.assertEqual(res_panic["position_multiplier"], 0.5)

        # Gentle warm uptrend series
        warm_closes = [100.0 + i * 0.12 for i in range(30)]
        res_warm = simulate_tomorrow_crowd(self._make_bars(warm_closes))
        self.assertEqual(res_warm["crowd_heat"], "温和偏暖")
        self.assertGreaterEqual(res_warm["position_multiplier"], 0.5)
        self.assertLessEqual(res_warm["position_multiplier"], 1.0)

        # Flat/quiet series
        quiet_closes = [100.0 + (0.1 if i % 2 == 0 else -0.1) for i in range(30)]
        res_quiet = simulate_tomorrow_crowd(self._make_bars(quiet_closes))
        self.assertEqual(res_quiet["crowd_heat"], "冷清观望")
        self.assertGreaterEqual(res_quiet["position_multiplier"], 0.5)
        self.assertLessEqual(res_quiet["position_multiplier"], 1.0)

        # Deterministic on real demo bars
        demo = generate_demo_bars("QQQ", days=120)
        r1 = simulate_tomorrow_crowd(demo)
        r2 = simulate_tomorrow_crowd(demo)
        self.assertEqual(r1, r2)
        self.assertIn(r1["crowd_heat"], valid_heats)
        self.assertGreaterEqual(r1["position_multiplier"], 0.5)
        self.assertLessEqual(r1["position_multiplier"], 1.0)

    def test_auto_recommend_for_all_sectors_demo(self) -> None:
        self.assertEqual(set(SECTOR_PRESETS.keys()), {"us_core", "cn_etf", "us_sector"})
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "adv_test.db")
            for sector_id in ("us_core", "cn_etf", "us_sector"):
                rec = auto_recommend_for_sector(
                    sector_id=sector_id,
                    capital=1000.0,
                    min_commission=0.0,
                    source="demo",
                    cache_db=db_path,
                    base_dir=tmp,
                )
                self.assertEqual(rec["sector_id"], sector_id)
                self.assertEqual(len(rec["candidates_summary"]), 3)
                scores = [c["oos_score"] for c in rec["candidates_summary"]]
                self.assertEqual(scores, sorted(scores, reverse=True))
                self.assertTrue(rec["candidates_summary"][0]["selected"])

                fp = rec["final_plan"]
                self.assertTrue(fp["chosen_strategy_name"])
                self.assertTrue(fp["why_this_strategy"])
                self.assertTrue(fp["crowd_adjustment_note"])
                self.assertIn("不构成任何投资建议", fp["disclaimer"])
                self.assertLessEqual(fp["effective_position_pct"], fp["base_position_pct"] + 1e-9)

                crowd = rec["crowd_simulation"]
                self.assertGreaterEqual(crowd["position_multiplier"], 0.5)
                self.assertLessEqual(crowd["position_multiplier"], 1.0)
                self.assertEqual(len(crowd["participants"]), 3)

                for key in (
                    "best_backtest",
                    "best_audit",
                    "correlation",
                    "risk",
                    "impact_model",
                    "capital_sandbox",
                    "macro_snapshot",
                    "decision_chain",
                    "realtime_quotes",
                    "news_pulse",
                    "strategy_trace",
                ):
                    self.assertIn(key, rec)
                self.assertLessEqual(fp["effective_position_pct"], 0.25 + 1e-9)
                self.assertIn(fp["action_direction"], {"做多", "防御配置", "1倍反向防守", "空仓观望"})
                self.assertTrue(fp["invalidation_condition"])
                self.assertGreaterEqual(rec["impact_model"]["position_multiplier"], 0.35)
                self.assertLessEqual(rec["impact_model"]["position_multiplier"], 1.0)
                self.assertEqual(len(rec["impact_model"]["factors"]), 24)
                self.assertEqual(len(rec["impact_model"]["dimensions_summary"]), 5)
                self.assertEqual(len(rec["capital_sandbox"]["participants"]), 5)
                self.assertGreaterEqual(rec["capital_sandbox"]["position_multiplier"], 0.45)
                self.assertLessEqual(rec["capital_sandbox"]["position_multiplier"], 1.0)
                self.assertEqual(len(rec["decision_chain"]), 4)

            # Physical KILL file must force CASH and 0 amount
            (Path(tmp) / "KILL").write_text("STOP", encoding="utf-8")
            rec_halt = auto_recommend_for_sector(
                sector_id="us_core",
                capital=1000.0,
                source="demo",
                cache_db=db_path,
                base_dir=tmp,
            )
            self.assertEqual(rec_halt["risk"]["decision"], "HALT")
            self.assertEqual(rec_halt["final_plan"]["target_symbol"], "CASH")
            self.assertEqual(rec_halt["final_plan"]["suggested_amount"], 0.0)

    def test_auto_recommend_unknown_sector_raises(self) -> None:
        with self.assertRaises(ValueError):
            auto_recommend_for_sector(sector_id="nonexistent_sector", source="demo")


class TestCLISmoke(unittest.TestCase):
    def test_cli_subcommands_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "cli_test.db")

            for argv in (
                ["backtest", "--strategy", "trend_ma", "--symbol", "QQQ", "--source", "demo", "--db", db_path, "--json"],
                ["audit", "--strategy", "dual_momentum", "--symbols", "QQQ,SPY,GLD,TLT", "--source", "demo", "--db", db_path, "--json"],
                ["risk-check", "--equity", "950", "--peak", "1000", "--proposed", "0.30", "--base-dir", tmp, "--json"],
                ["paper-status", "--db", db_path, "--json"],
                ["advise", "--sector", "us_core", "--capital", "1000", "--min-fee", "0", "--source", "demo", "--db", db_path, "--base-dir", tmp, "--json"],
                ["realtime", "--sector", "us_core", "--source", "demo", "--db", db_path, "--json"],
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(argv)
                self.assertEqual(rc, 0)
                parsed = json.loads(buf.getvalue())
                self.assertIsInstance(parsed, dict)

            # Plain-Chinese CLI advise output (non-JSON) with external events
            buf_txt = io.StringIO()
            with redirect_stdout(buf_txt):
                rc_txt = cli.main(
                    [
                        "advise",
                        "--sector",
                        "cn_etf",
                        "--capital",
                        "1000",
                        "--min-fee",
                        "0",
                        "--source",
                        "demo",
                        "--events",
                        "tariff_geopolitics",
                        "--db",
                        db_path,
                        "--base-dir",
                        tmp,
                    ]
                )
            self.assertEqual(rc_txt, 0)
            out_txt = buf_txt.getvalue()
            self.assertIn("自动择优建议", out_txt)
            self.assertIn("多因子研判", out_txt)
            self.assertIn("五维24因子多面体汇总", out_txt)
            self.assertIn("五方逐利资本博弈沙盘", out_txt)
            self.assertIn("四步因果决策链", out_txt)
            self.assertIn("明日市场各方心理推演", out_txt)


class TestRealtimeAndFactors(unittest.TestCase):
    def test_merge_realtime_bar_same_day_next_day_and_immutability(self) -> None:
        base = [
            {"date": "2026-12-03", "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 1000.0},
            {"date": "2026-12-04", "open": 101.0, "high": 103.0, "low": 100.0, "close": 102.0, "volume": 1200.0},
        ]
        snapshot = copy.deepcopy(base)

        # Same-day update with higher price -> high must expand, open preserved
        same_day_q = {
            "symbol": "QQQ",
            "price": 105.0,
            "open": 101.5,
            "high": 104.0,
            "low": 98.5,
            "volume": 1800.0,
            "timestamp": "2026-12-04T15:00:00",
        }
        updated = merge_realtime_bar(base, same_day_q)
        self.assertEqual(base, snapshot)  # input not mutated
        self.assertEqual(len(updated), 2)
        self.assertEqual(updated[-1]["open"], 101.0)
        self.assertEqual(updated[-1]["close"], 105.0)
        self.assertGreaterEqual(updated[-1]["high"], 105.0)
        self.assertLessEqual(updated[-1]["low"], 98.5)
        self.assertEqual(detect_anomalies(updated), [])

        # Next-day append
        next_day_q = {
            "symbol": "QQQ",
            "price": 106.5,
            "open": 105.5,
            "high": 107.0,
            "low": 104.5,
            "volume": 950.0,
            "timestamp": "2026-12-07T10:30:00",
        }
        appended = merge_realtime_bar(base, next_day_q)
        self.assertEqual(base, snapshot)
        self.assertEqual(len(appended), 3)
        self.assertEqual(appended[-1]["date"], "2026-12-07")
        self.assertEqual(appended[-1]["close"], 106.5)
        self.assertGreaterEqual(appended[-1]["high"], max(appended[-1]["open"], appended[-1]["close"]))
        self.assertLessEqual(appended[-1]["low"], min(appended[-1]["open"], appended[-1]["close"]))

        # Stale quote (older date) is ignored
        stale_q = {"symbol": "QQQ", "price": 99.0, "timestamp": "2026-12-01T15:00:00"}
        self.assertEqual(merge_realtime_bar(base, stale_q), snapshot)

    def test_fetch_realtime_quotes_demo_and_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "rt_test.db")
            demo_q = fetch_realtime_quotes(["QQQ", "513100.SS"], cache_db=db_path, source="demo")
            self.assertEqual(set(demo_q.keys()), {"QQQ", "513100.SS"})
            for sym, q in demo_q.items():
                self.assertEqual(q["symbol"], sym)
                self.assertEqual(q["source"], "demo")
                self.assertFalse(q["is_realtime"])
                self.assertGreater(q["price"], 0.0)

            _save_realtime_quote(
                db_path,
                {
                    "symbol": "QQQ",
                    "name": "Invesco QQQ",
                    "price": 512.34,
                    "open": 510.0,
                    "high": 514.0,
                    "low": 509.0,
                    "prev_close": 508.0,
                    "change_pct": 0.008543,
                    "volume": 25000000.0,
                    "timestamp": "2026-12-08T16:00:00",
                    "source": "yahoo",
                },
            )
            cached_q = fetch_realtime_quotes(["QQQ"], cache_db=db_path, source="cache")
            self.assertIn("QQQ", cached_q)
            self.assertAlmostEqual(cached_q["QQQ"]["price"], 512.34, places=2)
            self.assertFalse(cached_q["QQQ"]["is_realtime"])

    def test_load_macro_context_demo_deterministic_and_valid(self) -> None:
        m1 = load_macro_context(source="demo")
        m2 = load_macro_context(source="demo")
        self.assertEqual(set(m1.keys()), set(MACRO_BAROMETER_SYMBOLS))
        self.assertEqual(m1, m2)
        for sym, series in m1.items():
            self.assertGreaterEqual(len(series), 100, sym)
            self.assertEqual(detect_anomalies(series), [], sym)

    def test_evaluate_comprehensive_impact_bounds_and_uncertainty_tightening(self) -> None:
        univ = load_universe(["QQQ", "SPY", "GLD", "TLT"], source="demo")
        univ_bars = {k: v["bars"] for k, v in univ.items()}
        macro_bars = load_macro_context(source="demo")

        calm_bars = [
            {
                "date": f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}",
                "open": 100.0 + i * 0.25,
                "high": 100.3 + i * 0.25,
                "low": 99.8 + i * 0.25,
                "close": 100.2 + i * 0.25,
                "volume": 1_000_000.0,
            }
            for i in range(120)
        ]
        res_calm = evaluate_comprehensive_impact(
            calm_bars,
            universe_bars=univ_bars,
            macro_bars=macro_bars,
            sector_id="us_core",
        )
        self.assertGreaterEqual(res_calm["composite_score"], -1.0)
        self.assertLessEqual(res_calm["composite_score"], 1.0)
        self.assertGreaterEqual(res_calm["uncertainty"], 0.0)
        self.assertLessEqual(res_calm["uncertainty"], 1.0)
        self.assertGreaterEqual(res_calm["position_multiplier"], 0.35)
        self.assertLessEqual(res_calm["position_multiplier"], 1.0)
        self.assertEqual(len(res_calm["factors"]), 24)
        self.assertEqual(len(res_calm["dimensions_summary"]), 5)
        expected_ids = {f[0] for f in FACTOR_REGISTRY}
        self.assertEqual({f["id"] for f in res_calm["factors"]}, expected_ids)
        for fac in res_calm["factors"]:
            self.assertGreaterEqual(fac["score"], -1.0)
            self.assertLessEqual(fac["score"], 1.0)
            self.assertGreaterEqual(fac["effectiveness"], 0.0)
            self.assertLessEqual(fac["effectiveness"], 1.0)
            self.assertIn(fac["impact_label"], {"正面支撑", "中性观望", "负面拖累"})
            self.assertTrue(fac["plain_reason"])

        # Historical analogue on full demo bars returns structured matches + explanation
        demo_qqq = generate_demo_bars("QQQ", days=300)
        res_demo = evaluate_comprehensive_impact(
            demo_qqq,
            universe_bars=univ_bars,
            macro_bars=macro_bars,
            sector_id="us_core",
        )
        analogue = res_demo["historical_analogue"]
        self.assertGreaterEqual(len(analogue["matches"]), 2)
        self.assertTrue(analogue["summary_plain"])
        self.assertTrue(analogue["why_this_time_differs"])

        # Inject extreme shock & volatility on latest bar -> weak_signal_amplified triggers & multiplier tightens
        shock_bars = copy.deepcopy(calm_bars)
        prev_c = shock_bars[-2]["close"]
        shock_bars[-1] = {
            "date": shock_bars[-1]["date"],
            "open": round(prev_c * 0.92, 4),
            "high": round(prev_c * 0.94, 4),
            "low": round(prev_c * 0.85, 4),
            "close": round(prev_c * 0.87, 4),
            "volume": 5_500_000.0,
        }
        res_shock = evaluate_comprehensive_impact(
            shock_bars,
            universe_bars=univ_bars,
            macro_bars=macro_bars,
            sector_id="us_core",
        )
        amplified_ids = [f["id"] for f in res_shock["factors"] if f["weak_signal_amplified"]]
        self.assertGreaterEqual(len(amplified_ids), 1)
        self.assertGreaterEqual(len(res_shock["latent_alerts"]), 1)

        # High-volatility & conflicting drop should increase uncertainty and tighten multiplier
        volatile_bars = []
        price = 120.0
        for i in range(120):
            swing = 0.045 if i % 2 == 0 else -0.055
            prev_p = price
            price = max(20.0, price * (1.0 + swing))
            volatile_bars.append(
                {
                    "date": f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}",
                    "open": round(prev_p * 1.01, 4),
                    "high": round(max(prev_p, price) * 1.03, 4),
                    "low": round(min(prev_p, price) * 0.96, 4),
                    "close": round(price, 4),
                    "volume": 2_500_000.0 if i > 100 else 1_000_000.0,
                }
            )
        res_vol = evaluate_comprehensive_impact(
            volatile_bars,
            universe_bars=univ_bars,
            macro_bars=macro_bars,
            sector_id="us_core",
        )
        self.assertGreater(res_vol["uncertainty"], res_calm["uncertainty"])
        self.assertLess(res_vol["position_multiplier"], res_calm["position_multiplier"])
        self.assertGreaterEqual(res_vol["position_multiplier"], 0.35)

    def test_external_events_affect_factor_24_transparently(self) -> None:
        bars = generate_demo_bars("QQQ", days=200)
        macro_bars = load_macro_context(source="demo")

        res_none = evaluate_comprehensive_impact(bars, macro_bars=macro_bars, external_events=None)
        res_tariff = evaluate_comprehensive_impact(
            bars, macro_bars=macro_bars, external_events=["tariff_geopolitics"]
        )
        res_ai = evaluate_comprehensive_impact(
            bars, macro_bars=macro_bars, external_events=["ai_tech_breakthrough"]
        )
        f_none = next(f for f in res_none["factors"] if f["id"] == "external_macro_events")
        f_tariff = next(f for f in res_tariff["factors"] if f["id"] == "external_macro_events")
        f_ai = next(f for f in res_ai["factors"] if f["id"] == "external_macro_events")

        self.assertEqual(f_none["score"], 0.0)
        self.assertLess(f_tariff["score"], 0.0)
        self.assertIn("关税", f_tariff["plain_reason"])
        self.assertGreater(f_ai["score"], 0.0)
        self.assertIn("AI", f_ai["plain_reason"])

    def test_simulate_capital_game_five_parties_and_bounds(self) -> None:
        bars = generate_demo_bars("513100.SS", days=200)
        univ = load_universe(["513100.SS", "518880.SS", "511010.SS"], source="demo")
        univ_bars = {k: v["bars"] for k, v in univ.items()}
        macro_bars = load_macro_context(source="demo")
        impact = evaluate_comprehensive_impact(
            bars,
            universe_bars=univ_bars,
            macro_bars=macro_bars,
            sector_id="cn_etf",
        )
        sandbox = simulate_capital_game(
            bars,
            impact,
            sector_id="cn_etf",
            universe_bars=univ_bars,
        )
        self.assertEqual(len(sandbox["participants"]), 5)
        expected_party_ids = {
            "global_institutions",
            "domestic_arbitrage",
            "momentum_hot_money",
            "retail_investors",
            "safe_haven_capital",
        }
        self.assertEqual({p["id"] for p in sandbox["participants"]}, expected_party_ids)
        for p in sandbox["participants"]:
            self.assertIn(p["stance"], {"偏多", "偏空", "分歧", "观望"})
            self.assertGreaterEqual(p["bias_score"], -1.0)
            self.assertLessEqual(p["bias_score"], 1.0)
            self.assertTrue(p["thinking"])
            self.assertTrue(p["likely_next_move"])
        self.assertIn(
            sandbox["overall_mood"],
            {"顺势共振", "高位派发陷阱", "恐慌错杀博弈", "多空拉锯消耗", "冷清观望"},
        )
        self.assertTrue(sandbox["equilibrium_summary"])
        self.assertGreaterEqual(sandbox["position_multiplier"], 0.45)
        self.assertLessEqual(sandbox["position_multiplier"], 1.0)


class TestV060ClosedLoopTraceabilityAndNotify(unittest.TestCase):
    def test_version_is_0_6_0(self) -> None:
        self.assertEqual(quant_workbench.__version__, "0.6.0")

    def test_fetch_market_news_pulse_demo_and_rss_offline_safety(self) -> None:
        from unittest import mock
        import urllib.error

        items = fetch_market_news_pulse(["QQQ", "SPY", "TLT"], source="demo")
        self.assertGreaterEqual(len(items), 4)
        for item in items:
            self.assertTrue(item["title"])
            self.assertTrue(item["source"])
            self.assertTrue(item["published_at"])
            self.assertIn(item["sentiment"], {"正面", "中性", "负面"})
            self.assertIn(item["relevance"], {"高", "中", "噪音"})
            self.assertTrue(item["impact_note"])
        self.assertTrue(any(it["relevance"] == "噪音" for it in items))
        self.assertTrue(any(it["relevance"] == "高" for it in items))

        # Live RSS network error gracefully falls back to []
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            self.assertEqual(fetch_market_news_pulse(["QQQ", "SPY"], source="live"), [])

        # Live RSS parses XML and classifies clickbait/rumors as 噪音
        sample_rss = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<rss><channel>"
            "<item><title>QQQ rallies on Fed rate cut hopes and AI growth</title><pubDate>2026-12-09</pubDate></item>"
            "<item><title>Shocking secret trick for 100x meme coin guaranteed profit rumor</title><pubDate>2026-12-09</pubDate></item>"
            "</channel></rss>"
        ).encode("utf-8")

        class _FakeResp:
            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return sample_rss

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
            parsed = fetch_market_news_pulse(["QQQ", "SPY"], source="live")
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["sentiment"], "正面")
        self.assertEqual(parsed[0]["relevance"], "高")
        self.assertEqual(parsed[1]["relevance"], "噪音")

    def test_build_strategy_traceability_maps_all_factors_and_noise(self) -> None:
        rec = auto_recommend_for_sector("cn_etf", capital=1000.0, source="demo")
        trace = build_strategy_traceability(
            rec["impact_model"],
            rec["capital_sandbox"],
            rec["risk"],
            rec["final_plan"],
            news_pulse=rec["news_pulse"],
        )
        valid_categories = {"核心驱动", "潜伏预警", "风控约束", "已过滤噪音"}
        valid_levers = {"方向判定", "仓位调节", "止损与边界", "标的轮动", "降权过滤（未干扰策略）"}

        rows = trace["rows"]
        # At least 24 factors + sandbox + risk + news_pulse items
        self.assertGreaterEqual(len(rows), 24 + len(rec["news_pulse"]))
        for r in rows:
            self.assertTrue(r["source_name"])
            self.assertTrue(r["raw_data"])
            self.assertIn(r["category"], valid_categories)
            self.assertIn(r["strategy_lever"], valid_levers)
            self.assertIsInstance(r["impact_score"], float)
            self.assertTrue(r["why_applied"])

        # Every single one of the 24 factors must be represented in rows
        row_sources = {r["source_name"] for r in rows}
        for fac in rec["impact_model"]["factors"]:
            self.assertIn(f"24因子·{fac['name']}", row_sources)

        noise_items = trace["noise_items"]
        self.assertGreaterEqual(len(noise_items), 2)
        for n in noise_items:
            self.assertEqual(n["category"], "已过滤噪音")
            self.assertEqual(n["strategy_lever"], "降权过滤（未干扰策略）")
            self.assertTrue(n["why_filtered"])

        self.assertEqual(trace["filtered_noise_count"], len(noise_items))
        self.assertEqual(
            trace["core_drivers_count"],
            sum(1 for r in rows if r["category"] == "核心驱动"),
        )
        self.assertTrue(trace["trace_summary_plain"])

    def test_send_feishu_quant_report_dry_run_and_signing(self) -> None:
        rec = auto_recommend_for_sector("us_core", capital=1000.0, source="demo")
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "company_config.local.json"
            secret_sentinel = "super_secret_do_not_leak_123"
            cfg_path.write_text(
                json.dumps(
                    {
                        "feishu_webhook_url": "https://open.feishu.cn/open-apis/bot/v2/hook/fake-id",
                        "feishu_secret": secret_sentinel,
                    }
                ),
                encoding="utf-8",
            )
            res = send_feishu_quant_report(rec, config_path=str(cfg_path), dry_run=True)
            self.assertTrue(res["ok"])
            self.assertFalse(res["sent"])
            self.assertTrue(res["dry_run"])
            self.assertTrue(res["signed"])

            payload = res["payload"]
            self.assertEqual(payload["msg_type"], "interactive")
            self.assertIn("timestamp", payload)
            self.assertIn("sign", payload)

            serialized = json.dumps(res, ensure_ascii=False)
            self.assertNotIn(secret_sentinel, serialized)
            self.assertNotIn("fake-id", serialized)
            card_md = res["card"]["elements"][0]["text"]["content"]
            self.assertIn("今日行动", card_md)
            self.assertIn("核心驱动因子 TOP 3", card_md)
            self.assertIn("已过滤噪音说明", card_md)
            self.assertIn("五方资本博弈均衡", card_md)
            self.assertIn("Paper-Only", card_md)

    def test_cli_report_and_paper_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "cli_v06.db")

            buf_rep = io.StringIO()
            with redirect_stdout(buf_rep):
                rc_rep = cli.main(
                    [
                        "report",
                        "--sector",
                        "cn_etf",
                        "--source",
                        "demo",
                        "--feishu",
                        "--dry-run",
                        "--db",
                        db_path,
                        "--base-dir",
                        tmp,
                        "--json",
                    ]
                )
            self.assertEqual(rc_rep, 0)
            rep_data = json.loads(buf_rep.getvalue())
            self.assertEqual(rep_data["sector_id"], "cn_etf")
            self.assertIn("news_pulse", rep_data)
            self.assertIn("strategy_trace", rep_data)
            self.assertIn("feishu_report", rep_data)
            self.assertTrue(rep_data["feishu_report"]["dry_run"])
            self.assertTrue(rep_data["feishu_report"]["ok"])

            buf_buy = io.StringIO()
            with redirect_stdout(buf_buy):
                rc_buy = cli.main(
                    [
                        "paper-record",
                        "--symbol",
                        "513100.SS",
                        "--side",
                        "BUY",
                        "--price",
                        "1.5",
                        "--shares",
                        "100",
                        "--fee",
                        "0.5",
                        "--note",
                        "cli_test_buy",
                        "--db",
                        db_path,
                        "--json",
                    ]
                )
            self.assertEqual(rc_buy, 0)
            buy_data = json.loads(buf_buy.getvalue())
            self.assertTrue(buy_data["ok"])
            self.assertEqual(buy_data["order"]["symbol"], "513100.SS")
            self.assertEqual(buy_data["order"]["side"], "BUY")
            self.assertAlmostEqual(buy_data["status"]["cash"], 849.5, places=2)

            buf_sell = io.StringIO()
            with redirect_stdout(buf_sell):
                rc_sell = cli.main(
                    [
                        "paper-record",
                        "--symbol",
                        "513100.SS",
                        "--side",
                        "SELL",
                        "--price",
                        "1.6",
                        "--shares",
                        "50",
                        "--fee",
                        "0.5",
                        "--note",
                        "cli_test_sell",
                        "--db",
                        db_path,
                        "--json",
                    ]
                )
            self.assertEqual(rc_sell, 0)
            sell_data = json.loads(buf_sell.getvalue())
            self.assertTrue(sell_data["ok"])
            self.assertEqual(len(sell_data["history"]), 2)
            self.assertAlmostEqual(sell_data["status"]["cash"], 929.0, places=2)


if __name__ == "__main__":
    unittest.main()
