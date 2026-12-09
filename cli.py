"""Command-line interface for Quant Workbench (100% pure Python stdlib)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure src/ is importable when invoked directly via `py cli.py ...`
_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from quant_workbench.advisor import SECTOR_PRESETS, auto_recommend_for_sector
from quant_workbench.audit import correlation_matrix, walk_forward_audit
from quant_workbench.backtest import run_dual_momentum_backtest, run_trend_ma_backtest
from quant_workbench.data import DEFAULT_UNIVERSE, fetch_realtime_quotes, load_bars, load_universe
from quant_workbench.notify import send_feishu_quant_report
from quant_workbench.paper import PaperLedger
from quant_workbench.risk import RiskConfig, evaluate_risk_gate


def _parse_symbols(raw: str) -> list[str]:
    return [s.strip().upper() for s in raw.split(",") if s.strip()]


def _cmd_backtest(args: argparse.Namespace) -> int:
    if args.strategy == "trend_ma":
        loaded = load_bars(args.symbol, source=args.source, cache_db=args.db)
        result = run_trend_ma_backtest(
            loaded["bars"],
            fast_window=args.fast,
            slow_window=args.slow,
            buffer_pct=args.buffer,
            initial_capital=args.capital,
            commission_bps=args.commission_bps,
            min_commission=args.min_fee,
            slippage_bps=args.slippage_bps,
            allow_inverse=args.inverse,
            symbol=loaded["symbol"],
        )
        output: dict[str, Any] = {
            "data_source": loaded["source"],
            "anomalies": loaded["anomalies"],
            "result": result,
        }
    else:
        symbols = _parse_symbols(args.symbols)
        univ = load_universe(symbols, source=args.source, cache_db=args.db)
        result = run_dual_momentum_backtest(
            univ,
            defensive_symbol=args.defensive,
            lookback=args.lookback,
            rebalance_days=args.rebalance,
            buffer_pct=args.buffer,
            initial_capital=args.capital,
            commission_bps=args.commission_bps,
            min_commission=args.min_fee,
            slippage_bps=args.slippage_bps,
        )
        output = {
            "data_sources": {k: v["source"] for k, v in univ.items()},
            "anomalies": {k: v["anomalies"] for k, v in univ.items() if v["anomalies"]},
            "result": result,
        }

    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    m = result["metrics"]
    print(f"=== Backtest: {result['strategy']} ===")
    print(f"Total Return    : {m['total_return'] * 100:+.2f}%  (Benchmark: {m['benchmark_return'] * 100:+.2f}%)")
    print(f"CAGR            : {m['cagr'] * 100:+.2f}%")
    print(f"Max Drawdown    : {m['max_drawdown'] * 100:.2f}%")
    print(f"Sharpe Ratio    : {m['sharpe']:.2f}")
    print(f"Win Rate        : {m['win_rate'] * 100:.1f}%  | Profit Factor: {m['profit_factor']:.2f}")
    print(f"Trades / Fees   : {m['trade_count']} trades | Total Fees: {m['total_fees']:.2f}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    symbols = _parse_symbols(args.symbols)
    univ = load_universe(symbols, source=args.source, cache_db=args.db)
    corr = correlation_matrix(univ)

    if args.strategy == "trend_ma":
        loaded = load_bars(args.symbol, source=args.source, cache_db=args.db)
        wf = walk_forward_audit(
            loaded["bars"],
            strategy="trend_ma",
            train_ratio=args.train_ratio,
            trials_tested=args.trials,
            initial_capital=args.capital,
            min_commission=args.min_fee,
            allow_inverse=args.inverse,
            symbol=loaded["symbol"],
        )
    else:
        wf = walk_forward_audit(
            univ,
            strategy="dual_momentum",
            train_ratio=args.train_ratio,
            trials_tested=args.trials,
            initial_capital=args.capital,
            min_commission=args.min_fee,
            defensive_symbol=args.defensive,
        )

    payload = {"walk_forward": wf, "correlation": corr}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    tr_m = wf["train"]["metrics"]
    te_m = wf["test"]["metrics"]
    ab = wf["alpha_beta"]
    k = wf["kelly"]
    print(f"=== Anti-Overfitting Audit: {wf['strategy']} ===")
    print(f"Train ({wf['train_period']['start']} ~ {wf['train_period']['end']}): "
          f"Ret={tr_m['total_return']*100:+.2f}%, Sharpe={tr_m['sharpe']:.2f}, MaxDD={tr_m['max_drawdown']*100:.2f}%")
    print(f"Test  ({wf['test_period']['start']} ~ {wf['test_period']['end']}): "
          f"Ret={te_m['total_return']*100:+.2f}%, Sharpe={te_m['sharpe']:.2f}, MaxDD={te_m['max_drawdown']*100:.2f}%")
    print(f"OOS Alpha/Beta  : Alpha(ann)={ab['alpha_annual']*100:+.2f}%, Beta={ab['beta']:.2f}")
    print(f"Kelly Sizing    : Full={k['full_kelly']*100:.1f}%, Half={k['half_kelly']*100:.1f}%, Quarter={k['quarter_kelly']*100:.1f}%")
    if wf["bonferroni_warning"]:
        print(f"[Bonferroni] {wf['bonferroni_warning']}")
    if wf["overfit_warning"]:
        for r in wf["overfit_reasons"]:
            print(f"[OVERFIT WARNING] {r}")
    print("\n=== Correlation Matrix ===")
    print("Symbols:", ", ".join(corr["symbols"]))
    for sym, row in zip(corr["symbols"], corr["matrix"]):
        print(f"  {sym:<10} " + " ".join(f"{v:+.2f}" for v in row))
    for w in corr["warnings"]:
        print(f"[CORR WARNING] {w}")
    return 0


def _cmd_risk_check(args: argparse.Namespace) -> int:
    cfg = RiskConfig(
        max_position_pct=args.max_pos,
        max_drawdown_halt_pct=args.max_dd,
        cooloff_losses=args.cooloff,
        kill_switch_file=args.kill_file,
    )
    res = evaluate_risk_gate(
        cfg,
        equity=args.equity,
        peak_equity=args.peak,
        proposed_position_pct=args.proposed,
        consecutive_losses=args.losses,
        base_dir=args.base_dir,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    print(f"=== Risk Gate: {res['decision']} ===")
    print(f"Proposed: {res['proposed_position_pct']*100:.1f}% -> Allowed: {res['allowed_position_pct']*100:.1f}%")
    print(f"Drawdown: {res['drawdown_pct']*100:.2f}% | Consecutive Losses: {res['consecutive_losses']} | Kill Switch: {res['kill_switch_active']}")
    for r in res["reasons"]:
        print(f"  - {r}")
    return 0


def _cmd_paper_status(args: argparse.Namespace) -> int:
    ledger = PaperLedger(db_path=args.db, initial_capital=args.capital)
    status = ledger.status()
    orders = ledger.history(limit=args.limit)
    payload = {"status": status, "orders": orders}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print("=== Paper Ledger Status ===")
    print(f"Initial Capital : {status['initial_capital']:.2f}")
    print(f"Cash            : {status['cash']:.2f}")
    print(f"Equity Estimate : {status['equity_estimate']:.2f}")
    print(f"Orders / Fees   : {status['total_orders']} orders | Fees: {status['total_fees']:.2f}")
    if status["positions"]:
        print("Positions:")
        for sym, pos in status["positions"].items():
            print(f"  {sym}: {pos['shares']} shares @ avg {pos['avg_cost']:.4f}")
    return 0


def _cmd_advise(args: argparse.Namespace) -> int:
    events = [e.strip().lower() for e in (args.events or "").split(",") if e.strip()]
    result = auto_recommend_for_sector(
        sector_id=args.sector,
        capital=args.capital,
        min_commission=args.min_fee,
        source=args.source,
        cache_db=args.db,
        base_dir=args.base_dir,
        external_events=events,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    fp = result["final_plan"]
    crowd = result["crowd_simulation"]
    impact = result.get("impact_model")
    sandbox = result.get("capital_sandbox")
    chain = result.get("decision_chain") or []

    print(f"=== 自动择优建议：{fp['sector_name']} ({result['source']}) ===")
    print(f"数据截止   : {fp['as_of_date']}")
    print(f"胜出方案   : {fp['chosen_strategy_name']}")
    print(f"当前走势   : {fp['trend_label']}")
    print(f"明日建议   : {fp['action_direction']} ({fp['action_label']}) · {fp['target_symbol']} (最新价 {fp['latest_price']})")
    print(f"参考金额   : {fp['suggested_amount']:.2f} (约 {fp['suggested_shares']:.2f} 份/股，仓位 {fp['position_pct'] * 100:.1f}%)")
    sl_str = f"{fp['stop_loss_price']}" if fp["stop_loss_price"] is not None else "无需设置"
    print(f"硬止损价   : {sl_str}")
    print(f"失效边界   : {fp.get('invalidation_condition', '')}")
    print(f"明日情绪   : {crowd['crowd_heat']} (仓位系数 {int(round(crowd['position_multiplier'] * 100))}%)")
    if impact:
        print(
            f"多因子研判 : {impact['regime_label']} "
            f"(综合分 {impact['composite_score']:+.2f} | 不确定性 {impact['uncertainty'] * 100:.0f}% | "
            f"仓位系数 {int(round(impact['position_multiplier'] * 100))}%)"
        )
    if sandbox:
        print(
            f"五方博弈   : {sandbox['overall_mood']} "
            f"(博弈仓位系数 {int(round(sandbox['position_multiplier'] * 100))}%)"
        )
        if sandbox.get("trap_warning"):
            print(f"陷阱预警   : {sandbox['trap_warning']}")
    print(f"择优原因   : {fp['why_this_strategy']}")
    print(f"情绪微调   : {fp['crowd_adjustment_note']}")
    if impact:
        print(f"因子结论   : {impact['summary_plain']}")
        print("\n--- 五维24因子多面体汇总 ---")
        for dim in impact.get("dimensions_summary", []):
            print(
                f"  [{dim['impact_label']}] {dim['name']} "
                f"(得分 {dim['score']:+.2f}, 有效权重 {dim['effective_weight']:.1%}, 因子数 {dim['factor_count']})"
            )
        alerts = impact.get("latent_alerts") or []
        if alerts:
            print("\n--- 潜在弱信号非线性放大预警 ---")
            for al in alerts:
                print(f"  [!] {al['name']} ({al['dimension']}, Z={al['z_score']:+.2f}): {al['reason']}")
        analogue = impact.get("historical_analogue")
        if analogue:
            print(f"\n历史相似状态 : {analogue['summary_plain']}")
            print(f"差异警示     : {analogue['why_this_time_differs']}")
    if sandbox:
        print("\n--- 五方逐利资本博弈沙盘 ---")
        for p in sandbox.get("participants", []):
            print(
                f"  [{p['stance']}] {p['name']} (倾向 {p['bias_score']:+.2f})："
                f"{p['thinking']} -> 动作：{p['likely_next_move']}"
            )
        print(f"  均衡结论：{sandbox['equilibrium_summary']}")
    if chain:
        print("\n--- 四步因果决策链 ---")
        for step in chain:
            print(f"  {step['title']}：{step['summary']}")
    print("\n--- 明日市场各方心理推演 ---")
    for part in crowd["participants"]:
        print(f"  [{part['group']}] {part['stance']}：{part['likely_move']}")
    print(f"\n提示：{fp['disclaimer']}")
    return 0


def _cmd_realtime(args: argparse.Namespace) -> int:
    if args.symbols:
        symbols = _parse_symbols(args.symbols)
    elif args.sector:
        symbols = list(SECTOR_PRESETS[args.sector]["symbols"])
    else:
        symbols = list(DEFAULT_UNIVERSE)

    quotes = fetch_realtime_quotes(symbols, cache_db=args.db, source=args.source)
    payload = {
        "sector": args.sector,
        "source": args.source,
        "quotes": quotes,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"=== Realtime Quotes ({args.source}) ===")
    for sym in symbols:
        q = quotes.get(sym)
        if not q:
            print(f"  {sym:<10} N/A")
            continue
        rt_tag = "LIVE" if q.get("is_realtime") else q.get("source", "cache").upper()
        print(
            f"  {sym:<10} {q['price']:>9.4f} ({q['change_pct'] * 100:+6.2f}%) "
            f"[{rt_tag}] @ {q['timestamp']}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from quant_workbench.server import run_server

    run_server(host=args.host, port=args.port, db_path=args.db)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    events = [e.strip().lower() for e in (args.events or "").split(",") if e.strip()]
    result = auto_recommend_for_sector(
        sector_id=args.sector,
        capital=args.capital,
        min_commission=args.min_fee,
        source=args.source,
        cache_db=args.db,
        base_dir=args.base_dir,
        external_events=events,
    )
    feishu_res: dict[str, Any] | None = None
    if args.feishu:
        feishu_res = send_feishu_quant_report(
            result,
            config_path=args.config,
            dry_run=args.dry_run,
        )

    if args.json:
        output = dict(result)
        if feishu_res is not None:
            output["feishu_report"] = feishu_res
        print(json.dumps(output, ensure_ascii=False, indent=2))
        if feishu_res is not None and not args.dry_run and not feishu_res.get("ok"):
            return 1
        return 0

    fp = result["final_plan"]
    trace = result.get("strategy_trace") or {}
    news = result.get("news_pulse") or []
    sandbox = result.get("capital_sandbox") or {}
    print(f"=== 全链路闭环日报：{fp['sector_name']} ({result['source']}) ===")
    print(f"数据截止   : {fp['as_of_date']} | 胜出方案: {fp['chosen_strategy_name']}")
    print(
        f"今日行动   : {fp['action_direction']} · {fp['target_symbol']} "
        f"| 金额 {fp['suggested_amount']:.2f} (约 {fp['suggested_shares']:.2f} 份, 仓位 {fp['position_pct'] * 100:.1f}%)"
    )
    print(f"硬止损价   : {fp['stop_loss_price'] if fp['stop_loss_price'] is not None else '无需设置'}")
    print(f"失效边界   : {fp.get('invalidation_condition', '')}")
    if trace:
        print(f"\n--- 数据到策略可追溯总览 (核心驱动 {trace.get('core_drivers_count', 0)} 项 | 过滤噪音 {trace.get('filtered_noise_count', 0)} 项) ---")
        print(trace.get("trace_summary_plain", ""))
        noise_items = trace.get("noise_items") or []
        if noise_items:
            print("已过滤噪音明细:")
            for item in noise_items[:5]:
                print(f"  - [{item.get('source_name', '')}] {item.get('why_filtered', '')}")
    if news:
        print(f"\n--- 市场新闻脉冲 ({len(news)} 条) ---")
        for n in news[:5]:
            print(f"  [{n['relevance']}/{n['sentiment']}] {n['title']} -> {n['impact_note']}")
    if sandbox:
        print(f"\n--- 五方资本博弈均衡：{sandbox.get('overall_mood', '')} ---")
        print(sandbox.get("equilibrium_summary", ""))
    if feishu_res is not None:
        print(f"\n[Feishu] {feishu_res.get('message', '')}")
        if not args.dry_run and not feishu_res.get("ok"):
            return 1
    print(f"\n提示：{fp['disclaimer']}")
    return 0


def _cmd_paper_record(args: argparse.Namespace) -> int:
    ledger = PaperLedger(db_path=args.db, initial_capital=args.capital)
    try:
        order = ledger.record_order(
            symbol=args.symbol,
            side=args.side,
            price=args.price,
            shares=args.shares,
            fee=args.fee,
            note=args.note,
        )
    except ValueError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    status = ledger.status()
    history = ledger.history(limit=args.limit)
    payload = {
        "ok": True,
        "mode": "paper-only",
        "order": order,
        "status": status,
        "history": history,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print("=== Paper Order Recorded (Paper-Only) ===")
    print(
        f"Order #{order['id']}: {order['side']} {order['shares']} {order['symbol']} "
        f"@ {order['price']:.4f} (Fee: {order['fee']:.2f})"
    )
    print(f"Cash After      : {status['cash']:.2f}")
    print(f"Equity Estimate : {status['equity_estimate']:.2f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quant-workbench",
        description="Personal Quantitative Trend Research System (100% Python stdlib)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # backtest
    p_bt = sub.add_parser("backtest", help="Run zero-look-ahead strategy backtest")
    p_bt.add_argument("--strategy", choices=["trend_ma", "dual_momentum"], default="trend_ma")
    p_bt.add_argument("--symbol", default="QQQ")
    p_bt.add_argument("--symbols", default=",".join(DEFAULT_UNIVERSE))
    p_bt.add_argument("--defensive", default="TLT")
    p_bt.add_argument("--fast", type=int, default=20)
    p_bt.add_argument("--slow", type=int, default=60)
    p_bt.add_argument("--lookback", type=int, default=60)
    p_bt.add_argument("--rebalance", type=int, default=20)
    p_bt.add_argument("--buffer", type=float, default=0.01)
    p_bt.add_argument("--capital", type=float, default=1000.0)
    p_bt.add_argument("--commission-bps", type=float, default=1.0)
    p_bt.add_argument("--min-fee", type=float, default=0.0)
    p_bt.add_argument("--slippage-bps", type=float, default=2.0)
    p_bt.add_argument("--source", choices=["demo", "auto", "cache", "yahoo"], default="auto")
    p_bt.add_argument("--inverse", action="store_true")
    p_bt.add_argument("--db", default="data/quant.db")
    p_bt.add_argument("--json", action="store_true")
    p_bt.set_defaults(func=_cmd_backtest)

    # audit
    p_au = sub.add_parser("audit", help="Run walk-forward & correlation anti-overfitting audit")
    p_au.add_argument("--strategy", choices=["trend_ma", "dual_momentum"], default="trend_ma")
    p_au.add_argument("--symbol", default="QQQ")
    p_au.add_argument("--symbols", default=",".join(DEFAULT_UNIVERSE))
    p_au.add_argument("--defensive", default="TLT")
    p_au.add_argument("--train-ratio", type=float, default=0.7)
    p_au.add_argument("--trials", type=int, default=1)
    p_au.add_argument("--capital", type=float, default=1000.0)
    p_au.add_argument("--min-fee", type=float, default=0.0)
    p_au.add_argument("--source", choices=["demo", "auto", "cache", "yahoo"], default="auto")
    p_au.add_argument("--inverse", action="store_true")
    p_au.add_argument("--db", default="data/quant.db")
    p_au.add_argument("--json", action="store_true")
    p_au.set_defaults(func=_cmd_audit)

    # risk-check
    p_rk = sub.add_parser("risk-check", help="Evaluate hard-coded risk gate and kill switch")
    p_rk.add_argument("--equity", type=float, required=True)
    p_rk.add_argument("--peak", type=float, required=True)
    p_rk.add_argument("--proposed", type=float, required=True)
    p_rk.add_argument("--losses", type=int, default=0)
    p_rk.add_argument("--max-pos", type=float, default=0.25)
    p_rk.add_argument("--max-dd", type=float, default=0.15)
    p_rk.add_argument("--cooloff", type=int, default=3)
    p_rk.add_argument("--kill-file", default="KILL")
    p_rk.add_argument("--base-dir", default=".")
    p_rk.add_argument("--json", action="store_true")
    p_rk.set_defaults(func=_cmd_risk_check)

    # paper-status
    p_ps = sub.add_parser("paper-status", help="Inspect SQLite paper trading ledger")
    p_ps.add_argument("--db", default="data/quant.db")
    p_ps.add_argument("--capital", type=float, default=1000.0)
    p_ps.add_argument("--limit", type=int, default=20)
    p_ps.add_argument("--json", action="store_true")
    p_ps.set_defaults(func=_cmd_paper_status)

    # advise
    p_ad = sub.add_parser(
        "advise",
        help="Auto-select best OOS strategy for a sector and simulate tomorrow's crowd",
    )
    p_ad.add_argument("--sector", choices=list(SECTOR_PRESETS.keys()), default="us_core")
    p_ad.add_argument("--capital", type=float, default=1000.0)
    p_ad.add_argument("--min-fee", type=float, default=0.0)
    p_ad.add_argument("--source", choices=["auto", "demo", "cache", "yahoo"], default="auto")
    p_ad.add_argument(
        "--events",
        default="",
        help="Comma-separated external event flags (e.g. fed_rate_window,tariff_geopolitics,ai_tech_breakthrough,earnings_peak)",
    )
    p_ad.add_argument("--db", default="data/quant.db")
    p_ad.add_argument("--base-dir", default=".")
    p_ad.add_argument("--json", action="store_true")
    p_ad.set_defaults(func=_cmd_advise)

    # realtime
    p_rt = sub.add_parser("realtime", help="Fetch real-time or cached/demo quotes")
    p_rt.add_argument("--sector", choices=list(SECTOR_PRESETS.keys()), default=None)
    p_rt.add_argument("--symbols", default=None)
    p_rt.add_argument("--source", choices=["auto", "demo", "cache", "live", "yahoo"], default="auto")
    p_rt.add_argument("--db", default="data/quant.db")
    p_rt.add_argument("--json", action="store_true")
    p_rt.set_defaults(func=_cmd_realtime)

    # serve
    p_sv = sub.add_parser("serve", help="Launch local HTTP dashboard server")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8765)
    p_sv.add_argument("--db", default="data/quant.db")
    p_sv.set_defaults(func=_cmd_serve)

    # report
    p_rp = sub.add_parser(
        "report",
        help="Generate full closed-loop quant report and optionally send Feishu card",
    )
    p_rp.add_argument("--sector", choices=list(SECTOR_PRESETS.keys()), default="us_core")
    p_rp.add_argument("--capital", type=float, default=1000.0)
    p_rp.add_argument("--min-fee", type=float, default=0.0)
    p_rp.add_argument("--source", choices=["auto", "demo", "cache", "yahoo"], default="auto")
    p_rp.add_argument("--events", default="")
    p_rp.add_argument("--feishu", action="store_true")
    p_rp.add_argument("--dry-run", action="store_true")
    p_rp.add_argument("--config", default=None)
    p_rp.add_argument("--db", default="data/quant.db")
    p_rp.add_argument("--base-dir", default=".")
    p_rp.add_argument("--json", action="store_true")
    p_rp.set_defaults(func=_cmd_report)

    # paper-record
    p_pr = sub.add_parser(
        "paper-record",
        help="Record a simulated BUY or SELL order into the PaperLedger SQLite database",
    )
    p_pr.add_argument("--symbol", required=True)
    p_pr.add_argument("--side", required=True, choices=["BUY", "SELL", "buy", "sell"])
    p_pr.add_argument("--price", type=float, required=True)
    p_pr.add_argument("--shares", type=float, required=True)
    p_pr.add_argument("--fee", type=float, default=0.0)
    p_pr.add_argument("--note", default="")
    p_pr.add_argument("--capital", type=float, default=1000.0)
    p_pr.add_argument("--limit", type=int, default=20)
    p_pr.add_argument("--db", default="data/quant.db")
    p_pr.add_argument("--json", action="store_true")
    p_pr.set_defaults(func=_cmd_paper_record)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
