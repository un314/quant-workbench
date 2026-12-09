"""Auto-sector strategy selector and tomorrow market crowd/opponent simulator (100% Python stdlib)."""

from __future__ import annotations

import math
import statistics
from typing import Any

from .audit import correlation_matrix, walk_forward_audit
from .backtest import (
    build_today_action_plan,
    run_dual_momentum_backtest,
    run_trend_ma_backtest,
)
from .data import Bar, fetch_realtime_quotes, load_macro_context, load_universe
from .factors import evaluate_comprehensive_impact
from .risk import RiskConfig, evaluate_risk_gate
from .sandbox import simulate_capital_game

SECTOR_PRESETS: dict[str, dict[str, Any]] = {
    "us_core": {
        "name": "美股科技与大盘",
        "symbols": ["QQQ", "SPY", "GLD", "TLT"],
        "primary": "QQQ",
        "defensive": "TLT",
    },
    "cn_etf": {
        "name": "国内跨境 1000 元实战池",
        "symbols": ["513100.SS", "518880.SS", "511010.SS"],
        "primary": "513100.SS",
        "defensive": "511010.SS",
    },
    "us_sector": {
        "name": "美股半导体与能源板块",
        "symbols": ["SMH", "XLE", "GLD", "TLT"],
        "primary": "SMH",
        "defensive": "TLT",
    },
}

_GENTLE_DISCLAIMER = (
    "仅基于历史真实数据与模拟盘研究参考，不构成任何投资建议；"
    "真实资金请务必在看懂规则并充分模拟验证后自行决策。"
)


def simulate_tomorrow_crowd(bars: list[Bar]) -> dict[str, Any]:
    """Deterministically simulate 3 market participant groups for tomorrow from recent real bars.

    Analyzes latest 20-60 bars:
      - 5-day and 20-day returns
      - Distance from 20-day moving average
      - Volume ratio vs 20-day average volume
      - Consecutive up/down streak
      - Recent 20-day return volatility

    Returns crowd heat, strictly tightening position_multiplier in [0.5, 1.0],
    3 participant stances/moves, a plain-Chinese tactical_note, and raw signals.
    """
    if not bars or len(bars) < 2:
        return {
            "crowd_heat": "冷清观望",
            "position_multiplier": 0.5,
            "participants": [
                {
                    "group": "追涨与趋势资金",
                    "stance": "暂无方向",
                    "likely_move": "近期行情数据不足，趋势资金大概率按兵不动，等待更清晰的走势。",
                },
                {
                    "group": "获利盘与止损抛压",
                    "stance": "观望为主",
                    "likely_move": "缺少连续波动，短期获利了结和恐慌止损的动力都不强。",
                },
                {
                    "group": "避险与观望资金",
                    "stance": "保持谨慎",
                    "likely_move": "场外资金偏谨慎，倾向先看清方向再决定是否进场。",
                },
            ],
            "tactical_note": "近期行情样本较少，已自动将模拟参考仓位收紧至 50%，耐心观望为主。",
            "signals": {
                "ret_5d": 0.0,
                "ret_20d": 0.0,
                "ma20_dist": 0.0,
                "vol_ratio": 1.0,
                "streak": 0,
            },
        }

    window = bars[-60:] if len(bars) > 60 else list(bars)
    closes = [float(b["close"]) for b in window]
    volumes = [max(0.0, float(b.get("volume", 0.0) or 0.0)) for b in window]
    n = len(closes)

    last_close = closes[-1]
    idx_5 = max(0, n - 1 - min(5, n - 1))
    idx_20 = max(0, n - 1 - min(20, n - 1))
    ret_5d = (last_close / closes[idx_5] - 1.0) if closes[idx_5] > 0.0 else 0.0
    ret_20d = (last_close / closes[idx_20] - 1.0) if closes[idx_20] > 0.0 else 0.0

    ma20_slice = closes[-min(20, n):]
    ma20 = sum(ma20_slice) / len(ma20_slice) if ma20_slice else last_close
    ma20_dist = (last_close / ma20 - 1.0) if ma20 > 0.0 else 0.0

    vol_slice = volumes[-min(20, n):]
    avg_vol_20 = sum(vol_slice) / len(vol_slice) if vol_slice else 0.0
    vol_ratio = (volumes[-1] / avg_vol_20) if avg_vol_20 > 1e-9 else 1.0

    # Consecutive up/down days ending at latest bar
    streak = 0
    for i in range(n - 1, 0, -1):
        diff = closes[i] - closes[i - 1]
        if diff > 1e-12:
            if streak < 0:
                break
            streak += 1
        elif diff < -1e-12:
            if streak > 0:
                break
            streak -= 1
        else:
            break

    # Recent 20-day daily volatility
    recent_rets: list[float] = []
    start_ret = max(1, n - 20)
    for i in range(start_ret, n):
        if closes[i - 1] > 0.0:
            recent_rets.append((closes[i] - closes[i - 1]) / closes[i - 1])
    vol_20d = statistics.stdev(recent_rets) if len(recent_rets) >= 2 else 0.0

    # Classify crowd heat deterministically
    is_overheated = (
        ma20_dist >= 0.045
        or ret_5d >= 0.045
        or (ret_20d >= 0.10 and ma20_dist >= 0.025)
        or (streak >= 4 and vol_ratio >= 1.25)
    )
    is_panic = (
        ret_5d <= -0.045
        or ma20_dist <= -0.045
        or ret_20d <= -0.08
        or (streak <= -3 and vol_ratio >= 1.25)
    )
    is_warm = (
        (ret_20d > 0.015 and ma20_dist > 0.0)
        or (ret_5d > 0.01 and ma20_dist >= -0.005)
    )

    if is_panic:
        crowd_heat = "恐慌抛售"
        mult = 0.5
        if ret_5d <= -0.07 or ma20_dist <= -0.07:
            mult = 0.5
    elif is_overheated:
        crowd_heat = "拥挤过热"
        mult = 0.65
        if ma20_dist >= 0.07 or ret_5d >= 0.07 or vol_ratio >= 1.8:
            mult = 0.55
    elif is_warm:
        crowd_heat = "温和偏暖"
        mult = 1.0
        if ma20_dist >= 0.03 or vol_20d >= 0.025:
            mult = 0.9
    else:
        crowd_heat = "冷清观望"
        mult = 0.8 if ret_20d >= 0.0 else 0.7

    # Strictly tighten within [0.5, 1.0]
    position_multiplier = round(max(0.5, min(1.0, mult)), 4)

    r5_txt = f"{ret_5d * 100:+.1f}%"
    r20_txt = f"{ret_20d * 100:+.1f}%"
    ma_txt = f"{ma20_dist * 100:+.1f}%"
    vr_txt = f"{vol_ratio:.2f} 倍"
    streak_txt = (
        f"连涨 {streak} 天" if streak > 0 else (f"连跌 {abs(streak)} 天" if streak < 0 else "昨日走平")
    )

    if crowd_heat == "拥挤过热":
        participants = [
            {
                "group": "追涨与趋势资金",
                "stance": "情绪亢奋、容易追高",
                "likely_move": (
                    f"近 5 日涨 {r5_txt}、已偏离 20 日均价 {ma_txt}（{streak_txt}），"
                    f"明天开盘可能还有惯性冲高，但接盘力量已偏拥挤。"
                ),
            },
            {
                "group": "获利盘与止损抛压",
                "stance": "落袋意愿显著升温",
                "likely_move": (
                    f"近 20 日累计涨 {r20_txt}，成交量达 20 日均量的 {vr_txt}，"
                    f"短线盈利盘明天随时可能借冲高集中兑现，造成盘中急回落。"
                ),
            },
            {
                "group": "避险与观望资金",
                "stance": "恐高不愿高位接棒",
                "likely_move": "理性观望资金普遍嫌当前价格偏贵，更倾向等回踩均线附近再考虑分批介入。",
            },
        ]
        tactical_note = (
            f"市场短期偏热（距 20 日均价 {ma_txt}），已自动将参考仓位收紧至原本的 "
            f"{int(round(position_multiplier * 100))}%，切忌盲目追高，严守止损线。"
        )
    elif crowd_heat == "恐慌抛售":
        participants = [
            {
                "group": "追涨与趋势资金",
                "stance": "快速撤离观望",
                "likely_move": (
                    f"近 5 日跌 {r5_txt}、低于 20 日均价 {ma_txt}（{streak_txt}），"
                    f"趋势资金大多已止损离场，短期不会急着回头拉升。"
                ),
            },
            {
                "group": "获利盘与止损抛压",
                "stance": "恐慌盘与被动止损集中释放",
                "likely_move": (
                    f"最新成交量为 20 日均量的 {vr_txt}，近 20 日回落 {r20_txt}，"
                    f"明天早盘仍可能出现情绪化惯性下探与止损踩踏。"
                ),
            },
            {
                "group": "避险与观望资金",
                "stance": "守住现金、防接飞刀",
                "likely_move": "稳健资金倾向先看跌势是否真正企稳，宁可少赚第一段也不贸然抄底。",
            },
        ]
        tactical_note = (
            f"当前市场处于恐慌释放阶段（近 5 日 {r5_txt}），已将参考仓位压缩至原本的 "
            f"{int(round(position_multiplier * 100))}%，优先保本防守、不接下跌飞刀。"
        )
    elif crowd_heat == "温和偏暖":
        participants = [
            {
                "group": "追涨与趋势资金",
                "stance": "稳步沿趋势加码",
                "likely_move": (
                    f"近 20 日稳步走强 {r20_txt}，价格位于 20 日均价上方 {ma_txt}（{streak_txt}），"
                    f"趋势资金愿意顺势持有而不过度躁动。"
                ),
            },
            {
                "group": "获利盘与止损抛压",
                "stance": "抛压温和可控",
                "likely_move": (
                    f"成交量为 20 日均量的 {vr_txt}，未见放量派发迹象，"
                    f"获利盘分歧较小，回调时容易有买盘承接。"
                ),
            },
            {
                "group": "避险与观望资金",
                "stance": "逢小回踩愿意补仓",
                "likely_move": "场外踏空资金心态平稳，倾向在盘中温和回落时逢低承接，对走势形成支撑。",
            },
        ]
        if position_multiplier < 1.0:
            tactical_note = (
                f"整体氛围温和偏暖，但短期波动略偏大，已将参考仓位微调至原本的 "
                f"{int(round(position_multiplier * 100))}%，按计划顺势执行即可。"
            )
        else:
            tactical_note = (
                "市场情绪温和偏暖、未见明显拥挤或恐慌，按策略正常参考仓位（100% 系数）稳步执行即可。"
            )
    else:
        participants = [
            {
                "group": "追涨与趋势资金",
                "stance": "缺乏方向、暂不发力",
                "likely_move": (
                    f"近 5 日变动 {r5_txt}、距 20 日均价 {ma_txt}（{streak_txt}），"
                    f"走势偏震荡，趋势资金多在等待明确突破信号。"
                ),
            },
            {
                "group": "获利盘与止损抛压",
                "stance": "高抛低吸、拉锯消化",
                "likely_move": (
                    f"成交量为 20 日均量的 {vr_txt}，场内筹码以小幅换手为主，"
                    f"涨一点有人卖、跌一点有人接，容易反复震荡。"
                ),
            },
            {
                "group": "避险与观望资金",
                "stance": "多看少动、保留子弹",
                "likely_move": "多数资金选择持币观望，不愿在震荡区间里频繁折腾损耗手续费。",
            },
        ]
        tactical_note = (
            f"市场偏冷清震荡，已自动将参考仓位收紧至原本的 "
            f"{int(round(position_multiplier * 100))}%，减少无效折腾、等方向明朗。"
        )

    return {
        "crowd_heat": crowd_heat,
        "position_multiplier": position_multiplier,
        "participants": participants,
        "tactical_note": tactical_note,
        "signals": {
            "ret_5d": round(ret_5d, 4),
            "ret_20d": round(ret_20d, 4),
            "ma20_dist": round(ma20_dist, 4),
            "vol_ratio": round(vol_ratio, 4),
            "streak": int(streak),
        },
    }


def _compute_benchmark_max_drawdown(equity_curve: list[dict[str, Any]]) -> float | None:
    vals = [float(p["benchmark"]) for p in equity_curve if p.get("benchmark") is not None]
    if not vals:
        return None
    peak = vals[0]
    max_dd = 0.0
    for val in vals:
        if val > peak:
            peak = val
        if peak > 0.0:
            dd = (peak - val) / peak
            if dd > max_dd:
                max_dd = dd
    return round(max_dd, 6)


def _normalize_split_metrics(section: dict[str, Any]) -> dict[str, Any]:
    src = section.get("metrics") if isinstance(section.get("metrics"), dict) else section
    return {
        "total_return": float(src.get("total_return", 0.0)),
        "cagr": float(src.get("cagr", 0.0)),
        "max_drawdown": float(src.get("max_drawdown", 0.0)),
        "sharpe_ratio": float(src.get("sharpe_ratio", src.get("sharpe", 0.0))),
        "sharpe": float(src.get("sharpe", src.get("sharpe_ratio", 0.0))),
        "win_rate": float(src.get("win_rate", 0.0)),
        "trade_count": int(src.get("trade_count", 0)),
        "metrics": dict(src),
    }


def _normalize_metrics(bt: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    raw_metrics = bt.get("metrics") if isinstance(bt.get("metrics"), dict) else {}
    audit_ab = audit.get("alpha_beta") if isinstance(audit.get("alpha_beta"), dict) else {}
    audit_kelly = audit.get("kelly") if isinstance(audit.get("kelly"), dict) else {}
    trades = bt.get("trades") if isinstance(bt.get("trades"), list) else []
    equity_curve = bt.get("equity_curve") if isinstance(bt.get("equity_curve"), list) else []

    total_fees = raw_metrics.get("total_fees")
    if total_fees is None:
        total_fees = sum(float(t.get("fee", 0.0) or 0.0) for t in trades)

    return {
        "total_return": float(raw_metrics.get("total_return", 0.0)),
        "benchmark_return": float(raw_metrics.get("benchmark_return", 0.0)),
        "cagr": float(raw_metrics.get("cagr", 0.0)),
        "max_drawdown": float(raw_metrics.get("max_drawdown", 0.0)),
        "benchmark_max_drawdown": _compute_benchmark_max_drawdown(equity_curve),
        "sharpe_ratio": float(raw_metrics.get("sharpe", 0.0)),
        "win_rate": float(raw_metrics.get("win_rate", 0.0)),
        "trade_count": int(raw_metrics.get("trade_count", len(trades))),
        "total_fees": round(float(total_fees), 4),
        "alpha": float(audit_ab.get("alpha_annual", 0.0)),
        "beta": float(audit_ab.get("beta", 0.0)),
        "quarter_kelly": float(audit_kelly.get("quarter_kelly", 0.0)),
    }


def _score_candidate_oos(audit: dict[str, Any]) -> float:
    """Score a candidate strictly on out-of-sample stability and drawdown (never train overfitting)."""
    tr_m = audit["train"]["metrics"]
    te_m = audit["test"]["metrics"]

    train_sharpe = float(tr_m.get("sharpe", 0.0))
    test_sharpe = float(te_m.get("sharpe", 0.0))
    test_dd = abs(float(te_m.get("max_drawdown", 0.0)))
    test_ret = float(te_m.get("total_return", 0.0))
    overfit_warning = bool(audit.get("overfit_warning", False))

    if not math.isfinite(test_sharpe):
        test_sharpe = -5.0
    if not math.isfinite(test_dd):
        test_dd = 1.0

    # Penalize train-to-test collapse so high-train/low-test curves never win
    collapse_penalty = max(0.0, train_sharpe - test_sharpe) * 0.25 if train_sharpe > 0.0 else 0.0
    overfit_penalty = 1.0 if overfit_warning else 0.0
    ret_bonus = 0.30 * max(-0.5, min(1.0, test_ret))

    score = test_sharpe - (2.5 * test_dd) + ret_bonus - overfit_penalty - collapse_penalty
    return round(score, 6)


def _consecutive_losses_from_trades(trades: list[dict[str, Any]]) -> int:
    streak = 0
    for trade in reversed(trades):
        pnl = trade.get("pnl")
        if pnl is None:
            continue
        if float(pnl) < 0.0:
            streak += 1
        else:
            break
    return streak


def _normalize_risk(risk_result: dict[str, Any], config: RiskConfig) -> dict[str, Any]:
    decision = str(risk_result.get("decision", "GO"))
    kill_active = bool(risk_result.get("kill_switch_active", False))
    dd = float(risk_result.get("drawdown_pct", 0.0) or 0.0)
    losses = int(risk_result.get("consecutive_losses", 0) or 0)
    return {
        **risk_result,
        "allowed": decision != "HALT" and not kill_active,
        "kill_exists": kill_active,
        "current_drawdown": dd,
        "max_drawdown_limit": config.max_drawdown_halt_pct,
        "consecutive_losses": losses,
        "max_consecutive_losses": config.cooloff_losses,
    }


def _build_macro_snapshot(macro_bars: dict[str, list[Bar]]) -> dict[str, dict[str, Any]]:
    snapshot: dict[str, dict[str, Any]] = {}
    for sym, series in macro_bars.items():
        if not series:
            continue
        closes = [float(b["close"]) for b in series if float(b.get("close") or 0.0) > 0.0]
        if not closes:
            continue
        idx5 = max(0, len(closes) - 1 - min(5, len(closes) - 1))
        idx20 = max(0, len(closes) - 1 - min(20, len(closes) - 1))
        r5 = (closes[-1] / closes[idx5] - 1.0) if closes[idx5] > 0.0 else 0.0
        r20 = (closes[-1] / closes[idx20] - 1.0) if closes[idx20] > 0.0 else 0.0
        snapshot[sym] = {
            "date": str(series[-1].get("date", "")),
            "close": round(closes[-1], 4),
            "ret_5d": round(r5, 4),
            "ret_20d": round(r20, 4),
        }
    return snapshot


def _resolve_action_direction(
    *,
    chosen_sym: str,
    action_label: str,
    defensive_symbol: str,
    effective_pct: float,
    risk_allowed: bool,
) -> str:
    if not risk_allowed or chosen_sym == "CASH" or effective_pct <= 0.0:
        return "空仓观望"
    if "反向" in action_label or chosen_sym == "SH":
        return "1倍反向防守"
    if chosen_sym == defensive_symbol or chosen_sym in {"TLT", "GLD", "511010.SS", "518880.SS"}:
        return "防御配置"
    return "做多"


def auto_recommend_for_sector(
    sector_id: str = "us_core",
    *,
    capital: float = 1000.0,
    min_commission: float = 0.0,
    source: str = "auto",
    cache_db: str = "data/quant.db",
    base_dir: str = ".",
    include_realtime: bool = True,
    external_events: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Auto-test 3 candidate strategies on a sector, pick the most OOS-stable winner,
    run tomorrow crowd simulation, enforce hard risk gate + crowd/impact tightening, and
    return a 100% plain-Chinese recommendation plus full internal audit details.
    """
    sid = (sector_id or "").strip().lower()
    if sid not in SECTOR_PRESETS:
        valid = ", ".join(SECTOR_PRESETS.keys())
        raise ValueError(f"Unknown sector: {sector_id!r}. Valid sectors: {valid}")

    preset = SECTOR_PRESETS[sid]
    symbols: list[str] = list(preset["symbols"])
    primary: str = str(preset["primary"])
    defensive: str = str(preset["defensive"])
    cap = max(10.0, float(capital))
    min_fee = max(0.0, float(min_commission))
    stop_loss_pct = 0.06
    mode = (source or "auto").strip().lower()
    use_rt = bool(include_realtime) and mode not in ("demo", "cache")
    rt_source = "demo" if mode == "demo" else ("cache" if (mode == "cache" or not include_realtime) else "auto")

    universe_payloads = load_universe(
        symbols,
        source=source,
        cache_db=cache_db,
        include_realtime=use_rt,
    )
    macro_bars = load_macro_context(
        source=source,
        cache_db=cache_db,
        include_realtime=use_rt,
    )
    macro_snapshot = _build_macro_snapshot(macro_bars)
    realtime_quotes = fetch_realtime_quotes(symbols, cache_db=cache_db, source=rt_source)
    universe_bars: dict[str, list[Bar]] = {
        sym: payload.get("bars", []) for sym, payload in universe_payloads.items()
    }
    primary_payload = universe_payloads.get(primary) or next(iter(universe_payloads.values()))
    primary_bars: list[Bar] = primary_payload.get("bars", [])
    resolved_source = str(primary_payload.get("source", source))
    primary_anomalies = list(primary_payload.get("anomalies", []))

    # Evaluate 3 candidate strategies on real sector data
    candidates: list[dict[str, Any]] = []

    # Candidate 1: 稳健趋势防守
    bt1 = run_trend_ma_backtest(
        primary_bars,
        initial_capital=cap,
        min_commission=min_fee,
        allow_inverse=False,
        stop_loss_pct=stop_loss_pct,
        symbol=primary,
    )
    au1 = walk_forward_audit(
        primary_bars,
        strategy="trend_ma",
        train_ratio=0.7,
        trials_tested=3,
        initial_capital=cap,
        min_commission=min_fee,
        allow_inverse=False,
        stop_loss_pct=stop_loss_pct,
        symbol=primary,
    )
    candidates.append(
        {
            "id": "trend_defensive",
            "name": "稳健趋势防守",
            "strategy": "trend_ma",
            "allow_inverse": False,
            "score": _score_candidate_oos(au1),
            "backtest": bt1,
            "audit": au1,
        }
    )

    # Candidate 2: 双向趋势（跌时1倍反向）
    bt2 = run_trend_ma_backtest(
        primary_bars,
        initial_capital=cap,
        min_commission=min_fee,
        allow_inverse=True,
        stop_loss_pct=stop_loss_pct,
        symbol=primary,
    )
    au2 = walk_forward_audit(
        primary_bars,
        strategy="trend_ma",
        train_ratio=0.7,
        trials_tested=3,
        initial_capital=cap,
        min_commission=min_fee,
        allow_inverse=True,
        stop_loss_pct=stop_loss_pct,
        symbol=primary,
    )
    candidates.append(
        {
            "id": "trend_bidirectional",
            "name": "双向趋势（跌时1倍反向）",
            "strategy": "trend_ma",
            "allow_inverse": True,
            "score": _score_candidate_oos(au2),
            "backtest": bt2,
            "audit": au2,
        }
    )

    # Candidate 3: 多标的强弱轮动
    bt3 = run_dual_momentum_backtest(
        universe_bars,
        defensive_symbol=defensive,
        initial_capital=cap,
        min_commission=min_fee,
        stop_loss_pct=stop_loss_pct,
    )
    au3 = walk_forward_audit(
        universe_bars,
        strategy="dual_momentum",
        train_ratio=0.7,
        trials_tested=3,
        defensive_symbol=defensive,
        initial_capital=cap,
        min_commission=min_fee,
        stop_loss_pct=stop_loss_pct,
    )
    candidates.append(
        {
            "id": "dual_momentum",
            "name": "多标的强弱轮动",
            "strategy": "dual_momentum",
            "allow_inverse": False,
            "score": _score_candidate_oos(au3),
            "backtest": bt3,
            "audit": au3,
        }
    )

    # Sort descending by out-of-sample stability score
    ranked = sorted(candidates, key=lambda c: c["score"], reverse=True)
    best = ranked[0]
    losers = ranked[1:]

    best_bt = best["backtest"]
    best_au = best["audit"]
    corr = correlation_matrix(universe_bars)

    # Evaluate hard-coded risk gate
    risk_cfg = RiskConfig()
    eq_curve = best_bt.get("equity_curve", [])
    trades = best_bt.get("trades", [])
    end_equity = float(eq_curve[-1]["equity"]) if eq_curve else cap
    peak_equity = max((float(p["equity"]) for p in eq_curve), default=cap)
    metrics_norm = _normalize_metrics(best_bt, best_au)
    proposed_pos = float(metrics_norm.get("quarter_kelly") or risk_cfg.max_position_pct)
    if proposed_pos <= 0.0:
        proposed_pos = risk_cfg.max_position_pct
    losses = _consecutive_losses_from_trades(trades)

    risk_raw = evaluate_risk_gate(
        risk_cfg,
        equity=end_equity,
        peak_equity=peak_equity,
        proposed_position_pct=proposed_pos,
        consecutive_losses=losses,
        base_dir=base_dir,
    )
    risk_norm = _normalize_risk(risk_raw, risk_cfg)

    # Build base next-day action plan from the winning strategy
    target_data = primary_bars if best["strategy"] == "trend_ma" else universe_bars
    base_plan = build_today_action_plan(
        best_bt,
        target_data,
        capital=cap,
        stop_loss_pct=stop_loss_pct,
        risk_gate=risk_norm,
        strategy=best["strategy"],
        target_symbol=primary,
    )

    # Run tomorrow crowd simulation, 24-factor polyhedron impact model, and 5-party capital game sandbox
    chosen_sym = str(base_plan.get("target_symbol", "CASH")).upper()
    crowd_symbol = chosen_sym if chosen_sym in universe_bars and universe_bars[chosen_sym] else primary
    crowd_bars = universe_bars.get(crowd_symbol, primary_bars)
    crowd = simulate_tomorrow_crowd(crowd_bars)
    impact_model = evaluate_comprehensive_impact(
        crowd_bars,
        universe_bars=universe_bars,
        realtime_quote=realtime_quotes.get(crowd_symbol),
        macro_bars=macro_bars,
        external_events=external_events,
        sector_id=sid,
    )
    capital_sandbox = simulate_capital_game(
        crowd_bars,
        impact_model,
        sector_id=sid,
        realtime_quote=realtime_quotes.get(crowd_symbol),
        universe_bars=universe_bars,
    )

    # Strictly tighten position across risk_gate, crowd, impact_model, and capital_sandbox (never loosens!)
    risk_allowed_pct = float(risk_norm.get("allowed_position_pct", 0.0))
    crowd_mult = float(crowd["position_multiplier"])
    impact_mult = float(impact_model["position_multiplier"])
    sandbox_mult = float(capital_sandbox["position_multiplier"])
    effective_pct = round(
        min(
            risk_allowed_pct,
            risk_allowed_pct * crowd_mult,
            risk_allowed_pct * impact_mult,
            risk_allowed_pct * sandbox_mult,
        ),
        6,
    )
    if not risk_norm.get("allowed", True):
        effective_pct = 0.0

    latest_price = float(base_plan.get("latest_price", 0.0))
    if chosen_sym == "CASH" or effective_pct <= 0.0:
        suggested_amount = 0.0
        suggested_shares = 0.0
    else:
        suggested_amount = round(cap * effective_pct, 2)
        suggested_shares = round(suggested_amount / latest_price, 2) if latest_price > 0.0 else 0.0

    action_direction = _resolve_action_direction(
        chosen_sym=chosen_sym,
        action_label=str(base_plan.get("action_label", "空仓观望")),
        defensive_symbol=defensive,
        effective_pct=effective_pct,
        risk_allowed=bool(risk_norm.get("allowed", True)),
    )
    sl_price = base_plan.get("stop_loss_price")
    if action_direction == "空仓观望":
        invalidation_condition = (
            "若后续行情重新站稳20日/60日均线之上、五维综合得分转正且硬风控门禁解除，则空仓观望结论失效，可重新评估分批介入。"
        )
    else:
        sl_clause = f"价格跌破硬止损价 {sl_price}（-{stop_loss_pct * 100:.0f}%）" if sl_price is not None else "组合回撤逼近风控红线"
        invalidation_condition = (
            f"出现以下任一情形本结论立即失效并执行防守：{sl_clause}；"
            f"或24因子状态切换为「恐慌承压」；或五方博弈升级为「高位派发陷阱」且出现放量破位；或触发本地 KILL 急停文件。"
        )

    # Plain-Chinese explanation of why this strategy beat the other 2
    best_te = best_au["test"]["metrics"]
    best_te_ret = float(best_te.get("total_return", 0.0)) * 100.0
    best_te_dd = abs(float(best_te.get("max_drawdown", 0.0))) * 100.0

    loser_notes: list[str] = []
    for l_cand in losers:
        l_te = l_cand["audit"]["test"]["metrics"]
        l_ret = float(l_te.get("total_return", 0.0)) * 100.0
        l_dd = abs(float(l_te.get("max_drawdown", 0.0))) * 100.0
        if l_cand["audit"].get("overfit_warning"):
            reason_tag = f"近期真实考验期表现失稳（近期收益 {l_ret:+.1f}%、最大回撤 {l_dd:.1f}%）"
        elif l_dd > best_te_dd + 2.0:
            reason_tag = f"近期最大回撤偏大（跌去 {l_dd:.1f}%，收益 {l_ret:+.1f}%）"
        else:
            reason_tag = f"近期稳健度不及胜出方案（近期收益 {l_ret:+.1f}%、最大回撤 {l_dd:.1f}%）"
        loser_notes.append(f"「{l_cand['name']}」因{reason_tag}被淘汰")

    why_this_strategy = (
        f"系统用「{preset['name']}」近 5 年行情自动对比了 3 套方案，专门看它们在最近一段"
        f"未参与调参的真实考验期里稳不稳、亏得深不深。最终「{best['name']}」胜出"
        f"（近期考验期收益 {best_te_ret:+.1f}%，最大回撤仅 {best_te_dd:.1f}%）；"
        + "；".join(loser_notes)
        + "。"
    )

    if chosen_sym == "CASH":
        crowd_adjustment_note = (
            f"明日市场情绪沙盘显示「{crowd['crowd_heat']}」（参考 {crowd_symbol} 近期走势）。"
            f"当前方案本身建议空仓观望，恰好避开短期波动，无需急着出手。"
        )
    elif not risk_norm.get("allowed", True):
        crowd_adjustment_note = (
            f"硬风控门禁已触发暂停开仓，明日统一保持现金观望（情绪沙盘：{crowd['crowd_heat']}）。"
        )
    else:
        crowd_adjustment_note = (
            f"明日市场情绪沙盘判断为「{crowd['crowd_heat']}」，"
            f"系统将安全仓位系数设为 {int(round(crowd_mult * 100))}%（最终参考仓位占本金 "
            f"{effective_pct * 100:.1f}%）。{crowd['tactical_note']}"
        )

    final_plan = {
        "as_of_date": base_plan.get("as_of_date", ""),
        "sector_id": sid,
        "sector_name": preset["name"],
        "chosen_strategy_id": best["id"],
        "chosen_strategy_name": best["name"],
        "chosen_strategy_key": best["strategy"],
        "trend_label": base_plan.get("trend_label", "下跌或震荡 · 防守"),
        "action_label": base_plan.get("action_label", "空仓观望"),
        "action_direction": action_direction,
        "target_symbol": chosen_sym,
        "latest_price": latest_price,
        "suggested_amount": suggested_amount,
        "suggested_shares": suggested_shares,
        "base_position_pct": round(risk_allowed_pct, 4),
        "crowd_multiplier": crowd_mult,
        "impact_multiplier": impact_mult,
        "sandbox_multiplier": sandbox_mult,
        "position_pct": round(effective_pct, 4),
        "effective_position_pct": round(effective_pct, 4),
        "stop_loss_price": sl_price,
        "stop_loss_pct": stop_loss_pct,
        "invalidation_condition": invalidation_condition,
        "why_this_strategy": why_this_strategy,
        "crowd_adjustment_note": crowd_adjustment_note,
        "signal_reason": base_plan.get("plain_reason", ""),
        "plain_reason": (
            f"{base_plan.get('plain_reason', '')} {why_this_strategy} "
            f"{crowd_adjustment_note} {impact_model['summary_plain']} "
            f"{capital_sandbox['equilibrium_summary']}"
        ).strip(),
        "disclaimer": _GENTLE_DISCLAIMER,
    }

    # Build 4-stage rational decision chain
    rt_live_count = sum(1 for q in realtime_quotes.values() if q.get("is_realtime"))
    vix_snap = macro_snapshot.get("^VIX")
    vix_desc = f"VIX报 {vix_snap['close']:.1f}（5日 {vix_snap['ret_5d'] * 100:+.1f}%）" if vix_snap else "VIX暂缺"
    events_list = [str(e).strip().lower() for e in (external_events or []) if str(e).strip()]
    decision_chain = [
        {
            "step": 1,
            "stage": "实时与宏观数据",
            "title": "1. 实时与宏观数据",
            "summary": (
                f"已加载「{preset['name']}」{len(symbols)} 只标的（数据源：{resolved_source}，实时行情 {rt_live_count} 只），"
                f"同步接入 {len(macro_snapshot)} 项全球宏观晴雨表（{vix_desc}）"
                + (f"，叠加外生事件：{', '.join(events_list)}。" if events_list else "。")
            ),
        },
        {
            "step": 2,
            "stage": "24因子多面体研判",
            "title": "2. 24因子多面体研判",
            "summary": (
                f"{impact_model['summary_plain']} "
                f"{impact_model['historical_analogue']['summary_plain']}"
            ),
        },
        {
            "step": 3,
            "stage": "五方逐利资本博弈",
            "title": "3. 五方逐利资本博弈",
            "summary": (
                f"博弈均衡判定为「{capital_sandbox['overall_mood']}」（博弈仓位系数 {int(round(sandbox_mult * 100))}%）。"
                + (f" {capital_sandbox['trap_warning']}" if capital_sandbox["trap_warning"] else "")
                + f" {capital_sandbox['equilibrium_summary']}"
            ),
        },
        {
            "step": 4,
            "stage": "最终策略与失效边界",
            "title": "4. 最终策略与失效边界",
            "summary": (
                f"最终执行方向「{action_direction}」· 标的 {chosen_sym}，参考仓位 {effective_pct * 100:.1f}% "
                f"（金额 {suggested_amount:.2f} / 约 {suggested_shares:.2f} 份），"
                f"硬止损价 {sl_price if sl_price is not None else '无需设置'}。{invalidation_condition}"
            ),
        },
    ]

    candidates_summary = []
    for rank_idx, c in enumerate(ranked, start=1):
        tr_m = c["audit"]["train"]["metrics"]
        te_m = c["audit"]["test"]["metrics"]
        full_m = c["backtest"]["metrics"]
        candidates_summary.append(
            {
                "rank": rank_idx,
                "selected": rank_idx == 1,
                "id": c["id"],
                "name": c["name"],
                "strategy": c["strategy"],
                "allow_inverse": c["allow_inverse"],
                "oos_score": c["score"],
                "overfit_warning": bool(c["audit"].get("overfit_warning", False)),
                "full_return": float(full_m.get("total_return", 0.0)),
                "full_max_drawdown": float(full_m.get("max_drawdown", 0.0)),
                "train_return": float(tr_m.get("total_return", 0.0)),
                "train_sharpe": float(tr_m.get("sharpe", 0.0)),
                "test_return": float(te_m.get("total_return", 0.0)),
                "test_sharpe": float(te_m.get("sharpe", 0.0)),
                "test_max_drawdown": float(te_m.get("max_drawdown", 0.0)),
                "trade_count": int(full_m.get("trade_count", 0)),
            }
        )

    best_audit_normalized = {
        **best_au,
        "train": _normalize_split_metrics(best_au["train"]),
        "test": _normalize_split_metrics(best_au["test"]),
    }

    return {
        "sector_id": sid,
        "sector_name": preset["name"],
        "symbols": symbols,
        "primary_symbol": primary,
        "defensive_symbol": defensive,
        "source": resolved_source,
        "params": {
            "capital": cap,
            "min_fee": min_fee,
            "stop_loss": stop_loss_pct,
            "source": source,
            "external_events": events_list,
        },
        "bars": crowd_bars,
        "anomalies": primary_anomalies,
        "final_plan": final_plan,
        "crowd_simulation": crowd,
        "capital_sandbox": capital_sandbox,
        "macro_snapshot": macro_snapshot,
        "decision_chain": decision_chain,
        "impact_model": impact_model,
        "realtime_quotes": realtime_quotes,
        "candidates_summary": candidates_summary,
        "best_backtest": best_bt,
        "best_audit": best_audit_normalized,
        "metrics": metrics_norm,
        "correlation": corr,
        "risk": risk_norm,
    }
