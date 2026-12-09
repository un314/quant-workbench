"""24-Factor Polyhedron comprehensive impact engine (100% pure Python stdlib).

Architecture (strictly zero look-ahead):
  1. Perception: extract 24 registered cues across 5 dimensions from historical bars,
     realtime quotes, global macro barometers, and optional external event flags.
  2. Effectiveness Audit: evaluate each factor's rolling directional utility and
     downweight noisy/missing low-utility factors.
  3. Dynamic Weak-Signal Amplification: amplify small-weight factors with extreme
     z-score (|z| >= 2.0) or sharp trend divergence up to 2x and surface latent alerts.
  4. Historical Regime Analogue: locate closest past regime windows and explicitly
     explain why history cannot be blindly copied.
  5. Synthesis: produce composite_score, uncertainty, confidence, regime_label, and
     strictly tightening position_multiplier in [0.35, 1.0].
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from .data import Bar

DIMENSION_METADATA: list[tuple[str, str]] = [
    ("trend_structure", "价格结构与多周期趋势"),
    ("volatility_uncertainty", "波动率与不确定性"),
    ("volume_microstructure", "量价微观与资金行为"),
    ("cross_asset_macro", "跨资产与全球宏观晴雨表"),
    ("market_structure_exogenous", "市场结构与科技政经外生维度"),
]

_DIM_NAME_MAP: dict[str, str] = dict(DIMENSION_METADATA)

# 24 registered factors across 5 dimensions; base_weights sum to 1.00
FACTOR_REGISTRY: list[tuple[str, str, str, float]] = [
    # Dimension 1: 价格结构与多周期趋势 (0.25)
    ("ma_trend_spread", "均线结构与斜率", "trend_structure", 0.06),
    ("momentum_20d", "20日短期动量", "trend_structure", 0.05),
    ("momentum_60d", "60日中期趋势", "trend_structure", 0.05),
    ("channel_breakout_pos", "20日唐奇安通道位置", "trend_structure", 0.05),
    ("trend_consistency", "趋势一致性与平滑度", "trend_structure", 0.04),
    # Dimension 2: 波动率与不确定性 (0.22)
    ("realized_vol_20d", "20日已实现波动率", "volatility_uncertainty", 0.06),
    ("vol_acceleration", "波动率加速度", "volatility_uncertainty", 0.04),
    ("intraday_range_stress", "日内振幅压力", "volatility_uncertainty", 0.04),
    ("overnight_gap_shock", "隔夜跳空冲击", "volatility_uncertainty", 0.04),
    ("downside_drawdown_slope", "60日回撤与下行偏度", "volatility_uncertainty", 0.04),
    # Dimension 3: 量价微观与资金行为 (0.21)
    ("volume_ratio_20d", "20日量比活跃度", "volume_microstructure", 0.04),
    ("price_volume_alignment", "量价配合与OBV斜率", "volume_microstructure", 0.05),
    ("intraday_clv", "日内收盘位置(CLV)", "volume_microstructure", 0.04),
    ("rsi_14_crowding", "14日RSI拥挤度", "volume_microstructure", 0.04),
    ("ma20_mean_reversion", "20日均线偏离度", "volume_microstructure", 0.04),
    # Dimension 4: 跨资产与全球宏观晴雨表 (0.19)
    ("vix_fear_gauge", "VIX恐慌晴雨表", "cross_asset_macro", 0.05),
    ("rates_bond_pressure", "美债利率环境(TLT)", "cross_asset_macro", 0.04),
    ("usd_liquidity_pressure", "美元流动性压力(UUP)", "cross_asset_macro", 0.03),
    ("gold_safe_haven_flow", "黄金避险资金流(GLD)", "cross_asset_macro", 0.03),
    ("cross_asset_corr_stress", "跨资产相关性与防御超额", "cross_asset_macro", 0.04),
    # Dimension 5: 市场结构与科技政经外生维度 (0.13)
    ("tech_cycle_proxy", "科技与AI周期(SMH/SPY)", "market_structure_exogenous", 0.04),
    ("geopolitics_energy_proxy", "地缘与能源通胀(XLE/SPY)", "market_structure_exogenous", 0.03),
    ("cross_border_basis", "跨境溢折价/实时脉冲", "market_structure_exogenous", 0.03),
    ("external_macro_events", "政经外生事件冲击", "market_structure_exogenous", 0.03),
]

EXTERNAL_EVENT_CATALOG: dict[str, dict[str, Any]] = {
    "fed_rate_window": {
        "name": "美联储议息/利率窗口",
        "score": -0.35,
        "uncertainty_add": 0.08,
        "reason": "利率决议窗口期宏观波动显著放大，方向明朗前宜降噪控仓",
    },
    "tariff_geopolitics": {
        "name": "关税与地缘摩擦升温",
        "score": -0.45,
        "uncertainty_add": 0.10,
        "reason": "贸易关税或地缘冲突抬升风险溢价，压制风险资产估值",
    },
    "ai_tech_breakthrough": {
        "name": "AI/科技产业重大突破",
        "score": 0.40,
        "uncertainty_add": 0.03,
        "reason": "科技产业周期催化盈利预期与风险偏好，偏向利好成长主线",
    },
    "earnings_peak": {
        "name": "核心财报密集披露期",
        "score": -0.15,
        "uncertainty_add": 0.07,
        "reason": "财报季隔夜跳空风险升高，需防范业绩不及预期引发的单日缺口",
    },
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _impact_label(score: float) -> str:
    if score >= 0.15:
        return "正面支撑"
    if score <= -0.15:
        return "负面拖累"
    return "中性观望"


def _compute_rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < 2:
        return 50.0
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    recent = deltas[-period:]
    gains = [d for d in recent if d > 0.0]
    losses = [-d for d in recent if d < 0.0]
    avg_gain = sum(gains) / len(recent)
    avg_loss = sum(losses) / len(recent)
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 1e-12 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _pearson_corr(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 5:
        return 0.0
    x_s = xs[-n:]
    y_s = ys[-n:]
    mx = sum(x_s) / n
    my = sum(y_s) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x_s, y_s))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x_s))
    dy = math.sqrt(sum((b - my) ** 2 for b in y_s))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return _clamp(num / (dx * dy), -1.0, 1.0)


def _rolling_z_score(
    value: float,
    history: list[float],
    *,
    min_std: float = 1e-4,
    fallback_scale: float = 1.0,
) -> float:
    """Compute standardized z-score against strictly historical observations."""
    clean = [x for x in history if math.isfinite(x)]
    if len(clean) >= 5:
        mean_v = sum(clean) / len(clean)
        std_v = statistics.stdev(clean)
        denom = max(std_v, min_std)
        return round(_clamp((value - mean_v) / denom, -5.0, 5.0), 3)
    if fallback_scale > 1e-9:
        return round(_clamp(value / fallback_scale, -5.0, 5.0), 3)
    return 0.0


def _rolling_effectiveness(
    signal_series: list[float],
    closes: list[float],
    *,
    horizon: int = 5,
    available: bool = True,
) -> float:
    """Audit historical directional utility (0.0..1.0) strictly without look-ahead."""
    if not available:
        return 0.20
    n = min(len(signal_series), len(closes))
    if n < horizon + 12:
        return 0.55

    sigs: list[float] = []
    fut_rets: list[float] = []
    # Only use pairs strictly completed before the latest bar (i + horizon < n)
    for i in range(n - horizon):
        c0 = closes[i]
        c1 = closes[i + horizon]
        if c0 > 0.0 and math.isfinite(signal_series[i]):
            sigs.append(signal_series[i])
            fut_rets.append((c1 - c0) / c0)

    if len(sigs) < 10:
        return 0.55

    sig_std = statistics.stdev(sigs)
    if sig_std <= 1e-9:
        return 0.25

    corr = abs(_pearson_corr(sigs, fut_rets))
    # Directional hit rate where signal is meaningfully non-zero
    hits = 0
    active = 0
    for s, r in zip(sigs, fut_rets):
        if abs(s) >= 0.05 and abs(r) >= 1e-6:
            active += 1
            if s * r > 0.0:
                hits += 1
    hit_rate = (hits / active) if active >= 5 else 0.50
    # Blend correlation utility + directional consistency + variance presence
    eff = 0.38 + 0.35 * corr + 0.35 * max(0.0, hit_rate - 0.35)
    return round(_clamp(eff, 0.20, 0.95), 4)


def _ret_over(closes: list[float], lookback: int) -> float:
    if len(closes) < 2:
        return 0.0
    idx = max(0, len(closes) - 1 - min(lookback, len(closes) - 1))
    base = closes[idx]
    return (closes[-1] / base - 1.0) if base > 0.0 else 0.0


def _bar_closes(series: list[Bar] | None, tail: int = 120) -> list[float]:
    if not series:
        return []
    sl = series[-tail:] if len(series) > tail else series
    return [float(b["close"]) for b in sl if float(b.get("close") or 0.0) > 0.0]


def _compute_historical_analogue(
    bars: list[Bar],
    *,
    cur_ret_20d: float,
    cur_ann_vol_20d: float,
    cur_ma20_dist: float,
    vix_level: float | None,
    external_events: list[str],
    latent_alerts_count: int,
) -> dict[str, Any]:
    """Find top 2-3 historical regime windows matching today's (ret_20d, vol_20d, ma20_dist)
    and compute strictly observable next-10d outcomes + why this time could differ.
    """
    n = len(bars)
    if n < 80:
        return {
            "matches": [],
            "sample_count": 0,
            "win_rate_10d": 0.5,
            "avg_next_10d_return": 0.0,
            "summary_plain": "历史K线样本不足80个交易日，暂无法匹配可靠的历史相似状态。",
            "why_this_time_differs": "样本偏短，不能以历史类比替代当下风控与实时波动约束。",
        }

    closes = [float(b["close"]) for b in bars]
    dates = [str(b["date"]) for b in bars]

    candidates: list[dict[str, Any]] = []
    # Strictly historical: end at n - 11 so t + 10 <= n - 1 is fully realized in the past
    for t in range(60, n - 11):
        c_t = closes[t]
        c_20 = closes[t - 20]
        if c_t <= 0.0 or c_20 <= 0.0:
            continue
        r20 = c_t / c_20 - 1.0
        ma20_t = sum(closes[t - 19 : t + 1]) / 20.0
        ma_dist_t = (c_t / ma20_t - 1.0) if ma20_t > 0.0 else 0.0
        rets_t = [
            (closes[k] - closes[k - 1]) / closes[k - 1]
            for k in range(t - 19, t + 1)
            if closes[k - 1] > 0.0
        ]
        vol_t = (statistics.stdev(rets_t) * math.sqrt(252.0)) if len(rets_t) >= 2 else 0.0
        next_10d = (closes[t + 10] / c_t - 1.0) if c_t > 0.0 else 0.0

        # Standardized Euclidean distance in regime feature space
        d_r20 = (r20 - cur_ret_20d) / 0.06
        d_vol = (vol_t - cur_ann_vol_20d) / 0.12
        d_ma = (ma_dist_t - cur_ma20_dist) / 0.04
        dist = math.sqrt(d_r20 * d_r20 + d_vol * d_vol + d_ma * d_ma)
        similarity = round(_clamp(math.exp(-0.55 * dist), 0.0, 1.0), 4)

        candidates.append(
            {
                "index": t,
                "date": dates[t],
                "distance": dist,
                "similarity": similarity,
                "ret_20d": round(r20, 4),
                "ann_vol_20d": round(vol_t, 4),
                "ma20_dist": round(ma_dist_t, 4),
                "next_10d_return": round(next_10d, 4),
            }
        )

    candidates.sort(key=lambda item: item["distance"])
    selected: list[dict[str, Any]] = []
    for cand in candidates:
        if all(abs(cand["index"] - s["index"]) >= 15 for s in selected):
            selected.append(cand)
        if len(selected) >= 3:
            break

    if not selected:
        return {
            "matches": [],
            "sample_count": 0,
            "win_rate_10d": 0.5,
            "avg_next_10d_return": 0.0,
            "summary_plain": "历史行情中未找到可比状态窗口。",
            "why_this_time_differs": "缺乏可比样本，应以当下宏观与风控规则为主。",
        }

    avg_next = sum(m["next_10d_return"] for m in selected) / len(selected)
    wins = sum(1 for m in selected if m["next_10d_return"] > 0.0)
    win_rate = wins / len(selected)
    avg_hist_vol = sum(m["ann_vol_20d"] for m in selected) / len(selected)

    diff_reasons: list[str] = []
    if abs(cur_ann_vol_20d - avg_hist_vol) >= 0.05:
        direction = "更高" if cur_ann_vol_20d > avg_hist_vol else "更低"
        diff_reasons.append(
            f"当前年化波动率({cur_ann_vol_20d * 100:.1f}%)较历史相似窗口均值({avg_hist_vol * 100:.1f}%){direction}"
        )
    if vix_level is not None and (vix_level >= 22.0 or vix_level <= 13.5):
        vix_note = "偏高恐慌" if vix_level >= 22.0 else "偏低自满"
        diff_reasons.append(f"当前全球VIX处于 {vix_level:.1f}（{vix_note}区间），跨资产定价环境不同于常规历史期")
    if external_events:
        diff_reasons.append(f"当前叠加了明确外生政经事件({', '.join(external_events)})，历史纯技术走势无法自动涵盖事件冲击")
    if latent_alerts_count > 0:
        diff_reasons.append(f"当前有 {latent_alerts_count} 个弱信号顶点出现非线性异动，可能正处于结构切换前夜")
    if not diff_reasons:
        diff_reasons.append("宏观利率周期、市场参与者结构与流动性深度随时代演变，历史统计胜率只能作为参考而非确定性保证")

    matches_clean = [
        {
            "date": m["date"],
            "similarity": m["similarity"],
            "ret_20d": m["ret_20d"],
            "ann_vol_20d": m["ann_vol_20d"],
            "ma20_dist": m["ma20_dist"],
            "next_10d_return": m["next_10d_return"],
        }
        for m in selected
    ]
    dates_str = "、".join(m["date"] for m in matches_clean)
    summary_plain = (
        f"历史最相似的 {len(matches_clean)} 个窗口（{dates_str}）在随后10个交易日中，"
        f"上涨胜率 {win_rate * 100:.0f}%，平均涨跌 {avg_next * 100:+.2f}%。"
    )
    why_diff = "不可机械照搬历史的原因：" + "；".join(diff_reasons) + "。"

    return {
        "matches": matches_clean,
        "sample_count": len(matches_clean),
        "win_rate_10d": round(win_rate, 4),
        "avg_next_10d_return": round(avg_next, 4),
        "summary_plain": summary_plain,
        "why_this_time_differs": why_diff,
    }


def _make_neutral_polyhedron(
    bars: list[Bar],
    realtime_quote: dict[str, Any] | None,
) -> dict[str, Any]:
    factors: list[dict[str, Any]] = []
    for fid, fname, dim_id, bw in FACTOR_REGISTRY:
        factors.append(
            {
                "id": fid,
                "name": fname,
                "dimension": dim_id,
                "dimension_name": _DIM_NAME_MAP[dim_id],
                "score": 0.0,
                "z_score": 0.0,
                "effectiveness": 0.20,
                "low_utility": True,
                "base_weight": bw,
                "weight": bw,
                "effective_weight": bw,
                "contribution": 0.0,
                "impact_label": "中性观望",
                "weak_signal_amplified": False,
                "raw_metrics": {},
                "plain_reason": "历史数据不足，暂无法提取有效信号，保持中性观望。",
            }
        )
    dims_summary = [
        {
            "id": dim_id,
            "name": dim_name,
            "score": 0.0,
            "factor_count": sum(1 for _, _, d, _ in FACTOR_REGISTRY if d == dim_id),
            "effective_weight": round(sum(w for _, _, d, w in FACTOR_REGISTRY if d == dim_id), 4),
            "impact_label": "中性观望",
            "amplified_count": 0,
            "summary_plain": f"{dim_name}：样本不足，暂维持中性。",
        }
        for dim_id, dim_name in DIMENSION_METADATA
    ]
    return {
        "composite_score": 0.0,
        "uncertainty": 0.85,
        "confidence": 0.15,
        "regime_label": "避险防御",
        "position_multiplier": 0.5,
        "factors": factors,
        "dimensions_summary": dims_summary,
        "latent_alerts": [],
        "historical_analogue": _compute_historical_analogue(
            bars,
            cur_ret_20d=0.0,
            cur_ann_vol_20d=0.0,
            cur_ma20_dist=0.0,
            vix_level=None,
            external_events=[],
            latent_alerts_count=0,
        ),
        "pruned_low_utility_count": len(factors),
        "summary_plain": "样本不足，系统不确定性较高（85%），已将24因子综合仓位系数收紧至 50%。",
        "data_freshness": {
            "latest_bar_date": str(bars[-1]["date"]) if bars else "",
            "is_realtime": bool(realtime_quote and realtime_quote.get("is_realtime")),
            "quote_source": str(realtime_quote.get("source", "")) if realtime_quote else "",
            "quote_timestamp": str(realtime_quote.get("timestamp", "")) if realtime_quote else "",
        },
    }


def evaluate_comprehensive_impact(
    bars: list[Bar],
    universe_bars: dict[str, list[Bar]] | None = None,
    realtime_quote: dict[str, Any] | None = None,
    macro_bars: dict[str, list[Bar]] | None = None,
    external_events: list[str] | tuple[str, ...] | None = None,
    sector_id: str | None = None,
    defensive_symbols: tuple[str, ...] = ("TLT", "511010.SS", "GLD", "518880.SS"),
) -> dict[str, Any]:
    """Evaluate 24-factor Polyhedron across 5 dimensions with effectiveness audit,
    weak-signal nonlinear amplification, historical regime analogue, and strict tightening.
    """
    if not bars or len(bars) < 2:
        return _make_neutral_polyhedron(bars, realtime_quote)

    window = bars[-120:] if len(bars) > 120 else list(bars)
    closes = [float(b["close"]) for b in window]
    opens = [float(b["open"]) for b in window]
    highs = [float(b["high"]) for b in window]
    lows = [float(b["low"]) for b in window]
    volumes = [max(0.0, float(b.get("volume", 0.0) or 0.0)) for b in window]
    n = len(closes)

    last_close = closes[-1]
    prev_close = closes[-2]
    last_open = opens[-1]
    last_high = highs[-1]
    last_low = lows[-1]
    last_vol = volumes[-1]

    # Precompute daily return series over window
    daily_rets_all: list[float] = [0.0]
    for i in range(1, n):
        daily_rets_all.append((closes[i] - closes[i - 1]) / closes[i - 1] if closes[i - 1] > 0.0 else 0.0)

    # Helper to look up macro series (check macro_bars first, fallback universe_bars)
    def _get_macro_closes(sym: str) -> list[float]:
        if macro_bars and sym in macro_bars and macro_bars[sym]:
            return _bar_closes(macro_bars[sym], tail=120)
        if universe_bars and sym in universe_bars and universe_bars[sym]:
            return _bar_closes(universe_bars[sym], tail=120)
        return []

    raw_specs: dict[str, dict[str, Any]] = {}

    # =========================================================================
    # Dimension 1: 价格结构与多周期趋势 (5 factors)
    # =========================================================================

    # 1. ma_trend_spread
    ma20 = sum(closes[-min(20, n) :]) / min(20, n)
    ma60 = sum(closes[-min(60, n) :]) / min(60, n)
    ma20_prev_slice = closes[max(0, n - 25) : max(1, n - 5)]
    ma20_prev5 = sum(ma20_prev_slice) / len(ma20_prev_slice) if ma20_prev_slice else ma20
    ma_spread = (ma20 / ma60 - 1.0) if ma60 > 0.0 else 0.0
    ma20_slope = (ma20 / ma20_prev5 - 1.0) if ma20_prev5 > 0.0 else 0.0
    ma_spread_hist: list[float] = []
    for i in range(n):
        w20 = closes[max(0, i - 19) : i + 1]
        w60 = closes[max(0, i - 59) : i + 1]
        m20_i = sum(w20) / len(w20)
        m60_i = sum(w60) / len(w60)
        ma_spread_hist.append((m20_i / m60_i - 1.0) if m60_i > 0.0 else 0.0)
    s_ma_trend = _clamp(0.65 * math.tanh(ma_spread / 0.04) + 0.35 * math.tanh(ma20_slope / 0.02), -1.0, 1.0)
    z_ma_trend = _rolling_z_score(ma_spread, ma_spread_hist[:-1], min_std=0.01, fallback_scale=0.03)
    eff_ma_trend = _rolling_effectiveness([math.tanh(x / 0.04) for x in ma_spread_hist], closes)
    raw_specs["ma_trend_spread"] = {
        "score": s_ma_trend,
        "z_score": z_ma_trend,
        "effectiveness": eff_ma_trend,
        "raw_metrics": {"ma_spread": round(ma_spread, 4), "ma20_slope": round(ma20_slope, 4)},
        "plain_reason": (
            f"20日均线相对60日均线偏离 {ma_spread * 100:+.1f}%，20日均线5日斜率 {ma20_slope * 100:+.2f}%，"
            f"均线结构{'多头排列' if s_ma_trend >= 0.15 else ('空头压制' if s_ma_trend <= -0.15 else '走平纠缠')}。"
        ),
    }

    # 2. momentum_20d
    ret_20d = _ret_over(closes, 20)
    ret_20d_hist = [
        (closes[i] / closes[max(0, i - 20)] - 1.0) if closes[max(0, i - 20)] > 0.0 else 0.0
        for i in range(n)
    ]
    s_mom20 = _clamp(math.tanh(ret_20d / 0.07), -1.0, 1.0)
    z_mom20 = _rolling_z_score(ret_20d, ret_20d_hist[:-1], min_std=0.02, fallback_scale=0.05)
    eff_mom20 = _rolling_effectiveness([math.tanh(x / 0.07) for x in ret_20d_hist], closes)
    raw_specs["momentum_20d"] = {
        "score": s_mom20,
        "z_score": z_mom20,
        "effectiveness": eff_mom20,
        "raw_metrics": {"ret_20d": round(ret_20d, 4)},
        "plain_reason": f"近20个交易日涨跌幅 {ret_20d * 100:+.1f}%，短期动量{'偏强' if s_mom20 >= 0.15 else ('走弱' if s_mom20 <= -0.15 else '温和')}。",
    }

    # 3. momentum_60d
    ret_60d = _ret_over(closes, 60)
    ret_60d_hist = [
        (closes[i] / closes[max(0, i - 60)] - 1.0) if closes[max(0, i - 60)] > 0.0 else 0.0
        for i in range(n)
    ]
    s_mom60 = _clamp(math.tanh(ret_60d / 0.12), -1.0, 1.0)
    z_mom60 = _rolling_z_score(ret_60d, ret_60d_hist[:-1], min_std=0.03, fallback_scale=0.08)
    eff_mom60 = _rolling_effectiveness([math.tanh(x / 0.12) for x in ret_60d_hist], closes)
    raw_specs["momentum_60d"] = {
        "score": s_mom60,
        "z_score": z_mom60,
        "effectiveness": eff_mom60,
        "raw_metrics": {"ret_60d": round(ret_60d, 4)},
        "plain_reason": f"近60个交易日累计涨跌 {ret_60d * 100:+.1f}%，中期趋势{'向上延续' if s_mom60 >= 0.15 else ('下行承压' if s_mom60 <= -0.15 else '区间拉锯')}。",
    }

    # 4. channel_breakout_pos (20-day Donchian channel position)
    ch_high_20 = max(highs[-min(20, n) :])
    ch_low_20 = min(lows[-min(20, n) :])
    ch_pos = (last_close - ch_low_20) / (ch_high_20 - ch_low_20) if ch_high_20 > ch_low_20 else 0.5
    ch_hist: list[float] = []
    for i in range(n):
        hi_i = max(highs[max(0, i - 19) : i + 1])
        lo_i = min(lows[max(0, i - 19) : i + 1])
        ch_hist.append(((closes[i] - lo_i) / (hi_i - lo_i) - 0.5) * 2.0 if hi_i > lo_i else 0.0)
    s_ch = _clamp((ch_pos - 0.5) * 2.0, -1.0, 1.0)
    z_ch = _rolling_z_score(s_ch, ch_hist[:-1], min_std=0.25, fallback_scale=0.5)
    eff_ch = _rolling_effectiveness(ch_hist, closes)
    raw_specs["channel_breakout_pos"] = {
        "score": s_ch,
        "z_score": z_ch,
        "effectiveness": eff_ch,
        "raw_metrics": {"donchian_pos_20d": round(ch_pos, 4), "high_20d": round(ch_high_20, 4), "low_20d": round(ch_low_20, 4)},
        "plain_reason": f"当前价格位于20日高低通道的 {ch_pos * 100:.0f}% 分位，{'贴近上轨具备突破动能' if s_ch >= 0.3 else ('逼近下轨支撑脆弱' if s_ch <= -0.3 else '处于通道中段')}。",
    }

    # 5. trend_consistency (ratio of up days & directional smoothness over 20d)
    recent_20_rets = daily_rets_all[-min(20, n - 1) :] if n > 1 else [0.0]
    up_ratio_20 = sum(1 for r in recent_20_rets if r > 0.0) / max(1, len(recent_20_rets))
    abs_sum_20 = sum(abs(r) for r in recent_20_rets)
    net_sum_20 = sum(recent_20_rets)
    efficiency_ratio = (net_sum_20 / abs_sum_20) if abs_sum_20 > 1e-9 else 0.0
    s_cons = _clamp(0.55 * efficiency_ratio + 0.45 * ((up_ratio_20 - 0.5) * 2.0), -1.0, 1.0)
    cons_hist: list[float] = []
    for i in range(n):
        sl_r = daily_rets_all[max(1, i - 19) : i + 1]
        if not sl_r:
            cons_hist.append(0.0)
            continue
        ur = sum(1 for r in sl_r if r > 0.0) / len(sl_r)
        asum = sum(abs(r) for r in sl_r)
        er = (sum(sl_r) / asum) if asum > 1e-9 else 0.0
        cons_hist.append(_clamp(0.55 * er + 0.45 * ((ur - 0.5) * 2.0), -1.0, 1.0))
    z_cons = _rolling_z_score(s_cons, cons_hist[:-1], min_std=0.18, fallback_scale=0.35)
    eff_cons = _rolling_effectiveness(cons_hist, closes)
    raw_specs["trend_consistency"] = {
        "score": s_cons,
        "z_score": z_cons,
        "effectiveness": eff_cons,
        "raw_metrics": {"up_day_ratio_20d": round(up_ratio_20, 4), "efficiency_ratio_20d": round(efficiency_ratio, 4)},
        "plain_reason": f"近20日上涨天数占比 {up_ratio_20 * 100:.0f}%、路径效率 {efficiency_ratio:+.2f}，走势{'顺滑单边' if abs(s_cons) >= 0.25 else '锯齿震荡'}。",
    }

    # Trend anchor used for detecting weak-signal divergence against prevailing trend
    trend_anchor = (s_ma_trend + s_mom20 + s_mom60) / 3.0

    # =========================================================================
    # Dimension 2: 波动率与不确定性 (5 factors)
    # =========================================================================

    # 6. realized_vol_20d
    vol_20_hist: list[float] = []
    for i in range(n):
        sl_r = daily_rets_all[max(1, i - 19) : i + 1]
        v_i = (statistics.stdev(sl_r) * math.sqrt(252.0)) if len(sl_r) >= 2 else 0.0
        vol_20_hist.append(v_i)
    ann_vol_20 = vol_20_hist[-1]
    s_rvol = _clamp(0.45 - max(0.0, (ann_vol_20 - 0.16) / 0.24) * 1.1, -1.0, 1.0)
    z_rvol = _rolling_z_score(ann_vol_20, vol_20_hist[:-1], min_std=0.025, fallback_scale=0.10)
    eff_rvol = _rolling_effectiveness([0.45 - max(0.0, (v - 0.16) / 0.24) for v in vol_20_hist], closes)
    raw_specs["realized_vol_20d"] = {
        "score": s_rvol,
        "z_score": z_rvol,
        "effectiveness": eff_rvol,
        "raw_metrics": {"ann_vol_20d": round(ann_vol_20, 4)},
        "plain_reason": f"20日年化波动率 {ann_vol_20 * 100:.1f}%，{'波动温和利于持仓' if s_rvol >= 0.15 else ('高波动放大回撤风险' if s_rvol <= -0.15 else '波动偏中性')}。",
    }

    # 7. vol_acceleration (5d vol vs 20d vol)
    vol_accel_hist: list[float] = []
    for i in range(n):
        sl5 = daily_rets_all[max(1, i - 4) : i + 1]
        v5 = (statistics.stdev(sl5) * math.sqrt(252.0)) if len(sl5) >= 2 else 0.0
        v20 = vol_20_hist[i]
        ratio = (v5 / v20) if v20 > 1e-6 else 1.0
        vol_accel_hist.append(ratio)
    vol_accel = vol_accel_hist[-1]
    s_vaccel = _clamp(-math.tanh((vol_accel - 1.0) / 0.55), -1.0, 1.0)
    z_vaccel = _rolling_z_score(vol_accel, vol_accel_hist[:-1], min_std=0.18, fallback_scale=0.35)
    eff_vaccel = _rolling_effectiveness([-math.tanh((r - 1.0) / 0.55) for r in vol_accel_hist], closes)
    raw_specs["vol_acceleration"] = {
        "score": s_vaccel,
        "z_score": z_vaccel,
        "effectiveness": eff_vaccel,
        "raw_metrics": {"vol_5d_to_20d_ratio": round(vol_accel, 4)},
        "plain_reason": f"5日/20日波动率比值 {vol_accel:.2f}，{'短期波动急剧扩张需防变盘' if vol_accel >= 1.35 else ('波动收敛趋稳' if vol_accel <= 0.80 else '波动节奏平稳')}。",
    }

    # 8. intraday_range_stress
    range_hist: list[float] = []
    for i in range(n):
        base_p = closes[i - 1] if i > 0 and closes[i - 1] > 0.0 else opens[i]
        range_hist.append((highs[i] - lows[i]) / base_p if base_p > 0.0 else 0.0)
    intraday_range = range_hist[-1]
    avg_range_20 = sum(range_hist[-min(20, n) :]) / min(20, n)
    range_ratio = (intraday_range / avg_range_20) if avg_range_20 > 1e-6 else 1.0
    s_range = _clamp(0.30 - max(0.0, (range_ratio - 1.0) / 0.9) * 0.85 - max(0.0, (intraday_range - 0.025) / 0.035) * 0.6, -1.0, 1.0)
    z_range = _rolling_z_score(intraday_range, range_hist[:-1], min_std=0.004, fallback_scale=0.012)
    eff_range = _rolling_effectiveness([0.3 - (r / max(avg_range_20, 0.01) - 1.0) * 0.5 for r in range_hist], closes)
    raw_specs["intraday_range_stress"] = {
        "score": s_range,
        "z_score": z_range,
        "effectiveness": eff_range,
        "raw_metrics": {"intraday_range": round(intraday_range, 4), "range_vs_20d_avg": round(range_ratio, 4)},
        "plain_reason": f"当日振幅 {intraday_range * 100:.2f}%（20日均值的 {range_ratio:.2f} 倍），{'盘中剧烈震荡分歧大' if s_range <= -0.15 else '日内振幅可控'}。",
    }

    # 9. overnight_gap_shock
    gap_hist: list[float] = [0.0]
    for i in range(1, n):
        gap_hist.append(abs(opens[i] - closes[i - 1]) / closes[i - 1] if closes[i - 1] > 0.0 else 0.0)
    overnight_gap = gap_hist[-1]
    signed_gap = (last_open - prev_close) / prev_close if prev_close > 0.0 else 0.0
    s_gap = _clamp(0.20 - max(0.0, (overnight_gap - 0.006) / 0.022) * 1.1, -1.0, 1.0)
    z_gap = _rolling_z_score(overnight_gap, gap_hist[:-1], min_std=0.003, fallback_scale=0.01)
    eff_gap = _rolling_effectiveness([0.2 - g / 0.02 for g in gap_hist], closes)
    raw_specs["overnight_gap_shock"] = {
        "score": s_gap,
        "z_score": z_gap,
        "effectiveness": eff_gap,
        "raw_metrics": {"overnight_gap_abs": round(overnight_gap, 4), "overnight_gap_signed": round(signed_gap, 4)},
        "plain_reason": f"隔夜跳空幅度 {signed_gap * 100:+.2f}%，{'出现显著跳空冲击需防情绪错配' if overnight_gap >= 0.015 else '隔夜承接平稳'}。",
    }

    # 10. downside_drawdown_slope (drawdown from 60d peak & recent downside skew)
    dd_hist: list[float] = []
    for i in range(n):
        pk = max(closes[max(0, i - 59) : i + 1])
        dd_hist.append((closes[i] / pk - 1.0) if pk > 0.0 else 0.0)
    cur_dd_60 = dd_hist[-1]  # <= 0
    neg_rets_20 = [r for r in recent_20_rets if r < 0.0]
    pos_rets_20 = [r for r in recent_20_rets if r > 0.0]
    down_asym = (sum(abs(r) for r in neg_rets_20) - sum(pos_rets_20)) / max(1e-6, abs_sum_20)
    s_dd = _clamp(0.35 + math.tanh(cur_dd_60 / 0.08) * 0.9 - 0.35 * max(0.0, down_asym), -1.0, 1.0)
    z_dd = _rolling_z_score(cur_dd_60, dd_hist[:-1], min_std=0.015, fallback_scale=0.05)
    eff_dd = _rolling_effectiveness([0.35 + math.tanh(d / 0.08) for d in dd_hist], closes)
    raw_specs["downside_drawdown_slope"] = {
        "score": s_dd,
        "z_score": z_dd,
        "effectiveness": eff_dd,
        "raw_metrics": {"drawdown_from_60d_peak": round(cur_dd_60, 4), "downside_asymmetry": round(down_asym, 4)},
        "plain_reason": f"距60日高点回撤 {cur_dd_60 * 100:.1f}%，{'下行斜率陡峭需严控止损' if s_dd <= -0.20 else ('贴近高点结构健康' if s_dd >= 0.15 else '回撤温和')}。",
    }

    # =========================================================================
    # Dimension 3: 量价微观与资金行为 (5 factors)
    # =========================================================================
    chg_1d = daily_rets_all[-1]

    # 11. volume_ratio_20d
    vol_ratio_hist: list[float] = []
    for i in range(n):
        vs = volumes[max(0, i - 19) : i + 1]
        avg_v = sum(vs) / len(vs) if vs else 0.0
        vol_ratio_hist.append((volumes[i] / avg_v) if avg_v > 1e-9 else 1.0)
    vol_ratio = vol_ratio_hist[-1]
    dir_1d = 1.0 if chg_1d > 0.0005 else (-1.0 if chg_1d < -0.0005 else 0.0)
    s_vratio = _clamp(dir_1d * math.tanh(max(0.0, vol_ratio - 0.6) / 0.9), -1.0, 1.0)
    z_vratio = _rolling_z_score(vol_ratio, vol_ratio_hist[:-1], min_std=0.18, fallback_scale=0.45)
    eff_vratio = _rolling_effectiveness(
        [(1.0 if daily_rets_all[i] >= 0 else -1.0) * (vol_ratio_hist[i] - 1.0) for i in range(n)],
        closes,
        available=any(v > 0.0 for v in volumes),
    )
    raw_specs["volume_ratio_20d"] = {
        "score": s_vratio,
        "z_score": z_vratio,
        "effectiveness": eff_vratio,
        "raw_metrics": {"vol_ratio_20d": round(vol_ratio, 4), "chg_1d": round(chg_1d, 4)},
        "plain_reason": f"最新成交量为20日均量的 {vol_ratio:.2f} 倍（日涨跌 {chg_1d * 100:+.2f}%），{'放量配合上涨' if s_vratio >= 0.15 else ('放量下杀资金出逃' if s_vratio <= -0.15 else '量能平淡')}。",
    }

    # 12. price_volume_alignment (OBV 10d slope + return/volume sign alignment)
    obv_series: list[float] = [0.0]
    for i in range(1, n):
        step = volumes[i] if closes[i] > closes[i - 1] else (-volumes[i] if closes[i] < closes[i - 1] else 0.0)
        obv_series.append(obv_series[-1] + step)
    avg_vol_20 = sum(volumes[-min(20, n) :]) / min(20, n)
    obv_slope_hist: list[float] = []
    for i in range(n):
        base_i = max(0, i - 10)
        denom = max(avg_vol_20 * 5.0, 1.0)
        obv_slope_hist.append((obv_series[i] - obv_series[base_i]) / denom)
    obv_slope = obv_slope_hist[-1]
    s_pva = _clamp(0.65 * math.tanh(obv_slope / 0.8) + 0.35 * math.tanh((chg_1d / 0.015) * _clamp(vol_ratio, 0.4, 2.0)), -1.0, 1.0)
    z_pva = _rolling_z_score(obv_slope, obv_slope_hist[:-1], min_std=0.25, fallback_scale=0.6)
    eff_pva = _rolling_effectiveness([math.tanh(x / 0.8) for x in obv_slope_hist], closes, available=any(v > 0.0 for v in volumes))
    raw_specs["price_volume_alignment"] = {
        "score": s_pva,
        "z_score": z_pva,
        "effectiveness": eff_pva,
        "raw_metrics": {"obv_10d_norm_slope": round(obv_slope, 4), "vol_ratio": round(vol_ratio, 4)},
        "plain_reason": f"10日OBV能量潮斜率 {obv_slope:+.2f}，{'资金持续净流入配合价格' if s_pva >= 0.15 else ('量价背离或资金净流出' if s_pva <= -0.15 else '量价筹码均衡')}。",
    }

    # 13. intraday_clv (Close Location Value or realtime position)
    rt_is_live = False
    rt_source = ""
    rt_timestamp = ""
    if realtime_quote and float(realtime_quote.get("price") or 0.0) > 0.0:
        rt_price = float(realtime_quote["price"])
        rt_high = float(realtime_quote.get("high") or rt_price)
        rt_low = float(realtime_quote.get("low") or rt_price)
        rt_prev = float(realtime_quote.get("prev_close") or prev_close or rt_price)
        rt_chg = (
            float(realtime_quote["change_pct"])
            if realtime_quote.get("change_pct") is not None
            else ((rt_price - rt_prev) / rt_prev if rt_prev > 0.0 else 0.0)
        )
        clv_now = (rt_price - rt_low) / (rt_high - rt_low) if rt_high > rt_low else 0.5
        rt_is_live = bool(realtime_quote.get("is_realtime", False))
        rt_source = str(realtime_quote.get("source", ""))
        rt_timestamp = str(realtime_quote.get("timestamp", ""))
    else:
        rt_chg = chg_1d
        clv_now = (last_close - last_low) / (last_high - last_low) if last_high > last_low else 0.5

    clv_hist = [
        ((closes[i] - lows[i]) / (highs[i] - lows[i]) - 0.5) * 2.0 if highs[i] > lows[i] else 0.0
        for i in range(n)
    ]
    s_clv = _clamp((clv_now - 0.5) * 2.0, -1.0, 1.0)
    z_clv = _rolling_z_score(s_clv, clv_hist[:-1], min_std=0.35, fallback_scale=0.6)
    eff_clv = _rolling_effectiveness(clv_hist, closes)
    raw_specs["intraday_clv"] = {
        "score": s_clv,
        "z_score": z_clv,
        "effectiveness": eff_clv,
        "raw_metrics": {"clv": round(clv_now, 4), "is_realtime": rt_is_live},
        "plain_reason": f"{'实时' if rt_is_live else '日内'}收盘位置分位 {clv_now * 100:.0f}%，{'尾盘/盘中买盘主动承接' if s_clv >= 0.2 else ('收于日内低位抛压明显' if s_clv <= -0.2 else '日内多空平衡')}。",
    }

    # 14. rsi_14_crowding
    rsi_hist = [_compute_rsi(closes[: i + 1], period=14) for i in range(n)]
    rsi_14 = rsi_hist[-1]
    if rsi_14 >= 72.0:
        s_rsi = -_clamp((rsi_14 - 65.0) / 25.0, 0.2, 1.0)
    elif rsi_14 <= 28.0:
        s_rsi = -0.30 if trend_anchor < -0.35 else 0.25
    else:
        s_rsi = _clamp((55.0 - abs(rsi_14 - 52.0)) / 55.0 * 0.35, -0.2, 0.35)
    z_rsi = _rolling_z_score(rsi_14, rsi_hist[:-1], min_std=8.0, fallback_scale=15.0)
    eff_rsi = _rolling_effectiveness([(50.0 - r) / 30.0 for r in rsi_hist], closes)
    raw_specs["rsi_14_crowding"] = {
        "score": s_rsi,
        "z_score": z_rsi,
        "effectiveness": eff_rsi,
        "raw_metrics": {"rsi_14": round(rsi_14, 2)},
        "plain_reason": f"14日RSI为 {rsi_14:.1f}，{'短期超买拥挤需防获利回吐' if rsi_14 >= 72.0 else ('超卖区间存在博弈弹性' if rsi_14 <= 28.0 else '拥挤度处于健康区间')}。",
    }

    # 15. ma20_mean_reversion
    ma20_dist_hist: list[float] = []
    for i in range(n):
        w20 = closes[max(0, i - 19) : i + 1]
        m20_i = sum(w20) / len(w20)
        ma20_dist_hist.append((closes[i] / m20_i - 1.0) if m20_i > 0.0 else 0.0)
    ma20_dist = ma20_dist_hist[-1]
    if ma20_dist >= 0.05:
        s_ma20_rev = -_clamp((ma20_dist - 0.03) / 0.07, 0.15, 1.0)
    elif ma20_dist <= -0.05:
        s_ma20_rev = -0.35 if trend_anchor < -0.35 else 0.15
    else:
        s_ma20_rev = _clamp(0.25 - abs(ma20_dist) * 3.5, -0.25, 0.30)
    z_ma20_rev = _rolling_z_score(ma20_dist, ma20_dist_hist[:-1], min_std=0.015, fallback_scale=0.035)
    eff_ma20_rev = _rolling_effectiveness([-math.tanh(d / 0.05) for d in ma20_dist_hist], closes)
    raw_specs["ma20_mean_reversion"] = {
        "score": s_ma20_rev,
        "z_score": z_ma20_rev,
        "effectiveness": eff_ma20_rev,
        "raw_metrics": {"ma20_dist": round(ma20_dist, 4)},
        "plain_reason": f"价格偏离20日均线 {ma20_dist * 100:+.1f}%，{'偏离过大存在均值回归压力' if ma20_dist >= 0.05 else ('深幅贴水均线需防惯性杀跌' if ma20_dist <= -0.05 else '紧贴均线健康运行')}。",
    }

    # =========================================================================
    # Dimension 4: 跨资产与全球宏观晴雨表 (5 factors)
    # =========================================================================

    # 16. vix_fear_gauge
    vix_closes = _get_macro_closes("^VIX")
    vix_level: float | None = None
    if len(vix_closes) >= 6:
        vix_level = vix_closes[-1]
        vix_chg_5d = _ret_over(vix_closes, 5)
        # VIX ~ 14-18 calm positive; > 22 negative; surging > +15% in 5d negative
        s_vix = _clamp(0.35 - max(0.0, (vix_level - 18.0) / 14.0) - 0.55 * math.tanh(vix_chg_5d / 0.18), -1.0, 1.0)
        z_vix = _rolling_z_score(vix_level, vix_closes[:-1], min_std=1.5, fallback_scale=4.0)
        eff_vix = 0.72
        vix_reason = f"VIX恐慌指数报 {vix_level:.1f}（5日变动 {vix_chg_5d * 100:+.1f}%），{'市场恐慌升温压制风险偏好' if s_vix <= -0.15 else ('波动预期平稳利于风险资产' if s_vix >= 0.15 else '恐慌度中性')}。"
        vix_metrics = {"vix_level": round(vix_level, 2), "vix_chg_5d": round(vix_chg_5d, 4)}
    else:
        s_vix, z_vix, eff_vix = 0.0, 0.0, 0.20
        vix_reason = "未获取到VIX宏观序列，恐慌晴雨表暂保持中性降权。"
        vix_metrics = {}
    raw_specs["vix_fear_gauge"] = {
        "score": s_vix,
        "z_score": z_vix,
        "effectiveness": eff_vix,
        "raw_metrics": vix_metrics,
        "plain_reason": vix_reason,
    }

    # 17. rates_bond_pressure (TLT 20d trend)
    tlt_closes = _get_macro_closes("TLT")
    if len(tlt_closes) >= 10:
        tlt_ret_20 = _ret_over(tlt_closes, 20)
        # Falling TLT = rising yields = valuation pressure on growth equities
        s_tlt = _clamp(math.tanh(tlt_ret_20 / 0.045), -1.0, 1.0)
        tlt_r20_hist = [
            (tlt_closes[i] / tlt_closes[max(0, i - 20)] - 1.0)
            for i in range(len(tlt_closes) - 1)
            if tlt_closes[max(0, i - 20)] > 0.0
        ]
        z_tlt = _rolling_z_score(tlt_ret_20, tlt_r20_hist, min_std=0.015, fallback_scale=0.03)
        eff_tlt = 0.65
        tlt_reason = f"美债代表TLT近20日变动 {tlt_ret_20 * 100:+.1f}%，{'美债走强/利率下行缓解估值压力' if s_tlt >= 0.15 else ('美债走弱/利率上行构成估值压制' if s_tlt <= -0.15 else '利率环境平稳')}。"
        tlt_metrics = {"tlt_ret_20d": round(tlt_ret_20, 4)}
    else:
        s_tlt, z_tlt, eff_tlt = 0.0, 0.0, 0.20
        tlt_reason = "未获取到TLT债券序列，美债利率因子暂保持中性降权。"
        tlt_metrics = {}
    raw_specs["rates_bond_pressure"] = {
        "score": s_tlt,
        "z_score": z_tlt,
        "effectiveness": eff_tlt,
        "raw_metrics": tlt_metrics,
        "plain_reason": tlt_reason,
    }

    # 18. usd_liquidity_pressure (UUP 20d trend)
    uup_closes = _get_macro_closes("UUP")
    if len(uup_closes) >= 10:
        uup_ret_20 = _ret_over(uup_closes, 20)
        # Strong surging USD tightens global liquidity -> headwind for risk assets
        s_uup = _clamp(-math.tanh(uup_ret_20 / 0.025), -1.0, 1.0)
        uup_r20_hist = [
            (uup_closes[i] / uup_closes[max(0, i - 20)] - 1.0)
            for i in range(len(uup_closes) - 1)
            if uup_closes[max(0, i - 20)] > 0.0
        ]
        z_uup = _rolling_z_score(uup_ret_20, uup_r20_hist, min_std=0.008, fallback_scale=0.02)
        eff_uup = 0.60
        uup_reason = f"美元指数代理UUP近20日 {uup_ret_20 * 100:+.1f}%，{'美元走强收紧全球流动性' if s_uup <= -0.15 else ('美元回落利好全球风险资产' if s_uup >= 0.15 else '汇率流动性平稳')}。"
        uup_metrics = {"uup_ret_20d": round(uup_ret_20, 4)}
    else:
        s_uup, z_uup, eff_uup = 0.0, 0.0, 0.20
        uup_reason = "未获取到UUP美元序列，美元流动性因子暂保持中性降权。"
        uup_metrics = {}
    raw_specs["usd_liquidity_pressure"] = {
        "score": s_uup,
        "z_score": z_uup,
        "effectiveness": eff_uup,
        "raw_metrics": uup_metrics,
        "plain_reason": uup_reason,
    }

    # 19. gold_safe_haven_flow (GLD relative strength vs target)
    gld_closes = _get_macro_closes("GLD")
    if len(gld_closes) >= 10:
        gld_ret_20 = _ret_over(gld_closes, 20)
        # If GLD strongly outperforms target -> risk-off flight
        gld_excess = gld_ret_20 - ret_20d
        s_gld = _clamp(-math.tanh(gld_excess / 0.06), -1.0, 1.0)
        z_gld = _rolling_z_score(gld_excess, [], fallback_scale=0.04)
        eff_gld = 0.62
        gld_reason = f"黄金GLD近20日相对当前标的超额 {gld_excess * 100:+.1f}%，{'避险资金明显涌向黄金' if s_gld <= -0.15 else ('风险资产跑赢避险黄金' if s_gld >= 0.15 else '避险流向均衡')}。"
        gld_metrics = {"gld_ret_20d": round(gld_ret_20, 4), "gld_excess_vs_target": round(gld_excess, 4)}
    else:
        s_gld, z_gld, eff_gld = 0.0, 0.0, 0.20
        gld_reason = "未获取到GLD黄金序列，黄金避险流向暂保持中性降权。"
        gld_metrics = {}
    raw_specs["gold_safe_haven_flow"] = {
        "score": s_gld,
        "z_score": z_gld,
        "effectiveness": eff_gld,
        "raw_metrics": gld_metrics,
        "plain_reason": gld_reason,
    }

    # 20. cross_asset_corr_stress (pairwise corr inside universe_bars + target vs defensive excess)
    def_set = {s.strip().upper() for s in defensive_symbols}
    rel_strength = 0.0
    avg_corr_stress = 0.0
    used_defensives: list[str] = []
    if universe_bars and len(universe_bars) >= 2:
        def_rets: list[float] = []
        ret_series: list[list[float]] = []
        for sym_u, u_bars in universe_bars.items():
            if not u_bars or len(u_bars) < 6:
                continue
            u_closes = _bar_closes(u_bars, tail=60)
            if len(u_closes) < 6:
                continue
            u_ret20 = _ret_over(u_closes, 20)
            if sym_u.upper() in def_set:
                def_rets.append(u_ret20)
                used_defensives.append(sym_u)
            u_daily = [
                (u_closes[i] - u_closes[i - 1]) / u_closes[i - 1]
                for i in range(1, len(u_closes))
                if u_closes[i - 1] > 0.0
            ]
            if len(u_daily) >= 5:
                ret_series.append(u_daily)
        if def_rets:
            rel_strength = ret_20d - (sum(def_rets) / len(def_rets))
        pair_corrs: list[float] = []
        for i in range(len(ret_series)):
            for j in range(i + 1, len(ret_series)):
                pair_corrs.append(abs(_pearson_corr(ret_series[i], ret_series[j])))
        if pair_corrs:
            avg_corr_stress = sum(pair_corrs) / len(pair_corrs)
        corr_penalty = max(0.0, (avg_corr_stress - 0.65) / 0.30)
        s_corr = _clamp(0.75 * math.tanh(rel_strength / 0.06) - 0.35 * corr_penalty, -1.0, 1.0)
        z_corr = round(_clamp((avg_corr_stress - 0.45) / 0.20, -4.0, 4.0), 3)
        eff_corr = 0.68
        corr_reason = (
            f"相对防御资产({','.join(used_defensives) or '无'})近20日超额 {rel_strength * 100:+.1f}%，"
            f"池内平均绝对相关性 {avg_corr_stress:.2f}，{'风险偏好占优' if s_corr >= 0.15 else ('避险占优或相关性趋同' if s_corr <= -0.15 else '跨资产结构均衡')}。"
        )
    else:
        s_corr, z_corr, eff_corr = 0.0, 0.0, 0.20
        corr_reason = "未提供多资产对照池，跨资产相关性因子暂保持中性降权。"
    raw_specs["cross_asset_corr_stress"] = {
        "score": s_corr,
        "z_score": z_corr,
        "effectiveness": eff_corr,
        "raw_metrics": {
            "rel_strength_vs_defensive": round(rel_strength, 4),
            "avg_abs_corr": round(avg_corr_stress, 4),
            "defensives_used": used_defensives,
        },
        "plain_reason": corr_reason,
    }

    # =========================================================================
    # Dimension 5: 市场结构与科技政经外生维度 (4 factors)
    # =========================================================================
    spy_closes = _get_macro_closes("SPY")
    spy_ret_20 = _ret_over(spy_closes, 20) if len(spy_closes) >= 10 else 0.0

    # 21. tech_cycle_proxy (SMH vs SPY 20d relative strength)
    smh_closes = _get_macro_closes("SMH")
    if len(smh_closes) >= 10 and len(spy_closes) >= 10:
        smh_ret_20 = _ret_over(smh_closes, 20)
        tech_rel = smh_ret_20 - spy_ret_20
        s_tech = _clamp(math.tanh(tech_rel / 0.06), -1.0, 1.0)
        z_tech = _rolling_z_score(tech_rel, [], fallback_scale=0.04)
        eff_tech = 0.66
        tech_reason = f"半导体SMH相对大盘SPY近20日超额 {tech_rel * 100:+.1f}%，{'科技与AI周期领涨提振情绪' if s_tech >= 0.15 else ('半导体景气走弱拖累成长偏好' if s_tech <= -0.15 else '科技周期中性')}。"
        tech_metrics = {"smh_ret_20d": round(smh_ret_20, 4), "spy_ret_20d": round(spy_ret_20, 4), "smh_vs_spy_20d": round(tech_rel, 4)}
    else:
        s_tech, z_tech, eff_tech = 0.0, 0.0, 0.20
        tech_reason = "未获取到SMH/SPY序列，科技周期因子暂保持中性降权。"
        tech_metrics = {}
    raw_specs["tech_cycle_proxy"] = {
        "score": s_tech,
        "z_score": z_tech,
        "effectiveness": eff_tech,
        "raw_metrics": tech_metrics,
        "plain_reason": tech_reason,
    }

    # 22. geopolitics_energy_proxy (XLE vs SPY 20d relative strength)
    xle_closes = _get_macro_closes("XLE")
    if len(xle_closes) >= 10 and len(spy_closes) >= 10:
        xle_ret_20 = _ret_over(xle_closes, 20)
        energy_rel = xle_ret_20 - spy_ret_20
        # Energy surging sharply vs SPY signals geopolitical/inflation cost stress (unless sector is energy)
        if (sector_id or "").lower() == "us_sector":
            s_geo = _clamp(0.35 * math.tanh(energy_rel / 0.06), -1.0, 1.0)
        else:
            s_geo = _clamp(-math.tanh(energy_rel / 0.06), -1.0, 1.0)
        z_geo = _rolling_z_score(energy_rel, [], fallback_scale=0.04)
        eff_geo = 0.58
        geo_reason = f"能源XLE相对大盘SPY近20日超额 {energy_rel * 100:+.1f}%，{'能源异动反映地缘/通胀压力抬头' if energy_rel >= 0.025 else ('能源通胀压力温和' if energy_rel <= -0.02 else '地缘能源信号平稳')}。"
        geo_metrics = {"xle_ret_20d": round(xle_ret_20, 4), "xle_vs_spy_20d": round(energy_rel, 4)}
    else:
        s_geo, z_geo, eff_geo = 0.0, 0.0, 0.20
        geo_reason = "未获取到XLE/SPY序列，地缘与能源因子暂保持中性降权。"
        geo_metrics = {}
    raw_specs["geopolitics_energy_proxy"] = {
        "score": s_geo,
        "z_score": z_geo,
        "effectiveness": eff_geo,
        "raw_metrics": geo_metrics,
        "plain_reason": geo_reason,
    }

    # 23. cross_border_basis
    is_cn_context = (sector_id or "").lower() == "cn_etf" or (
        realtime_quote is not None and str(realtime_quote.get("symbol", "")).upper().endswith((".SS", ".SZ"))
    )
    ret_5d = _ret_over(closes, 5)
    qqq_closes = _get_macro_closes("QQQ")
    if is_cn_context and len(qqq_closes) >= 6:
        us_ref_5d = _ret_over(qqq_closes, 5)
        basis_div = ret_5d - us_ref_5d  # positive -> local ETF ran ahead of US benchmark (premium risk)
        s_basis = _clamp(-math.tanh(basis_div / 0.03), -1.0, 1.0)
        z_basis = _rolling_z_score(basis_div, [], fallback_scale=0.02)
        eff_basis = 0.65
        basis_reason = (
            f"跨境ETF近5日涨跌({ret_5d * 100:+.1f}%)相对美股基准QQQ({us_ref_5d * 100:+.1f}%)偏离 {basis_div * 100:+.1f}%，"
            f"{'疑似存在较高溢价，需防套利盘回吐' if basis_div >= 0.015 else ('折价/补涨空间略具保护' if basis_div <= -0.015 else '跨境价差基本均衡')}。"
        )
        basis_metrics = {"local_ret_5d": round(ret_5d, 4), "us_benchmark_ret_5d": round(us_ref_5d, 4), "basis_divergence_5d": round(basis_div, 4)}
    else:
        s_basis = _clamp(0.65 * math.tanh(rt_chg / 0.02) + 0.35 * ((clv_now - 0.5) * 2.0), -1.0, 1.0)
        z_basis = _rolling_z_score(rt_chg, daily_rets_all[:-1], min_std=0.008, fallback_scale=0.015)
        eff_basis = 0.64
        basis_reason = (
            f"{'实时' if rt_is_live else '最新'}盘中脉冲涨跌 {rt_chg * 100:+.2f}%，"
            f"{'日内买盘动能活跃' if s_basis >= 0.15 else ('日内承压偏弱' if s_basis <= -0.15 else '盘中脉冲温和')}。"
        )
        basis_metrics = {"intraday_change_pct": round(rt_chg, 4), "is_realtime": rt_is_live}
    raw_specs["cross_border_basis"] = {
        "score": s_basis,
        "z_score": z_basis,
        "effectiveness": eff_basis,
        "raw_metrics": basis_metrics,
        "plain_reason": basis_reason,
    }

    # 24. external_macro_events
    cleaned_events: list[str] = []
    if external_events:
        for ev in external_events:
            e = str(ev).strip().lower()
            if e and e not in cleaned_events:
                cleaned_events.append(e)

    event_uncertainty_add = 0.0
    if cleaned_events:
        ev_scores: list[float] = []
        ev_names: list[str] = []
        ev_reasons: list[str] = []
        for ev in cleaned_events:
            info = EXTERNAL_EVENT_CATALOG.get(ev)
            if info:
                ev_scores.append(float(info["score"]))
                event_uncertainty_add += float(info["uncertainty_add"])
                ev_names.append(str(info["name"]))
                ev_reasons.append(str(info["reason"]))
            else:
                ev_scores.append(-0.10)
                event_uncertainty_add += 0.04
                ev_names.append(ev)
                ev_reasons.append(f"自定义外生事件({ev})增加短期不确定性")
        s_events = _clamp(sum(ev_scores) / max(1, len(ev_scores)), -1.0, 1.0)
        z_events = round(_clamp(abs(s_events) * 4.5, 1.5, 4.0) * (1.0 if s_events >= 0 else -1.0), 3)
        eff_events = 0.85
        ev_reason = f"已激活外生事件[{', '.join(ev_names)}]：{'；'.join(ev_reasons)}。"
        ev_metrics = {"active_events": cleaned_events, "event_names": ev_names}
    else:
        s_events = 0.0
        z_events = 0.0
        eff_events = 0.20
        ev_reason = "未勾选外生政经事件标签，该因子保持中性 0（不干扰客观行情研判）。"
        ev_metrics = {"active_events": []}
    raw_specs["external_macro_events"] = {
        "score": s_events,
        "z_score": z_events,
        "effectiveness": eff_events,
        "raw_metrics": ev_metrics,
        "plain_reason": ev_reason,
    }

    # =========================================================================
    # Effectiveness Audit & Dynamic Weak-Signal Amplification
    # =========================================================================
    preliminary: list[dict[str, Any]] = []
    latent_alerts: list[dict[str, Any]] = []
    pruned_low_utility_count = 0

    for fid, fname, dim_id, base_w in FACTOR_REGISTRY:
        spec = raw_specs[fid]
        score = round(_clamp(float(spec["score"]), -1.0, 1.0), 4)
        z_val = round(float(spec["z_score"]), 3)
        eff = round(_clamp(float(spec["effectiveness"]), 0.0, 1.0), 4)
        low_utility = eff < 0.35
        if low_utility:
            pruned_low_utility_count += 1

        # Effectiveness-adjusted raw weight
        adj_w = base_w * (eff if low_utility else (0.5 + 0.5 * eff))

        # Dynamic weak-signal amplification: small-weight vertex with extreme z-score or strong trend divergence
        is_extreme_z = abs(z_val) >= 2.0
        is_trend_divergence = abs(score) >= 0.55 and (score * trend_anchor < -0.20)
        weak_amp = (not low_utility) and (is_extreme_z or is_trend_divergence)
        if weak_amp:
            amp_mult = min(2.0, 1.35 + 0.25 * max(0.0, abs(z_val) - 2.0)) if is_extreme_z else 1.55
            adj_w *= amp_mult

        preliminary.append(
            {
                "id": fid,
                "name": fname,
                "dimension": dim_id,
                "dimension_name": _DIM_NAME_MAP[dim_id],
                "score": score,
                "z_score": z_val,
                "effectiveness": eff,
                "low_utility": low_utility,
                "base_weight": base_w,
                "_raw_eff_w": adj_w,
                "weak_signal_amplified": weak_amp,
                "raw_metrics": spec["raw_metrics"],
                "plain_reason": spec["plain_reason"],
            }
        )

    total_adj_w = sum(item["_raw_eff_w"] for item in preliminary)
    factors: list[dict[str, Any]] = []
    for item in preliminary:
        eff_w = round(
            (item["_raw_eff_w"] / total_adj_w) if total_adj_w > 1e-9 else item["base_weight"],
            4,
        )
        contrib = round(eff_w * item["score"], 4)
        fac = {
            "id": item["id"],
            "name": item["name"],
            "dimension": item["dimension"],
            "dimension_name": item["dimension_name"],
            "score": item["score"],
            "z_score": item["z_score"],
            "effectiveness": item["effectiveness"],
            "low_utility": item["low_utility"],
            "base_weight": item["base_weight"],
            "weight": eff_w,
            "effective_weight": eff_w,
            "contribution": contrib,
            "impact_label": _impact_label(item["score"]),
            "weak_signal_amplified": item["weak_signal_amplified"],
            "raw_metrics": item["raw_metrics"],
            "plain_reason": item["plain_reason"],
        }
        factors.append(fac)
        if fac["weak_signal_amplified"]:
            trigger_tag = (
                f"极端异动 |Z|={abs(fac['z_score']):.2f}"
                if abs(fac["z_score"]) >= 2.0
                else "与主趋势出现显著背离"
            )
            latent_alerts.append(
                {
                    "factor_id": fac["id"],
                    "name": fac["name"],
                    "dimension": fac["dimension_name"],
                    "z_score": fac["z_score"],
                    "score": fac["score"],
                    "effective_weight": fac["effective_weight"],
                    "reason": f"弱信号非线性放大（{trigger_tag}）：{fac['plain_reason']}",
                }
            )

    # =========================================================================
    # 5-Dimension Summary
    # =========================================================================
    dimensions_summary: list[dict[str, Any]] = []
    for dim_id, dim_name in DIMENSION_METADATA:
        dim_facs = [f for f in factors if f["dimension"] == dim_id]
        dim_w = sum(f["effective_weight"] for f in dim_facs)
        dim_score = (
            sum(f["score"] * f["effective_weight"] for f in dim_facs) / dim_w
            if dim_w > 1e-9
            else 0.0
        )
        dim_score_r = round(_clamp(dim_score, -1.0, 1.0), 4)
        amp_cnt = sum(1 for f in dim_facs if f["weak_signal_amplified"])
        dimensions_summary.append(
            {
                "id": dim_id,
                "name": dim_name,
                "score": dim_score_r,
                "factor_count": len(dim_facs),
                "effective_weight": round(dim_w, 4),
                "impact_label": _impact_label(dim_score_r),
                "amplified_count": amp_cnt,
                "summary_plain": (
                    f"{dim_name}（{_impact_label(dim_score_r)}，得分 {dim_score_r:+.2f}，有效权重 {dim_w * 100:.1f}%"
                    + (f"，含 {amp_cnt} 个放大预警" if amp_cnt > 0 else "")
                    + "）"
                ),
            }
        )

    # =========================================================================
    # Historical Regime Analogue
    # =========================================================================
    historical_analogue = _compute_historical_analogue(
        bars,
        cur_ret_20d=ret_20d,
        cur_ann_vol_20d=ann_vol_20,
        cur_ma20_dist=ma20_dist,
        vix_level=vix_level,
        external_events=cleaned_events,
        latent_alerts_count=len(latent_alerts),
    )

    # =========================================================================
    # Synthesis, Uncertainty & Strictly Tightening Position Multiplier
    # =========================================================================
    composite_score = round(_clamp(sum(f["contribution"] for f in factors), -1.0, 1.0), 4)

    active_scores = [f["score"] for f in factors if not f["low_utility"]] or [f["score"] for f in factors]
    vol_stress = _clamp(ann_vol_20 / 0.42, 0.0, 1.0)
    dispersion = _clamp(statistics.stdev(active_scores) / 0.85, 0.0, 1.0) if len(active_scores) >= 2 else 0.0
    if abs(composite_score) < 0.05:
        conflict_ratio = sum(1 for s in active_scores if abs(s) >= 0.15) / len(active_scores)
    else:
        comp_sign = 1.0 if composite_score > 0.0 else -1.0
        conflict_ratio = sum(1 for s in active_scores if s * comp_sign < -0.10) / len(active_scores)

    latent_stress = min(0.12, 0.025 * len(latent_alerts))
    uncertainty = round(
        _clamp(
            0.40 * vol_stress + 0.35 * dispersion + 0.15 * conflict_ratio + latent_stress + min(0.15, event_uncertainty_add),
            0.0,
            1.0,
        ),
        4,
    )
    confidence = round(_clamp(1.0 - uncertainty, 0.0, 1.0), 4)

    dim_score_map = {d["id"]: d["score"] for d in dimensions_summary}
    crowding_score = (raw_specs["rsi_14_crowding"]["score"] + raw_specs["ma20_mean_reversion"]["score"]) / 2.0
    macro_dim_score = dim_score_map.get("cross_asset_macro", 0.0)

    if composite_score <= -0.28 or (vol_stress >= 0.70 and composite_score < 0.0):
        regime_label = "恐慌承压"
    elif crowding_score <= -0.35 and dim_score_map.get("trend_structure", 0.0) > 0.15:
        regime_label = "过热警惕"
    elif composite_score >= 0.22 and uncertainty < 0.55:
        regime_label = "顺风趋势"
    elif macro_dim_score <= -0.25 or composite_score <= -0.10:
        regime_label = "避险防御"
    else:
        regime_label = "震荡拉锯"

    raw_mult = 1.0 - 0.35 * uncertainty - 0.30 * max(0.0, -composite_score)
    if regime_label == "过热警惕":
        raw_mult = min(raw_mult, 0.75)
    elif regime_label == "恐慌承压":
        raw_mult = min(raw_mult, 0.50)
    position_multiplier = round(_clamp(raw_mult, 0.35, 1.0), 4)

    strongest_pos = max(factors, key=lambda x: x["contribution"])
    strongest_neg = min(factors, key=lambda x: x["contribution"])
    summary_plain = (
        f"24因子五维多面体研判为「{regime_label}」（综合得分 {composite_score:+.2f}，不确定性 {uncertainty * 100:.0f}%），"
        f"主要支撑来自「{strongest_pos['name']}」（{strongest_pos['score']:+.2f}），"
        f"主要拖累来自「{strongest_neg['name']}」（{strongest_neg['score']:+.2f}），"
        f"已识别 {len(latent_alerts)} 个弱信号异动、降权 {pruned_low_utility_count} 个低效/缺失因子，"
        f"多因子仓位系数收紧至 {int(round(position_multiplier * 100))}%。"
    )

    return {
        "composite_score": composite_score,
        "uncertainty": uncertainty,
        "confidence": confidence,
        "regime_label": regime_label,
        "position_multiplier": position_multiplier,
        "factors": factors,
        "dimensions_summary": dimensions_summary,
        "latent_alerts": latent_alerts,
        "historical_analogue": historical_analogue,
        "pruned_low_utility_count": pruned_low_utility_count,
        "summary_plain": summary_plain,
        "data_freshness": {
            "latest_bar_date": str(bars[-1]["date"]),
            "is_realtime": rt_is_live,
            "quote_source": rt_source,
            "quote_timestamp": rt_timestamp,
        },
    }
