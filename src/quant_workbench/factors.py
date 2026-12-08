"""Multi-factor comprehensive impact model (perception -> appraisal -> synthesis -> decision).

Pure Python stdlib implementation with zero look-ahead bias.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from .data import Bar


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


def _make_factor(
    *,
    factor_id: str,
    name: str,
    score: float,
    weight: float,
    raw_metrics: dict[str, Any],
    plain_reason: str,
) -> dict[str, Any]:
    s = round(_clamp(score, -1.0, 1.0), 4)
    return {
        "id": factor_id,
        "name": name,
        "score": s,
        "weight": weight,
        "contribution": round(weight * s, 4),
        "impact_label": _impact_label(s),
        "raw_metrics": raw_metrics,
        "plain_reason": plain_reason,
    }


def evaluate_comprehensive_impact(
    bars: list[Bar],
    universe_bars: dict[str, list[Bar]] | None = None,
    realtime_quote: dict[str, Any] | None = None,
    defensive_symbols: tuple[str, ...] = ("TLT", "511010.SS", "GLD", "518880.SS"),
) -> dict[str, Any]:
    """Evaluate 6-factor market impact with explicit uncertainty and position tightening.

    Pipeline:
      1. Perception: extract observable cues up to latest bar / quote (zero look-ahead).
      2. Appraisal: normalize each factor to [-1.0, +1.0] with weight & plain-Chinese reason.
      3. Synthesis: compute composite_score, uncertainty, confidence, regime_label, and
         strictly tightening position_multiplier in [0.35, 1.0].
    """
    if not bars or len(bars) < 2:
        neutral_factors = [
            _make_factor(
                factor_id=fid,
                name=fname,
                score=0.0,
                weight=fw,
                raw_metrics={},
                plain_reason="历史数据不足，暂无法提取有效信号，保持中性观望。",
            )
            for fid, fname, fw in (
                ("trend_momentum", "趋势与动量", 0.25),
                ("volatility_uncertainty", "波动率与不确定性", 0.15),
                ("volume_flow", "量价配合度", 0.15),
                ("mean_reversion_crowding", "均值偏离与拥挤度", 0.15),
                ("cross_asset_macro", "跨资产强弱与宏观压力", 0.15),
                ("realtime_pulse", "盘中实时脉冲", 0.15),
            )
        ]
        return {
            "composite_score": 0.0,
            "uncertainty": 0.85,
            "confidence": 0.15,
            "regime_label": "避险防御",
            "position_multiplier": 0.5,
            "factors": neutral_factors,
            "summary_plain": "样本不足，系统不确定性较高（85%），已将综合仓位系数收紧至 50%。",
            "data_freshness": {
                "latest_bar_date": str(bars[-1]["date"]) if bars else "",
                "is_realtime": bool(realtime_quote and realtime_quote.get("is_realtime")),
                "quote_source": str(realtime_quote.get("source", "")) if realtime_quote else "",
                "quote_timestamp": str(realtime_quote.get("timestamp", "")) if realtime_quote else "",
            },
        }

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

    # --- Factor 1: trend_momentum (weight 0.25) ---
    ma20 = sum(closes[-min(20, n):]) / min(20, n)
    ma60 = sum(closes[-min(60, n):]) / min(60, n)
    ma20_prev_slice = closes[max(0, n - 25):max(1, n - 5)]
    ma20_prev5 = sum(ma20_prev_slice) / len(ma20_prev_slice) if ma20_prev_slice else ma20

    ma_spread = (ma20 / ma60 - 1.0) if ma60 > 0.0 else 0.0
    ma20_slope = (ma20 / ma20_prev5 - 1.0) if ma20_prev5 > 0.0 else 0.0
    idx_5 = max(0, n - 1 - min(5, n - 1))
    idx_20 = max(0, n - 1 - min(20, n - 1))
    ret_5d = (last_close / closes[idx_5] - 1.0) if closes[idx_5] > 0.0 else 0.0
    ret_20d = (last_close / closes[idx_20] - 1.0) if closes[idx_20] > 0.0 else 0.0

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

    trend_score = _clamp(
        0.35 * math.tanh(ma_spread / 0.04)
        + 0.20 * math.tanh(ma20_slope / 0.02)
        + 0.25 * math.tanh(ret_20d / 0.07)
        + 0.15 * math.tanh(ret_5d / 0.03)
        + 0.05 * math.tanh(streak / 3.0),
        -1.0,
        1.0,
    )
    f_trend = _make_factor(
        factor_id="trend_momentum",
        name="趋势与动量",
        score=trend_score,
        weight=0.25,
        raw_metrics={
            "ma_spread": round(ma_spread, 4),
            "ma20_slope": round(ma20_slope, 4),
            "ret_5d": round(ret_5d, 4),
            "ret_20d": round(ret_20d, 4),
            "streak": streak,
        },
        plain_reason=(
            f"20日均线相对60日均线偏离 {ma_spread * 100:+.1f}%，近20日涨跌 {ret_20d * 100:+.1f}%、"
            f"近5日 {ret_5d * 100:+.1f}%，中期趋势{'向上支撑' if trend_score >= 0.15 else ('走弱压制' if trend_score <= -0.15 else '暂不明朗')}。"
        ),
    )

    # --- Factor 2: volatility_uncertainty (weight 0.15) ---
    daily_rets: list[float] = []
    for i in range(max(1, n - 20), n):
        if closes[i - 1] > 0.0:
            daily_rets.append((closes[i] - closes[i - 1]) / closes[i - 1])
    daily_vol_20 = statistics.stdev(daily_rets) if len(daily_rets) >= 2 else 0.0
    ann_vol_20 = daily_vol_20 * math.sqrt(252.0)
    intraday_range = (last_high - last_low) / prev_close if prev_close > 0.0 else 0.0
    overnight_gap = abs(last_open - prev_close) / prev_close if prev_close > 0.0 else 0.0

    # Calm low/moderate vol (~12%-18%) is mildly supportive; >30% ann_vol or >3% range is negative
    vol_penalty = max(0.0, (ann_vol_20 - 0.18) / 0.25) + max(0.0, (intraday_range - 0.025) / 0.04) + max(0.0, (overnight_gap - 0.012) / 0.025)
    vol_score = _clamp(0.45 - 0.85 * vol_penalty, -1.0, 1.0)
    f_vol = _make_factor(
        factor_id="volatility_uncertainty",
        name="波动率与不确定性",
        score=vol_score,
        weight=0.15,
        raw_metrics={
            "ann_vol_20d": round(ann_vol_20, 4),
            "intraday_range": round(intraday_range, 4),
            "overnight_gap": round(overnight_gap, 4),
        },
        plain_reason=(
            f"近20日年化波动率 {ann_vol_20 * 100:.1f}%、单日振幅 {intraday_range * 100:.1f}%、"
            f"隔夜跳空 {overnight_gap * 100:.1f}%，{'波动平稳利于持仓' if vol_score >= 0.15 else ('剧烈波动放大不确定性' if vol_score <= -0.15 else '波动处于正常偏高区间')}。"
        ),
    )

    # --- Factor 3: volume_flow (weight 0.15) ---
    vol_slice = volumes[-min(20, n):]
    avg_vol_20 = sum(vol_slice) / len(vol_slice) if vol_slice else 0.0
    vol_ratio = (last_vol / avg_vol_20) if avg_vol_20 > 1e-9 else 1.0
    chg_1d = (last_close - prev_close) / prev_close if prev_close > 0.0 else 0.0
    # Positive when price rises with healthy volume; negative when price drops on heavy volume
    if abs(chg_1d) < 0.001:
        vf_score = 0.0
    else:
        sign_1d = 1.0 if chg_1d > 0.0 else -1.0
        strength = math.tanh(abs(chg_1d) / 0.015) * _clamp(vol_ratio, 0.4, 2.2) / 1.4
        vf_score = _clamp(sign_1d * strength, -1.0, 1.0)
    f_vol_flow = _make_factor(
        factor_id="volume_flow",
        name="量价配合度",
        score=vf_score,
        weight=0.15,
        raw_metrics={
            "vol_ratio": round(vol_ratio, 4),
            "price_chg_1d": round(chg_1d, 4),
        },
        plain_reason=(
            f"最新成交量为20日均量的 {vol_ratio:.2f} 倍，日涨跌 {chg_1d * 100:+.2f}%，"
            f"{'放量上攻资金承接积极' if vf_score >= 0.15 else ('放量下跌抛压较重' if vf_score <= -0.15 else '量价关系相对平淡')}。"
        ),
    )

    # --- Factor 4: mean_reversion_crowding (weight 0.15) ---
    ma20_dist = (last_close / ma20 - 1.0) if ma20 > 0.0 else 0.0
    rsi_14 = _compute_rsi(closes, period=14)
    if ma20_dist >= 0.05 or rsi_14 >= 74.0:
        # Overbought / crowded -> negative risk pressure
        crowd_score = -_clamp(
            0.5 * max(0.0, (ma20_dist - 0.03) / 0.06) + 0.5 * max(0.0, (rsi_14 - 65.0) / 25.0),
            0.15,
            1.0,
        )
    elif ma20_dist <= -0.05 or rsi_14 <= 28.0:
        # Deeply oversold: mild contrarian bounce potential if trend isn't collapsing, else risk
        crowd_score = -0.35 if trend_score < -0.35 else 0.15
    else:
        # Healthy zone: slight positive when near MA20 without overheating
        crowd_score = _clamp(0.25 - abs(ma20_dist) * 3.0, -0.2, 0.35)
    f_crowd = _make_factor(
        factor_id="mean_reversion_crowding",
        name="均值偏离与拥挤度",
        score=crowd_score,
        weight=0.15,
        raw_metrics={
            "ma20_dist": round(ma20_dist, 4),
            "rsi_14": round(rsi_14, 2),
        },
        plain_reason=(
            f"价格偏离20日均线 {ma20_dist * 100:+.1f}%，14日RSI为 {rsi_14:.1f}，"
            f"{'短期偏热需防获利回吐' if crowd_score <= -0.15 else ('处于均线附近健康区间' if crowd_score >= 0.15 else '拥挤度中性')}。"
        ),
    )

    # --- Factor 5: cross_asset_macro (weight 0.15) ---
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
            u_closes = [float(b["close"]) for b in u_bars[-60:]]
            u_idx20 = max(0, len(u_closes) - 1 - min(20, len(u_closes) - 1))
            u_ret20 = (u_closes[-1] / u_closes[u_idx20] - 1.0) if u_closes[u_idx20] > 0.0 else 0.0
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
            avg_def_ret = sum(def_rets) / len(def_rets)
            rel_strength = ret_20d - avg_def_ret

        pair_corrs: list[float] = []
        for i in range(len(ret_series)):
            for j in range(i + 1, len(ret_series)):
                pair_corrs.append(abs(_pearson_corr(ret_series[i], ret_series[j])))
        if pair_corrs:
            avg_corr_stress = sum(pair_corrs) / len(pair_corrs)

        # Positive if target outperforms defensives and correlation stress isn't extreme (>0.75)
        corr_penalty = max(0.0, (avg_corr_stress - 0.65) / 0.30)
        macro_score = _clamp(0.75 * math.tanh(rel_strength / 0.06) - 0.35 * corr_penalty, -1.0, 1.0)
        macro_reason = (
            f"相对防御资产({','.join(used_defensives) or '无'})近20日超额 {rel_strength * 100:+.1f}%，"
            f"资产池平均相关性 {avg_corr_stress:.2f}，{'风险偏好占优' if macro_score >= 0.15 else ('避险资产占优或相关性趋同' if macro_score <= -0.15 else '跨资产强弱均衡')}。"
        )
    else:
        macro_score = 0.0
        macro_reason = "未提供多资产对照池，跨资产与宏观因子保持中性观望。"

    f_macro = _make_factor(
        factor_id="cross_asset_macro",
        name="跨资产强弱与宏观压力",
        score=macro_score,
        weight=0.15,
        raw_metrics={
            "rel_strength_vs_defensive": round(rel_strength, 4),
            "avg_abs_corr": round(avg_corr_stress, 4),
            "defensives_used": used_defensives,
        },
        plain_reason=macro_reason,
    )

    # --- Factor 6: realtime_pulse (weight 0.15) ---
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
        rt_pos = (rt_price - rt_low) / (rt_high - rt_low) if rt_high > rt_low else 0.5
        rt_is_live = bool(realtime_quote.get("is_realtime", False))
        rt_source = str(realtime_quote.get("source", ""))
        rt_timestamp = str(realtime_quote.get("timestamp", ""))
    else:
        rt_chg = chg_1d
        rt_pos = (last_close - last_low) / (last_high - last_low) if last_high > last_low else 0.5

    pulse_score = _clamp(
        0.65 * math.tanh(rt_chg / 0.02) + 0.35 * ((rt_pos - 0.5) * 2.0),
        -1.0,
        1.0,
    )
    f_pulse = _make_factor(
        factor_id="realtime_pulse",
        name="盘中实时脉冲",
        score=pulse_score,
        weight=0.15,
        raw_metrics={
            "intraday_change_pct": round(rt_chg, 4),
            "intraday_range_pos": round(rt_pos, 4),
            "is_realtime": rt_is_live,
        },
        plain_reason=(
            f"{'实时' if rt_is_live else '最近交易日'}涨跌幅 {rt_chg * 100:+.2f}%，"
            f"价格位于日内区间 {rt_pos * 100:.0f}% 分位，"
            f"{'日内买盘主动' if pulse_score >= 0.15 else ('日内承压偏弱' if pulse_score <= -0.15 else '日内表现平稳')}。"
        ),
    )

    # --- Layer 3: Synthesis & Uncertainty ---
    factors = [f_trend, f_vol, f_vol_flow, f_crowd, f_macro, f_pulse]
    composite_score = round(_clamp(sum(f["contribution"] for f in factors), -1.0, 1.0), 4)

    scores = [f["score"] for f in factors]
    vol_stress = _clamp(ann_vol_20 / 0.42, 0.0, 1.0)
    dispersion = _clamp(statistics.stdev(scores) / 0.85, 0.0, 1.0) if len(scores) >= 2 else 0.0
    if abs(composite_score) < 0.05:
        conflict_ratio = sum(1 for s in scores if abs(s) >= 0.15) / len(scores)
    else:
        comp_sign = 1.0 if composite_score > 0.0 else -1.0
        conflict_ratio = sum(1 for s in scores if s * comp_sign < -0.10) / len(scores)

    uncertainty = round(
        _clamp(0.45 * vol_stress + 0.40 * dispersion + 0.15 * conflict_ratio, 0.0, 1.0),
        4,
    )
    confidence = round(_clamp(1.0 - uncertainty, 0.0, 1.0), 4)

    if composite_score <= -0.30 or (vol_stress >= 0.70 and composite_score < 0.0):
        regime_label = "恐慌承压"
    elif f_crowd["score"] <= -0.35 and f_trend["score"] > 0.15:
        regime_label = "过热警惕"
    elif composite_score >= 0.25 and uncertainty < 0.55:
        regime_label = "顺风趋势"
    elif f_macro["score"] <= -0.25 or composite_score <= -0.10:
        regime_label = "避险防御"
    else:
        regime_label = "震荡拉锯"

    raw_mult = 1.0 - 0.35 * uncertainty - 0.30 * max(0.0, -composite_score)
    if regime_label == "过热警惕":
        raw_mult = min(raw_mult, 0.75)
    elif regime_label == "恐慌承压":
        raw_mult = min(raw_mult, 0.50)
    position_multiplier = round(_clamp(raw_mult, 0.35, 1.0), 4)

    strongest_pos = max(factors, key=lambda x: x["score"])
    strongest_neg = min(factors, key=lambda x: x["score"])
    summary_plain = (
        f"综合六因子研判为「{regime_label}」（综合得分 {composite_score:+.2f}，不确定性 {uncertainty * 100:.0f}%），"
        f"主要支撑来自「{strongest_pos['name']}」（{strongest_pos['score']:+.2f}），"
        f"主要拖累来自「{strongest_neg['name']}」（{strongest_neg['score']:+.2f}），"
        f"多因子仓位系数收紧至 {int(round(position_multiplier * 100))}%。"
    )

    return {
        "composite_score": composite_score,
        "uncertainty": uncertainty,
        "confidence": confidence,
        "regime_label": regime_label,
        "position_multiplier": position_multiplier,
        "factors": factors,
        "summary_plain": summary_plain,
        "data_freshness": {
            "latest_bar_date": str(bars[-1]["date"]),
            "is_realtime": rt_is_live,
            "quote_source": rt_source,
            "quote_timestamp": rt_timestamp,
        },
    }
