"""Five-party profit-seeking capital game sandbox (100% pure Python stdlib).

Infers strictly from real market bars & 24-factor polyhedron cues (ZERO fabricated holdings)
how 5 distinct profit-seeking capital camps reason and what move maximizes their own utility.
"""

from __future__ import annotations

from typing import Any

from .data import Bar


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _stance_from_bias(bias: float, conflict: float = 0.0) -> str:
    if conflict >= 0.45 and abs(bias) < 0.22:
        return "分歧"
    if bias >= 0.18:
        return "偏多"
    if bias <= -0.18:
        return "偏空"
    return "观望"


def simulate_capital_game(
    bars: list[Bar],
    impact_model: dict[str, Any],
    sector_id: str = "us_core",
    realtime_quote: dict[str, Any] | None = None,
    universe_bars: dict[str, list[Bar]] | None = None,
) -> dict[str, Any]:
    """Simulate the 5-party profit-seeking capital game and synthesize equilibrium.

    Strictly tightening position_multiplier in [0.45, 1.0].
    """
    factors_list = impact_model.get("factors") or []
    fmap: dict[str, dict[str, Any]] = {str(f.get("id", "")): f for f in factors_list if isinstance(f, dict)}

    def _fscore(fid: str, default: float = 0.0) -> float:
        fac = fmap.get(fid)
        return float(fac.get("score", default)) if fac else default

    def _fmetric(fid: str, key: str, default: float = 0.0) -> float:
        fac = fmap.get(fid)
        if not fac:
            return default
        rm = fac.get("raw_metrics") or {}
        val = rm.get(key, default)
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    uncertainty = float(impact_model.get("uncertainty", 0.5))
    composite = float(impact_model.get("composite_score", 0.0))
    sid = (sector_id or "us_core").strip().lower()

    # Extract observable cues from the 24-factor polyhedron
    ma_trend = _fscore("ma_trend_spread")
    mom_20 = _fscore("momentum_20d")
    mom_60 = _fscore("momentum_60d")
    ch_pos = _fscore("channel_breakout_pos")
    rvol = _fscore("realized_vol_20d")
    vaccel = _fscore("vol_acceleration")
    dd_slope = _fscore("downside_drawdown_slope")
    vol_ratio_s = _fscore("volume_ratio_20d")
    pva = _fscore("price_volume_alignment")
    clv = _fscore("intraday_clv")
    rsi_s = _fscore("rsi_14_crowding")
    ma20_rev = _fscore("ma20_mean_reversion")
    vix_s = _fscore("vix_fear_gauge")
    rates_s = _fscore("rates_bond_pressure")
    usd_s = _fscore("usd_liquidity_pressure")
    gld_s = _fscore("gold_safe_haven_flow")
    corr_s = _fscore("cross_asset_corr_stress")
    tech_s = _fscore("tech_cycle_proxy")
    geo_s = _fscore("geopolitics_energy_proxy")
    basis_s = _fscore("cross_border_basis")
    ev_s = _fscore("external_macro_events")

    ann_vol_20 = _fmetric("realized_vol_20d", "ann_vol_20d", 0.18)
    rsi_14 = _fmetric("rsi_14_crowding", "rsi_14", 50.0)
    ma20_dist = _fmetric("ma20_mean_reversion", "ma20_dist", 0.0)
    ret_20d = _fmetric("momentum_20d", "ret_20d", 0.0)
    basis_div = _fmetric("cross_border_basis", "basis_divergence_5d", 0.0)
    vol_ratio_raw = _fmetric("volume_ratio_20d", "vol_ratio_20d", 1.0)
    vix_lvl = _fmetric("vix_fear_gauge", "vix_level", 0.0)

    # -------------------------------------------------------------------------
    # 1. global_institutions (海外大型机构 / 量化基金)
    # -------------------------------------------------------------------------
    inst_bias = round(
        _clamp(
            0.28 * ma_trend
            + 0.22 * rvol
            + 0.18 * vix_s
            + 0.14 * dd_slope
            + 0.10 * corr_s
            + 0.08 * vaccel,
            -1.0,
            1.0,
        ),
        4,
    )
    inst_conflict = abs(ma_trend - rvol)
    inst_stance = _stance_from_bias(inst_bias, inst_conflict)
    vix_txt = f"VIX={vix_lvl:.1f}" if vix_lvl > 0.0 else "VIX中性"
    if inst_stance == "偏多":
        inst_thinking = (
            f"年化波动率 {ann_vol_20 * 100:.1f}% 处于目标控仓容忍区间（{vix_txt}），"
            f"中期均线结构向上，量化与基准跟踪模型允许稳步维持多头敞口。"
        )
        inst_move = "按波动率目标模型顺势持有或逢小回踩微幅加仓，暂不急于大规模派发。"
    elif inst_stance == "偏空":
        inst_thinking = (
            f"波动率抬升（{ann_vol_20 * 100:.1f}%，{vix_txt}）或回撤斜率触发风控预算，"
            f"为守住回撤红线与基准跟踪误差，风控模型要求主动压缩风险敞口。"
        )
        inst_move = "逢反弹机械式减仓降杠杆，优先保住组合净值曲线，不与波动率硬扛。"
    else:
        inst_thinking = (
            f"趋势方向与波动预算（年化 {ann_vol_20 * 100:.1f}%）信号并不一致，大资金调仓摩擦成本偏高。"
        )
        inst_move = "维持中性基准配置，减少方向性押注，等待波动率回落或趋势再度确认。"

    # -------------------------------------------------------------------------
    # 2. domestic_arbitrage (国内机构 / ETF 套利与汇率资金)
    # -------------------------------------------------------------------------
    if sid == "cn_etf":
        arb_bias = round(
            _clamp(0.45 * basis_s + 0.25 * usd_s + 0.15 * clv + 0.15 * pva, -1.0, 1.0),
            4,
        )
        arb_conflict = abs(basis_s - usd_s)
        arb_stance = _stance_from_bias(arb_bias, arb_conflict)
        if basis_div >= 0.015:
            arb_thinking = (
                f"国内跨境ETF近5日相对美股基准偏离 {basis_div * 100:+.1f}%，存在明显溢价套利空间，"
                f"套利资金有强烈动力在高位卖出二级市场份额并锁汇对冲。"
            )
            arb_move = "借情绪冲高在场内派发高溢价筹码，压制次日开盘后的接力空间。"
        elif basis_div <= -0.015:
            arb_thinking = (
                f"场内价格相对美股基准折价/滞涨 {basis_div * 100:+.1f}%，具备折价修复安全垫。"
            )
            arb_move = "逢恐慌盘杀跌时低吸折价份额，等待跨时区价差收敛。"
        else:
            arb_thinking = (
                f"跨境价差偏离仅 {basis_div * 100:+.1f}%，汇率与流动性压力受控，套利空间有限。"
            )
            arb_move = "以常规做市提供流动性为主，不主动制造单边方向冲击。"
    else:
        arb_bias = round(
            _clamp(0.35 * usd_s + 0.25 * clv + 0.20 * basis_s + 0.20 * rates_s, -1.0, 1.0),
            4,
        )
        arb_conflict = abs(usd_s - clv)
        arb_stance = _stance_from_bias(arb_bias, arb_conflict)
        if arb_stance == "偏多":
            arb_thinking = "美元流动性与盘中承接均偏友好，相对收益考核资金愿意保持高仓位跟随。"
            arb_move = "尾盘与盘中逢回踩稳步承接，博取相对基准的超额收益。"
        elif arb_stance == "偏空":
            arb_thinking = "美元或利率环境偏紧叠加盘中承接走弱，套利与相对收益资金偏向兑现锁定价差。"
            arb_move = "在盘中冲高时段分批兑现，防止流动性收紧导致净值回吐。"
        else:
            arb_thinking = "汇率、利率与日内价差均无显著错价，套利资金缺乏高确定性出手理由。"
            arb_move = "维持低频做市与中性对冲，静待明确价差机会。"

    # -------------------------------------------------------------------------
    # 3. momentum_hot_money (趋势游资与动量资金)
    # -------------------------------------------------------------------------
    mom_bias = round(
        _clamp(
            0.30 * ch_pos
            + 0.25 * mom_20
            + 0.20 * pva
            + 0.15 * vol_ratio_s
            + 0.10 * tech_s,
            -1.0,
            1.0,
        ),
        4,
    )
    mom_conflict = abs(ch_pos - pva)
    mom_stance = _stance_from_bias(mom_bias, mom_conflict)
    if mom_stance == "偏多":
        mom_thinking = (
            f"价格靠近20日通道强势区，近20日动量 {ret_20d * 100:+.1f}% 且量能配合（量比 {vol_ratio_raw:.2f}），"
            f"短线突破赔率清晰。"
        )
        mom_move = "顺势接力追击强势主线，但一旦跌破短线支撑会毫不犹豫快速撤离。"
    elif mom_stance == "偏空":
        mom_thinking = (
            f"通道破位或量价背离（量比 {vol_ratio_raw:.2f}），短线动量已经失效，继续留守机会成本过高。"
        )
        mom_move = "果断止损撤出并切换到其他强势板块，短期不会急于回头接盘。"
    else:
        mom_thinking = "既无放量突破也无情绪冰点，缺乏高弹性赚钱效应。"
        mom_move = "轻仓试探或转战其他高弹性主线，不恋战。"

    # -------------------------------------------------------------------------
    # 4. retail_investors (场内散户与情绪资金)
    # -------------------------------------------------------------------------
    # Retail chases recent rallies (high RSI / stretched above MA20 / positive 20d return)
    # and panics on drawdowns (oversold / negative 20d return)
    fomo_drive = (
        0.40 * mom_20
        + 0.30 * _clamp((rsi_14 - 50.0) / 25.0, -1.0, 1.0)
        + 0.20 * _clamp(ma20_dist / 0.06, -1.0, 1.0)
        + 0.10 * clv
    )
    retail_bias = round(_clamp(fomo_drive, -1.0, 1.0), 4)
    retail_conflict = abs(mom_20 - clv)
    retail_stance = _stance_from_bias(retail_bias, retail_conflict)
    if retail_bias >= 0.35:
        retail_thinking = (
            f"看到近20日累计涨 {ret_20d * 100:+.1f}%、RSI 达 {rsi_14:.0f}（偏离20日均线 {ma20_dist * 100:+.1f}%），"
            f"踏空焦虑（FOMO）占上风，担心再不买就彻底错过。"
        )
        retail_move = "倾向在次日开盘或冲高时情绪化追涨入场，容易成为高位接盘资金。"
    elif retail_bias <= -0.30:
        retail_thinking = (
            f"近期连续回撤（近20日 {ret_20d * 100:+.1f}%，RSI {rsi_14:.0f}）引发明显亏损厌恶与恐慌情绪。"
        )
        retail_move = "容易在早盘惯性下探时集中割肉离场，短期放大下跌踩踏。"
    elif retail_stance == "偏多":
        retail_thinking = f"近期走势偏暖（{ret_20d * 100:+.1f}%），赚钱效应尚可但尚未进入极端狂热。"
        retail_move = "小步跟随买入，情绪相对平稳。"
    elif retail_stance == "偏空":
        retail_thinking = f"走势偏弱（{ret_20d * 100:+.1f}%），亏损体验削弱持股信心。"
        retail_move = "逢小反弹倾向解套卖出，承接意愿偏弱。"
    else:
        retail_thinking = "涨跌幅度都不刺激，市场讨论热度平淡。"
        retail_move = "观望为主，交易频率降低。"

    # -------------------------------------------------------------------------
    # 5. safe_haven_capital (避险与观望长钱)
    # -------------------------------------------------------------------------
    # Long-term defensive money prefers cheap asymmetric entries, hates overheating & high geo/event risk
    safe_bias = round(
        _clamp(
            0.30 * rsi_s
            + 0.25 * ma20_rev
            + 0.20 * rates_s
            + 0.15 * geo_s
            + 0.10 * ev_s
            - 0.15 * max(0.0, uncertainty - 0.55),
            -1.0,
            1.0,
        ),
        4,
    )
    safe_conflict = abs(rsi_s - gld_s)
    safe_stance = _stance_from_bias(safe_bias, safe_conflict)
    if safe_stance == "偏多":
        safe_thinking = "当前价格未过热且估值/拥挤度处于合理区，长期风险收益比具备吸引力。"
        safe_move = "愿意在回调时分批吸纳筹码，为市场提供中长期底部承接。"
    elif safe_stance == "偏空":
        safe_thinking = (
            f"当前要么短期过热（偏离均线 {ma20_dist * 100:+.1f}%），要么宏观/地缘不确定性偏高（{uncertainty * 100:.0f}%），"
            f"赔率不划算，本金安全优先。"
        )
        safe_move = "停留在现金、国债或黄金等避险资产中，绝不轻易高位接棒或接下跌飞刀。"
    else:
        safe_thinking = "多空边界尚不极端，缺少极高赔率的左侧击球区。"
        safe_move = "保留大部分现金子弹，耐心等待市场给出更清晰的错杀或回踩买点。"

    participants = [
        {
            "id": "global_institutions",
            "name": "海外大型机构 / 量化基金",
            "motive": "追求基准跑赢、波动率目标控仓（Vol-Targeting）与回撤红线管理",
            "stance": inst_stance,
            "bias_score": inst_bias,
            "thinking": inst_thinking,
            "likely_next_move": inst_move,
        },
        {
            "id": "domestic_arbitrage",
            "name": "国内机构 / ETF 套利与汇率资金",
            "motive": "追求相对收益排名、跨境ETF溢折价套利与流动性价差",
            "stance": arb_stance,
            "bias_score": arb_bias,
            "thinking": arb_thinking,
            "likely_next_move": arb_move,
        },
        {
            "id": "momentum_hot_money",
            "name": "趋势游资与动量资金",
            "motive": "追求突破赔率、放量确认与高弹性板块快速轮动",
            "stance": mom_stance,
            "bias_score": mom_bias,
            "thinking": mom_thinking,
            "likely_next_move": mom_move,
        },
        {
            "id": "retail_investors",
            "name": "场内散户与情绪资金",
            "motive": "受踏空焦虑（FOMO）驱动追涨，受亏损厌恶驱动恐慌割肉",
            "stance": retail_stance,
            "bias_score": retail_bias,
            "thinking": retail_thinking,
            "likely_next_move": retail_move,
        },
        {
            "id": "safe_haven_capital",
            "name": "避险与观望长钱",
            "motive": "追求本金安全优先与非对称高赔率（跌透才买、贵了就等）",
            "stance": safe_stance,
            "bias_score": safe_bias,
            "thinking": safe_thinking,
            "likely_next_move": safe_move,
        },
    ]

    # -------------------------------------------------------------------------
    # Synthesize Game Equilibrium & Trap Warning
    # -------------------------------------------------------------------------
    biases = [inst_bias, arb_bias, mom_bias, retail_bias, safe_bias]
    bias_spread = max(biases) - min(biases)

    smart_money_selling = (inst_bias <= -0.10 or arb_bias <= -0.15)
    retail_chasing = (retail_bias >= 0.25 or rsi_14 >= 72.0 or ma20_dist >= 0.05)
    is_distribution_trap = (retail_chasing and smart_money_selling) or (
        retail_bias >= 0.35 and (inst_bias < 0.05 or safe_bias <= -0.25)
    )
    is_panic_game = (retail_bias <= -0.25) and (
        safe_bias >= 0.05 or arb_bias >= 0.10 or inst_bias >= -0.05
    )
    is_trend_resonance = (
        inst_bias >= 0.15
        and mom_bias >= 0.15
        and not is_distribution_trap
        and uncertainty < 0.60
    )

    trap_warning = ""
    if is_distribution_trap:
        overall_mood = "高位派发陷阱"
        trap_warning = (
            "警惕高位派发陷阱：场内散户追涨情绪偏热，但海外机构或套利/避险长钱已转向谨慎甚至逢高派发，"
            "切勿在此时情绪化追高接最后一棒。"
        )
        raw_mult = 0.52 if (inst_bias <= -0.20 or arb_bias <= -0.20) else 0.60
        equilibrium_summary = (
            "当前博弈由高位兑现资金占优，散户FOMO情绪正在为大资金提供流动性出口。"
            "对小资金研究者最理性的反制动作是：严格收缩仓位、绝不追高、把硬止损线摆在第一位。"
        )
    elif is_panic_game:
        overall_mood = "恐慌错杀博弈"
        raw_mult = 0.55 if inst_bias <= -0.15 else 0.65
        equilibrium_summary = (
            "当前散户恐慌情绪集中释放，而避险长钱或套利资金开始评估错杀赔率。"
            "对小资金研究者最理性的做法是：不盲目接下跌飞刀，先压低仓位等待放量止跌或右侧信号确认。"
        )
    elif is_trend_resonance:
        overall_mood = "顺势共振"
        raw_mult = 0.95 if uncertainty < 0.40 else 0.88
        equilibrium_summary = (
            "机构控仓模型与趋势动量资金方向一致，市场未见明显派发背离，多头占据主动。"
            "对小资金研究者最理性的做法是：顺势按计划执行，同时保留硬止损防止突发黑天鹅。"
        )
    elif bias_spread >= 0.50 or (inst_bias * mom_bias < -0.04):
        overall_mood = "多空拉锯消耗"
        raw_mult = 0.72 if uncertainty >= 0.50 else 0.78
        equilibrium_summary = (
            "五方资金出现明显分歧，机构、游资与避险资金各怀算盘，短期极易走出反复震荡洗盘。"
            "对小资金研究者最理性的做法是：主动降仓减频，避免在无方向拉锯中反复磨损本金与手续费。"
        )
    else:
        overall_mood = "冷清观望"
        raw_mult = 0.80 if composite >= 0.0 else 0.70
        equilibrium_summary = (
            "各方逐利资金均缺乏高确定性出手理由，场内交投偏平淡。"
            "对小资金研究者最理性的做法是：管住手、保留现金弹性，等待趋势与量能重新共振。"
        )

    # Extra safety tightening when uncertainty is elevated or retail is chasing while institutions are flat
    if uncertainty >= 0.65:
        raw_mult -= 0.08
    if not trap_warning and retail_bias >= 0.30 and (inst_bias <= 0.0 or arb_bias <= -0.10):
        trap_warning = (
            "情绪背离提醒：散户情绪偏亢奋，但机构与套利资金未同步加码，谨防冲高回落。"
        )
        raw_mult = min(raw_mult, 0.68)

    position_multiplier = round(_clamp(raw_mult, 0.45, 1.0), 4)

    return {
        "sector_id": sid,
        "overall_mood": overall_mood,
        "trap_warning": trap_warning,
        "equilibrium_summary": equilibrium_summary,
        "position_multiplier": position_multiplier,
        "participants": participants,
        "has_realtime": bool(realtime_quote and realtime_quote.get("is_realtime")),
        "universe_size": len(universe_bars) if universe_bars else 0,
        "bars_analyzed": len(bars) if bars else 0,
    }
