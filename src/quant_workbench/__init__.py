"""Quant Workbench: zero-dependency personal quantitative trend research system."""

from .advisor import (
    SECTOR_PRESETS,
    auto_recommend_for_sector,
    build_strategy_traceability,
    simulate_tomorrow_crowd,
)
from .audit import (
    compute_alpha_beta,
    compute_kelly,
    correlation_matrix,
    walk_forward_audit,
)
from .backtest import (
    EXECUTION_LAG_DAYS,
    build_today_action_plan,
    run_dual_momentum_backtest,
    run_trend_ma_backtest,
)
from .data import (
    DEFAULT_UNIVERSE,
    EXTENDED_UNIVERSE,
    MACRO_BAROMETER_SYMBOLS,
    Bar,
    detect_anomalies,
    fetch_market_news_pulse,
    fetch_realtime_quote,
    fetch_realtime_quotes,
    fetch_yahoo_chart,
    generate_demo_bars,
    load_bars,
    load_macro_context,
    load_universe,
    merge_realtime_bar,
)
from .factors import evaluate_comprehensive_impact
from .notify import send_feishu_quant_report
from .paper import PaperLedger
from .risk import RiskConfig, evaluate_risk_gate
from .sandbox import simulate_capital_game

__version__ = "0.6.0"

__all__ = [
    "__version__",
    "SECTOR_PRESETS",
    "simulate_tomorrow_crowd",
    "build_strategy_traceability",
    "auto_recommend_for_sector",
    "Bar",
    "DEFAULT_UNIVERSE",
    "EXTENDED_UNIVERSE",
    "MACRO_BAROMETER_SYMBOLS",
    "EXECUTION_LAG_DAYS",
    "fetch_yahoo_chart",
    "fetch_market_news_pulse",
    "fetch_realtime_quote",
    "fetch_realtime_quotes",
    "merge_realtime_bar",
    "generate_demo_bars",
    "detect_anomalies",
    "load_bars",
    "load_macro_context",
    "load_universe",
    "evaluate_comprehensive_impact",
    "send_feishu_quant_report",
    "simulate_capital_game",
    "run_trend_ma_backtest",
    "run_dual_momentum_backtest",
    "build_today_action_plan",
    "compute_alpha_beta",
    "compute_kelly",
    "walk_forward_audit",
    "correlation_matrix",
    "RiskConfig",
    "evaluate_risk_gate",
    "PaperLedger",
]
