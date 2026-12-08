"""Quant Workbench: zero-dependency personal quantitative trend research system."""

from .advisor import (
    SECTOR_PRESETS,
    auto_recommend_for_sector,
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
    Bar,
    detect_anomalies,
    fetch_realtime_quote,
    fetch_realtime_quotes,
    fetch_yahoo_chart,
    generate_demo_bars,
    load_bars,
    load_universe,
    merge_realtime_bar,
)
from .factors import evaluate_comprehensive_impact
from .paper import PaperLedger
from .risk import RiskConfig, evaluate_risk_gate

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "SECTOR_PRESETS",
    "simulate_tomorrow_crowd",
    "auto_recommend_for_sector",
    "Bar",
    "DEFAULT_UNIVERSE",
    "EXTENDED_UNIVERSE",
    "EXECUTION_LAG_DAYS",
    "fetch_yahoo_chart",
    "fetch_realtime_quote",
    "fetch_realtime_quotes",
    "merge_realtime_bar",
    "generate_demo_bars",
    "detect_anomalies",
    "load_bars",
    "load_universe",
    "evaluate_comprehensive_impact",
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
