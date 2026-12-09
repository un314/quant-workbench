# Quant Workbench — Personal Quantitative Trend Research System (v0.6.0)

**English** | [简体中文](README.zh-CN.md)

A lightweight, **100% pure Python 3.15 stdlib** quantitative trend research workbench with zero third-party `pip` dependencies (**strictly Paper-Only** — simulated research and paper ledger only, no live order routing). Built around strict zero-look-ahead execution, realistic small-capital fee modeling, anti-overfitting walk-forward auditing, hard-coded risk gates, and SQLite WAL persistence.

## Core Design Principles

1. **Zero Dependencies**: Uses only Python stdlib (`sqlite3`, `urllib.request`, `math`, `statistics`, `json`, `csv`, `datetime`, `pathlib`, `dataclasses`, `unittest`, `http.server`).
2. **Strict Zero Look-Ahead (`EXECUTION_LAG_DAYS = 1`)**: Signals computed on day `i` close NEVER fill on day `i`; they execute on day `i + 1` open with slippage and commission.
3. **Small-Capital Realism**: Models both proportional commission (`commission_bps`) and minimum ticket fee (`min_commission`, e.g., the 5 RMB fee trap on 1000 RMB accounts).
4. **Anti-Overfitting First**:
   - Transparent 2-rule moving average trend strategy (`trend_ma`) with optional 1x inverse mode.
   - Antonacci-style cross-asset Dual Momentum rotation (`dual_momentum`) with hysteresis buffer.
   - Strict chronological Walk-Forward train/test split, OLS Alpha/Beta decomposition, Quarter-Kelly sizing, Bonferroni multiple-testing alerts, and pairwise Correlation Matrix ("伪分散提醒" for `|r| >= 0.75`).
5. **Hard-Coded Risk Gate**: Physical `KILL` file halt, max drawdown circuit breaker, consecutive-loss cooloff, and hard position cap (`Python strictly tightens, never loosens`).

## What's New in v0.6 (Closed-Loop Traceability, News Pulse & Feishu Daily Report)

- **Multi-Source News Pulse** (`src/quant_workbench/data.py` — `fetch_market_news_pulse`): Stdlib RSS/macro wire market pulse with deterministic offline demo fallback and automatic rumor/off-topic noise tagging.
- **Data-to-Strategy Traceability & Noise Filter Log** (`src/quant_workbench/advisor.py` — `build_strategy_traceability`): Maps every 24-factor, 5-party sandbox, risk gate, and news pulse signal to its exact strategy lever (`方向判定` / `标的轮动` / `仓位调节` / `止损与边界`), while isolating filtered noise (`noise_items` with `why_filtered`) in Tab 1 (`web/index.html`).
- **Closed-Loop Paper Ledger & Feishu Card Push** (`src/quant_workbench/server.py`, `src/quant_workbench/notify.py`): Added `POST /api/paper/order` (one-click suggested order + manual BUY/SELL ledger form in `web/index.html`) and `POST /api/notify/feishu` (`send_feishu_quant_report` with HMAC-SHA256 signing & `--dry-run` support), verified by **44 tests**.
- **New CLI Commands** (`cli.py`): `report --feishu` (with `--dry-run`) and `paper-record` (`--symbol --side --price --shares`).

## What's New in v0.5 (4-Stage Rational Decision Architecture)

- **24-Factor 5-Dimension Polyhedron Engine** (`src/quant_workbench/factors.py` — `evaluate_comprehensive_impact`): Expands impact evaluation across 5 dimensions (price trend structure, volatility/uncertainty, volume microstructure, cross-asset global macro barometers, and market structure/exogenous events), with effectiveness pruning (`pruned_low_utility_count`), nonlinear weak-signal amplification (`latent_alerts`), and **Historical Regime Analogue** (`historical_analogue` with `why_this_time_differs`).
- **5-Party Profit-Seeking Capital Game Sandbox** (`src/quant_workbench/sandbox.py` — `simulate_capital_game`): Infers strictly from real bars and 24-factor cues how 5 distinct capital camps (global institutions, domestic ETF arbitrage, momentum hot money, retail FOMO/panic, safe-haven long money) reason, surfaces `trap_warning`, and strictly tightens `position_multiplier`.
- **External Event Toggles & Global Macro Barometer**: Optional exogenous scenarios (`fed_rate_window`, `tariff_geopolitics`, `ai_tech_breakthrough`, `earnings_peak`) via `--events` / `?events=` plus live/cached `macro_snapshot` (`^VIX`, `TLT`, `UUP`, `GLD`, `SMH`, `XLE`).
- **4-Stage Causal Decision Chain & Invalidation Boundaries** (`src/quant_workbench/advisor.py` — `final_plan`, `decision_chain`): Transparently traces `1. 实时与宏观数据 → 2. 24因子多面体 → 3. 五方资本博弈 → 4. 最终策略`, displaying explicit `action_direction`, `position_pct`, and `invalidation_condition` on the local HTTP dashboard (`web/index.html`).
- **Scheme A Minimalist Dual-Theme UI** (`web/index.html`): Financial terminal layout with persisted dark/light dual-theme toggle (`localStorage["qt-theme"]`) and interactive TradingView `lightweight-charts`.
- **24-Factor Cross-Sector Effectiveness Audit** (`scripts/factor_audit.py`): Deterministic, read-only SQLite stress test over rolling history that reports Pearson/Rank IC, directional hit rate, extreme (`|z| >= 2`) post-trigger forward drawdown gap, and the 24×24 pairwise redundancy matrix (`|r| >= 0.75`).

## What's New in v0.4 (Paper-Only Research & Dashboard)

- **Real-Time Market Quotes**: `fetch_realtime_quote` / `fetch_realtime_quotes` supporting Tencent (`qt.gtimg.cn`), Eastmoney, and Yahoo Finance with SQLite WAL `realtime_quotes` caching and offline demo fallback.
- **6-Factor Comprehensive Impact Model** (`src/quant_workbench/factors.py` — `evaluate_comprehensive_impact`): Evaluates trend/momentum, volatility/uncertainty, volume-price flow, mean-reversion crowding, cross-asset macro stress, and intraday real-time pulse into a bounded composite score and strict position multiplier.
- **Sector Auto-Advisor & Tomorrow Crowd Simulation** (`src/quant_workbench/advisor.py` — `auto_recommend_for_sector`, `simulate_tomorrow_crowd`): Evaluates candidate strategies out-of-sample across preset sector universes (`us_core`, `cn_etf`, `us_sector`) and simulates tomorrow's participant sentiment (`position_multiplier` strictly in `[0.5, 1.0]`).
- **Local HTTP Dashboard** (`src/quant_workbench/server.py`, `web/index.html`): Local-only `127.0.0.1` web UI and JSON API for backtests, audits, paper ledger, real-time quotes, and sector auto-advice.

## Quick Start

```powershell
# Run MA trend backtest in offline deterministic demo mode
py cli.py backtest --strategy trend_ma --symbol QQQ --capital 1000 --min-fee 0 --source demo

# Demonstrate the 5 RMB minimum fee trap on 1000 RMB capital
py cli.py backtest --strategy trend_ma --symbol QQQ --capital 1000 --min-fee 5 --source demo

# Run Dual Momentum rotation across QQQ, SPY, GLD, TLT
py cli.py backtest --strategy dual_momentum --symbols QQQ,SPY,GLD,TLT --source demo

# Run Walk-Forward + Correlation Matrix anti-overfitting audit
py cli.py audit --strategy dual_momentum --symbols QQQ,SPY,GLD,TLT --trials 5 --source demo

# Evaluate hard-coded risk gate
py cli.py risk-check --equity 920 --peak 1000 --proposed 0.40 --losses 1

# Inspect paper trading ledger
py cli.py paper-status --db data/quant.db

# Fetch real-time (or cached/demo) quotes for the CN cross-border ETF preset
py cli.py realtime --sector cn_etf

# Run sector OOS auto-advisor, 6-factor impact model, and tomorrow crowd simulation
py cli.py advise --sector cn_etf

# Launch local-only HTTP dashboard (http://127.0.0.1:8765)
py cli.py serve --port 8765

# Run read-only 24-factor cross-sector effectiveness audit
py scripts/factor_audit.py --step 5 --out reports/factor_audit.json

# Generate full closed-loop report & dry-run Feishu interactive card
py cli.py report --sector cn_etf --source demo --feishu --dry-run

# Record a simulated paper order into SQLite ledger
py cli.py paper-record --symbol QQQ --side BUY --price 100 --shares 2 --note "demo entry"

# Run full test suite (44 tests)
py -m pytest -v
```

## Module Layout

- `src/quant_workbench/data.py`: Yahoo Finance v8 chart fetcher, real-time quote fetchers (`fetch_realtime_quote`, `fetch_realtime_quotes` via Tencent/Eastmoney/Yahoo), SQLite WAL bar & quote cache, deterministic offline demo generator, anomaly detector, and cross-market date alignment.
- `src/quant_workbench/backtest.py`: Zero-look-ahead `trend_ma` and `dual_momentum` engines, plus `build_today_action_plan`.
- `src/quant_workbench/audit.py`: `compute_alpha_beta`, `compute_kelly`, `walk_forward_audit`, and `correlation_matrix`.
- `src/quant_workbench/factors.py`: 24-factor 5-dimension polyhedron impact model (`evaluate_comprehensive_impact`), weak-signal alerts, and historical regime analogue.
- `src/quant_workbench/sandbox.py`: 5-party profit-seeking capital game sandbox (`simulate_capital_game`).
- `src/quant_workbench/advisor.py`: Sector OOS auto-selector (`auto_recommend_for_sector`), `SECTOR_PRESETS`, 4-stage `decision_chain`, and `simulate_tomorrow_crowd`.
- `src/quant_workbench/risk.py`: `RiskConfig` and `evaluate_risk_gate`.
- `src/quant_workbench/paper.py`: `PaperLedger` SQLite WAL simulated account & order journal (Paper-Only).
- `src/quant_workbench/notify.py`: Feishu interactive card formatter and HMAC-SHA256 webhook notifier (`send_feishu_quant_report`, supports `--dry-run`).
- `src/quant_workbench/server.py` & `web/index.html`: Local-only HTTP dashboard server (including `POST /api/paper/order` & `POST /api/notify/feishu`) and Scheme A minimalist light/dark dual-theme financial terminal UI.
- `scripts/factor_audit.py`: Deterministic, read-only SQLite 24-factor cross-sector effectiveness audit (Pearson/Rank IC, hit rate, extreme `|z| >= 2` drawdown gap, and 24×24 correlation redundancy).
- `cli.py`: Command-line entry point (`backtest`, `audit`, `risk-check`, `paper-status`, `paper-record`, `advise`, `realtime`, `report`, `serve`).

## License

PolyForm Noncommercial License 1.0.0 — see [LICENSE](LICENSE).
