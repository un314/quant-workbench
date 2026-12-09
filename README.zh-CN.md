# Quant Workbench — 个人量化趋势研究系统 (v0.6.0)

[English](README.md) | **简体中文**

一个轻量级、**100% 纯 Python 3.15 标准库**驱动的量化趋势研究工作台，零第三方 `pip` 依赖（**严格仅限模拟盘 Paper-Only** —— 仅用于模拟研究与纸面账本记录，不接入任何实盘下单路由）。围绕严格零未来函数执行、真实小资金手续费建模、防过拟合前向滚动（Walk-Forward）审计、硬编码风控闸门与 SQLite WAL 持久化构建。

## 核心设计原则

1. **零外部依赖**：仅使用 Python 标准库（`sqlite3`、`urllib.request`、`math`、`statistics`、`json`、`csv`、`datetime`、`pathlib`、`dataclasses`、`unittest`、`http.server`）。
2. **严格零未来函数（`EXECUTION_LAG_DAYS = 1`）**：基于第 `i` 日收盘价计算的信号**绝不在第 `i` 日成交**；统一在第 `i + 1` 日开盘价按滑点与佣金模拟成交。
3. **小资金真实感建模**：同时刻画比例佣金（`commission_bps`）与最低单笔手续费（`min_commission`，例如 1000 元本金下“5 元最低佣金陷阱”）。
4. **防过拟合优先**：
   - 透明的双规则均线趋势策略（`trend_ma`），支持可选 1x 反向模式。
   - 仿 Antonacci 跨资产双动量轮动策略（`dual_momentum`），带滞后缓冲区间。
   - 严格按时间顺序划分训练/测试集的前向滚动检验（Walk-Forward）、OLS Alpha/Beta 分解、四分之一凯利（Quarter-Kelly）仓位缩放、Bonferroni 多重检验提示，以及两两相关系数矩阵（针对 `|r| >= 0.75` 的“伪分散提醒”）。
5. **硬编码风控闸门**：支持物理 `KILL` 文件紧急停机、最大回撤熔断器、连续亏损冷却期与硬性仓位上限（**Python 代码层只收紧，绝不放松**）。

## v0.6 新增特性（全链路可追溯、新闻脉冲与飞书闭环）

- **多源市场资讯脉冲**（`src/quant_workbench/data.py` — `fetch_market_news_pulse`）：基于纯标准库抓取宏观与市场快讯，支持确定性离线演示模式及自动传闻/无关噪音标注。
- **数据到策略全链路可追溯与噪音过滤日志**（`src/quant_workbench/advisor.py` — `build_strategy_traceability`）：将 24 因子、五方资本博弈、硬风控门禁及新闻脉冲逐条映射至具体策略落点（`方向判定` / `标的轮动` / `仓位调节` / `止损与边界`），并在看板 Tab 1 隔离展示被过滤噪音及 `why_filtered` 过滤原因。
- **模拟盘下单闭环与飞书交互卡片推送**（`src/quant_workbench/server.py`、`src/quant_workbench/notify.py`）：新增 `POST /api/paper/order`（支持看板「一键记入模拟盘」与手动 BUY/SELL 模拟单录入表单）及 `POST /api/notify/feishu`（支持 HMAC-SHA256 签名与 `--dry-run` 演练），全套共 **44 项测试**通过。
- **新增 CLI 命令**（`cli.py`）：`report --feishu`（支持 `--dry-run`）与 `paper-record`（`--symbol --side --price --shares`）。

## v0.5 新增特性（四阶段理性决策架构）

- **24 因子 5 维度多面体引擎**（`src/quant_workbench/factors.py` — `evaluate_comprehensive_impact`）：将影响评估扩展至 5 个维度（价格趋势结构、波动率/不确定性、成交量微观结构、跨资产全球宏观晴雨表、市场结构/外生事件），具备有效性剪枝（`pruned_low_utility_count`）、非线性弱信号放大（`latent_alerts`）以及**历史情境类比**（`historical_analogue` 及 `why_this_time_differs`）。
- **五方逐利资本博弈沙盘**（`src/quant_workbench/sandbox.py` — `simulate_capital_game`）：严格基于真实 K 线与 24 因子线索，推演五大资本阵营（全球机构、国内 ETF 套利资金、动量游资、散户 FOMO/恐慌盘、避险长线资金）的博弈意图，输出 `trap_warning` 并严格收紧 `position_multiplier`。
- **外生事件开关与全球宏观晴雨表**：支持通过 `--events` / `?events=` 注入可选外生情景（`fed_rate_window`、`tariff_geopolitics`、`ai_tech_breakthrough`、`earnings_peak`），并结合实时/缓存的 `macro_snapshot`（`^VIX`、`TLT`、`UUP`、`GLD`、`SMH`、`XLE`）。
- **四阶段因果决策链与失效边界**（`src/quant_workbench/advisor.py` — `final_plan`、`decision_chain`）：透明追踪 `1. 实时与宏观数据 → 2. 24因子多面体 → 3. 五方资本博弈 → 4. 最终策略`，在本地 HTTP 看板（`web/index.html`）上清晰展示 `action_direction`、`position_pct` 与 `invalidation_condition`。
- **Scheme A 极简双主题金融终端 UI**（`web/index.html`）：极简金融终端布局，支持暗色/亮色双主题切换（状态持久化于 `localStorage["qt-theme"]`）及 TradingView `lightweight-charts` 交互图表。
- **24 因子跨板块有效性审计脚本**（`scripts/factor_audit.py`）：确定性、只读 SQLite 历史滚动压力测试脚本，输出各因子的 Pearson IC / Rank IC、方向命中率、极端信号（`|z| >= 2`）触发后前向回撤差值，以及 24×24 成对相关性冗余矩阵（`|r| >= 0.75`）。

## v0.4 既有特性（仅模拟盘研究与本地看板）

- **实时行情抓取**：`fetch_realtime_quote` / `fetch_realtime_quotes` 支持腾讯（`qt.gtimg.cn`）、东方财富与 Yahoo Finance，内置 SQLite WAL `realtime_quotes` 缓存与离线演示数据回退。
- **6 因子综合影响模型**（`src/quant_workbench/factors.py` — `evaluate_comprehensive_impact`）：评估趋势/动量、波动率/不确定性、量价资金流、均值回归拥挤度、跨资产宏观压力与日内实时脉冲，输出有界综合评分与严格仓位乘数。
- **板块自动参谋与明日人群情绪模拟**（`src/quant_workbench/advisor.py` — `auto_recommend_for_sector`、`simulate_tomorrow_crowd`）：跨预设板块标的池（`us_core`、`cn_etf`、`us_sector`）进行样本外策略优选，并模拟明日市场参与者情绪（`position_multiplier` 严格限制在 `[0.5, 1.0]`）。
- **本地 HTTP 看板**（`src/quant_workbench/server.py`、`web/index.html`）：仅监听 `127.0.0.1` 的本地网页界面与 JSON API，支持回测、审计、模拟盘账本、实时行情与板块自动建议。

## 快速开始

```powershell
# 在离线确定性演示模式下运行均线趋势回测
py cli.py backtest --strategy trend_ma --symbol QQQ --capital 1000 --min-fee 0 --source demo

# 演示 1000 元本金下的“5 元最低佣金陷阱”
py cli.py backtest --strategy trend_ma --symbol QQQ --capital 1000 --min-fee 5 --source demo

# 运行跨资产双动量轮动回测（QQQ, SPY, GLD, TLT）
py cli.py backtest --strategy dual_momentum --symbols QQQ,SPY,GLD,TLT --source demo

# 运行 Walk-Forward + 相关系数矩阵防过拟合审计
py cli.py audit --strategy dual_momentum --symbols QQQ,SPY,GLD,TLT --trials 5 --source demo

# 评估硬编码风控闸门
py cli.py risk-check --equity 920 --peak 1000 --proposed 0.40 --losses 1

# 查看模拟盘交易账本状态
py cli.py paper-status --db data/quant.db

# 获取国内跨境 ETF 预设板块的实时（或缓存/演示）行情
py cli.py realtime --sector cn_etf

# 运行板块样本外自动参谋、综合因子影响模型与明日情绪模拟
py cli.py advise --sector cn_etf

# 启动本地 HTTP 看板（http://127.0.0.1:8765）
py cli.py serve --port 8765

# 运行只读 24 因子跨板块有效性审计
py scripts/factor_audit.py --step 5 --out reports/factor_audit.json

# 生成全链路闭环日报并演练飞书交互卡片
py cli.py report --sector cn_etf --source demo --feishu --dry-run

# 向本地 SQLite 模拟盘账本记入一笔模拟订单
py cli.py paper-record --symbol QQQ --side BUY --price 100 --shares 2 --note "demo entry"

# 运行全量测试套件（44 项测试）
py -m pytest -v
```

## 模块结构

- `src/quant_workbench/data.py`：Yahoo Finance v8 图表数据抓取器、实时行情抓取器（`fetch_realtime_quote`、`fetch_realtime_quotes`，支持腾讯/东方财富/Yahoo）、SQLite WAL K 线与行情缓存、确定性离线演示数据生成器、异常检测及跨市场日期对齐。
- `src/quant_workbench/backtest.py`：零未来函数 `trend_ma` 与 `dual_momentum` 回测引擎，以及 `build_today_action_plan`。
- `src/quant_workbench/audit.py`：`compute_alpha_beta`、`compute_kelly`、`walk_forward_audit` 与 `correlation_matrix`。
- `src/quant_workbench/factors.py`：24 因子 5 维度多面体影响模型（`evaluate_comprehensive_impact`）、弱信号预警与历史情境类比。
- `src/quant_workbench/sandbox.py`：五方逐利资本博弈沙盘（`simulate_capital_game`）。
- `src/quant_workbench/advisor.py`：板块样本外自动选择器（`auto_recommend_for_sector`）、`SECTOR_PRESETS`、四阶段 `decision_chain` 与 `simulate_tomorrow_crowd`。
- `src/quant_workbench/risk.py`：`RiskConfig` 与 `evaluate_risk_gate`。
- `src/quant_workbench/paper.py`：`PaperLedger` SQLite WAL 模拟账户与订单流水（Paper-Only）。
- `src/quant_workbench/notify.py`：飞书交互卡片构建与 HMAC-SHA256 Webhook 推送器（`send_feishu_quant_report`，支持 `--dry-run`）。
- `src/quant_workbench/server.py` 与 `web/index.html`：仅限本地的 HTTP 看板服务（含 `POST /api/paper/order` 与 `POST /api/notify/feishu`）及 Scheme A 极简亮/暗双主题金融终端界面。
- `scripts/factor_audit.py`：确定性、只读 SQLite 24 因子跨板块有效性审计脚本（Pearson/Rank IC、命中率、极端 `|z| >= 2` 回撤差值及 24×24 相关性冗余矩阵）。
- `cli.py`：命令行入口（`backtest`、`audit`、`risk-check`、`paper-status`、`paper-record`、`advise`、`realtime`、`report`、`serve`）。

## 开源许可

PolyForm Noncommercial License 1.0.0 — 详见 [LICENSE](LICENSE)。
