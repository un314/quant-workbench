"""Anti-overfitting audit: Walk-Forward split, Alpha/Beta OLS, Kelly sizing, and Correlation Matrix."""

from __future__ import annotations

import math
from typing import Any

from .backtest import run_dual_momentum_backtest, run_trend_ma_backtest


def compute_alpha_beta(
    strategy_returns: list[float],
    benchmark_returns: list[float],
) -> dict[str, float]:
    """OLS regression of strategy daily returns on benchmark daily returns.

    Strips out market Beta to isolate annualized Alpha.
    """
    n = min(len(strategy_returns), len(benchmark_returns))
    if n < 2:
        return {"alpha_annual": 0.0, "beta": 0.0}

    xs = [float(benchmark_returns[i]) for i in range(n)]
    ys = [float(strategy_returns[i]) for i in range(n)]

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)

    if var_x <= 1e-18:
        beta = 0.0
        alpha_daily = mean_y
    else:
        cov_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        beta = cov_xy / var_x
        alpha_daily = mean_y - beta * mean_x

    return {
        "alpha_annual": round(alpha_daily * 252.0, 6),
        "beta": round(beta, 6),
    }


def compute_kelly(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
) -> dict[str, float]:
    """Compute Full, Half, and Quarter Kelly fractions clamped to [0, 1]."""
    p = max(0.0, min(1.0, float(win_rate)))
    w = float(avg_win)
    l = abs(float(avg_loss))

    if p <= 0.0 or w <= 0.0:
        full_k = 0.0
    elif l <= 1e-12:
        full_k = 1.0
    else:
        payoff_ratio = w / l
        q = 1.0 - p
        raw_k = p - (q / payoff_ratio)
        full_k = max(0.0, min(1.0, raw_k))

    return {
        "full_kelly": round(full_k, 6),
        "half_kelly": round(full_k * 0.5, 6),
        "quarter_kelly": round(full_k * 0.25, 6),
    }


def _extract_returns_from_curve(
    equity_curve: list[dict[str, Any]],
) -> tuple[list[float], list[float]]:
    strat_rets: list[float] = []
    bench_rets: list[float] = []
    for i in range(1, len(equity_curve)):
        prev_eq = float(equity_curve[i - 1]["equity"])
        curr_eq = float(equity_curve[i]["equity"])
        prev_bm = float(equity_curve[i - 1]["benchmark"])
        curr_bm = float(equity_curve[i]["benchmark"])
        if prev_eq > 0.0 and prev_bm > 0.0:
            strat_rets.append((curr_eq - prev_eq) / prev_eq)
            bench_rets.append((curr_bm - prev_bm) / prev_bm)
    return strat_rets, bench_rets


def _estimate_win_loss_from_returns(daily_rets: list[float]) -> tuple[float, float, float]:
    wins = [r for r in daily_rets if r > 0.0]
    losses = [abs(r) for r in daily_rets if r < 0.0]
    total = len(wins) + len(losses)
    if total == 0:
        return 0.0, 0.0, 0.0
    win_rate = len(wins) / total
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    return win_rate, avg_win, avg_loss


def walk_forward_audit(
    data_input: Any,
    *,
    strategy: str = "trend_ma",
    train_ratio: float = 0.7,
    trials_tested: int = 1,
    **kwargs: Any,
) -> dict[str, Any]:
    """Split data strictly by time into in-sample train and unseen out-of-sample test.

    Runs the strategy on both periods, strips market Beta via OLS, computes Quarter-Kelly,
    emits a Bonferroni multiple-testing warning when `trials_tested > 1`, and flags
    `overfit_warning: True` if out-of-sample Sharpe collapses or goes negative.
    """
    if not (0.2 <= train_ratio <= 0.9):
        raise ValueError("train_ratio must be between 0.2 and 0.9")

    strat = strategy.strip().lower()
    trials = max(1, int(trials_tested))

    if strat == "trend_ma":
        bars = data_input["bars"] if isinstance(data_input, dict) and "bars" in data_input else data_input
        if not bars or len(bars) < 20:
            raise ValueError("Insufficient bars for walk-forward audit (need >= 20)")
        split_idx = int(len(bars) * train_ratio)
        train_bars = bars[:split_idx]
        test_bars = bars[split_idx:]
        train_res = run_trend_ma_backtest(train_bars, **kwargs)
        test_res = run_trend_ma_backtest(test_bars, **kwargs)
        train_period = {
            "start": str(train_bars[0]["date"]),
            "end": str(train_bars[-1]["date"]),
            "bars": len(train_bars),
        }
        test_period = {
            "start": str(test_bars[0]["date"]),
            "end": str(test_bars[-1]["date"]),
            "bars": len(test_bars),
        }

    elif strat == "dual_momentum":
        if not isinstance(data_input, dict) or not data_input:
            raise ValueError("dual_momentum requires a universe dict of symbol -> bars")
        # Align common dates first
        raw_map: dict[str, dict[str, Any]] = {}
        for sym, payload in data_input.items():
            b_list = payload["bars"] if isinstance(payload, dict) and "bars" in payload else payload
            if b_list:
                raw_map[sym.strip().upper()] = {str(b["date"]): b for b in b_list}
        if not raw_map:
            raise ValueError("Empty universe bars for walk-forward audit")
        common_dates = sorted(set.intersection(*(set(m.keys()) for m in raw_map.values())))
        if len(common_dates) < 20:
            raise ValueError("Insufficient common dates for walk-forward audit (need >= 20)")

        split_idx = int(len(common_dates) * train_ratio)
        train_dates = common_dates[:split_idx]
        test_dates = common_dates[split_idx:]

        train_univ = {s: [raw_map[s][d] for d in train_dates] for s in raw_map}
        test_univ = {s: [raw_map[s][d] for d in test_dates] for s in raw_map}

        train_res = run_dual_momentum_backtest(train_univ, **kwargs)
        test_res = run_dual_momentum_backtest(test_univ, **kwargs)
        train_period = {
            "start": train_dates[0],
            "end": train_dates[-1],
            "bars": len(train_dates),
        }
        test_period = {
            "start": test_dates[0],
            "end": test_dates[-1],
            "bars": len(test_dates),
        }
    else:
        raise ValueError(f"Unsupported strategy for walk_forward_audit: {strategy}")

    train_s_rets, train_b_rets = _extract_returns_from_curve(train_res["equity_curve"])
    test_s_rets, test_b_rets = _extract_returns_from_curve(test_res["equity_curve"])

    train_ab = compute_alpha_beta(train_s_rets, train_b_rets)
    test_ab = compute_alpha_beta(test_s_rets, test_b_rets)

    wr, avg_w, avg_l = _estimate_win_loss_from_returns(test_s_rets or train_s_rets)
    kelly = compute_kelly(wr, avg_w, avg_l)

    bonferroni_warning: str | None = None
    if trials > 1:
        adj_p = 0.05 / trials
        bonferroni_warning = (
            f"已测试 {trials} 组参数（Bonferroni 多重检验提醒）："
            f"显著性阈值需收紧至 p < {adj_p:.4f}，谨防数据窥探与过拟合。"
        )

    train_sharpe = float(train_res["metrics"]["sharpe"])
    test_sharpe = float(test_res["metrics"]["sharpe"])
    overfit_reasons: list[str] = []
    if test_sharpe < 0.0:
        overfit_reasons.append(
            f"样本外 Sharpe 为负 ({test_sharpe:.2f})，策略在未见数据上失效。"
        )
    if train_sharpe > 0.5 and test_sharpe < train_sharpe * 0.5:
        overfit_reasons.append(
            f"样本外 Sharpe ({test_sharpe:.2f}) 较样本内 ({train_sharpe:.2f}) 下滑超过 50%，存在过拟合风险。"
        )
    if trials >= 10:
        overfit_reasons.append(
            f"参数尝试次数过多 ({trials} 次)，样本内高绩效可能来自随机碰巧。"
        )

    overfit_warning = len(overfit_reasons) > 0

    return {
        "strategy": strat,
        "train_ratio": train_ratio,
        "trials_tested": trials,
        "train_period": train_period,
        "test_period": test_period,
        "train": train_res,
        "test": test_res,
        "alpha_beta": test_ab,
        "train_alpha_beta": train_ab,
        "test_alpha_beta": test_ab,
        "kelly": kelly,
        "bonferroni_warning": bonferroni_warning,
        "overfit_warning": overfit_warning,
        "overfit_reasons": overfit_reasons,
    }


def _pearson_corr(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    mean_x = sum(xs[:n]) / n
    mean_y = sum(ys[:n]) / n
    num = sum((xs[i] - mean_x) * (ys[i] - mean_y) for i in range(n))
    den_x = sum((xs[i] - mean_x) ** 2 for i in range(n))
    den_y = sum((ys[i] - mean_y) ** 2 for i in range(n))
    denom = math.sqrt(den_x * den_y)
    if denom <= 1e-18:
        return 0.0
    return max(-1.0, min(1.0, num / denom))


def correlation_matrix(universe_bars: dict[str, Any]) -> dict[str, Any]:
    """Compute pairwise Pearson correlation of daily returns and flag pseudo-diversification (|r| >= 0.75)."""
    raw_map: dict[str, dict[str, float]] = {}
    for sym, payload in universe_bars.items():
        bars = payload["bars"] if isinstance(payload, dict) and "bars" in payload else payload
        if not bars:
            continue
        raw_map[sym.strip().upper()] = {str(b["date"]): float(b["close"]) for b in bars}

    symbols = list(raw_map.keys())
    if not symbols:
        return {"symbols": [], "matrix": [], "warnings": []}

    common_dates = sorted(set.intersection(*(set(m.keys()) for m in raw_map.values())))
    returns: dict[str, list[float]] = {s: [] for s in symbols}
    for i in range(1, len(common_dates)):
        d_prev = common_dates[i - 1]
        d_curr = common_dates[i]
        for s in symbols:
            c_prev = raw_map[s][d_prev]
            c_curr = raw_map[s][d_curr]
            returns[s].append((c_curr - c_prev) / c_prev if c_prev > 0.0 else 0.0)

    n = len(symbols)
    matrix: list[list[float]] = [[0.0] * n for _ in range(n)]
    warnings: list[str] = []

    for i in range(n):
        matrix[i][i] = 1.0
        for j in range(i + 1, n):
            corr = round(_pearson_corr(returns[symbols[i]], returns[symbols[j]]), 4)
            matrix[i][j] = corr
            matrix[j][i] = corr
            if abs(corr) >= 0.75:
                direction = "高度正相关（同涨同跌）" if corr > 0 else "高度负相关（近乎完全对冲）"
                warnings.append(
                    f"伪分散提醒：{symbols[i]} 与 {symbols[j]} 日收益相关系数 r = {corr:.2f}"
                    f"（|r| >= 0.75，{direction}）。"
                )

    return {
        "symbols": symbols,
        "matrix": matrix,
        "warnings": warnings,
    }
