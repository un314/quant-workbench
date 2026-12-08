"""Zero-look-ahead backtest engine with strict T+1 open execution and realistic cost modeling."""

from __future__ import annotations

import math
import statistics
from typing import Any

from .data import Bar

EXECUTION_LAG_DAYS: int = 1


def _calc_fee(notional: float, commission_bps: float, min_commission: float) -> float:
    if notional <= 0.0:
        return 0.0
    pct_fee = notional * (max(0.0, float(commission_bps)) / 10_000.0)
    return max(pct_fee, max(0.0, float(min_commission)))


def _size_order_from_cash(
    available_cash: float,
    commission_bps: float,
    min_commission: float,
) -> tuple[float, float]:
    """Return (notional, fee) such that notional + fee <= available_cash."""
    cash = max(0.0, float(available_cash))
    min_fee = max(0.0, float(min_commission))
    comm_rate = max(0.0, float(commission_bps)) / 10_000.0

    if cash <= min_fee or cash <= 1e-9:
        return 0.0, 0.0

    notional_pct = cash / (1.0 + comm_rate)
    fee_pct = notional_pct * comm_rate
    if fee_pct >= min_fee:
        return notional_pct, fee_pct

    notional_min = max(0.0, cash - min_fee)
    return notional_min, min_fee


def _compute_metrics(
    equity_curve: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    round_trip_pnls: list[float],
    initial_capital: float,
) -> dict[str, Any]:
    if not equity_curve:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "max_drawdown": 0.0,
            "sharpe": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "trade_count": len(trades),
            "total_fees": round(sum(float(t["fee"]) for t in trades), 4),
            "benchmark_return": 0.0,
        }

    final_equity = float(equity_curve[-1]["equity"])
    final_bench = float(equity_curve[-1]["benchmark"])
    total_return = (final_equity / initial_capital) - 1.0 if initial_capital > 0 else 0.0
    bench_return = (final_bench / initial_capital) - 1.0 if initial_capital > 0 else 0.0

    n_days = len(equity_curve)
    if n_days > 1 and final_equity > 0.0 and initial_capital > 0.0:
        cagr = (final_equity / initial_capital) ** (252.0 / n_days) - 1.0
    elif final_equity <= 0.0:
        cagr = -1.0
    else:
        cagr = 0.0

    # Max drawdown (positive fraction in [0, 1])
    max_dd = 0.0
    for pt in equity_curve:
        dd = abs(float(pt["drawdown"]))
        if dd > max_dd:
            max_dd = dd

    # Daily returns for Sharpe
    daily_rets: list[float] = []
    for i in range(1, n_days):
        prev_eq = float(equity_curve[i - 1]["equity"])
        curr_eq = float(equity_curve[i]["equity"])
        if prev_eq > 0.0:
            daily_rets.append((curr_eq - prev_eq) / prev_eq)

    if len(daily_rets) >= 2:
        mean_r = statistics.fmean(daily_rets)
        std_r = statistics.stdev(daily_rets)
        sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0
    else:
        sharpe = 0.0

    # Win rate & profit factor from completed round trips
    wins = [p for p in round_trip_pnls if p > 0.0]
    losses = [p for p in round_trip_pnls if p < 0.0]
    win_rate = len(wins) / len(round_trip_pnls) if round_trip_pnls else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    if gross_loss > 1e-12:
        profit_factor = min(99.99, gross_profit / gross_loss)
    elif gross_profit > 0.0:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    total_fees = sum(float(t["fee"]) for t in trades)

    return {
        "total_return": round(total_return, 6),
        "cagr": round(cagr, 6),
        "max_drawdown": round(max_dd, 6),
        "sharpe": round(sharpe, 4),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 4),
        "trade_count": len(trades),
        "total_fees": round(total_fees, 4),
        "benchmark_return": round(bench_return, 6),
    }


def run_trend_ma_backtest(
    bars: list[Bar],
    *,
    fast_window: int = 20,
    slow_window: int = 60,
    buffer_pct: float = 0.01,
    initial_capital: float = 1000.0,
    commission_bps: float = 1.0,
    min_commission: float = 0.0,
    slippage_bps: float = 2.0,
    allow_inverse: bool = False,
    stop_loss_pct: float = 0.0,
    symbol: str = "ASSET",
) -> dict[str, Any]:
    """Run a transparent 2-rule moving-average trend backtest with strict T+1 open execution.

    Rules (computed on day i close, filled on day i + 1 open):
      - fast_ma > slow_ma * (1 + buffer_pct) -> Long (+1)
      - fast_ma < slow_ma * (1 - buffer_pct) -> Cash (0) or 1x Inverse (-1 if allow_inverse)
      - Otherwise -> hold previous target (hysteresis deadband)
      - Optional per-trade hard stop-loss (`stop_loss_pct > 0`) checked intraday without look-ahead
    """
    if fast_window < 1 or slow_window < fast_window:
        raise ValueError("Require 1 <= fast_window <= slow_window")
    if initial_capital <= 0.0:
        raise ValueError("initial_capital must be positive")
    stop_loss = float(stop_loss_pct)
    if stop_loss < 0.0 or stop_loss >= 1.0:
        raise ValueError("stop_loss_pct must be in [0, 1)")

    params = {
        "symbol": symbol,
        "fast_window": int(fast_window),
        "slow_window": int(slow_window),
        "buffer_pct": float(buffer_pct),
        "initial_capital": float(initial_capital),
        "commission_bps": float(commission_bps),
        "min_commission": float(min_commission),
        "slippage_bps": float(slippage_bps),
        "allow_inverse": bool(allow_inverse),
        "stop_loss_pct": stop_loss,
        "execution_lag_days": EXECUTION_LAG_DAYS,
    }

    if not bars:
        return {
            "strategy": "trend_ma",
            "params": params,
            "equity_curve": [],
            "trades": [],
            "metrics": _compute_metrics([], [], [], initial_capital),
        }

    slip = max(0.0, float(slippage_bps)) / 10_000.0
    cash = float(initial_capital)
    shares = 0.0  # >0 long, <0 short (1x inverse)
    position = 0  # -1, 0, +1
    pending_target: int | None = None
    pending_reason: str = ""
    entry_equity: float | None = None
    entry_price: float | None = None

    first_close = float(bars[0]["close"])
    peak_equity = float(initial_capital)
    closes_seen: list[float] = []
    equity_curve: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    round_trip_pnls: list[float] = []

    for i, bar in enumerate(bars):
        dt = str(bar["date"])
        open_p = float(bar["open"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        close_p = float(bar["close"])

        # Step 1: Execute signal decided on day (i - 1) close at day i OPEN
        if pending_target is not None and pending_target != position:
            target = pending_target
            reason = pending_reason

            # First close any existing position
            if position == 1 and shares > 0.0:
                fill_p = open_p * (1.0 - slip)
                notional = shares * fill_p
                fee = _calc_fee(notional, commission_bps, min_commission)
                cash += notional - fee
                trades.append(
                    {
                        "date": dt,
                        "action": "SELL",
                        "symbol": symbol,
                        "price": round(fill_p, 4),
                        "shares": round(shares, 6),
                        "fee": round(fee, 4),
                        "reason": reason,
                    }
                )
                shares = 0.0
                position = 0
                entry_price = None
                if entry_equity is not None:
                    round_trip_pnls.append(cash - entry_equity)
                    entry_equity = None

            elif position == -1 and shares < 0.0:
                fill_p = open_p * (1.0 + slip)
                cover_shares = abs(shares)
                notional = cover_shares * fill_p
                fee = _calc_fee(notional, commission_bps, min_commission)
                cash -= notional + fee
                trades.append(
                    {
                        "date": dt,
                        "action": "COVER",
                        "symbol": symbol,
                        "price": round(fill_p, 4),
                        "shares": round(cover_shares, 6),
                        "fee": round(fee, 4),
                        "reason": reason,
                    }
                )
                shares = 0.0
                position = 0
                entry_price = None
                if entry_equity is not None:
                    round_trip_pnls.append(cash - entry_equity)
                    entry_equity = None

            if cash < 0.0:
                cash = 0.0

            # Open new target position if non-zero
            if target == 1 and cash > 0.0:
                fill_p = open_p * (1.0 + slip)
                notional, fee = _size_order_from_cash(cash, commission_bps, min_commission)
                if notional > 0.0 and fill_p > 0.0:
                    entry_equity = cash
                    entry_price = fill_p
                    buy_shares = notional / fill_p
                    cash -= notional + fee
                    shares = buy_shares
                    position = 1
                    trades.append(
                        {
                            "date": dt,
                            "action": "BUY",
                            "symbol": symbol,
                            "price": round(fill_p, 4),
                            "shares": round(buy_shares, 6),
                            "fee": round(fee, 4),
                            "reason": reason,
                        }
                    )

            elif target == -1 and cash > 0.0:
                fill_p = open_p * (1.0 - slip)
                notional, fee = _size_order_from_cash(cash, commission_bps, min_commission)
                if notional > 0.0 and fill_p > 0.0:
                    entry_equity = cash
                    entry_price = fill_p
                    short_shares = notional / fill_p
                    # Short proceeds credited to cash; mark-to-market equity = cash + shares * close
                    cash = (cash - fee) + short_shares * fill_p
                    shares = -short_shares
                    position = -1
                    trades.append(
                        {
                            "date": dt,
                            "action": "SHORT",
                            "symbol": symbol,
                            "price": round(fill_p, 4),
                            "shares": round(short_shares, 6),
                            "fee": round(fee, 4),
                            "reason": reason,
                        }
                    )

        pending_target = None
        pending_reason = ""

        # Step 1.5: Intraday Hard Stop-Loss check (strictly using day i OHLC, zero look-ahead)
        if stop_loss > 0.0 and entry_price is not None and entry_price > 0.0:
            if position == 1 and shares > 0.0:
                stop_price = entry_price * (1.0 - stop_loss)
                if low_p <= stop_price:
                    raw_exit = min(open_p, stop_price)
                    fill_p = raw_exit * (1.0 - slip)
                    notional = shares * fill_p
                    fee = _calc_fee(notional, commission_bps, min_commission)
                    cash += notional - fee
                    trades.append(
                        {
                            "date": dt,
                            "action": "SELL",
                            "symbol": symbol,
                            "price": round(fill_p, 4),
                            "shares": round(shares, 6),
                            "fee": round(fee, 4),
                            "reason": "硬止损触发",
                        }
                    )
                    shares = 0.0
                    position = 0
                    entry_price = None
                    if entry_equity is not None:
                        round_trip_pnls.append(cash - entry_equity)
                        entry_equity = None
            elif position == -1 and shares < 0.0:
                stop_price = entry_price * (1.0 + stop_loss)
                if high_p >= stop_price:
                    raw_exit = max(open_p, stop_price)
                    fill_p = raw_exit * (1.0 + slip)
                    cover_shares = abs(shares)
                    notional = cover_shares * fill_p
                    fee = _calc_fee(notional, commission_bps, min_commission)
                    cash -= notional + fee
                    if cash < 0.0:
                        cash = 0.0
                    trades.append(
                        {
                            "date": dt,
                            "action": "COVER",
                            "symbol": symbol,
                            "price": round(fill_p, 4),
                            "shares": round(cover_shares, 6),
                            "fee": round(fee, 4),
                            "reason": "硬止损触发",
                        }
                    )
                    shares = 0.0
                    position = 0
                    entry_price = None
                    if entry_equity is not None:
                        round_trip_pnls.append(cash - entry_equity)
                        entry_equity = None

        # Step 2: Mark-to-market at day i CLOSE
        equity = max(0.0, cash + shares * close_p)
        if equity > peak_equity:
            peak_equity = equity
        drawdown = (equity - peak_equity) / peak_equity if peak_equity > 0.0 else 0.0
        benchmark = initial_capital * (close_p / first_close) if first_close > 0.0 else initial_capital

        equity_curve.append(
            {
                "date": dt,
                "equity": round(equity, 4),
                "benchmark": round(benchmark, 4),
                "position": position,
                "drawdown": round(drawdown, 6),
            }
        )

        # Step 3: Compute signal using ONLY closes up to and including day i (zero look-ahead)
        closes_seen.append(close_p)
        if len(closes_seen) >= slow_window:
            fast_ma = sum(closes_seen[-fast_window:]) / fast_window
            slow_ma = sum(closes_seen[-slow_window:]) / slow_window

            if fast_ma > slow_ma * (1.0 + buffer_pct):
                if position != 1:
                    pending_target = 1
                    pending_reason = (
                        f"MA{fast_window} ({fast_ma:.2f}) > "
                        f"MA{slow_window}*{1 + buffer_pct:.2f} ({slow_ma * (1 + buffer_pct):.2f})"
                    )
            elif fast_ma < slow_ma * (1.0 - buffer_pct):
                desired = -1 if allow_inverse else 0
                if position != desired:
                    pending_target = desired
                    pending_reason = (
                        f"MA{fast_window} ({fast_ma:.2f}) < "
                        f"MA{slow_window}*{1 - buffer_pct:.2f} ({slow_ma * (1 - buffer_pct):.2f})"
                    )

    metrics = _compute_metrics(equity_curve, trades, round_trip_pnls, initial_capital)
    return {
        "strategy": "trend_ma",
        "params": params,
        "equity_curve": equity_curve,
        "trades": trades,
        "metrics": metrics,
    }


def _normalize_universe_bars(
    universe_bars: dict[str, Any],
) -> tuple[list[str], dict[str, list[Bar]]]:
    raw_map: dict[str, dict[str, Bar]] = {}
    for sym, payload in universe_bars.items():
        bars = payload["bars"] if isinstance(payload, dict) and "bars" in payload else payload
        if not bars:
            continue
        raw_map[sym.strip().upper()] = {str(b["date"]): b for b in bars}

    if not raw_map:
        return [], {}

    common_dates = sorted(set.intersection(*(set(m.keys()) for m in raw_map.values())))
    aligned = {sym: [raw_map[sym][d] for d in common_dates] for sym in raw_map}
    return common_dates, aligned


def run_dual_momentum_backtest(
    universe_bars: dict[str, Any],
    *,
    defensive_symbol: str = "TLT",
    lookback: int = 60,
    rebalance_days: int = 20,
    buffer_pct: float = 0.02,
    initial_capital: float = 1000.0,
    commission_bps: float = 1.0,
    min_commission: float = 0.0,
    slippage_bps: float = 2.0,
    stop_loss_pct: float = 0.0,
) -> dict[str, Any]:
    """Run Antonacci-style Dual Momentum rotation with hysteresis and strict T+1 open execution.

    Every `rebalance_days` (at day i close):
      1. Rank risk assets (all symbols except `defensive_symbol`) by `lookback`-day return.
      2. Pick top risk asset only if its return > 0 AND (if already holding another positive risk
         asset) beats current holding by > `buffer_pct`.
      3. Otherwise rotate into `defensive_symbol` (or CASH if `defensive_symbol` not in universe).
      4. Fill rotation on day i + 1 open.
      5. Optional per-trade hard stop-loss (`stop_loss_pct > 0`) checked intraday without look-ahead.
    """
    if lookback < 1 or rebalance_days < 1:
        raise ValueError("lookback and rebalance_days must be >= 1")
    if initial_capital <= 0.0:
        raise ValueError("initial_capital must be positive")
    stop_loss = float(stop_loss_pct)
    if stop_loss < 0.0 or stop_loss >= 1.0:
        raise ValueError("stop_loss_pct must be in [0, 1)")

    def_sym = defensive_symbol.strip().upper()
    common_dates, aligned = _normalize_universe_bars(universe_bars)
    symbols = list(aligned.keys())

    params = {
        "symbols": symbols,
        "defensive_symbol": def_sym,
        "lookback": int(lookback),
        "rebalance_days": int(rebalance_days),
        "buffer_pct": float(buffer_pct),
        "initial_capital": float(initial_capital),
        "commission_bps": float(commission_bps),
        "min_commission": float(min_commission),
        "slippage_bps": float(slippage_bps),
        "stop_loss_pct": stop_loss,
        "execution_lag_days": EXECUTION_LAG_DAYS,
    }

    if not common_dates or not symbols:
        return {
            "strategy": "dual_momentum",
            "params": params,
            "equity_curve": [],
            "trades": [],
            "metrics": _compute_metrics([], [], [], initial_capital),
        }

    risk_symbols = [s for s in symbols if s != def_sym]
    if not risk_symbols:
        risk_symbols = list(symbols)

    slip = max(0.0, float(slippage_bps)) / 10_000.0
    cash = float(initial_capital)
    held_symbol = "CASH"
    held_shares = 0.0
    entry_equity: float | None = None
    entry_price: float | None = None
    pending_target: str | None = None
    pending_reason: str = ""

    first_closes = {s: float(aligned[s][0]["close"]) for s in symbols}
    peak_equity = float(initial_capital)
    equity_curve: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    round_trip_pnls: list[float] = []

    for i, dt in enumerate(common_dates):
        # Step 1: Execute pending rotation decided on day (i - 1) close at day i OPEN
        if pending_target is not None and pending_target != held_symbol:
            target_sym = pending_target
            reason = pending_reason

            # Liquidate current holding
            if held_symbol != "CASH" and held_shares > 0.0:
                sell_open = float(aligned[held_symbol][i]["open"])
                fill_p = sell_open * (1.0 - slip)
                notional = held_shares * fill_p
                fee = _calc_fee(notional, commission_bps, min_commission)
                cash += notional - fee
                trades.append(
                    {
                        "date": dt,
                        "action": "SELL",
                        "symbol": held_symbol,
                        "price": round(fill_p, 4),
                        "shares": round(held_shares, 6),
                        "fee": round(fee, 4),
                        "reason": reason,
                    }
                )
                held_shares = 0.0
                held_symbol = "CASH"
                entry_price = None
                if entry_equity is not None:
                    round_trip_pnls.append(cash - entry_equity)
                    entry_equity = None

            if cash < 0.0:
                cash = 0.0

            # Enter new target asset
            if target_sym != "CASH" and target_sym in aligned and cash > 0.0:
                buy_open = float(aligned[target_sym][i]["open"])
                fill_p = buy_open * (1.0 + slip)
                notional, fee = _size_order_from_cash(cash, commission_bps, min_commission)
                if notional > 0.0 and fill_p > 0.0:
                    entry_equity = cash
                    entry_price = fill_p
                    buy_shares = notional / fill_p
                    cash -= notional + fee
                    held_shares = buy_shares
                    held_symbol = target_sym
                    trades.append(
                        {
                            "date": dt,
                            "action": "BUY",
                            "symbol": target_sym,
                            "price": round(fill_p, 4),
                            "shares": round(buy_shares, 6),
                            "fee": round(fee, 4),
                            "reason": reason,
                        }
                    )

        pending_target = None
        pending_reason = ""

        # Step 1.5: Intraday Hard Stop-Loss check (strictly using day i OHLC, zero look-ahead)
        if (
            stop_loss > 0.0
            and held_symbol != "CASH"
            and held_shares > 0.0
            and entry_price is not None
            and entry_price > 0.0
        ):
            cur_bar = aligned[held_symbol][i]
            cur_open = float(cur_bar["open"])
            cur_low = float(cur_bar["low"])
            stop_price = entry_price * (1.0 - stop_loss)
            if cur_low <= stop_price:
                raw_exit = min(cur_open, stop_price)
                fill_p = raw_exit * (1.0 - slip)
                notional = held_shares * fill_p
                fee = _calc_fee(notional, commission_bps, min_commission)
                cash += notional - fee
                trades.append(
                    {
                        "date": dt,
                        "action": "SELL",
                        "symbol": held_symbol,
                        "price": round(fill_p, 4),
                        "shares": round(held_shares, 6),
                        "fee": round(fee, 4),
                        "reason": "硬止损触发",
                    }
                )
                held_shares = 0.0
                held_symbol = "CASH"
                entry_price = None
                if entry_equity is not None:
                    round_trip_pnls.append(cash - entry_equity)
                    entry_equity = None

        # Step 2: Mark-to-market at day i CLOSE
        if held_symbol != "CASH" and held_shares > 0.0:
            close_p = float(aligned[held_symbol][i]["close"])
            equity = max(0.0, cash + held_shares * close_p)
        else:
            equity = max(0.0, cash)

        if equity > peak_equity:
            peak_equity = equity
        drawdown = (equity - peak_equity) / peak_equity if peak_equity > 0.0 else 0.0

        # Equal-weight buy-and-hold benchmark across universe
        bench_sum = 0.0
        for s in symbols:
            c0 = first_closes[s]
            ci = float(aligned[s][i]["close"])
            bench_sum += (ci / c0) if c0 > 0.0 else 1.0
        benchmark = initial_capital * (bench_sum / len(symbols))

        equity_curve.append(
            {
                "date": dt,
                "equity": round(equity, 4),
                "benchmark": round(benchmark, 4),
                "position": held_symbol,
                "drawdown": round(drawdown, 6),
            }
        )

        # Step 3: Rebalance decision at day i CLOSE (strictly using closes <= i)
        if i >= lookback and (i - lookback) % rebalance_days == 0:
            mom: dict[str, float] = {}
            for s in risk_symbols:
                past_c = float(aligned[s][i - lookback]["close"])
                curr_c = float(aligned[s][i]["close"])
                mom[s] = (curr_c / past_c) - 1.0 if past_c > 0.0 else -1.0

            best_sym = max(mom, key=lambda s: mom[s])
            best_ret = mom[best_sym]

            if best_ret > 0.0:
                if held_symbol in mom and mom[held_symbol] > 0.0 and held_symbol != best_sym:
                    if best_ret > mom[held_symbol] + buffer_pct:
                        chosen = best_sym
                        reason = (
                            f"{best_sym} {lookback}d ret {best_ret * 100:.2f}% beats "
                            f"{held_symbol} {mom[held_symbol] * 100:.2f}% by > {buffer_pct * 100:.1f}%"
                        )
                    else:
                        chosen = held_symbol
                        reason = ""
                else:
                    chosen = best_sym
                    reason = f"Top positive {lookback}d momentum: {best_sym} ({best_ret * 100:.2f}%)"
            else:
                chosen = def_sym if def_sym in aligned else "CASH"
                reason = (
                    f"All risk assets negative (best {best_sym}: {best_ret * 100:.2f}%); "
                    f"rotate to {chosen}"
                )

            if chosen != held_symbol:
                pending_target = chosen
                pending_reason = reason

    metrics = _compute_metrics(equity_curve, trades, round_trip_pnls, initial_capital)
    return {
        "strategy": "dual_momentum",
        "params": params,
        "equity_curve": equity_curve,
        "trades": trades,
        "metrics": metrics,
    }


_ACTION_PLAN_DISCLAIMER = (
    "仅基于历史数据与模拟盘研究参考，不构成任何投资建议；"
    "真实资金请务必在看懂规则并充分模拟验证后自行决策。"
)


def build_today_action_plan(
    result: dict[str, Any],
    bars_or_universe: Any,
    *,
    capital: float = 1000.0,
    stop_loss_pct: float = 0.06,
    risk_gate: dict[str, Any] | None = None,
    strategy: str = "trend_ma",
    target_symbol: str = "QQQ",
) -> dict[str, Any]:
    """Build a beginner-friendly plain-Chinese next-day paper action plan from latest data."""
    strat = (strategy or str(result.get("strategy") or "trend_ma")).strip().lower()
    params = result.get("params") if isinstance(result.get("params"), dict) else {}
    equity_curve = result.get("equity_curve") if isinstance(result.get("equity_curve"), list) else []
    cap = max(0.0, float(capital))
    sl_pct = max(0.0, min(0.99, float(stop_loss_pct)))

    risk_halted = False
    allowed_pct = 1.0
    if isinstance(risk_gate, dict):
        decision = str(risk_gate.get("decision", "GO")).upper()
        kill_active = bool(risk_gate.get("kill_switch_active") or risk_gate.get("kill_exists"))
        if decision == "HALT" or kill_active:
            risk_halted = True
            allowed_pct = 0.0
        elif risk_gate.get("allowed_position_pct") is not None:
            allowed_pct = max(0.0, min(1.0, float(risk_gate["allowed_position_pct"])))

    if strat == "dual_momentum":
        if isinstance(bars_or_universe, dict):
            common_dates, aligned = _normalize_universe_bars(bars_or_universe)
        else:
            common_dates, aligned = [], {}

        if not common_dates or not aligned:
            return {
                "as_of_date": "",
                "trend_label": "下跌或震荡 · 防守",
                "action_label": "空仓观望",
                "target_symbol": "CASH",
                "latest_price": 0.0,
                "suggested_amount": 0.0,
                "suggested_shares": 0.0,
                "stop_loss_price": None,
                "plain_reason": "暂无足够的多标的历史行情数据，明日模拟参考先保持空仓观望。",
                "disclaimer": _ACTION_PLAN_DISCLAIMER,
            }

        as_of_date = common_dates[-1]
        symbols = list(aligned.keys())
        def_sym = str(params.get("defensive_symbol", "TLT")).strip().upper()
        lookback = max(1, int(params.get("lookback", 60)))
        buffer_pct = float(params.get("buffer_pct", 0.02))
        risk_symbols = [s for s in symbols if s != def_sym] or list(symbols)
        cur_held = str(equity_curve[-1].get("position", "CASH")) if equity_curve else "CASH"

        mom: dict[str, float] = {}
        last_idx = len(common_dates) - 1
        if last_idx >= lookback:
            for s in risk_symbols:
                past_c = float(aligned[s][last_idx - lookback]["close"])
                curr_c = float(aligned[s][last_idx]["close"])
                mom[s] = (curr_c / past_c) - 1.0 if past_c > 0.0 else -1.0
            best_sym = max(mom, key=lambda s: mom[s])
            best_ret = mom[best_sym]

            if best_ret > 0.0:
                if (
                    cur_held in mom
                    and mom[cur_held] > 0.0
                    and cur_held != best_sym
                    and best_ret <= mom[cur_held] + buffer_pct
                ):
                    chosen = cur_held
                else:
                    chosen = best_sym
            else:
                chosen = def_sym if def_sym in aligned else "CASH"
        else:
            best_sym = risk_symbols[0]
            best_ret = 0.0
            chosen = "CASH"

        is_defensive = chosen == def_sym and def_sym not in risk_symbols
        trend_label = "上升趋势 · 偏多" if (chosen != "CASH" and not is_defensive) else "下跌或震荡 · 防守"

        if risk_halted:
            ref_price = round(float(aligned[chosen][-1]["close"]), 4) if chosen in aligned else 0.0
            return {
                "as_of_date": as_of_date,
                "trend_label": trend_label,
                "action_label": "空仓观望",
                "target_symbol": "CASH",
                "latest_price": ref_price,
                "suggested_amount": 0.0,
                "suggested_shares": 0.0,
                "stop_loss_price": None,
                "plain_reason": (
                    f"截至 {as_of_date} 收盘，硬风控门禁已触发暂停开仓，明日模拟参考保持现金空仓，等待风险解除后再行动。"
                ),
                "disclaimer": _ACTION_PLAN_DISCLAIMER,
            }

        if chosen == "CASH":
            return {
                "as_of_date": as_of_date,
                "trend_label": "下跌或震荡 · 防守",
                "action_label": "空仓观望",
                "target_symbol": "CASH",
                "latest_price": 0.0,
                "suggested_amount": 0.0,
                "suggested_shares": 0.0,
                "stop_loss_price": None,
                "plain_reason": (
                    f"截至 {as_of_date} 收盘，标的池内进攻资产近 {lookback} 个交易日全部走弱"
                    f"（相对最强 {best_sym} 涨跌幅 {best_ret * 100:+.1f}%），明日模拟参考空仓持现防守。"
                ),
                "disclaimer": _ACTION_PLAN_DISCLAIMER,
            }

        latest_price = round(float(aligned[chosen][-1]["close"]), 4)
        suggested_amount = round(cap * allowed_pct, 2)
        suggested_shares = round(suggested_amount / latest_price, 2) if latest_price > 0.0 else 0.0
        stop_loss_price = round(latest_price * (1.0 - sl_pct), 2) if sl_pct > 0.0 else None

        if is_defensive:
            return {
                "as_of_date": as_of_date,
                "trend_label": "下跌或震荡 · 防守",
                "action_label": "切防守资产",
                "target_symbol": chosen,
                "latest_price": latest_price,
                "suggested_amount": suggested_amount,
                "suggested_shares": suggested_shares,
                "stop_loss_price": stop_loss_price,
                "plain_reason": (
                    f"截至 {as_of_date} 收盘，进攻资产近 {lookback} 个交易日均未录得正收益"
                    f"（最高 {best_sym} 为 {best_ret * 100:+.1f}%），明日模拟参考切换至防守标的 {chosen} 避险。"
                ),
                "disclaimer": _ACTION_PLAN_DISCLAIMER,
            }

        chosen_ret = mom.get(chosen, best_ret)
        return {
            "as_of_date": as_of_date,
            "trend_label": "上升趋势 · 偏多",
            "action_label": "做多持有",
            "target_symbol": chosen,
            "latest_price": latest_price,
            "suggested_amount": suggested_amount,
            "suggested_shares": suggested_shares,
            "stop_loss_price": stop_loss_price,
            "plain_reason": (
                f"截至 {as_of_date} 收盘，{chosen} 近 {lookback} 个交易日累计上涨 {chosen_ret * 100:+.1f}%，"
                f"在标的池中走势最强且保持向上。明日模拟参考按风控上限持有 {chosen}。"
            ),
            "disclaimer": _ACTION_PLAN_DISCLAIMER,
        }

    # Default: trend_ma
    sym_upper = (target_symbol or str(params.get("symbol") or "QQQ")).strip().upper()
    if isinstance(bars_or_universe, dict):
        if "bars" in bars_or_universe:
            bars = bars_or_universe["bars"]
        elif sym_upper in bars_or_universe:
            item = bars_or_universe[sym_upper]
            bars = item["bars"] if isinstance(item, dict) and "bars" in item else item
        else:
            first_val = next(iter(bars_or_universe.values()), [])
            bars = first_val["bars"] if isinstance(first_val, dict) and "bars" in first_val else first_val
    else:
        bars = bars_or_universe or []

    if not bars:
        return {
            "as_of_date": "",
            "trend_label": "下跌或震荡 · 防守",
            "action_label": "空仓观望",
            "target_symbol": "CASH",
            "latest_price": 0.0,
            "suggested_amount": 0.0,
            "suggested_shares": 0.0,
            "stop_loss_price": None,
            "plain_reason": "暂无足够历史行情数据，明日模拟参考先保持空仓观望。",
            "disclaimer": _ACTION_PLAN_DISCLAIMER,
        }

    as_of_date = str(bars[-1]["date"])
    latest_price = round(float(bars[-1]["close"]), 4)
    fast_window = max(1, int(params.get("fast_window", 20)))
    slow_window = max(fast_window, int(params.get("slow_window", 60)))
    buffer_pct = float(params.get("buffer_pct", 0.01))
    allow_inverse = bool(params.get("allow_inverse", False))

    prev_pos = int(equity_curve[-1].get("position", 0)) if equity_curve else 0
    if len(bars) >= slow_window:
        fast_ma = sum(float(b["close"]) for b in bars[-fast_window:]) / fast_window
        slow_ma = sum(float(b["close"]) for b in bars[-slow_window:]) / slow_window
        if fast_ma > slow_ma * (1.0 + buffer_pct):
            next_pos = 1
        elif fast_ma < slow_ma * (1.0 - buffer_pct):
            next_pos = -1 if allow_inverse else 0
        else:
            next_pos = prev_pos
    else:
        fast_ma = latest_price
        slow_ma = latest_price
        next_pos = 0

    if next_pos == 1:
        trend_label = "上升趋势 · 偏多"
    elif next_pos == -1:
        trend_label = "下跌趋势 · 反向防守"
    else:
        trend_label = "下跌或震荡 · 防守"

    if risk_halted:
        return {
            "as_of_date": as_of_date,
            "trend_label": trend_label,
            "action_label": "空仓观望",
            "target_symbol": "CASH",
            "latest_price": latest_price,
            "suggested_amount": 0.0,
            "suggested_shares": 0.0,
            "stop_loss_price": None,
            "plain_reason": (
                f"截至 {as_of_date} 收盘，硬风控门禁已触发暂停开仓，明日模拟参考保持现金空仓，等待风险解除后再行动。"
            ),
            "disclaimer": _ACTION_PLAN_DISCLAIMER,
        }

    if next_pos == 1:
        suggested_amount = round(cap * allowed_pct, 2)
        suggested_shares = round(suggested_amount / latest_price, 2) if latest_price > 0.0 else 0.0
        stop_loss_price = round(latest_price * (1.0 - sl_pct), 2) if sl_pct > 0.0 else None
        return {
            "as_of_date": as_of_date,
            "trend_label": trend_label,
            "action_label": "做多持有",
            "target_symbol": sym_upper,
            "latest_price": latest_price,
            "suggested_amount": suggested_amount,
            "suggested_shares": suggested_shares,
            "stop_loss_price": stop_loss_price,
            "plain_reason": (
                f"截至 {as_of_date} 收盘，{sym_upper} 近 {fast_window} 日均价（{fast_ma:.2f}）高于"
                f"近 {slow_window} 日均价（{slow_ma:.2f}），说明中期处于上升通道。"
                f"明日开盘模拟参考继续持有/轻仓做多，并严守止损线。"
            ),
            "disclaimer": _ACTION_PLAN_DISCLAIMER,
        }

    if next_pos == -1:
        suggested_amount = round(cap * allowed_pct, 2)
        suggested_shares = round(suggested_amount / latest_price, 2) if latest_price > 0.0 else 0.0
        return {
            "as_of_date": as_of_date,
            "trend_label": trend_label,
            "action_label": "1倍反向模拟做空",
            "target_symbol": sym_upper,
            "latest_price": latest_price,
            "suggested_amount": suggested_amount,
            "suggested_shares": suggested_shares,
            "stop_loss_price": None,
            "plain_reason": (
                f"截至 {as_of_date} 收盘，{sym_upper} 近 {fast_window} 日均价（{fast_ma:.2f}）明显低于"
                f"近 {slow_window} 日均价（{slow_ma:.2f}），下跌趋势确立。因已开启反向模式，明日模拟参考 1 倍反向防守。"
            ),
            "disclaimer": _ACTION_PLAN_DISCLAIMER,
        }

    return {
        "as_of_date": as_of_date,
        "trend_label": trend_label,
        "action_label": "空仓观望",
        "target_symbol": "CASH",
        "latest_price": latest_price,
        "suggested_amount": 0.0,
        "suggested_shares": 0.0,
        "stop_loss_price": None,
        "plain_reason": (
            f"截至 {as_of_date} 收盘，{sym_upper} 近 {fast_window} 日均价（{fast_ma:.2f}）尚未站稳"
            f"近 {slow_window} 日均价（{slow_ma:.2f}）上方，当前偏弱或震荡。明日模拟参考保留现金观望，不盲目抄底。"
        ),
        "disclaimer": _ACTION_PLAN_DISCLAIMER,
    }
