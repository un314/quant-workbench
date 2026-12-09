"""Local-only HTTP dashboard and JSON API server (100% Python stdlib)."""

from __future__ import annotations

import json
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .advisor import SECTOR_PRESETS, _build_macro_snapshot, auto_recommend_for_sector
from .audit import correlation_matrix, walk_forward_audit
from .backtest import (
    build_today_action_plan,
    run_dual_momentum_backtest,
    run_trend_ma_backtest,
)
from .data import fetch_realtime_quotes, load_bars, load_macro_context, load_universe
from .factors import evaluate_comprehensive_impact
from .notify import send_feishu_quant_report
from .paper import PaperLedger
from .risk import RiskConfig, evaluate_risk_gate
from .sandbox import simulate_capital_game

DEFAULT_SYMBOLS = ("QQQ", "SPY", "GLD", "TLT")


def _safe_float(raw: str | None, default: float, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric parameter: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite numeric parameter: {raw!r}")
    if min_val is not None and val < min_val:
        val = min_val
    if max_val is not None and val > max_val:
        val = max_val
    return val


def _safe_int(raw: str | None, default: int, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer parameter: {raw!r}") from exc
    if min_val is not None and val < min_val:
        val = min_val
    if max_val is not None and val > max_val:
        val = max_val
    return val


def _safe_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_symbols(raw: str | None, fallback_symbol: str) -> list[str]:
    if not raw:
        items = list(DEFAULT_SYMBOLS)
    else:
        items = [s.strip().upper() for s in raw.split(",") if s.strip()]
    if not items:
        items = list(DEFAULT_SYMBOLS)
    if fallback_symbol and fallback_symbol not in items:
        items.insert(0, fallback_symbol)
    # Preserve order while deduplicating
    seen: set[str] = set()
    unique: list[str] = []
    for sym in items:
        if sym not in seen:
            seen.add(sym)
            unique.append(sym)
    return unique[:12]


def _parse_events(raw: str | None) -> list[str]:
    if not raw:
        return []
    seen: set[str] = set()
    events: list[str] = []
    for item in raw.split(","):
        ev = item.strip().lower()
        if ev and ev not in seen:
            seen.add(ev)
            events.append(ev)
    return events[:10]


def _pick(mapping: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _compute_benchmark_max_drawdown(equity_curve: list[dict[str, Any]]) -> float | None:
    vals = [float(p["benchmark"]) for p in equity_curve if p.get("benchmark") is not None]
    if not vals:
        return None
    peak = vals[0]
    max_dd = 0.0
    for val in vals:
        if val > peak:
            peak = val
        if peak > 0:
            dd = (peak - val) / peak
            if dd > max_dd:
                max_dd = dd
    return round(max_dd, 6)


def _normalize_metrics(bt: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    raw_metrics = bt.get("metrics") if isinstance(bt.get("metrics"), dict) else bt
    audit_ab = audit.get("alpha_beta") if isinstance(audit.get("alpha_beta"), dict) else {}
    audit_kelly = audit.get("kelly") if isinstance(audit.get("kelly"), dict) else {}
    trades = bt.get("trades") if isinstance(bt.get("trades"), list) else []
    equity_curve = bt.get("equity_curve") if isinstance(bt.get("equity_curve"), list) else []

    total_fees = _pick(raw_metrics, "total_fees", "total_commission", "fees_paid")
    if total_fees is None:
        total_fees = sum(float(t.get("fee", t.get("commission", 0.0)) or 0.0) for t in trades)

    bench_dd = _pick(raw_metrics, "benchmark_max_drawdown", "buy_and_hold_max_drawdown")
    if bench_dd is None:
        bench_dd = _compute_benchmark_max_drawdown(equity_curve)

    return {
        "total_return": _pick(raw_metrics, "total_return", "strategy_return", default=0.0),
        "benchmark_return": _pick(raw_metrics, "benchmark_return", "buy_and_hold_return", default=0.0),
        "cagr": _pick(raw_metrics, "cagr", "annualized_return", default=0.0),
        "max_drawdown": _pick(raw_metrics, "max_drawdown", "max_drawdown_pct", default=0.0),
        "benchmark_max_drawdown": bench_dd,
        "sharpe_ratio": _pick(raw_metrics, "sharpe_ratio", "sharpe", default=0.0),
        "win_rate": _pick(raw_metrics, "win_rate", default=0.0),
        "trade_count": _pick(raw_metrics, "trade_count", "num_trades", default=len(trades)),
        "total_fees": round(float(total_fees), 4),
        "alpha": _pick(raw_metrics, "alpha", default=_pick(audit_ab, "alpha", "alpha_annual", "annualized_alpha")),
        "beta": _pick(raw_metrics, "beta", default=_pick(audit_ab, "beta")),
        "quarter_kelly": _pick(
            raw_metrics,
            "quarter_kelly",
            "quarter_kelly_pct",
            default=_pick(audit_kelly, "quarter_kelly", "quarter_kelly_pct", default=0.0),
        ),
    }


def _normalize_split_metrics(section: Any) -> dict[str, Any]:
    if not isinstance(section, dict):
        return {}
    src = section.get("metrics") if isinstance(section.get("metrics"), dict) else section
    return {
        "total_return": _pick(src, "total_return", "strategy_return", default=0.0),
        "cagr": _pick(src, "cagr", "annualized_return", default=0.0),
        "max_drawdown": _pick(src, "max_drawdown", "max_drawdown_pct", default=0.0),
        "sharpe_ratio": _pick(src, "sharpe_ratio", "sharpe", default=0.0),
        "win_rate": _pick(src, "win_rate", default=0.0),
        "trade_count": _pick(src, "trade_count", "num_trades", default=0),
    }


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


def _resolve_web_dir(base_dir: Path) -> Path:
    candidate = base_dir / "web"
    if (candidate / "index.html").is_file():
        return candidate.resolve()
    pkg_web = Path(__file__).resolve().parents[2] / "web"
    if (pkg_web / "index.html").is_file():
        return pkg_web.resolve()
    return candidate.resolve()


def _consecutive_losses_from_trades(trades: list[dict[str, Any]]) -> int:
    streak = 0
    for trade in reversed(trades):
        pnl = trade.get("pnl")
        if pnl is None:
            continue
        if float(pnl) < 0:
            streak += 1
        else:
            break
    return streak


class QuantWorkbenchHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying workbench runtime configuration."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        request_handler_class: type[BaseHTTPRequestHandler],
        *,
        db_path: str,
        base_dir: str,
        web_dir: Path,
        risk_config: RiskConfig,
    ) -> None:
        self.db_path = db_path
        self.base_dir = base_dir
        self.web_dir = web_dir
        self.risk_config = risk_config
        super().__init__(server_address, request_handler_class)


class QuantRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the single-file dashboard and JSON APIs."""

    server: QuantWorkbenchHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress noisy stderr logging during tests while keeping server clean.
        return

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _serve_static(self, rel_path: str) -> None:
        web_root = self.server.web_dir.resolve()
        cleaned = rel_path.lstrip("/") or "index.html"
        target = (web_root / cleaned).resolve()
        if not target.is_relative_to(web_root):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden path"})
            return
        if not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
            return

        suffix = target.suffix.lower()
        content_types = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".svg": "image/svg+xml",
        }
        ctype = content_types.get(suffix, "application/octet-stream")
        self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes())

    def _handle_health(self) -> None:
        self._send_json(HTTPStatus.OK, {"ok": True, "mode": "paper-only"})

    def _handle_risk(self) -> None:
        ledger = PaperLedger(db_path=self.server.db_path)
        status = ledger.status()
        equity = float(_pick(status, "equity", "total_equity", "cash", default=1000.0))
        peak = float(_pick(status, "peak_equity", "initial_capital", default=max(equity, 1000.0)))
        if peak < equity:
            peak = equity
        losses = int(_pick(status, "consecutive_losses", default=0))
        verdict = evaluate_risk_gate(
            self.server.risk_config,
            equity=equity,
            peak_equity=peak,
            proposed_position_pct=self.server.risk_config.max_position_pct,
            consecutive_losses=losses,
            base_dir=self.server.base_dir,
        )
        self._send_json(HTTPStatus.OK, _normalize_risk(verdict, self.server.risk_config))

    def _handle_paper(self) -> None:
        ledger = PaperLedger(db_path=self.server.db_path)
        status = ledger.status()
        orders = ledger.history(limit=50)
        self._send_json(
            HTTPStatus.OK,
            {
                "mode": "paper-only",
                "status": status,
                "orders": orders,
            },
        )

    def _handle_backtest(self, query: dict[str, list[str]]) -> None:
        def qget(name: str, default: str | None = None) -> str | None:
            vals = query.get(name)
            return vals[0] if vals else default

        strategy = (qget("strategy", "trend_ma") or "trend_ma").strip().lower()
        if strategy not in {"trend_ma", "dual_momentum"}:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unsupported strategy: {strategy}"})
            return

        symbol = (qget("symbol", "QQQ") or "QQQ").strip().upper()
        symbols = _parse_symbols(qget("symbols"), symbol)
        source = (qget("source", "demo") or "demo").strip().lower()
        if source not in {"demo", "auto", "yahoo", "cache"}:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unsupported source: {source}"})
            return

        capital = _safe_float(qget("capital"), 1000.0, min_val=10.0, max_val=1e9)
        min_fee = _safe_float(qget("min_fee"), 0.0, min_val=0.0, max_val=1000.0)
        stop_loss = _safe_float(qget("stop_loss"), 0.06, min_val=0.0, max_val=0.5)
        allow_inverse = _safe_bool(qget("inverse"), False)
        fast_window = _safe_int(qget("fast"), 20, min_val=2, max_val=200)
        slow_window = _safe_int(qget("slow"), 60, min_val=3, max_val=400)
        if fast_window >= slow_window:
            slow_window = fast_window + 5
        include_realtime = _safe_bool(qget("realtime"), False)
        external_events = _parse_events(qget("events"))
        use_rt = include_realtime and source not in {"demo", "cache"}
        rt_source = "demo" if source == "demo" else ("cache" if (source == "cache" or not include_realtime) else "auto")

        universe_payloads = load_universe(
            symbols,
            source=source,
            cache_db=self.server.db_path,
            include_realtime=use_rt,
        )
        macro_bars = load_macro_context(
            source=source,
            cache_db=self.server.db_path,
            include_realtime=use_rt,
        )
        macro_snapshot = _build_macro_snapshot(macro_bars)
        universe_bars: dict[str, list[dict[str, Any]]] = {
            sym: payload.get("bars", []) for sym, payload in universe_payloads.items()
        }

        primary_payload = universe_payloads.get(symbol)
        if primary_payload is None:
            primary_payload = load_bars(
                symbol,
                source=source,
                cache_db=self.server.db_path,
                include_realtime=use_rt,
            )
            universe_bars[symbol] = primary_payload.get("bars", [])

        realtime_quotes = fetch_realtime_quotes(
            symbols,
            cache_db=self.server.db_path,
            source=rt_source,
        )

        primary_bars = primary_payload.get("bars", [])
        anomalies = primary_payload.get("anomalies", [])
        resolved_source = primary_payload.get("source", source)

        if strategy == "trend_ma":
            bt = run_trend_ma_backtest(
                primary_bars,
                fast_window=fast_window,
                slow_window=slow_window,
                initial_capital=capital,
                min_commission=min_fee,
                allow_inverse=allow_inverse,
                stop_loss_pct=stop_loss,
                symbol=symbol,
            )
            audit_raw = walk_forward_audit(
                primary_bars,
                strategy="trend_ma",
                train_ratio=0.7,
                fast_window=fast_window,
                slow_window=slow_window,
                initial_capital=capital,
                min_commission=min_fee,
                allow_inverse=allow_inverse,
                stop_loss_pct=stop_loss,
                symbol=symbol,
            )
        else:
            defensive_sym = "TLT" if "TLT" in universe_bars else symbols[-1]
            bt = run_dual_momentum_backtest(
                universe_bars,
                defensive_symbol=defensive_sym,
                initial_capital=capital,
                min_commission=min_fee,
                stop_loss_pct=stop_loss,
            )
            audit_raw = walk_forward_audit(
                universe_bars,
                strategy="dual_momentum",
                train_ratio=0.7,
                defensive_symbol=defensive_sym,
                initial_capital=capital,
                min_commission=min_fee,
                stop_loss_pct=stop_loss,
            )

        corr = correlation_matrix(universe_bars)

        equity_curve = bt.get("equity_curve", [])
        raw_trades = bt.get("trades", [])
        trades = [
            {**t, "symbol": symbol} if t.get("symbol") == "ASSET" else t
            for t in raw_trades
        ]
        end_equity = float(equity_curve[-1]["equity"]) if equity_curve else capital
        peak_equity = max((float(p["equity"]) for p in equity_curve), default=capital)
        metrics = _normalize_metrics(bt, audit_raw)
        proposed_pos = float(metrics.get("quarter_kelly") or self.server.risk_config.max_position_pct)
        losses = _consecutive_losses_from_trades(trades)

        risk_raw = evaluate_risk_gate(
            self.server.risk_config,
            equity=end_equity,
            peak_equity=peak_equity,
            proposed_position_pct=proposed_pos,
            consecutive_losses=losses,
            base_dir=self.server.base_dir,
        )

        audit_normalized = {
            **audit_raw,
            "train": _normalize_split_metrics(audit_raw.get("train")),
            "test": _normalize_split_metrics(audit_raw.get("test")),
        }

        normalized_risk = _normalize_risk(risk_raw, self.server.risk_config)
        action_plan = build_today_action_plan(
            bt,
            primary_bars if strategy == "trend_ma" else universe_bars,
            capital=capital,
            stop_loss_pct=stop_loss,
            risk_gate=normalized_risk,
            strategy=strategy,
            target_symbol=symbol,
        )
        inferred_sector = "cn_etf" if symbol.endswith((".SS", ".SZ")) else "us_core"
        impact_model = evaluate_comprehensive_impact(
            primary_bars,
            universe_bars=universe_bars,
            realtime_quote=realtime_quotes.get(symbol),
            macro_bars=macro_bars,
            external_events=external_events,
            sector_id=inferred_sector,
        )
        capital_sandbox = simulate_capital_game(
            primary_bars,
            impact_model,
            sector_id=inferred_sector,
            realtime_quote=realtime_quotes.get(symbol),
            universe_bars=universe_bars,
        )

        payload = {
            "strategy": strategy,
            "symbol": symbol,
            "symbols": symbols,
            "source": resolved_source,
            "params": {
                "capital": capital,
                "min_fee": min_fee,
                "stop_loss": stop_loss,
                "inverse": allow_inverse,
                "fast": fast_window,
                "slow": slow_window,
                "realtime": include_realtime,
                "external_events": external_events,
            },
            "bars": primary_bars,
            "anomalies": anomalies,
            "equity_curve": equity_curve,
            "trades": trades,
            "metrics": metrics,
            "audit": audit_normalized,
            "correlation": corr,
            "risk": normalized_risk,
            "action_plan": action_plan,
            "impact_model": impact_model,
            "capital_sandbox": capital_sandbox,
            "macro_snapshot": macro_snapshot,
            "realtime_quotes": realtime_quotes,
        }
        self._send_json(HTTPStatus.OK, payload)

    def _handle_realtime(self, query: dict[str, list[str]]) -> None:
        def qget(name: str, default: str | None = None) -> str | None:
            vals = query.get(name)
            return vals[0] if vals else default

        sector_raw = (qget("sector", "") or "").strip().lower()
        sector: str | None = sector_raw or None
        if sector is not None and sector not in SECTOR_PRESETS:
            valid = ", ".join(SECTOR_PRESETS.keys())
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"Unknown sector: {sector}. Valid sectors: {valid}"},
            )
            return

        source = (qget("source", "auto") or "auto").strip().lower()
        if source not in {"demo", "auto", "yahoo", "cache", "live"}:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unsupported source: {source}"})
            return

        raw_symbols = qget("symbols")
        if raw_symbols:
            symbols = _parse_symbols(raw_symbols, "")
        elif sector is not None:
            symbols = list(SECTOR_PRESETS[sector]["symbols"])
        else:
            symbols = list(DEFAULT_SYMBOLS)

        quotes = fetch_realtime_quotes(
            symbols,
            cache_db=self.server.db_path,
            source=source,
        )
        self._send_json(
            HTTPStatus.OK,
            {
                "quotes": quotes,
                "sector": sector,
                "source": source,
            },
        )

    def _handle_auto_sector(self, query: dict[str, list[str]]) -> None:
        def qget(name: str, default: str | None = None) -> str | None:
            vals = query.get(name)
            return vals[0] if vals else default

        sector = (qget("sector", "us_core") or "us_core").strip().lower()
        if sector not in SECTOR_PRESETS:
            valid = ", ".join(SECTOR_PRESETS.keys())
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"Unknown sector: {sector}. Valid sectors: {valid}"},
            )
            return

        source = (qget("source", "auto") or "auto").strip().lower()
        if source not in {"demo", "auto", "yahoo", "cache"}:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unsupported source: {source}"})
            return

        capital = _safe_float(qget("capital"), 1000.0, min_val=10.0, max_val=1e9)
        min_fee = _safe_float(qget("min_fee"), 0.0, min_val=0.0, max_val=1000.0)
        include_realtime = _safe_bool(qget("realtime"), default=(source not in {"demo", "cache"}))
        external_events = _parse_events(qget("events"))

        payload = auto_recommend_for_sector(
            sector_id=sector,
            capital=capital,
            min_commission=min_fee,
            source=source,
            cache_db=self.server.db_path,
            base_dir=self.server.base_dir,
            include_realtime=include_realtime,
            external_events=external_events,
        )
        self._send_json(HTTPStatus.OK, payload)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        try:
            if path in {"/", "/index.html"}:
                self._serve_static("index.html")
            elif path == "/api/health":
                self._handle_health()
            elif path == "/api/realtime":
                self._handle_realtime(query)
            elif path == "/api/auto-sector":
                self._handle_auto_sector(query)
            elif path == "/api/backtest":
                self._handle_backtest(query)
            elif path == "/api/risk":
                self._handle_risk()
            elif path == "/api/paper":
                self._handle_paper()
            elif not path.startswith("/api/"):
                self._serve_static(path)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown API route: {path}"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or raw_len.strip() == "":
            return {}
        try:
            content_len = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if content_len < 0:
            raise ValueError("Negative Content-Length header")
        if content_len > 1_048_576:
            raise ValueError("Request body exceeds 1MB limit")
        if content_len == 0:
            return {}
        raw_bytes = self.rfile.read(content_len)
        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Request body must be valid UTF-8 JSON") from exc
        if not isinstance(decoded, dict):
            raise ValueError("Request JSON body must be an object")
        return decoded

    @staticmethod
    def _parse_json_float(val: Any, name: str) -> float:
        if val is None or isinstance(val, bool):
            raise ValueError(f"{name} must be a valid number")
        try:
            num = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a valid number") from exc
        if not math.isfinite(num):
            raise ValueError(f"{name} must be finite")
        return num

    def _handle_paper_order(self) -> None:
        body = self._read_json_body()
        raw_symbol = body.get("symbol")
        if not isinstance(raw_symbol, str) or not raw_symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        raw_side = body.get("side")
        if not isinstance(raw_side, str) or raw_side.strip().upper() not in {"BUY", "SELL"}:
            raise ValueError("side must be 'BUY' or 'SELL'")

        price = self._parse_json_float(body.get("price"), "price")
        shares = self._parse_json_float(body.get("shares"), "shares")
        if price <= 0.0 or shares <= 0.0:
            raise ValueError("price and shares must be positive")

        raw_fee = body.get("fee", 0.0)
        fee = 0.0 if raw_fee is None else self._parse_json_float(raw_fee, "fee")
        if fee < 0.0:
            raise ValueError("fee must be non-negative")

        note = str(body.get("note") or "")
        ledger = PaperLedger(db_path=self.server.db_path)
        order = ledger.record_order(
            symbol=raw_symbol.strip().upper(),
            side=raw_side.strip().upper(),
            price=price,
            shares=shares,
            fee=fee,
            note=note,
        )
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "mode": "paper-only",
                "order": order,
                "status": ledger.status(),
                "history": ledger.history(limit=50),
            },
        )

    def _handle_notify_feishu(self) -> None:
        body = self._read_json_body()
        sector = str(body.get("sector") or "us_core").strip().lower()
        if sector not in SECTOR_PRESETS:
            valid = ", ".join(SECTOR_PRESETS.keys())
            raise ValueError(f"Unknown sector: {sector}. Valid sectors: {valid}")

        source = str(body.get("source") or "auto").strip().lower()
        if source not in {"demo", "auto", "yahoo", "cache"}:
            raise ValueError(f"Unsupported source: {source}")

        raw_cap = body.get("capital")
        capital = (
            1000.0
            if raw_cap is None
            else max(10.0, min(1e9, self._parse_json_float(raw_cap, "capital")))
        )
        raw_fee = body.get("min_fee")
        min_fee = (
            0.0
            if raw_fee is None
            else max(0.0, min(1000.0, self._parse_json_float(raw_fee, "min_fee")))
        )

        raw_events = body.get("events")
        if isinstance(raw_events, list):
            events = [str(e).strip().lower() for e in raw_events if str(e).strip()][:10]
        elif isinstance(raw_events, str):
            events = _parse_events(raw_events)
        elif raw_events is None:
            events = []
        else:
            raise ValueError("events must be a list of strings or comma-separated string")

        raw_dry = body.get("dry_run", False)
        if isinstance(raw_dry, str):
            dry_run = _safe_bool(raw_dry, False)
        else:
            dry_run = bool(raw_dry)

        include_realtime = source not in {"demo", "cache"}
        rec = auto_recommend_for_sector(
            sector_id=sector,
            capital=capital,
            min_commission=min_fee,
            source=source,
            cache_db=self.server.db_path,
            base_dir=self.server.base_dir,
            include_realtime=include_realtime,
            external_events=events,
        )
        res = send_feishu_quant_report(rec, dry_run=dry_run)
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": bool(res.get("ok", False)),
                "sent": bool(res.get("sent", False)),
                "dry_run": bool(res.get("dry_run", dry_run)),
                "message": str(res.get("message", "")),
                "sector_id": sector,
                "card": res.get("card"),
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            if path == "/api/paper/order":
                self._handle_paper_order()
            elif path == "/api/notify/feishu":
                self._handle_notify_feishu()
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown API route: {path}"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: str = "data/quant.db",
    base_dir: str = ".",
) -> QuantWorkbenchHTTPServer:
    """Create and configure the local-only Quant Workbench HTTP server."""
    base = Path(base_dir).resolve()
    web_dir = _resolve_web_dir(base)
    resolved_db = str((base / db_path).resolve()) if not Path(db_path).is_absolute() else db_path
    return QuantWorkbenchHTTPServer(
        (host, int(port)),
        QuantRequestHandler,
        db_path=resolved_db,
        base_dir=str(base),
        web_dir=web_dir,
        risk_config=RiskConfig(),
    )


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: str = "data/quant.db",
    base_dir: str = ".",
) -> None:
    """Run the local-only Quant Workbench HTTP server until interrupted."""
    server = create_server(host=host, port=port, db_path=db_path, base_dir=base_dir)
    actual_host, actual_port = server.server_address[:2]
    print(f"Quant Workbench running at http://{actual_host}:{actual_port} (paper-only)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    run_server()
