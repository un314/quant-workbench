"""Market data ingestion, SQLite WAL caching, offline demo generator, and anomaly checks."""

from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

Bar = dict[str, Any]

DEFAULT_UNIVERSE: list[str] = ["QQQ", "SPY", "GLD", "TLT"]
EXTENDED_UNIVERSE: list[str] = [
    "QQQ",
    "SPY",
    "GLD",
    "TLT",
    "SH",
    "513100.SS",
    "518880.SS",
    "511010.SS",
]
MACRO_BAROMETER_SYMBOLS: list[str] = [
    "^VIX",
    "TLT",
    "GLD",
    "UUP",
    "SMH",
    "XLE",
    "SPY",
    "QQQ",
]

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

# Deterministic demo profiles: (start_price, annual_drift, daily_vol, eq_beta, rates_beta, base_vol_shares)
_DEMO_PROFILES: dict[str, tuple[float, float, float, float, float, float]] = {
    "QQQ": (310.0, 0.14, 0.0145, 0.88, -0.10, 42_000_000.0),
    "SPY": (410.0, 0.10, 0.0105, 0.92, -0.05, 68_000_000.0),
    "GLD": (180.0, 0.07, 0.0090, 0.05, 0.25, 8_500_000.0),
    "TLT": (105.0, 0.02, 0.0095, -0.32, 0.85, 22_000_000.0),
    "SH": (15.0, -0.08, 0.0105, -0.92, 0.05, 18_000_000.0),
    "513100.SS": (1.15, 0.13, 0.0140, 0.85, -0.08, 95_000_000.0),
    "518880.SS": (4.60, 0.07, 0.0088, 0.06, 0.22, 35_000_000.0),
    "511010.SS": (125.0, 0.03, 0.0040, -0.20, 0.80, 12_000_000.0),
    "^VIX": (18.5, 0.00, 0.0520, -0.78, 0.10, 0.0),
    "UUP": (28.0, 0.015, 0.0048, -0.25, -0.45, 2_200_000.0),
    "SMH": (210.0, 0.18, 0.0195, 0.85, -0.12, 9_500_000.0),
    "XLE": (88.0, 0.06, 0.0145, 0.52, -0.15, 16_000_000.0),
}


def _seed_from_label(label: str) -> int:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _connect_cache(cache_db: str) -> sqlite3.Connection:
    if cache_db != ":memory:":
        Path(cache_db).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(cache_db)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS market_bars (
            symbol TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (symbol, date)
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_market_bars_symbol_date "
        "ON market_bars(symbol, date);"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS realtime_quotes (
            symbol TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            price REAL NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            prev_close REAL NOT NULL,
            change_pct REAL NOT NULL,
            volume REAL NOT NULL,
            timestamp TEXT NOT NULL,
            source TEXT NOT NULL,
            fetched_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    return conn


def _save_bars_to_cache(cache_db: str, symbol: str, bars: list[Bar]) -> None:
    if not bars:
        return
    now_iso = datetime.now(timezone.utc).isoformat()
    conn = _connect_cache(cache_db)
    try:
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_bars
            (symbol, date, open, high, low, close, volume, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    symbol,
                    str(b["date"]),
                    float(b["open"]),
                    float(b["high"]),
                    float(b["low"]),
                    float(b["close"]),
                    float(b["volume"]),
                    now_iso,
                )
                for b in bars
            ],
        )
        conn.commit()
    finally:
        conn.close()


def _load_bars_from_cache(cache_db: str, symbol: str) -> list[Bar]:
    if cache_db != ":memory:" and not Path(cache_db).exists():
        return []
    conn = _connect_cache(cache_db)
    try:
        rows = conn.execute(
            """
            SELECT date, open, high, low, close, volume
            FROM market_bars
            WHERE symbol = ?
            ORDER BY date ASC
            """,
            (symbol,),
        ).fetchall()
        return [
            {
                "date": str(r[0]),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[5]),
            }
            for r in rows
        ]
    finally:
        conn.close()


def _save_realtime_quote(cache_db: str, quote: dict[str, Any]) -> None:
    if not quote or not quote.get("symbol"):
        return
    now_iso = datetime.now(timezone.utc).isoformat()
    conn = _connect_cache(cache_db)
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO realtime_quotes
            (symbol, name, price, open, high, low, prev_close, change_pct, volume, timestamp, source, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(quote["symbol"]).upper(),
                str(quote.get("name", quote["symbol"])),
                float(quote["price"]),
                float(quote.get("open", quote["price"])),
                float(quote.get("high", quote["price"])),
                float(quote.get("low", quote["price"])),
                float(quote.get("prev_close", quote["price"])),
                float(quote.get("change_pct", 0.0)),
                float(quote.get("volume", 0.0)),
                str(quote.get("timestamp", now_iso)),
                str(quote.get("source", "cache")),
                now_iso,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _load_realtime_quote(cache_db: str, symbol: str) -> dict[str, Any] | None:
    if cache_db != ":memory:" and not Path(cache_db).exists():
        return None
    sym = symbol.strip().upper()
    conn = _connect_cache(cache_db)
    try:
        row = conn.execute(
            """
            SELECT symbol, name, price, open, high, low, prev_close, change_pct,
                   volume, timestamp, source, fetched_at
            FROM realtime_quotes
            WHERE symbol = ?
            """,
            (sym,),
        ).fetchone()
        if row is None:
            return None
        return {
            "symbol": str(row[0]),
            "name": str(row[1]),
            "price": float(row[2]),
            "open": float(row[3]),
            "high": float(row[4]),
            "low": float(row[5]),
            "prev_close": float(row[6]),
            "change_pct": float(row[7]),
            "volume": float(row[8]),
            "timestamp": str(row[9]),
            "source": str(row[10]),
            "fetched_at": str(row[11]),
            "is_realtime": False,
        }
    finally:
        conn.close()


def _normalize_quote_dict(
    *,
    symbol: str,
    name: str,
    price: float,
    open_p: float,
    high_p: float,
    low_p: float,
    prev_close: float,
    volume: float,
    timestamp: str,
    source: str,
    is_realtime: bool,
) -> dict[str, Any] | None:
    if not math.isfinite(price) or price <= 0.0:
        return None
    o = open_p if (math.isfinite(open_p) and open_p > 0.0) else price
    pc = prev_close if (math.isfinite(prev_close) and prev_close > 0.0) else price
    h = high_p if (math.isfinite(high_p) and high_p > 0.0) else max(o, price)
    l = low_p if (math.isfinite(low_p) and low_p > 0.0) else min(o, price)
    h = max(h, o, price)
    l = min(l, o, price)
    chg = (price - pc) / pc if pc > 0.0 else 0.0
    vol = max(0.0, volume) if math.isfinite(volume) else 0.0
    return {
        "symbol": symbol,
        "name": name or symbol,
        "price": round(price, 4),
        "open": round(o, 4),
        "high": round(h, 4),
        "low": round(l, 4),
        "prev_close": round(pc, 4),
        "change_pct": round(chg, 6),
        "volume": round(vol, 2),
        "timestamp": timestamp,
        "source": source,
        "is_realtime": is_realtime,
    }


def _decode_bytes_safe(raw: bytes) -> str:
    for enc in ("gbk", "gb18030", "utf-8"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _fetch_tencent_quote(sym: str, timeout: int = 5) -> dict[str, Any] | None:
    is_cn = sym.endswith(".SS") or sym.endswith(".SZ")
    if is_cn:
        code, suffix = sym.split(".", 1)
        qt_code = ("sh" if suffix == "SS" else "sz") + code
    else:
        qt_code = "us" + sym

    url = f"https://qt.gtimg.cn/q={urllib.parse.quote(qt_code, safe='')}"
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = _decode_bytes_safe(resp.read())
        if '="' not in text:
            return None
        body = text.split('="', 1)[1].rsplit('"', 1)[0]
        if not body or "~" not in body:
            return None
        parts = body.split("~")
        if len(parts) < 35:
            return None
        name = parts[1].strip() or sym
        price = float(parts[3])
        prev_close = float(parts[4]) if parts[4] else price
        open_p = float(parts[5]) if parts[5] else price
        raw_vol = float(parts[6]) if parts[6] else 0.0
        vol = raw_vol * 100.0 if is_cn else raw_vol
        high_p = float(parts[33]) if len(parts) > 33 and parts[33] else max(open_p, price)
        low_p = float(parts[34]) if len(parts) > 34 and parts[34] else min(open_p, price)
        raw_ts = parts[30].strip() if len(parts) > 30 else ""
        if len(raw_ts) == 14 and raw_ts.isdigit():
            ts = (
                f"{raw_ts[0:4]}-{raw_ts[4:6]}-{raw_ts[6:8]}"
                f"T{raw_ts[8:10]}:{raw_ts[10:12]}:{raw_ts[12:14]}"
            )
        elif raw_ts:
            ts = raw_ts.replace(" ", "T")
        else:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        return _normalize_quote_dict(
            symbol=sym,
            name=name,
            price=price,
            open_p=open_p,
            high_p=high_p,
            low_p=low_p,
            prev_close=prev_close,
            volume=vol,
            timestamp=ts,
            source="tencent",
            is_realtime=True,
        )
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        ValueError,
        IndexError,
        OSError,
    ):
        return None


def _fetch_eastmoney_quote(sym: str, timeout: int = 5) -> dict[str, Any] | None:
    if not (sym.endswith(".SS") or sym.endswith(".SZ")):
        return None
    code, suffix = sym.split(".", 1)
    secid = f"{1 if suffix == 'SS' else 0}.{code}"
    url = (
        "https://push2.eastmoney.com/api/qt/stock/get"
        f"?secid={urllib.parse.quote(secid, safe='.')}"
        "&fields=f43,f44,f45,f46,f47,f57,f58,f59,f60"
    )
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        data = payload.get("data")
        if not isinstance(data, dict):
            return None
        decimals = int(data.get("f59") or 2)
        scale = float(10 ** max(0, min(6, decimals)))
        raw_price = data.get("f43")
        if raw_price is None or raw_price == "-":
            return None
        price = float(raw_price) / scale
        high_p = float(data.get("f44") or raw_price) / scale
        low_p = float(data.get("f45") or raw_price) / scale
        open_p = float(data.get("f46") or raw_price) / scale
        prev_close = float(data.get("f60") or raw_price) / scale
        vol = float(data.get("f47") or 0.0) * 100.0
        name = str(data.get("f58") or sym)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        return _normalize_quote_dict(
            symbol=sym,
            name=name,
            price=price,
            open_p=open_p,
            high_p=high_p,
            low_p=low_p,
            prev_close=prev_close,
            volume=vol,
            timestamp=ts,
            source="eastmoney",
            is_realtime=True,
        )
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        OSError,
    ):
        return None


def _fetch_yahoo_realtime_quote(sym: str, timeout: int = 5) -> dict[str, Any] | None:
    encoded = urllib.parse.quote(sym, safe="")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?range=1d&interval=1m"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        result_list = payload.get("chart", {}).get("result")
        if not result_list:
            return None
        result = result_list[0]
        meta = result.get("meta") or {}
        quote_list = (result.get("indicators") or {}).get("quote") or []
        q = quote_list[0] if quote_list else {}

        opens = [float(x) for x in (q.get("open") or []) if x is not None and float(x) > 0]
        highs = [float(x) for x in (q.get("high") or []) if x is not None and float(x) > 0]
        lows = [float(x) for x in (q.get("low") or []) if x is not None and float(x) > 0]
        closes = [float(x) for x in (q.get("close") or []) if x is not None and float(x) > 0]
        vols = [float(x) for x in (q.get("volume") or []) if x is not None and float(x) >= 0]

        price = float(meta.get("regularMarketPrice") or (closes[-1] if closes else 0.0))
        if price <= 0.0:
            return None
        prev_close = float(
            meta.get("chartPreviousClose") or meta.get("previousClose") or (opens[0] if opens else price)
        )
        open_p = float(opens[0] if opens else price)
        high_p = float(meta.get("regularMarketDayHigh") or (max(highs) if highs else max(open_p, price)))
        low_p = float(meta.get("regularMarketDayLow") or (min(lows) if lows else min(open_p, price)))
        vol = float(meta.get("regularMarketVolume") or (sum(vols) if vols else 0.0))
        mkt_time = meta.get("regularMarketTime")
        if mkt_time is not None:
            ts = datetime.fromtimestamp(int(mkt_time), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        else:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        name = str(meta.get("shortName") or meta.get("symbol") or sym)
        return _normalize_quote_dict(
            symbol=sym,
            name=name,
            price=price,
            open_p=open_p,
            high_p=high_p,
            low_p=low_p,
            prev_close=prev_close,
            volume=vol,
            timestamp=ts,
            source="yahoo",
            is_realtime=True,
        )
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        OSError,
    ):
        return None


def fetch_realtime_quote(symbol: str, timeout: int = 5) -> dict[str, Any] | None:
    """Fetch a single real-time quote using stdlib urllib with safe fallbacks."""
    sym = symbol.strip().upper()
    if not sym:
        return None
    if sym.startswith("^"):
        return _fetch_yahoo_realtime_quote(sym, timeout=timeout)
    if sym.endswith(".SS") or sym.endswith(".SZ"):
        return (
            _fetch_tencent_quote(sym, timeout=timeout)
            or _fetch_eastmoney_quote(sym, timeout=timeout)
            or _fetch_yahoo_realtime_quote(sym, timeout=timeout)
        )
    return (
        _fetch_yahoo_realtime_quote(sym, timeout=timeout)
        or _fetch_tencent_quote(sym, timeout=timeout)
    )


def _quote_from_bars(symbol: str, bars: list[Bar], *, source: str) -> dict[str, Any] | None:
    if not bars:
        return None
    last = bars[-1]
    prev_close = float(bars[-2]["close"]) if len(bars) >= 2 else float(last["open"])
    return _normalize_quote_dict(
        symbol=symbol,
        name=symbol,
        price=float(last["close"]),
        open_p=float(last["open"]),
        high_p=float(last["high"]),
        low_p=float(last["low"]),
        prev_close=prev_close,
        volume=float(last.get("volume", 0.0)),
        timestamp=f"{last['date']}T15:00:00",
        source=source,
        is_realtime=False,
    )


def fetch_realtime_quotes(
    symbols: list[str],
    timeout: int = 5,
    cache_db: str = "data/quant.db",
    source: str = "auto",
) -> dict[str, dict[str, Any]]:
    """Fetch real-time quotes for multiple symbols with demo/cache/auto modes."""
    mode = (source or "auto").strip().lower()
    out: dict[str, dict[str, Any]] = {}
    now_utc = datetime.now(timezone.utc)

    for raw_sym in symbols:
        sym = raw_sym.strip().upper()
        if not sym or sym in out:
            continue

        if mode == "demo":
            q = _quote_from_bars(sym, generate_demo_bars(sym, days=60), source="demo")
            if q is not None:
                out[sym] = q
            continue

        if mode == "cache":
            cached_q = _load_realtime_quote(cache_db, sym)
            if cached_q is not None:
                cached_q.pop("fetched_at", None)
                cached_q["is_realtime"] = False
                out[sym] = cached_q
                continue
            cached_bars = _load_bars_from_cache(cache_db, sym)
            if cached_bars:
                q = _quote_from_bars(sym, cached_bars, source="cache")
                if q is not None:
                    out[sym] = q
                continue
            q = _quote_from_bars(sym, generate_demo_bars(sym, days=60), source="demo")
            if q is not None:
                out[sym] = q
            continue

        # "auto" / "live" / "yahoo"
        if mode == "auto":
            cached_q = _load_realtime_quote(cache_db, sym)
            if cached_q is not None:
                fetched_at_raw = str(cached_q.pop("fetched_at", ""))
                try:
                    fetched_dt = datetime.fromisoformat(fetched_at_raw)
                    if fetched_dt.tzinfo is None:
                        fetched_dt = fetched_dt.replace(tzinfo=timezone.utc)
                    if (now_utc - fetched_dt).total_seconds() <= 30.0:
                        cached_q["is_realtime"] = True
                        out[sym] = cached_q
                        continue
                except ValueError:
                    pass

        live_q = fetch_realtime_quote(sym, timeout=timeout)
        if live_q is not None:
            _save_realtime_quote(cache_db, live_q)
            out[sym] = live_q
            continue

        cached_q = _load_realtime_quote(cache_db, sym)
        if cached_q is not None:
            cached_q.pop("fetched_at", None)
            cached_q["is_realtime"] = False
            out[sym] = cached_q
            continue

        cached_bars = _load_bars_from_cache(cache_db, sym)
        if cached_bars:
            q = _quote_from_bars(sym, cached_bars, source="cache")
            if q is not None:
                out[sym] = q
            continue

        q = _quote_from_bars(sym, generate_demo_bars(sym, days=60), source="demo")
        if q is not None:
            out[sym] = q

    return out


def merge_realtime_bar(bars: list[Bar], quote: dict[str, Any] | None) -> list[Bar]:
    """Overlay a realtime quote onto a bar series without mutating the input list."""
    copied = [dict(b) for b in bars]
    if not quote:
        return copied

    try:
        price = float(quote.get("price") or 0.0)
    except (TypeError, ValueError):
        return copied
    if not math.isfinite(price) or price <= 0.0:
        return copied

    ts_raw = str(quote.get("timestamp") or "").strip()
    if len(ts_raw) < 10:
        return copied
    quote_date = ts_raw[:10]
    try:
        date.fromisoformat(quote_date)
    except ValueError:
        return copied

    def _pos_float(val: Any, fallback: float) -> float:
        try:
            fval = float(val)
            return fval if math.isfinite(fval) and fval > 0.0 else fallback
        except (TypeError, ValueError):
            return fallback

    q_open = _pos_float(quote.get("open"), price)
    q_high = _pos_float(quote.get("high"), price)
    q_low = _pos_float(quote.get("low"), price)
    try:
        q_vol = max(0.0, float(quote.get("volume") or 0.0))
        if not math.isfinite(q_vol):
            q_vol = 0.0
    except (TypeError, ValueError):
        q_vol = 0.0

    if copied:
        last_date = str(copied[-1].get("date", ""))
        if quote_date < last_date:
            return copied
        if quote_date == last_date:
            last = copied[-1]
            open_p = _pos_float(last.get("open"), q_open)
            high_p = max(_pos_float(last.get("high"), price), q_high, open_p, price)
            low_p = min(_pos_float(last.get("low"), price), q_low, open_p, price)
            vol = max(float(last.get("volume") or 0.0), q_vol)
            copied[-1] = {
                "date": quote_date,
                "open": round(open_p, 4),
                "high": round(high_p, 4),
                "low": round(low_p, 4),
                "close": round(price, 4),
                "volume": round(vol, 2),
            }
            return copied

    high_p = max(q_high, q_open, price)
    low_p = min(q_low, q_open, price)
    copied.append(
        {
            "date": quote_date,
            "open": round(q_open, 4),
            "high": round(high_p, 4),
            "low": round(low_p, 4),
            "close": round(price, 4),
            "volume": round(q_vol, 2),
        }
    )
    return copied


def _is_cache_stale(last_date_str: str, today: date | None = None) -> bool:
    try:
        last_dt = date.fromisoformat(last_date_str[:10])
    except ValueError:
        return True
    ref = today or date.today()
    delta = (ref - last_dt).days
    if delta > 3:
        return True
    if ref.weekday() < 5 and delta > 1:
        return True
    return False


def fetch_yahoo_chart(
    symbol: str,
    years: int = 5,
    timeout: int = 8,
) -> list[Bar] | None:
    """Fetch daily OHLCV bars from Yahoo Finance v8 chart JSON API (stdlib only).

    Returns a sorted list of Bar dicts on success, or None on any network/parse error.
    """
    sym = symbol.strip().upper()
    if not sym:
        return None
    years_clamped = max(1, int(years))
    encoded = urllib.parse.quote(sym, safe="")
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}"
        f"?range={years_clamped}y&interval=1d"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        payload = json.loads(raw)
        result_list = payload.get("chart", {}).get("result")
        if not result_list:
            return None
        result = result_list[0]
        timestamps = result.get("timestamp") or []
        indicators = result.get("indicators", {})
        quote_list = indicators.get("quote") or []
        if not timestamps or not quote_list:
            return None
        quote = quote_list[0]
        opens = quote.get("open") or []
        highs = quote.get("high") or []
        lows = quote.get("low") or []
        closes = quote.get("close") or []
        volumes = quote.get("volume") or []

        adj_list = indicators.get("adjclose") or []
        adjcloses = adj_list[0].get("adjclose") if adj_list else None

        by_date: dict[str, Bar] = {}
        n = min(len(timestamps), len(opens), len(highs), len(lows), len(closes))
        for i in range(n):
            o = opens[i]
            h = highs[i]
            l = lows[i]
            c = closes[i]
            if o is None or h is None or l is None or c is None:
                continue
            o_f, h_f, l_f, c_f = float(o), float(h), float(l), float(c)
            if not (
                math.isfinite(o_f)
                and math.isfinite(h_f)
                and math.isfinite(l_f)
                and math.isfinite(c_f)
            ):
                continue
            if o_f <= 0 or h_f <= 0 or l_f <= 0 or c_f <= 0:
                continue

            # Apply split/dividend adjustment ratio if adjclose is available
            if adjcloses and i < len(adjcloses) and adjcloses[i] is not None:
                adj_c = float(adjcloses[i])
                if math.isfinite(adj_c) and adj_c > 0:
                    ratio = adj_c / c_f
                    o_f *= ratio
                    h_f *= ratio
                    l_f *= ratio
                    c_f = adj_c

            v_raw = volumes[i] if i < len(volumes) else 0.0
            v_f = float(v_raw) if (v_raw is not None and math.isfinite(float(v_raw))) else 0.0
            dt_str = datetime.fromtimestamp(int(timestamps[i]), tz=timezone.utc).strftime(
                "%Y-%m-%d"
            )
            by_date[dt_str] = {
                "date": dt_str,
                "open": round(o_f, 4),
                "high": round(max(h_f, o_f, c_f), 4),
                "low": round(min(l_f, o_f, c_f), 4),
                "close": round(c_f, 4),
                "volume": round(max(0.0, v_f), 2),
            }

        if not by_date:
            return None
        return [by_date[d] for d in sorted(by_date.keys())]
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
        OSError,
    ):
        return None


def _business_dates(days: int, end_date: date = date(2026, 12, 4)) -> list[str]:
    result: list[str] = []
    cur = end_date
    while len(result) < days:
        if cur.weekday() < 5:
            result.append(cur.strftime("%Y-%m-%d"))
        cur -= timedelta(days=1)
    result.reverse()
    return result


def generate_demo_bars(symbol: str, days: int = 750) -> list[Bar]:
    """Generate deterministic offline daily OHLCV bars with realistic cross-asset correlations.

    Shared market & rates factors ensure:
      - QQQ and SPY move together (high positive correlation >= 0.75)
      - SH moves inversely to SPY/QQQ (strong negative correlation)
      - TLT and GLD have low or negative correlation with QQQ/SPY (real diversification)
    """
    sym = symbol.strip().upper()
    n_days = max(10, int(days))
    dates = _business_dates(n_days)

    if sym in _DEMO_PROFILES:
        start_price, ann_drift, daily_vol, eq_beta, rates_beta, base_vol = _DEMO_PROFILES[sym]
    else:
        rng_p = random.Random(_seed_from_label(f"PROFILE::{sym}"))
        start_price = rng_p.uniform(25.0, 250.0)
        ann_drift = rng_p.uniform(0.02, 0.12)
        daily_vol = rng_p.uniform(0.008, 0.018)
        eq_beta = rng_p.uniform(-0.2, 0.85)
        rates_beta = rng_p.uniform(-0.2, 0.4)
        base_vol = rng_p.uniform(2_000_000.0, 30_000_000.0)

    # Shared deterministic macro factors with multi-month trend regimes
    rng_eq = random.Random(_seed_from_label("__MACRO_EQUITY_FACTOR__"))
    rng_rt = random.Random(_seed_from_label("__MACRO_RATES_FACTOR__"))
    rng_id = random.Random(_seed_from_label(f"IDIO::{sym}"))

    eq_z: list[float] = []
    rt_z: list[float] = []
    for i in range(n_days):
        # Smooth multi-quarter regime wave so trend-following has real trends + drawdowns
        regime_eq = 0.18 * math.sin(2.0 * math.pi * i / 260.0) + 0.10 * math.cos(
            2.0 * math.pi * i / 130.0
        )
        regime_rt = -0.12 * math.sin(2.0 * math.pi * i / 260.0 + 0.6)
        eq_z.append(rng_eq.gauss(regime_eq, 1.0))
        rt_z.append(rng_rt.gauss(regime_rt, 1.0))

    idio_weight = math.sqrt(max(0.08, 1.0 - min(0.92, eq_beta * eq_beta + rates_beta * rates_beta)))
    daily_drift = ann_drift / 252.0

    bars: list[Bar] = []
    prev_close = start_price
    is_vix = sym == "^VIX"
    for i in range(n_days):
        z_idio = rng_id.gauss(0.0, 1.0)
        shock = eq_beta * eq_z[i] + rates_beta * rt_z[i] + idio_weight * z_idio
        if is_vix:
            # Mean-reverting Ornstein-Uhlenbeck style log-return around VIX ~ 18.5
            mean_rev = 0.06 * math.log(start_price / max(8.0, prev_close))
            ret = mean_rev + daily_vol * shock
            ret = max(-0.18, min(0.22, ret))
        else:
            ret = daily_drift + daily_vol * shock
            ret = max(-0.18, min(0.18, ret))

        gap = rng_id.gauss(0.0, daily_vol * 0.25)
        open_p = max(0.01, prev_close * (1.0 + gap))
        close_p = max(0.01, prev_close * math.exp(ret))
        if is_vix:
            open_p = max(9.5, min(65.0, open_p))
            close_p = max(9.5, min(65.0, close_p))
        intraday_spread = abs(rng_id.gauss(0.0, daily_vol * 0.55))
        high_p = max(open_p, close_p) * (1.0 + intraday_spread)
        low_p = max(0.01, min(open_p, close_p) * (1.0 - intraday_spread))
        vol = base_vol * (0.7 + 0.8 * abs(shock) + rng_id.uniform(0.0, 0.4))

        bars.append(
            {
                "date": dates[i],
                "open": round(open_p, 4),
                "high": round(high_p, 4),
                "low": round(low_p, 4),
                "close": round(close_p, 4),
                "volume": round(vol, 2),
            }
        )
        prev_close = close_p

    return bars


def detect_anomalies(bars: list[Bar]) -> list[dict[str, Any]]:
    """Detect missing/zero prices, OHLC inconsistencies, and <= -45% single-day drops."""
    anomalies: list[dict[str, Any]] = []
    prev_close: float | None = None

    for bar in bars:
        dt = str(bar.get("date", "UNKNOWN"))
        prices: dict[str, float] = {}
        invalid = False
        for field in ("open", "high", "low", "close"):
            val = bar.get(field)
            if val is None:
                anomalies.append(
                    {
                        "date": dt,
                        "type": "invalid_price",
                        "detail": f"Missing {field} price",
                    }
                )
                invalid = True
                break
            try:
                fval = float(val)
            except (TypeError, ValueError):
                anomalies.append(
                    {
                        "date": dt,
                        "type": "invalid_price",
                        "detail": f"Non-numeric {field} price: {val}",
                    }
                )
                invalid = True
                break
            if not math.isfinite(fval) or fval <= 0.0:
                anomalies.append(
                    {
                        "date": dt,
                        "type": "invalid_price",
                        "detail": f"Non-positive or non-finite {field} price: {fval}",
                    }
                )
                invalid = True
                break
            prices[field] = fval

        if invalid:
            prev_close = None
            continue

        if (
            prices["high"] < prices["low"]
            or prices["high"] < max(prices["open"], prices["close"])
            or prices["low"] > min(prices["open"], prices["close"])
        ):
            anomalies.append(
                {
                    "date": dt,
                    "type": "ohlc_inconsistency",
                    "detail": (
                        f"Inconsistent OHLC: O={prices['open']} H={prices['high']} "
                        f"L={prices['low']} C={prices['close']}"
                    ),
                }
            )

        if prev_close is not None and prev_close > 0.0:
            pct = (prices["close"] - prev_close) / prev_close
            if pct <= -0.45:
                anomalies.append(
                    {
                        "date": dt,
                        "type": "possible_unadjusted_split",
                        "pct_change": round(pct, 4),
                        "detail": (
                            f"Single-day drop {pct * 100:.2f}% <= -45% "
                            "(possible unadjusted split)"
                        ),
                    }
                )

        prev_close = prices["close"]

    return anomalies


def load_bars(
    symbol: str,
    source: str = "auto",
    cache_db: str = "data/quant.db",
    years: int = 5,
    include_realtime: bool = False,
) -> dict[str, Any]:
    """Load daily bars for a symbol.

    source:
      - "demo": deterministic offline generator
      - "cache": SQLite cache only (falls back to demo if empty)
      - "yahoo": live Yahoo Finance -> save to cache -> fallback cache -> demo
      - "auto": cache (refresh if stale) -> Yahoo Finance (saved to cache) -> demo fallback
    """
    sym = symbol.strip().upper()
    mode = source.strip().lower()

    def _maybe_overlay_realtime(bars_list: list[Bar], src_label: str) -> dict[str, Any]:
        out_bars = bars_list
        if include_realtime and mode not in ("demo", "cache"):
            quote = fetch_realtime_quote(sym, timeout=5)
            if quote is not None:
                _save_realtime_quote(cache_db, quote)
                out_bars = merge_realtime_bar(bars_list, quote)
        return {
            "symbol": sym,
            "source": src_label,
            "bars": out_bars,
            "anomalies": detect_anomalies(out_bars),
        }

    if mode == "demo":
        bars = generate_demo_bars(sym, days=750)
        return _maybe_overlay_realtime(bars, "demo")

    if mode == "cache":
        cached = _load_bars_from_cache(cache_db, sym)
        if cached:
            return _maybe_overlay_realtime(cached, "cache")
        bars = generate_demo_bars(sym, days=750)
        return _maybe_overlay_realtime(bars, "demo")

    if mode == "yahoo":
        fetched = fetch_yahoo_chart(sym, years=years)
        if fetched:
            _save_bars_to_cache(cache_db, sym, fetched)
            return _maybe_overlay_realtime(fetched, "yahoo")
        cached = _load_bars_from_cache(cache_db, sym)
        if cached:
            return _maybe_overlay_realtime(cached, "cache")
        bars = generate_demo_bars(sym, days=750)
        return _maybe_overlay_realtime(bars, "demo")

    # Default: "auto" -> cache (refresh if stale) -> Yahoo -> demo
    cached = _load_bars_from_cache(cache_db, sym)
    if cached:
        if _is_cache_stale(str(cached[-1]["date"])):
            fetched = fetch_yahoo_chart(sym, years=years, timeout=5)
            if fetched:
                _save_bars_to_cache(cache_db, sym, fetched)
                return _maybe_overlay_realtime(fetched, "yahoo")
        return _maybe_overlay_realtime(cached, "cache")

    fetched = fetch_yahoo_chart(sym, years=years)
    if fetched:
        _save_bars_to_cache(cache_db, sym, fetched)
        return _maybe_overlay_realtime(fetched, "yahoo")

    bars = generate_demo_bars(sym, days=750)
    return _maybe_overlay_realtime(bars, "demo")


def load_universe(
    symbols: list[str],
    source: str = "auto",
    cache_db: str = "data/quant.db",
    years: int = 5,
    include_realtime: bool = False,
) -> dict[str, dict[str, Any]]:
    """Load multiple symbols and align all bar series to their common date intersection."""
    loaded: dict[str, dict[str, Any]] = {}
    date_sets: list[set[str]] = []

    for raw_sym in symbols:
        sym = raw_sym.strip().upper()
        if not sym or sym in loaded:
            continue
        item = load_bars(
            sym,
            source=source,
            cache_db=cache_db,
            years=years,
            include_realtime=include_realtime,
        )
        loaded[sym] = item
        if item["bars"]:
            date_sets.append({str(b["date"]) for b in item["bars"]})

    if not date_sets:
        return loaded

    common_dates = set.intersection(*date_sets)
    aligned: dict[str, dict[str, Any]] = {}
    for sym, item in loaded.items():
        filtered = [b for b in item["bars"] if str(b["date"]) in common_dates]
        filtered.sort(key=lambda b: str(b["date"]))
        aligned[sym] = {
            "symbol": sym,
            "source": item["source"],
            "bars": filtered,
            "anomalies": detect_anomalies(filtered),
        }
    return aligned


def load_macro_context(
    source: str = "auto",
    cache_db: str = "data/quant.db",
    include_realtime: bool = False,
) -> dict[str, list[Bar]]:
    """Load global macro barometer series gracefully without failing if any single symbol errors."""
    mode = (source or "auto").strip().lower()
    use_rt = bool(include_realtime) and mode not in ("demo", "cache")
    macro_bars: dict[str, list[Bar]] = {}

    for sym in MACRO_BAROMETER_SYMBOLS:
        try:
            loaded = load_bars(
                sym,
                source=mode,
                cache_db=cache_db,
                years=2,
                include_realtime=use_rt,
            )
            bars = loaded.get("bars") or []
            if bars:
                macro_bars[sym] = bars
        except Exception:  # noqa: BLE001
            continue

    return macro_bars


_NEWS_NOISE_KEYWORDS: tuple[str, ...] = (
    "rumor",
    "clickbait",
    "100x",
    "secret trick",
    "you won't believe",
    "shocking",
    "guaranteed profit",
    "meme coin",
    "crypto airdrop",
    "celebrity",
    "gossip",
    "horoscope",
    "sponsored",
    "advertisement",
    "传闻",
    "小道消息",
    "震惊",
    "必看",
    "暴富",
    "稳赚",
    "广告",
)

_NEWS_POS_KEYWORDS: tuple[str, ...] = (
    "beat",
    "beats",
    "surge",
    "surges",
    "rally",
    "rallies",
    "soar",
    "soars",
    "breakthrough",
    "rate cut",
    "dovish",
    "inflow",
    "inflows",
    "upgrade",
    "growth",
    "record high",
    "bullish",
    "strong",
    "gain",
    "gains",
    "rise",
    "rises",
    "jump",
    "rebound",
    "easing",
    "利好",
    "突破",
    "降息",
    "回暖",
    "净流入",
    "上涨",
    "走强",
)

_NEWS_NEG_KEYWORDS: tuple[str, ...] = (
    "drop",
    "drops",
    "fall",
    "falls",
    "plunge",
    "plunges",
    "tariff",
    "tariffs",
    "sanction",
    "hawkish",
    "rate hike",
    "recession",
    "war",
    "miss",
    "misses",
    "downgrade",
    "outflow",
    "outflows",
    "fear",
    "selloff",
    "sell-off",
    "crash",
    "warning",
    "slump",
    "risk",
    "inflation spike",
    "利空",
    "关税",
    "加息",
    "下跌",
    "承压",
    "暴跌",
    "风险",
    "回撤",
)

_NEWS_MACRO_KEYWORDS: tuple[str, ...] = (
    "fed",
    "fomc",
    "cpi",
    "pce",
    "treasury",
    "yield",
    "yields",
    "nasdaq",
    "s&p",
    "semiconductor",
    "chip",
    "nvidia",
    "ai",
    "etf",
    "gold",
    "oil",
    "energy",
    "china",
    "tariff",
    "rate",
    "rates",
    "inflation",
    "vix",
    "market",
    "stocks",
    "bond",
    "bonds",
    "dollar",
    "美联储",
    "利率",
    "纳指",
    "标普",
    "黄金",
    "国债",
    "半导体",
    "跨境",
    "关税",
    "通胀",
)


def _classify_news_headline(title: str, symbols: list[str]) -> tuple[str, str, str]:
    """Deterministically classify a news headline into (sentiment, relevance, impact_note)."""
    title_l = title.lower()

    if any(kw in title_l for kw in _NEWS_NOISE_KEYWORDS):
        return (
            "中性",
            "噪音",
            "疑似市场传闻、标题党或诱导性噪音信息，已被规则引擎隔离过滤，不干扰策略参数。",
        )

    pos_hits = sum(1 for kw in _NEWS_POS_KEYWORDS if kw in title_l)
    neg_hits = sum(1 for kw in _NEWS_NEG_KEYWORDS if kw in title_l)
    if pos_hits > neg_hits:
        sentiment = "正面"
    elif neg_hits > pos_hits:
        sentiment = "负面"
    else:
        sentiment = "中性"

    sym_tokens: list[str] = []
    for s in symbols:
        clean = s.strip().lower()
        if not clean:
            continue
        sym_tokens.append(clean)
        if "." in clean:
            sym_tokens.append(clean.split(".", 1)[0])
        if clean.startswith("^"):
            sym_tokens.append(clean[1:])

    sym_hit = any(tok and tok in title_l for tok in sym_tokens)
    macro_hits = sum(1 for kw in _NEWS_MACRO_KEYWORDS if kw in title_l)

    if sym_hit or macro_hits >= 2:
        relevance = "高"
    elif macro_hits == 1:
        relevance = "中"
    else:
        return (
            sentiment,
            "噪音",
            "未命中观察池标的及核心宏观关键词，属于低相关性外围噪音，已过滤不触发交易。",
        )

    note_map = {
        ("正面", "高"): "与观察池核心标的或宏观利率高度相关且情绪偏正面，可作为顺势方向校验。",
        ("负面", "高"): "与核心标的或宏观风险高度相关且情绪偏负面，触发潜伏预警并维持风控收紧。",
        ("中性", "高"): "直接涉及核心标的或关键宏观事件窗口，多空信息尚中性，纳入事件背景观察。",
        ("正面", "中"): "外围板块情绪偏暖，提供温和顺风参考，但不单独放大参考仓位。",
        ("负面", "中"): "外围存在一定利空扰动，提示防范波动放大，但不直接逆转趋势信号。",
        ("中性", "中"): "一般性市场资讯，与核心资产直接关联有限，暂作中性参考。",
    }
    return sentiment, relevance, note_map[(sentiment, relevance)]


def fetch_market_news_pulse(
    symbols: list[str],
    source: str = "auto",
    timeout: int = 4,
) -> list[dict[str, Any]]:
    """Fetch macro/market news headlines (stdlib urllib + xml.etree) with deterministic demo mode."""
    mode = (source or "auto").strip().lower()
    clean_syms = [str(s).strip().upper() for s in symbols if str(s).strip()]

    if mode in ("demo", "cache"):
        is_cn = any(s.endswith((".SS", ".SZ")) for s in clean_syms)
        is_sector = any(s in {"SMH", "XLE"} for s in clean_syms)
        if is_cn:
            lead_title = "纳指ETF(513100.SS)跨境资金申赎稳健，汇率波动温和可控"
            macro_title = "美联储利率预期趋稳，美债收益率回落支撑成长与黄金ETF表现"
        elif is_sector:
            lead_title = "AI算力需求推动半导体ETF(SMH)景气度上行，能源板块维持温和波动"
            macro_title = "全球贸易关税与通胀预期仍有反复，美债TLT受避险资金阶段性关注"
        else:
            lead_title = "QQQ与SPY维持科技盈利预期支撑，美债TLT及黄金GLD波动保持温和"
            macro_title = "美联储议息窗口临近，市场关注核心通胀与美元流动性节奏"

        return [
            {
                "title": lead_title,
                "source": "demo-macro-wire",
                "published_at": "2026-12-09T08:00:00Z",
                "sentiment": "正面",
                "relevance": "高",
                "impact_note": "与当前观察池核心标的直接相关且基本面偏暖，用于校验趋势动量信号一致性。",
            },
            {
                "title": macro_title,
                "source": "demo-macro-wire",
                "published_at": "2026-12-09T07:30:00Z",
                "sentiment": "负面" if is_sector else "中性",
                "relevance": "高",
                "impact_note": (
                    "宏观政策与利率不确定性仍需防范，提示保持硬止损与仓位上限约束。"
                    if is_sector
                    else "关键宏观利率窗口期，提示控仓防隔夜波动。"
                ),
            },
            {
                "title": "黄金与长端国债ETF近期交投平稳，避险资金维持理性配置节奏",
                "source": "demo-market-brief",
                "published_at": "2026-12-09T06:45:00Z",
                "sentiment": "中性",
                "relevance": "中",
                "impact_note": "跨资产避险资产情绪平稳，未见恐慌挤兑，辅助确认市场微观结构。",
            },
            {
                "title": "【小道消息/震惊】某匿名论坛传闻明日大盘暴富百倍行情必看",
                "source": "demo-social-rumor",
                "published_at": "2026-12-09T06:10:00Z",
                "sentiment": "中性",
                "relevance": "噪音",
                "impact_note": "疑似社交平台传闻与标题党情绪煽动，已被降噪过滤，严禁介入决策。",
            },
            {
                "title": "Celebrity sponsored meme coin airdrop gossip hits weekend social feeds",
                "source": "demo-offtopic-feed",
                "published_at": "2026-12-09T05:20:00Z",
                "sentiment": "中性",
                "relevance": "噪音",
                "impact_note": "与观察池股票/ETF/国债黄金无关的外围娱乐及币圈噪音，已自动隔离。",
            },
        ]

    # "auto" / "live" / "yahoo" -> lightweight Yahoo Finance RSS fetch with graceful [] fallback
    rss_syms = [s for s in clean_syms if not s.startswith("^")][:6]
    sym_param = ",".join(rss_syms) if rss_syms else "QQQ,SPY"
    url = (
        "https://feeds.finance.yahoo.com/rss/2.0/headline"
        f"?s={urllib.parse.quote(sym_param, safe=',')}&region=US&lang=en-US"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=max(1, int(timeout))) as resp:
            raw_xml = resp.read().decode("utf-8", errors="replace")
        root = ET.fromstring(raw_xml)
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        ET.ParseError,
        OSError,
        ValueError,
    ):
        return []

    items_out: list[dict[str, Any]] = []
    for item in root.findall(".//item")[:15]:
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        pub_date = (item.findtext("pubDate") or "").strip() or datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        src_el = item.findtext("source")
        src_name = src_el.strip() if (src_el and src_el.strip()) else "Yahoo Finance RSS"
        sentiment, relevance, impact_note = _classify_news_headline(title, clean_syms)
        items_out.append(
            {
                "title": title,
                "source": src_name,
                "published_at": pub_date,
                "sentiment": sentiment,
                "relevance": relevance,
                "impact_note": impact_note,
            }
        )
    return items_out
