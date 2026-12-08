"""SQLite-backed paper trading ledger with WAL mode and atomic order recording."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PaperLedger:
    """Persistent simulated trading ledger backed by SQLite (WAL + busy_timeout=5000)."""

    def __init__(self, db_path: str = "data/quant.db", initial_capital: float = 1000.0) -> None:
        self.db_path = db_path
        self.initial_capital = float(initial_capital)
        if self.initial_capital <= 0.0:
            raise ValueError("initial_capital must be positive")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_capital REAL NOT NULL,
                    cash REAL NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_positions (
                    symbol TEXT PRIMARY KEY,
                    shares REAL NOT NULL,
                    avg_cost REAL NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    price REAL NOT NULL,
                    shares REAL NOT NULL,
                    fee REAL NOT NULL,
                    notional REAL NOT NULL,
                    note TEXT NOT NULL
                );
                """
            )
            row = conn.execute("SELECT id FROM paper_account WHERE id = 1").fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO paper_account (id, initial_capital, cash, updated_at)
                    VALUES (1, ?, ?, ?)
                    """,
                    (self.initial_capital, self.initial_capital, now_iso),
                )
            conn.commit()
        finally:
            conn.close()

    def status(self) -> dict[str, Any]:
        """Return current paper account cash, positions, fees, and equity estimate."""
        conn = self._connect()
        try:
            acct = conn.execute(
                "SELECT initial_capital, cash, updated_at FROM paper_account WHERE id = 1"
            ).fetchone()
            pos_rows = conn.execute(
                "SELECT symbol, shares, avg_cost, updated_at FROM paper_positions ORDER BY symbol ASC"
            ).fetchall()
            agg = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(fee), 0.0) AS fees FROM paper_orders"
            ).fetchone()

            positions: dict[str, dict[str, Any]] = {}
            positions_cost_value = 0.0
            for r in pos_rows:
                sh = float(r["shares"])
                ac = float(r["avg_cost"])
                mv = sh * ac
                positions_cost_value += mv
                positions[str(r["symbol"])] = {
                    "shares": round(sh, 6),
                    "avg_cost": round(ac, 4),
                    "cost_basis": round(mv, 4),
                    "updated_at": str(r["updated_at"]),
                }

            cash = float(acct["cash"]) if acct else self.initial_capital
            init_cap = float(acct["initial_capital"]) if acct else self.initial_capital
            return {
                "initial_capital": round(init_cap, 4),
                "cash": round(cash, 4),
                "positions": positions,
                "equity_estimate": round(cash + positions_cost_value, 4),
                "total_orders": int(agg["cnt"]) if agg else 0,
                "total_fees": round(float(agg["fees"]), 4) if agg else 0.0,
                "updated_at": str(acct["updated_at"]) if acct else "",
            }
        finally:
            conn.close()

    def record_order(
        self,
        symbol: str,
        side: str,
        price: float,
        shares: float,
        fee: float = 0.0,
        note: str = "",
    ) -> dict[str, Any]:
        """Record a simulated BUY or SELL order and atomically update cash & positions."""
        sym = symbol.strip().upper()
        act = side.strip().upper()
        px = float(price)
        qty = float(shares)
        fee_val = float(fee)

        if not sym:
            raise ValueError("symbol must be non-empty")
        if act not in ("BUY", "SELL"):
            raise ValueError("side must be 'BUY' or 'SELL'")
        if px <= 0.0 or qty <= 0.0:
            raise ValueError("price and shares must be positive")
        if fee_val < 0.0:
            raise ValueError("fee must be non-negative")

        notional = px * qty
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            acct = conn.execute(
                "SELECT cash FROM paper_account WHERE id = 1"
            ).fetchone()
            cash = float(acct["cash"])

            pos = conn.execute(
                "SELECT shares, avg_cost FROM paper_positions WHERE symbol = ?",
                (sym,),
            ).fetchone()
            curr_shares = float(pos["shares"]) if pos else 0.0
            curr_avg = float(pos["avg_cost"]) if pos else 0.0

            if act == "BUY":
                total_cost = notional + fee_val
                if total_cost > cash + 1e-6:
                    raise ValueError(
                        f"Insufficient cash ({cash:.2f}) for BUY order cost ({total_cost:.2f})"
                    )
                new_cash = max(0.0, cash - total_cost)
                new_shares = curr_shares + qty
                new_avg = ((curr_shares * curr_avg) + notional) / new_shares
                conn.execute(
                    """
                    INSERT OR REPLACE INTO paper_positions (symbol, shares, avg_cost, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (sym, new_shares, new_avg, now_iso),
                )
            else:
                if qty > curr_shares + 1e-6:
                    raise ValueError(
                        f"Insufficient shares of {sym} ({curr_shares:.6f}) to SELL {qty:.6f}"
                    )
                new_cash = cash + notional - fee_val
                new_shares = curr_shares - qty
                if new_shares <= 1e-9:
                    conn.execute("DELETE FROM paper_positions WHERE symbol = ?", (sym,))
                else:
                    conn.execute(
                        """
                        UPDATE paper_positions
                        SET shares = ?, updated_at = ?
                        WHERE symbol = ?
                        """,
                        (new_shares, now_iso, sym),
                    )

            conn.execute(
                "UPDATE paper_account SET cash = ?, updated_at = ? WHERE id = 1",
                (new_cash, now_iso),
            )
            cur = conn.execute(
                """
                INSERT INTO paper_orders
                (timestamp, symbol, side, price, shares, fee, notional, note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now_iso, sym, act, px, qty, fee_val, notional, str(note)),
            )
            order_id = int(cur.lastrowid)
            conn.commit()

            return {
                "id": order_id,
                "timestamp": now_iso,
                "symbol": sym,
                "side": act,
                "price": round(px, 4),
                "shares": round(qty, 6),
                "fee": round(fee_val, 4),
                "notional": round(notional, 4),
                "note": str(note),
                "cash_after": round(new_cash, 4),
            }
        finally:
            conn.close()

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent paper orders ordered newest-first."""
        lim = max(1, int(limit))
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT id, timestamp, symbol, side, price, shares, fee, notional, note
                FROM paper_orders
                ORDER BY id DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "timestamp": str(r["timestamp"]),
                    "symbol": str(r["symbol"]),
                    "side": str(r["side"]),
                    "price": round(float(r["price"]), 4),
                    "shares": round(float(r["shares"]), 6),
                    "fee": round(float(r["fee"]), 4),
                    "notional": round(float(r["notional"]), 4),
                    "note": str(r["note"]),
                }
                for r in rows
            ]
        finally:
            conn.close()
