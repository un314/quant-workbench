#!/usr/bin/env python
"""24-factor cross-sector effectiveness stress test (read-only, 100% pure stdlib).

What it does
------------
1. Reads the already-cached daily bars straight out of ``data/quant.db`` in
   **read-only** SQLite mode (``file:...?mode=ro``). Nothing is ever written back.
2. For every sector preset (``us_core`` / ``cn_etf`` / ``us_sector``) and every
   constituent series of that preset, walks the history with a rolling window:
   at sample bar ``i`` it hands ``bars[:i+1]`` plus date-truncated universe and
   macro series to ``evaluate_comprehensive_impact`` -- exactly the information
   set that existed at the close of ``i``. No future bar ever enters the call.
3. Records all 24 factor scores / z-scores / effectiveness / weights and the
   aggregate (composite_score, uncertainty, position_multiplier, regime_label),
   then joins them with the strictly forward 5 / 10 / 20 trading-day returns and
   forward path max-drawdowns.
4. Reports per factor: directional hit rate, Pearson IC, Rank IC, approximate
   t-stat, coverage, extreme (|z| >= 2) trigger frequency, post-trigger realised
   risk (forward return, forward max drawdown) and the drawdown gap versus the
   unconditional sample -- i.e. the real "risk-avoidance" value of the alert.
5. Reports the 24x24 pairwise factor correlation matrix and every redundant pair
   with |r| >= 0.75.
6. Validates the aggregate engine itself (composite score IC, regime buckets,
   position_multiplier behaviour).

Everything is deterministic: fixed sample grid, no random numbers, no network.

Usage
-----
    py scripts/factor_audit.py --step 5 --out reports/factor_audit.json

The DB is only read, so this can be run while the dashboard / tests are running.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sqlite3
import statistics
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from quant_workbench.advisor import SECTOR_PRESETS  # noqa: E402
from quant_workbench.data import MACRO_BAROMETER_SYMBOLS  # noqa: E402
from quant_workbench.factors import (  # noqa: E402
    DIMENSION_METADATA,
    FACTOR_REGISTRY,
    evaluate_comprehensive_impact,
)

HORIZONS: tuple[int, ...] = (5, 10, 20)
ACTIVE_THRESHOLD = 0.05  # same "meaningfully non-zero signal" bar the engine uses
EXTREME_Z = 2.0          # same amplification gate the engine uses
REDUNDANCY_R = 0.75      # same "fake diversification" bar the project uses
MIN_BARS = 130           # engine window is 120 bars; require a little warm-up
WARMUP = 60              # extra history so MA60 / 60d drawdown are real


# ---------------------------------------------------------------------------
# Small numeric helpers (pure stdlib, no numpy)
# ---------------------------------------------------------------------------
def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _stdev(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) >= 2 else 0.0


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = min(len(xs), len(ys))
    if n < 5:
        return None
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs[:n], ys[:n]))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs[:n]))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys[:n]))
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return num / (dx * dy)


def _ranks(values: list[float]) -> list[float]:
    """Average-rank transform (ties share their mean rank)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    n = min(len(xs), len(ys))
    if n < 5:
        return None
    return _pearson(_ranks(xs[:n]), _ranks(ys[:n]))


def _ic_tstat(r: float | None, n: int) -> float | None:
    """Naive t-stat for a correlation (overlapping samples -> optimistic)."""
    if r is None or n < 4 or abs(r) >= 1.0:
        return None
    return r * math.sqrt((n - 2) / max(1e-12, 1.0 - r * r))


def _binom_z(p: float, n: int) -> float:
    if n <= 0:
        return 0.0
    return (p - 0.5) / math.sqrt(0.25 / n)


# ---------------------------------------------------------------------------
# Read-only bar loading
# ---------------------------------------------------------------------------
class Series:
    """One symbol's daily bars plus the helpers the sweep needs."""

    __slots__ = ("symbol", "bars", "dates", "closes")

    def __init__(self, symbol: str, bars: list[dict[str, Any]]) -> None:
        self.symbol = symbol
        self.bars = bars
        self.dates = [str(b["date"]) for b in bars]
        self.closes = [float(b["close"]) for b in bars]

    def upto(self, cutoff: str) -> list[dict[str, Any]]:
        """Bars whose date is <= cutoff (zero look-ahead truncation)."""
        return self.bars[: bisect.bisect_right(self.dates, cutoff)]


def load_series(db_path: Path) -> dict[str, Series]:
    uri = "file:" + db_path.resolve().as_posix() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        rows = con.execute(
            "SELECT symbol, date, open, high, low, close, volume "
            "FROM market_bars ORDER BY symbol, date"
        ).fetchall()
    finally:
        con.close()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for sym, d, o, h, low, c, v in rows:
        grouped.setdefault(str(sym), []).append(
            {
                "symbol": str(sym),
                "date": str(d),
                "open": float(o),
                "high": float(h),
                "low": float(low),
                "close": float(c),
                "volume": float(v or 0.0),
            }
        )
    return {sym: Series(sym, bars) for sym, bars in grouped.items()}


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
def build_target_pairs(series: dict[str, Series]) -> list[tuple[str, str]]:
    """(sector_id, target_symbol), de-duplicated: first sector that owns a symbol.

    Every preset stays represented; GLD/TLT are not counted twice even though
    they appear in both us_core and us_sector (their macro role is identical,
    and they still act as universe context for the other preset's samples).
    """
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for sid in ("us_core", "cn_etf", "us_sector"):
        preset = SECTOR_PRESETS.get(sid)
        if not preset:
            continue
        for raw in preset["symbols"]:
            sym = raw.strip().upper()
            if sym in seen or sym not in series:
                continue
            seen.add(sym)
            pairs.append((sid, sym))
    return pairs


def forward_stats(closes: list[float], i: int, h: int) -> tuple[float | None, float | None, float | None]:
    """(forward return, forward path max drawdown, forward path max run-up)."""
    if i + h >= len(closes):
        return None, None, None
    base = closes[i]
    if base <= 0.0:
        return None, None, None
    path = closes[i + 1 : i + h + 1]
    fwd_ret = path[-1] / base - 1.0
    mdd = min(p / base - 1.0 for p in path)
    mfe = max(p / base - 1.0 for p in path)
    return fwd_ret, mdd, mfe


def run_sweep(
    series: dict[str, Series],
    pairs: list[tuple[str, str]],
    *,
    step: int,
) -> list[dict[str, Any]]:
    macro_syms = [s for s in MACRO_BAROMETER_SYMBOLS if s in series]
    samples: list[dict[str, Any]] = []

    for sid, sym in pairs:
        target = series[sym]
        preset = SECTOR_PRESETS[sid]
        sector_syms = [s.strip().upper() for s in preset["symbols"] if s.strip().upper() in series]
        n = len(target.bars)
        last_i = n - 1 - max(HORIZONS)
        start = max(MIN_BARS, WARMUP)
        for i in range(start, last_i + 1, step):
            cutoff = target.dates[i]
            bars_t = target.bars[: i + 1]
            universe_t = {s: series[s].upto(cutoff) for s in sector_syms}
            macro_t = {s: series[s].upto(cutoff) for s in macro_syms}
            result = evaluate_comprehensive_impact(
                bars_t,
                universe_bars=universe_t,
                macro_bars=macro_t,
                realtime_quote=None,
                external_events=None,
                sector_id=sid,
            )
            fwd: dict[int, float | None] = {}
            mdd: dict[int, float | None] = {}
            mfe: dict[int, float | None] = {}
            for h in HORIZONS:
                fr, md, mf = forward_stats(target.closes, i, h)
                fwd[h], mdd[h], mfe[h] = fr, md, mf
            samples.append(
                {
                    "sector": sid,
                    "symbol": sym,
                    "date": cutoff,
                    "fwd": fwd,
                    "mdd": mdd,
                    "mfe": mfe,
                    "composite": result["composite_score"],
                    "uncertainty": result["uncertainty"],
                    "position_multiplier": result["position_multiplier"],
                    "regime": result["regime_label"],
                    "pruned": result["pruned_low_utility_count"],
                    "alerts": len(result["latent_alerts"]),
                    "factors": {
                        f["id"]: {
                            "score": f["score"],
                            "z": f["z_score"],
                            "eff": f["effectiveness"],
                            "low": f["low_utility"],
                            "w": f["effective_weight"],
                            "amp": f["weak_signal_amplified"],
                            "has_data": bool(f["raw_metrics"]),
                        }
                        for f in result["factors"]
                    },
                }
            )
    return samples


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _ic_hit(rows: list[dict[str, Any]], fid: str, h: int) -> dict[str, Any]:
    """Compact IC / hit-rate pair for one factor on one horizon over a row subset."""
    pairs = [
        (r["factors"][fid]["score"], r["fwd"][h])
        for r in rows
        if r["fwd"][h] is not None
    ]
    if not pairs:
        return {"n": 0, "ic": None, "hit": None, "n_active": 0}
    sc = [p[0] for p in pairs]
    fwd = [p[1] for p in pairs]
    ic = _pearson(sc, fwd)
    act = [(a, b) for a, b in pairs if abs(a) >= ACTIVE_THRESHOLD and abs(b) > 1e-9]
    hit = (sum(1 for a, b in act if a * b > 0.0) / len(act)) if act else None
    return {
        "n": len(pairs),
        "ic": None if ic is None else round(ic, 4),
        "hit": None if hit is None else round(hit, 4),
        "n_active": len(act),
    }


def factor_metrics(samples: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    n_all = len(samples)
    sectors = sorted({s["sector"] for s in samples})
    years = sorted({s["date"][:4] for s in samples})
    symbols = sorted({s["symbol"] for s in samples})
    for fid, fname, dim_id, base_w in FACTOR_REGISTRY:
        rows = samples
        scores = [s["factors"][fid]["score"] for s in rows]
        zs = [s["factors"][fid]["z"] for s in rows]
        effs = [s["factors"][fid]["eff"] for s in rows]
        ws = [s["factors"][fid]["w"] for s in rows]
        has_data = [s["factors"][fid]["has_data"] for s in rows]
        amps = [s["factors"][fid]["amp"] for s in rows]
        lows = [s["factors"][fid]["low"] for s in rows]

        per_h: dict[str, dict[str, Any]] = {}
        for h in HORIZONS:
            idx = [k for k, s in enumerate(rows) if s["fwd"][h] is not None]
            fwd = [rows[k]["fwd"][h] for k in idx]
            mdd = [rows[k]["mdd"][h] for k in idx]
            sc = [scores[k] for k in idx]

            ic = _pearson(sc, fwd)
            ric = _spearman(sc, fwd)
            tstat = _ic_tstat(ic, len(idx))
            active = [(a, b, m) for a, b, m in zip(sc, fwd, mdd) if abs(a) >= ACTIVE_THRESHOLD and abs(b) > 1e-9]
            hits = sum(1 for a, b, _ in active if a * b > 0.0)
            hit_rate = (hits / len(active)) if active else None

            # Extreme-trigger split: every sample whose |z| >= 2, then split by signal sign.
            trig = [
                (sc[k], fwd[k], mdd[k], rows[idx[k]]["mfe"][h], zs[idx[k]])
                for k in range(len(idx))
                if abs(zs[idx[k]]) >= EXTREME_Z
            ]
            neg = [t for t in trig if t[0] < 0.0]
            pos = [t for t in trig if t[0] >= 0.0]
            uncond_ret = _mean(fwd)
            uncond_mdd = _mean(mdd)
            neg_ret = _mean([t[1] for t in neg])
            neg_mdd = _mean([t[2] for t in neg])
            neg_prec = sum(1 for t in neg if t[1] < 0.0) / len(neg) if neg else None
            pos_ret = _mean([t[1] for t in pos])
            pos_prec = sum(1 for t in pos if t[1] > 0.0) / len(pos) if pos else None
            per_h[str(h)] = {
                "n": len(idx),
                "ic": None if ic is None else round(ic, 4),
                "rank_ic": None if ric is None else round(ric, 4),
                "ic_t": None if tstat is None else round(tstat, 2),
                "active_n": len(active),
                "active_cov": round(len(active) / len(idx), 4) if idx else 0.0,
                "hit_rate": None if hit_rate is None else round(hit_rate, 4),
                "hit_z": None if hit_rate is None else round(_binom_z(hit_rate, len(active)), 2),
                "trig_n": len(trig),
                "trig_rate": round(len(trig) / len(idx), 4) if idx else 0.0,
                "trig_neg_n": len(neg),
                "trig_pos_n": len(pos),
                "trig_neg_precision": None if neg_prec is None else round(neg_prec, 4),
                "trig_neg_fwd_ret": round(neg_ret, 4) if neg else None,
                "trig_pos_fwd_ret": round(pos_ret, 4) if pos else None,
                "trig_pos_precision": None if pos_prec is None else round(pos_prec, 4),
                "uncond_fwd_ret": round(uncond_ret, 4),
                "uncond_mdd": round(uncond_mdd, 4),
                "trig_neg_fwd_mdd": round(neg_mdd, 4) if neg else None,
                "dd_gap_pp": round((uncond_mdd - neg_mdd) * 100.0, 2) if neg else None,
                "hedge_gain_pp": round(-neg_ret * 100.0, 2) if neg else None,
            }

        out[fid] = {
            "id": fid,
            "name": fname,
            "dimension": dim_id,
            "dimension_name": dict(DIMENSION_METADATA)[dim_id],
            "base_weight": base_w,
            "data_coverage": round(sum(1 for x in has_data if x) / n_all, 4) if n_all else 0.0,
            "mean_abs_score": round(_mean([abs(s) for s in scores]), 4),
            "mean_engine_eff": round(_mean(effs), 4),
            "mean_effective_weight": round(_mean(ws), 4),
            "low_utility_rate": round(sum(1 for x in lows if x) / n_all, 4) if n_all else 0.0,
            "amplify_rate": round(sum(1 for x in amps if x) / n_all, 4) if n_all else 0.0,
            "horizons": per_h,
            "by_sector": {
                sid: {str(h): _ic_hit([s for s in samples if s["sector"] == sid], fid, h) for h in HORIZONS}
                for sid in sectors
            },
            "by_year": {
                y: {str(h): _ic_hit([s for s in samples if s["date"][:4] == y], fid, h) for h in HORIZONS}
                for y in years
            },
            "by_symbol": {
                sym: {str(h): _ic_hit([s for s in samples if s["symbol"] == sym], fid, h) for h in HORIZONS}
                for sym in symbols
            },
        }
    return out


def ranking(metrics: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Transparent 0-100 utility score + graded verdict.

    Grading rules (identical to the ones documented in the report):
      * 不可压测              : zero variance across every sample / factor never had data
      * 核心主力              : signed mean IC >= 0.03, mean hit-rate >= 0.51, coverage >= 25%
      * 潜伏预警型            : signed mean IC >= 0.02 and mean hit-rate >= 0.51
      * 潜伏预警型(反向有效)  : signed mean IC <= -0.03 but hit-rate >= 0.52 (directionally
                                right more often than not, yet magnitude skew is inverted --
                                usable as a contrarian / tail-alert vertex, not as a linear
                                upside predictor)
      * 方向反转待校准        : signed mean IC <= -0.03 (or 20d IC <= -0.03 with hit < 0.52),
                                i.e. the engine's sign is systematically backwards here
      * 低效待降权/剔除       : everything else (|IC| < 0.03 and no directional edge)
    The 0-100 utility score is only used for ordering inside a grade; it is
    computed as 50% IC score + 30% hit-rate score + 20% extreme-trigger precision.
    """
    rows: list[dict[str, Any]] = []
    for fid, m in metrics.items():
        hs = [m["horizons"][str(h)] for h in HORIZONS]
        signed = [x["ic"] for x in hs if x["ic"] is not None]
        valid_hit = [x["hit_rate"] for x in hs if x["hit_rate"] is not None]
        signed_ic = _mean(signed) if signed else 0.0
        avg_abs_ic = _mean([abs(x) for x in signed]) if signed else 0.0
        avg_hit = _mean(valid_hit) if valid_hit else 0.5
        neg_precs = [x["trig_neg_precision"] for x in hs if x["trig_neg_precision"] is not None]
        ext_prec = _mean(neg_precs) if neg_precs else None
        dd_gaps = [x["dd_gap_pp"] for x in hs if x["dd_gap_pp"] is not None]
        dd_gap = _mean(dd_gaps) if dd_gaps else 0.0
        trig_rate = _mean([x["trig_rate"] for x in hs])
        neg_trig_n = sum(x["trig_neg_n"] for x in hs)

        ic_part = min(1.0, max(0.0, signed_ic) / 0.06)
        hit_part = min(1.0, max(0.0, avg_hit - 0.5) / 0.10)
        ext_part = 0.0 if ext_prec is None else min(1.0, max(0.0, ext_prec - 0.5) / 0.15)
        utility = 100.0 * (0.50 * ic_part + 0.30 * hit_part + 0.20 * ext_part)

        # Cross-section / cross-regime robustness
        sec_ic20 = {sid: v["20"]["ic"] for sid, v in m["by_sector"].items() if v["20"]["ic"] is not None}
        sec_pos = sum(1 for x in sec_ic20.values() if x > 0.0)
        sec_consistency = (sec_pos / len(sec_ic20)) if sec_ic20 else None
        yr_ic20 = {y: v["20"]["ic"] for y, v in m["by_year"].items() if v["20"]["ic"] is not None}
        yr_pos = sum(1 for x in yr_ic20.values() if x > 0.0)
        yr_consistency = (yr_pos / len(yr_ic20)) if yr_ic20 else None
        ic20 = m["horizons"]["20"]["ic"]
        hit20 = m["horizons"]["20"]["hit_rate"]

        if m["data_coverage"] <= 0.0 or m["mean_abs_score"] <= 1e-9:
            grade = "不可压测(零方差/无历史标注)"
        elif signed_ic >= 0.03 and avg_hit >= 0.51 and m["data_coverage"] >= 0.25:
            grade = "核心主力"
        elif signed_ic >= 0.02 and avg_hit >= 0.51:
            grade = "潜伏预警型"
        elif signed_ic <= -0.03 and avg_hit >= 0.52:
            grade = "潜伏预警型(反向有效)"
        elif signed_ic <= -0.03 or (ic20 is not None and ic20 <= -0.03 and (hit20 or 0.0) < 0.52):
            grade = "方向反转待校准"
        else:
            grade = "低效待降权/剔除"

        if signed_ic >= 0.01:
            direction = "正向"
        elif signed_ic <= -0.01:
            direction = "反转"
        else:
            direction = "中性"

        rows.append(
            {
                "id": fid,
                "name": m["name"],
                "dimension": m["dimension_name"],
                "base_weight": m["base_weight"],
                "utility": round(utility, 2),
                "avg_abs_ic": round(avg_abs_ic, 4),
                "avg_hit": round(avg_hit, 4),
                "avg_ic": round(signed_ic, 4),
                "direction": direction,
                "ext_precision": None if ext_prec is None else round(ext_prec, 4),
                "dd_gap_pp": round(dd_gap, 2),
                "trig_rate": round(trig_rate, 4),
                "neg_trig_n": neg_trig_n,
                "sector_ic20_pos_share": None if sec_consistency is None else round(sec_consistency, 4),
                "year_ic20_pos_share": None if yr_consistency is None else round(yr_consistency, 4),
                "ic20": ic20,
                "hit20": hit20,
                "by_sector": m["by_sector"],
                "by_year": m["by_year"],
                "by_symbol": m["by_symbol"],
                "data_coverage": m["data_coverage"],
                "mean_engine_eff": m["mean_engine_eff"],
                "mean_effective_weight": m["mean_effective_weight"],
                "amplify_rate": m["amplify_rate"],
                "low_utility_rate": m["low_utility_rate"],
                "mean_abs_score": m["mean_abs_score"],
                "horizons": m["horizons"],
                "grade": grade,
            }
        )
    rows.sort(key=lambda r: (-r["utility"], -r["avg_abs_ic"], r["base_weight"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def correlation_block(samples: list[dict[str, Any]]) -> dict[str, Any]:
    fids = [f[0] for f in FACTOR_REGISTRY]
    cols = {fid: [s["factors"][fid]["score"] for s in samples] for fid in fids}
    matrix: dict[str, dict[str, float | None]] = {}
    for a in fids:
        matrix[a] = {}
        for b in fids:
            r = _pearson(cols[a], cols[b]) if a != b else 1.0
            matrix[a][b] = None if r is None else round(r, 4)
    pairs: list[dict[str, Any]] = []
    for i, a in enumerate(fids):
        for b in fids[i + 1 :]:
            r = matrix[a][b]
            if r is not None and abs(r) >= REDUNDANCY_R:
                pairs.append({"a": a, "b": b, "r": r})
    pairs.sort(key=lambda p: -abs(p["r"]))
    avg_abs: dict[str, float] = {}
    for a in fids:
        vals = [abs(matrix[a][b]) for b in fids if b != a and matrix[a][b] is not None]
        avg_abs[a] = round(_mean(vals), 4) if vals else 0.0
    top_partner: dict[str, dict[str, Any] | None] = {}
    for a in fids:
        best: dict[str, Any] | None = None
        for b in fids:
            if b == a or matrix[a][b] is None:
                continue
            if best is None or abs(matrix[a][b]) > abs(best["r"]):
                best = {"id": b, "r": matrix[a][b]}
        top_partner[a] = best
    return {"matrix": matrix, "redundant_pairs": pairs, "avg_abs_corr": avg_abs, "top_partner": top_partner}


def composite_block(samples: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"horizons": {}}
    comp = [s["composite"] for s in samples]
    for h in HORIZONS:
        idx = [k for k, s in enumerate(samples) if s["fwd"][h] is not None]
        fwd = [samples[k]["fwd"][h] for k in idx]
        sc = [comp[k] for k in idx]
        active = [(a, b) for a, b in zip(sc, fwd) if abs(a) >= 0.05 and abs(b) > 1e-9]
        hits = sum(1 for a, b in active if a * b > 0.0)
        ic = _pearson(sc, fwd)
        out["horizons"][str(h)] = {
            "n": len(idx),
            "ic": None if ic is None else round(ic, 4),
            "rank_ic": None if _spearman(sc, fwd) is None else round(_spearman(sc, fwd), 4),
            "ic_t": None if _ic_tstat(ic, len(idx)) is None else round(_ic_tstat(ic, len(idx)), 2),
            "sign_hit": round(hits / len(active), 4) if active else None,
            "sign_hit_n": len(active),
        }

    # Quintile bucket of composite vs forward 20d return
    idx20 = [k for k, s in enumerate(samples) if s["fwd"][20] is not None]
    ordered = sorted(idx20, key=lambda k: samples[k]["composite"])
    q = max(1, len(ordered) // 5)
    buckets: list[dict[str, Any]] = []
    for b in range(5):
        chunk = ordered[b * q : (b + 1) * q] if b < 4 else ordered[4 * q :]
        if not chunk:
            continue
        buckets.append(
            {
                "bucket": b + 1,
                "n": len(chunk),
                "avg_composite": round(_mean([samples[k]["composite"] for k in chunk]), 4),
                "avg_fwd20": round(_mean([samples[k]["fwd"][20] for k in chunk]), 4),
                "win_rate": round(sum(1 for k in chunk if samples[k]["fwd"][20] > 0.0) / len(chunk), 4),
            }
        )
    out["composite_quintiles_fwd20"] = buckets

    # Regime buckets
    regimes: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        regimes.setdefault(s["regime"], []).append(s)
    out["regimes"] = {}
    for name, rows in sorted(regimes.items()):
        r20 = [r["fwd"][20] for r in rows if r["fwd"][20] is not None]
        mult = _mean([r["position_multiplier"] for r in rows])
        out["regimes"][name] = {
            "n": len(rows),
            "share": round(len(rows) / len(samples), 4),
            "avg_fwd20": round(_mean(r20), 4) if r20 else None,
            "win_rate_20": round(sum(1 for x in r20 if x > 0.0) / len(r20), 4) if r20 else None,
            "avg_position_multiplier": round(mult, 4),
        }

    # position_multiplier / uncertainty diagnostics
    mults = [s["position_multiplier"] for s in samples]
    uncs = [s["uncertainty"] for s in samples]
    out["position_multiplier"] = {
        "mean": round(_mean(mults), 4),
        "min": round(min(mults), 4),
        "max": round(max(mults), 4),
        "share_at_floor_035": round(sum(1 for m in mults if m <= 0.3501) / len(mults), 4),
        "share_lt_050": round(sum(1 for m in mults if m < 0.5) / len(mults), 4),
        "uncertainty_mean": round(_mean(uncs), 4),
        "corr_mult_vs_fwd20": None,
        "corr_unc_vs_fwd20": None,
        "corr_mult_vs_mdd20": None,
    }
    i20 = [k for k, s in enumerate(samples) if s["fwd"][20] is not None]
    r20 = _pearson([mults[k] for k in i20], [samples[k]["fwd"][20] for k in i20])
    ru = _pearson([uncs[k] for k in i20], [samples[k]["fwd"][20] for k in i20])
    rm = _pearson([mults[k] for k in i20], [samples[k]["mdd"][20] for k in i20])
    out["position_multiplier"]["corr_mult_vs_fwd20"] = None if r20 is None else round(r20, 4)
    out["position_multiplier"]["corr_unc_vs_fwd20"] = None if ru is None else round(ru, 4)
    out["position_multiplier"]["corr_mult_vs_mdd20"] = None if rm is None else round(rm, 4)

    # Exposure overlay sanity check on a non-overlapping 20d grid per symbol
    overlay: list[dict[str, Any]] = []
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        by_symbol.setdefault(s["symbol"], []).append(s)
    for sym, rows in by_symbol.items():
        rows.sort(key=lambda r: r["date"])
        hold = mult = 1.0
        prev_date_idx = -10_000
        for k, r in enumerate(rows):
            if k - prev_date_idx < 20:  # noqa: PLR2004  (non-overlapping 20d grid)
                continue
            prev_date_idx = k
            fr = r["fwd"][20]
            if fr is None:
                continue
            hold *= 1.0 + fr
            mult *= 1.0 + fr * r["position_multiplier"]
        overlay.append({sym: {"hold_growth": round(hold - 1.0, 4), "scaled_growth": round(mult - 1.0, 4)}})
    out["exposure_overlay_20d"] = overlay

    # Composite stability across sectors and calendar years
    def _comp_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for h in HORIZONS:
            pairs = [(r["composite"], r["fwd"][h]) for r in rows if r["fwd"][h] is not None]
            if not pairs:
                res[str(h)] = {"n": 0, "ic": None, "sign_hit": None}
                continue
            sc = [p[0] for p in pairs]
            fwd = [p[1] for p in pairs]
            act = [(a, b) for a, b in pairs if abs(a) >= 0.05 and abs(b) > 1e-9]
            ic = _pearson(sc, fwd)
            res[str(h)] = {
                "n": len(pairs),
                "ic": None if ic is None else round(ic, 4),
                "sign_hit": round(sum(1 for a, b in act if a * b > 0.0) / len(act), 4) if act else None,
            }
        return res

    out["by_sector"] = {
        sid: _comp_stats([s for s in samples if s["sector"] == sid]) for sid in sorted({s["sector"] for s in samples})
    }
    out["by_year"] = {
        y: _comp_stats([s for s in samples if s["date"][:4] == y]) for y in sorted({s["date"][:4] for s in samples})
    }
    return out


def engine_eff_vs_ic(metrics: dict[str, dict[str, Any]], rank_rows: list[dict[str, Any]]) -> dict[str, Any]:
    effs = [m["mean_engine_eff"] for m in metrics.values()]
    ics = [abs(_mean([abs(h["ic"]) for h in m["horizons"].values() if h["ic"] is not None]) or 0.0) for m in metrics.values()]
    r = _pearson(effs, ics)
    r_rank = _spearman(effs, ics)
    return {
        "pearson_engine_eff_vs_abs_ic": None if r is None else round(r, 4),
        "spearman_engine_eff_vs_abs_ic": None if r_rank is None else round(r_rank, 4),
        "pairs": [
            {"id": row["id"], "engine_eff": row["mean_engine_eff"], "abs_ic": row["avg_abs_ic"]}
            for row in rank_rows
        ],
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_tables(rank_rows: list[dict[str, Any]], metrics: dict[str, dict[str, Any]], corr: dict[str, Any]) -> None:
    print("\n=== 24-FACTOR RANKING ===")
    head = (
        f"{'#':>2} {'factor':<24} {'dim':<10} {'w':>5} {'util':>6} {'|IC|':>6} {'IC':>7} "
        f"{'dir':<4} {'hit':>6} {'extP':>6} {'ddGap':>6} {'trig%':>6} {'cov%':>6} {'yrs+':>6} {'sec+':>6} {'grade'}"
    )
    print(head)
    for r in rank_rows:
        print(
            f"{r['rank']:>2} {r['id']:<24} {r['dimension'][:8]:<10} {r['base_weight']:>5.2f} "
            f"{r['utility']:>6.1f} {r['avg_abs_ic']:>6.3f} {r['avg_ic']:>+7.3f} "
            f"{r['direction']:<4} {r['avg_hit']:>6.3f} "
            f"{(r['ext_precision'] if r['ext_precision'] is not None else float('nan')):>6.2f} "
            f"{r['dd_gap_pp']:>6.2f} {r['trig_rate'] * 100:>5.1f}% {r['data_coverage'] * 100:>5.1f}% "
            f"{(r['year_ic20_pos_share'] if r['year_ic20_pos_share'] is not None else float('nan')):>6.2f} "
            f"{(r['sector_ic20_pos_share'] if r['sector_ic20_pos_share'] is not None else float('nan')):>6.2f} "
            f"{r['grade']}"
        )
    print("\n=== REDUNDANT PAIRS |r|>=0.75 ===")
    for p in corr["redundant_pairs"]:
        print(f"  {p['a']:<24} ~ {p['b']:<24} r={p['r']:+.3f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="24-factor effectiveness stress test (read-only).")
    ap.add_argument("--db", default=str(_ROOT / "data" / "quant.db"))
    ap.add_argument("--step", type=int, default=5, help="rolling-window sample stride in bars")
    ap.add_argument("--out", default=str(_ROOT / "reports" / "factor_audit_latest.json"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    db_path = Path(args.db)
    if not db_path.is_absolute():
        db_path = (_ROOT / db_path).resolve()
    if not db_path.exists():
        print(f"DB not found: {db_path}", file=sys.stderr)
        return 2

    series = load_series(db_path)
    if not series:
        print("No bars in cache", file=sys.stderr)
        return 2

    pairs = build_target_pairs(series)
    if not pairs:
        print("No sector symbols found in cache", file=sys.stderr)
        return 2

    print(f"DB        : {db_path}")
    print(f"Symbols   : {len(series)}  ({', '.join(sorted(series))})")
    print(f"Pairs     : {len(pairs)}  ({pairs})")
    print(f"Stride    : {args.step} bars")

    samples = run_sweep(series, pairs, step=args.step)
    print(f"Samples   : {len(samples)}")
    if not samples:
        return 2

    metrics = factor_metrics(samples)
    rank_rows = ranking(metrics)
    corr = correlation_block(samples)
    comp = composite_block(samples)
    eng = engine_eff_vs_ic(metrics, rank_rows)

    payload = {
        "config": {
            "db": str(db_path),
            "step": args.step,
            "horizons": list(HORIZONS),
            "active_threshold": ACTIVE_THRESHOLD,
            "extreme_z": EXTREME_Z,
            "redundancy_r": REDUNDANCY_R,
            "pairs": [{"sector": s, "symbol": y} for s, y in pairs],
            "symbols_available": sorted(series),
            "symbol_bars": {s: [len(series[s].bars), series[s].dates[0], series[s].dates[-1]] for s in sorted(series)},
            "samples": len(samples),
            "samples_by_symbol": {y: sum(1 for s in samples if s["symbol"] == y) for _sid, y in pairs},
            "sample_date_range": [min(s["date"] for s in samples), max(s["date"] for s in samples)],
        },
        "ranking": rank_rows,
        "factor_metrics": metrics,
        "correlation": corr,
        "composite": comp,
        "engine_effectiveness_vs_realized_ic": eng,
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (_ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"JSON      : {out_path}")

    if not args.quiet:
        print_tables(rank_rows, metrics, corr)
        print("\n=== COMPOSITE ENGINE ===")
        for h, v in comp["horizons"].items():
            print(f"  h={h:>2}  IC={v['ic']}  rankIC={v['rank_ic']}  t={v['ic_t']}  signHit={v['sign_hit']} (n={v['sign_hit_n']})")
        print("  regimes:", json.dumps(comp["regimes"], ensure_ascii=False))
        print("  multiplier:", json.dumps(comp["position_multiplier"], ensure_ascii=False))
        print("  quintiles:", json.dumps(comp["composite_quintiles_fwd20"], ensure_ascii=False))
        print("  engine_eff_vs_ic:", json.dumps(eng, ensure_ascii=False)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
