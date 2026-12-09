"""Feishu Interactive Card daily quant report notifier (100% pure Python stdlib, Paper-Only)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_FEISHU_CONFIG_PATH = Path(r"D:\智能体公司\08_机房\配置\company_config.local.json")


def _compute_feishu_sign(timestamp: str, secret: str) -> str:
    """Compute Feishu custom bot HMAC-SHA256 signature (matching feishu_notify.py)."""
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    digest = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def _load_feishu_credentials(config_path: str | None) -> tuple[str, str]:
    """Load Feishu webhook URL and optional secret without logging or hardcoding."""
    cfg_file = Path(config_path) if config_path else DEFAULT_FEISHU_CONFIG_PATH
    cfg: dict[str, Any] = {}
    if cfg_file.is_file():
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg = loaded
        except (OSError, json.JSONDecodeError):
            cfg = {}

    webhook_url = str(
        cfg.get("feishu_webhook_url") or os.environ.get("FEISHU_WEBHOOK_URL") or ""
    ).strip()
    secret = str(
        cfg.get("feishu_secret") or os.environ.get("FEISHU_SECRET") or ""
    ).strip()
    return webhook_url, secret


def _select_top3_drivers(payload: dict[str, Any]) -> list[str]:
    trace = payload.get("strategy_trace") or {}
    rows = trace.get("rows") or []
    core_rows = [
        r
        for r in rows
        if isinstance(r, dict) and r.get("category") == "核心驱动"
    ]
    if core_rows:
        top = sorted(
            core_rows,
            key=lambda r: abs(float(r.get("impact_score", 0.0) or 0.0)),
            reverse=True,
        )[:3]
        lines: list[str] = []
        for idx, r in enumerate(top, start=1):
            sc = float(r.get("impact_score", 0.0) or 0.0)
            lines.append(
                f"{idx}. **{r.get('source_name', '因子')}**（{r.get('strategy_lever', '方向判定')}，"
                f"影响分 `{sc:+.2f}`）：{r.get('why_applied', '')}"
            )
        return lines

    impact = payload.get("impact_model") or {}
    factors = [f for f in (impact.get("factors") or []) if isinstance(f, dict) and not f.get("low_utility")]
    if factors:
        top_f = sorted(
            factors,
            key=lambda f: abs(float(f.get("contribution", f.get("score", 0.0)) or 0.0)),
            reverse=True,
        )[:3]
        return [
            f"{idx}. **{f.get('name', f.get('id', '因子'))}**（得分 `{float(f.get('score', 0.0)):+.2f}`）："
            f"{f.get('plain_reason', '')}"
            for idx, f in enumerate(top_f, start=1)
        ]
    return ["1. 暂无可用核心驱动因子明细（数据样本不足或全部处于观望区间）。"]


def _format_noise_section(payload: dict[str, Any]) -> str:
    trace = payload.get("strategy_trace") or {}
    noise_items = trace.get("noise_items") or []
    filtered_cnt = int(trace.get("filtered_noise_count", len(noise_items)) or 0)
    if not noise_items:
        return f"共过滤 `{filtered_cnt}` 项低效或传闻噪音，核心信号洁净。"

    lines = [f"已自动隔离 **{filtered_cnt}** 项低效因子或标题党传闻噪音（未干扰今日参数）："]
    for item in noise_items[:3]:
        lines.append(
            f"- {item.get('source_name', '噪音项')}：{item.get('why_filtered', '已降权隔离')}"
        )
    if len(noise_items) > 3:
        lines.append(f"- 另有 {len(noise_items) - 3} 项低相关性噪音已一并归档过滤。")
    return "\n".join(lines)


def build_feishu_quant_card(payload: dict[str, Any]) -> dict[str, Any]:
    """Build a concise, plain-Chinese Feishu interactive card payload (without secrets)."""
    fp = payload.get("final_plan") or {}
    sandbox = payload.get("capital_sandbox") or {}
    trace = payload.get("strategy_trace") or {}

    sector_name = str(fp.get("sector_name") or payload.get("sector_name") or payload.get("sector_id") or "默认观察池")
    as_of = str(fp.get("as_of_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    strategy_name = str(fp.get("chosen_strategy_name") or "自动择优策略")
    direction = str(fp.get("action_direction") or "空仓观望")
    action_label = str(fp.get("action_label") or direction)
    target = str(fp.get("target_symbol") or "CASH")
    latest_price = float(fp.get("latest_price", 0.0) or 0.0)
    amount = float(fp.get("suggested_amount", 0.0) or 0.0)
    shares = float(fp.get("suggested_shares", 0.0) or 0.0)
    pos_pct = float(fp.get("effective_position_pct", fp.get("position_pct", 0.0)) or 0.0) * 100.0
    sl_price = fp.get("stop_loss_price")
    sl_str = f"`{sl_price}`" if sl_price is not None else "无需设置（当前空仓观望）"
    invalidation = str(fp.get("invalidation_condition") or "跌破硬止损或触发风控门禁即停止执行。")
    disclaimer = str(
        fp.get("disclaimer")
        or "仅基于历史真实数据与模拟盘研究参考（Paper-Only），不构成任何投资建议。"
    )

    top3_lines = _select_top3_drivers(payload)
    noise_block = _format_noise_section(payload)

    sb_mood = str(sandbox.get("overall_mood") or "冷清观望")
    sb_mult = float(sandbox.get("position_multiplier", 1.0) or 1.0) * 100.0
    sb_summary = str(sandbox.get("equilibrium_summary") or "五方博弈保持常规风控均衡。")
    sb_trap = str(sandbox.get("trap_warning") or "")

    template = "green" if direction == "做多" else ("orange" if direction in ("防御配置", "1倍反向防守") else "blue")

    md_parts = [
        f"**板块**：{sector_name}（截止 `{as_of}` · 胜出方案：{strategy_name}）",
        "",
        "**今日行动（仅限模拟盘 Paper-Only）**",
        f"- **方向**：{direction}（{action_label}）",
        f"- **买哪个**：`{target}`（最新参考价 `{latest_price:.4f}`）",
        f"- **买多少**：参考金额 `{amount:.2f}`（约 `{shares:.2f}` 份/股，仓位 `{pos_pct:.1f}%`）",
        f"- **止损线**：{sl_str}",
        f"- **失效条件**：{invalidation}",
        "",
        "**核心驱动因子 TOP 3**",
        *top3_lines,
        "",
        "**已过滤噪音说明**",
        noise_block,
        "",
        "**五方资本博弈均衡**",
        f"- **均衡状态**：`{sb_mood}`（博弈仓位系数 `{sb_mult:.0f}%`）",
        f"- **均衡解读**：{sb_summary}",
    ]
    if sb_trap:
        md_parts.append(f"- **陷阱预警**：{sb_trap}")
    if trace.get("trace_summary_plain"):
        md_parts.extend(["", f"**可追溯总览**：{trace['trace_summary_plain']}"])

    md_parts.extend(["", f"> **Paper-Only 免责声明**：{disclaimer}"])

    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {
                "tag": "plain_text",
                "content": f"[量化日报 · Paper-Only] {sector_name} · {direction} {target}",
            },
            "template": template,
        },
        "elements": [
            {
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": "\n".join(md_parts),
                },
            },
            {"tag": "hr"},
            {
                "tag": "note",
                "elements": [
                    {
                        "tag": "plain_text",
                        "content": f"Personal Quant Workbench v0.6.0 · Strictly Paper-Only · {as_of}",
                    }
                ],
            },
        ],
    }


def send_feishu_quant_report(
    payload: dict[str, Any],
    config_path: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Send a concise plain-Chinese quant daily report card to Feishu custom bot webhook.

    Supports HMAC-SHA256 signing when feishu_secret is present and never logs/exposes secrets.
    """
    webhook_url, secret = _load_feishu_credentials(config_path)
    card = build_feishu_quant_card(payload)

    body_payload: dict[str, Any] = {
        "msg_type": "interactive",
        "card": card,
    }
    if secret:
        timestamp = str(int(time.time()))
        body_payload["timestamp"] = timestamp
        body_payload["sign"] = _compute_feishu_sign(timestamp, secret)

    if dry_run:
        return {
            "ok": True,
            "sent": False,
            "dry_run": True,
            "signed": bool(secret),
            "message": "Dry-run 模式：已生成飞书量化日报卡片（未发出网络请求）。",
            "card": card,
            "payload": body_payload,
        }

    if not webhook_url:
        return {
            "ok": False,
            "sent": False,
            "dry_run": False,
            "signed": bool(secret),
            "message": "未配置 feishu_webhook_url（或 FEISHU_WEBHOOK_URL 环境变量），跳过发送。",
            "card": card,
        }

    encoded = json.dumps(body_payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=encoded,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            api_resp = json.loads(raw) if raw.strip() else {"status": resp.status}
    except urllib.error.HTTPError as exc:
        return {
            "ok": False,
            "sent": False,
            "dry_run": False,
            "signed": bool(secret),
            "message": f"飞书接口返回 HTTP {exc.code}。",
            "card": card,
        }
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
        return {
            "ok": False,
            "sent": False,
            "dry_run": False,
            "signed": bool(secret),
            "message": f"飞书推送失败：{type(exc).__name__}",
            "card": card,
        }

    code = api_resp.get("code", api_resp.get("StatusCode", 0))
    if code not in (0, None):
        return {
            "ok": False,
            "sent": False,
            "dry_run": False,
            "signed": bool(secret),
            "message": f"飞书接口拒绝请求（code={code}）：{api_resp.get('msg', '')}",
            "card": card,
        }

    return {
        "ok": True,
        "sent": True,
        "dry_run": False,
        "signed": bool(secret),
        "message": "飞书量化日报卡片推送成功。",
        "card": card,
    }
