"""Hard-coded risk gate and kill-switch enforcement (strictly tightens, never loosens)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RiskConfig:
    """Immutable risk limits enforced by the Python risk gate."""

    max_risk_per_trade_pct: float = 0.01
    max_position_pct: float = 0.25
    max_drawdown_halt_pct: float = 0.15
    cooloff_losses: int = 3
    kill_switch_file: str = "KILL"


def evaluate_risk_gate(
    config: RiskConfig,
    *,
    equity: float,
    peak_equity: float,
    proposed_position_pct: float,
    consecutive_losses: int = 0,
    base_dir: str = ".",
) -> dict[str, Any]:
    """Evaluate a proposed position against physical kill switch, drawdown, cooloff, and cap.

    Python strictly tightens, never loosens:
      - HALT if physical KILL file exists
      - HALT if drawdown >= max_drawdown_halt_pct
      - HALT if consecutive_losses >= cooloff_losses
      - GO_SMALLER if proposed_position_pct > max_position_pct (clamped to max_position_pct)
      - GO otherwise
    """
    proposed = max(0.0, float(proposed_position_pct))
    eq = float(equity)
    peak = float(peak_equity)
    losses = max(0, int(consecutive_losses))

    drawdown = 0.0
    if peak > 0.0:
        drawdown = max(0.0, (peak - eq) / peak)
    elif eq <= 0.0:
        drawdown = 1.0

    kill_candidate = Path(config.kill_switch_file)
    kill_path = kill_candidate if kill_candidate.is_absolute() else Path(base_dir) / kill_candidate
    kill_active = kill_path.exists()

    reasons: list[str] = []

    if kill_active:
        reasons.append(f"Physical kill switch detected at {kill_path}; all trading halted.")
        return {
            "decision": "HALT",
            "proposed_position_pct": round(proposed, 6),
            "allowed_position_pct": 0.0,
            "drawdown_pct": round(drawdown, 6),
            "consecutive_losses": losses,
            "kill_switch_active": True,
            "reasons": reasons,
        }

    if drawdown >= config.max_drawdown_halt_pct:
        reasons.append(
            f"Drawdown {drawdown * 100:.2f}% >= halt limit "
            f"{config.max_drawdown_halt_pct * 100:.2f}%."
        )
        return {
            "decision": "HALT",
            "proposed_position_pct": round(proposed, 6),
            "allowed_position_pct": 0.0,
            "drawdown_pct": round(drawdown, 6),
            "consecutive_losses": losses,
            "kill_switch_active": False,
            "reasons": reasons,
        }

    if losses >= config.cooloff_losses:
        reasons.append(
            f"Consecutive losses ({losses}) >= cooloff threshold ({config.cooloff_losses})."
        )
        return {
            "decision": "HALT",
            "proposed_position_pct": round(proposed, 6),
            "allowed_position_pct": 0.0,
            "drawdown_pct": round(drawdown, 6),
            "consecutive_losses": losses,
            "kill_switch_active": False,
            "reasons": reasons,
        }

    cap = max(0.0, float(config.max_position_pct))
    if proposed > cap:
        reasons.append(
            f"Proposed position {proposed * 100:.2f}% exceeds cap "
            f"{cap * 100:.2f}%; clamped to {cap * 100:.2f}%."
        )
        return {
            "decision": "GO_SMALLER",
            "proposed_position_pct": round(proposed, 6),
            "allowed_position_pct": round(cap, 6),
            "drawdown_pct": round(drawdown, 6),
            "consecutive_losses": losses,
            "kill_switch_active": False,
            "reasons": reasons,
        }

    reasons.append("All risk checks passed.")
    return {
        "decision": "GO",
        "proposed_position_pct": round(proposed, 6),
        "allowed_position_pct": round(proposed, 6),
        "drawdown_pct": round(drawdown, 6),
        "consecutive_losses": losses,
        "kill_switch_active": False,
        "reasons": reasons,
    }
