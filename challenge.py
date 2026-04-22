# challenge.py — Anti-spoof challenge/response system
# =====================================================
"""
Periodically issues a random liveness challenge (blink or head-turn).
The caller feeds it updated ear / head_pose values and checks responses.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple
from collections import deque

from config import CHALLENGE_INTERVAL, CHALLENGE_WINDOW


@dataclass
class Challenge:
    kind:      str    # 'blink' | 'turn'
    start:     float  = field(default_factory=time.time)
    responded: bool   = False

    @property
    def time_left(self) -> float:
        return max(0.0, CHALLENGE_WINDOW - (time.time() - self.start))

    @property
    def expired(self) -> bool:
        return time.time() - self.start > CHALLENGE_WINDOW


class ChallengeSystem:
    """
    Stateful challenge manager.

    Usage
    -----
    cs = ChallengeSystem()
    ...
    msg = cs.update(ear=0.28, head_pose=(5, -8, 0), blink_buffer=buf)
    """

    def __init__(self) -> None:
        self._active:     Optional[Challenge] = None
        self._last_issue: float = 0.0
        self.log:         list[str] = []

    # ── Public ────────────────────────────────────────────────

    @property
    def active(self) -> Optional[Challenge]:
        return self._active

    def update(
        self,
        ear: float,
        head_pose: Tuple[float, float, float],
        blink_buffer: deque,
    ) -> str:
        """
        Call once per frame. Returns a human-readable status string.
        Returns empty string when idle.
        """
        t = time.time()

        # ── Issue new challenge? ──────────────────────────────
        if self._active is None and (t - self._last_issue) > CHALLENGE_INTERVAL:
            kind = random.choice(["blink", "turn"])
            self._active    = Challenge(kind=kind)
            self._last_issue = t
            self._log(f"Challenge issued: {kind.upper()}")
            return f"CHALLENGE: {kind.upper()} – respond within {CHALLENGE_WINDOW:.0f}s"

        if self._active is None:
            return ""

        # ── Check expiry ─────────────────────────────────────
        if self._active.expired:
            if not self._active.responded:
                self._log("Challenge FAILED (no response)")
            self._active = None
            return ""

        # ── Check response ────────────────────────────────────
        if not self._active.responded:
            if self._active.kind == "blink":
                if blink_buffer and (t - blink_buffer[-1]) < 1.0:
                    self._active.responded = True
                    self._log("Blink challenge VERIFIED ✓")
                    return "CHALLENGE OK ✓"

            elif self._active.kind == "turn":
                pitch, yaw, _ = head_pose
                if abs(yaw) > 20 or abs(pitch) > 15:
                    self._active.responded = True
                    self._log("Head-turn challenge VERIFIED ✓")
                    return "CHALLENGE OK ✓"

        tl = self._active.time_left
        return f"CHALLENGE: {self._active.kind.upper()} — {tl:.1f}s left"

    # ── Private ───────────────────────────────────────────────

    def _log(self, msg: str) -> None:
        entry = f"[SEC] {time.strftime('%H:%M:%S')} | {msg}"
        self.log.append(entry)
        print(entry)
