# engagement_monitor.py — Standalone OpenCV engagement monitor (MAE-ready)
# =========================================================================
"""
Run independently for head-pose MAE evaluation:
    python engagement_monitor.py

Controls
--------
  0-4 : set ground-truth scenario
  F   : toggle fullscreen
  Q / ESC : quit
"""

from __future__ import annotations

import csv
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from challenge import ChallengeSystem
from config import (
    CAMERA_INDEX,
    CSV_LOG_FILE,
    EYE_AR_THRESH,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    GT_SCENARIOS,
    LIVENESS_SCORE_SUSPECT,
    LIVENESS_SCORE_VERIFIED,
    PITCH_THRESHOLD,
    TARGET_FPS,
    YAW_THRESHOLD,
)
from face_engine import FaceEngine, FaceResult


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _fmt_time(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s   = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ─────────────────────────────────────────────────────────────
# UI renderer
# ─────────────────────────────────────────────────────────────

class _UI:
    """All cv2 drawing code lives here, separate from logic."""

    # Palette
    BG_BAR      = (20,  23,  28)
    BG_CARD     = (30,  34,  40)
    TEXT_PRI    = (255, 255, 255)
    TEXT_SEC    = (140, 144, 153)
    TEXT_ACC    = ( 10, 132, 255)
    TEXT_GT     = (255, 215,   0)
    C_GREEN     = ( 52, 199,  89)
    C_ORANGE    = (255, 149,   0)
    C_RED       = (255,  59,  48)

    BAR_H = 108

    @staticmethod
    def _capsule(img, cx, cy, w, h, color, thickness=-1):
        r   = h // 2
        x1  = cx - w // 2
        x2  = cx + w // 2
        y1  = cy - r
        y2  = cy + r
        if thickness == -1:
            cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
            cv2.circle(img, (x1 + r, cy), r, color, -1)
            cv2.circle(img, (x2 - r, cy), r, color, -1)
        else:
            cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
            cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
            cv2.ellipse(img, (x1 + r, cy), (r, r), 180, 0, 180, color, thickness)
            cv2.ellipse(img, (x2 - r, cy), (r, r),   0, 0, 180, color, thickness)

    @staticmethod
    def _status_color(status: str, ui: "_UI") -> tuple:
        return {
            "Focused":    ui.C_GREEN,
            "Drowsy":     ui.C_ORANGE,
            "Distracted": ui.C_RED,
            "Spoof":      ui.C_RED,
        }.get(status, ui.TEXT_SEC)

    def render(
        self,
        frame: np.ndarray,
        result: FaceResult,
        challenge_msg: str,
        focus_time: float,
        fps: float,
        gt_name: str,
        log_lines: deque,
    ) -> None:
        h, w = frame.shape[:2]
        B    = self.BAR_H

        # ── Top bar background ────────────────────────────────
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, B), self.BG_BAR, -1)
        cv2.addWeighted(overlay, 0.93, frame, 0.07, 0, frame)
        cv2.line(frame, (0, B), (w, B), (80, 80, 80), 1)

        fnt  = cv2.FONT_HERSHEY_SIMPLEX
        fntb = cv2.FONT_HERSHEY_DUPLEX

        # ── LEFT: branding, fps, gt ────────────────────────────
        cv2.putText(frame, "ENGAGE", (18, 28), fntb, 0.52, self.TEXT_ACC, 1)
        cv2.putText(frame, f"{fps:.0f} FPS", (18, 50), fnt, 0.34, self.TEXT_SEC, 1)
        cv2.putText(frame, "GT:", (18, 70), fnt, 0.32, self.TEXT_GT, 1)
        cv2.putText(frame, gt_name, (18, 84), fnt, 0.33, self.TEXT_PRI, 1)
        cv2.line(frame, (155, 8), (155, B - 8), (60, 60, 60), 1)

        # ── CENTER: status pill + focus timer ─────────────────
        s_col  = self._status_color(result.status, self)
        s_text = result.status.upper()
        (sw, _), _ = cv2.getTextSize(s_text, fnt, 0.42, 1)
        cx = w // 2
        self._capsule(frame, cx, 28, sw + 22, 22, self.BG_CARD, -1)
        self._capsule(frame, cx, 28, sw + 22, 22, s_col, 1)
        cv2.putText(frame, s_text, (cx - sw // 2, 34), fnt, 0.42, s_col, 1)

        timer_str = _fmt_time(focus_time)
        (tw, _), _ = cv2.getTextSize(timer_str, fntb, 0.9, 2)
        tx = w // 2 - tw // 2
        t_col = self.C_GREEN if result.is_focused else self.TEXT_SEC
        cv2.putText(frame, timer_str, (tx, 82), fntb, 0.9, t_col, 2)
        dot_col = self.C_GREEN if result.is_focused else (60, 60, 60)
        cv2.circle(frame, (tx - 12, 76), 5, dot_col, -1)

        # ── RIGHT: metric gauges ───────────────────────────────
        rx = w - 248
        ry = 14

        def _gauge(label, val_str, pct, gy, val_color):
            cv2.putText(frame, label,   (rx, gy),      fnt, 0.30, self.TEXT_SEC, 1)
            cv2.putText(frame, val_str, (rx + 188, gy), fnt, 0.30, val_color,    1)
            cv2.line(frame, (rx, gy + 6), (rx + 232, gy + 6), (50, 50, 55), 3)
            bar_w = int(np.clip(pct, 0, 1) * 232)
            cv2.line(frame, (rx, gy + 6), (rx + bar_w, gy + 6), val_color, 3)

        # Liveness
        l_col = (
            self.C_GREEN  if result.liveness_score >= LIVENESS_SCORE_VERIFIED
            else self.C_ORANGE if result.liveness_score >= LIVENESS_SCORE_SUSPECT
            else self.C_RED
        )
        _gauge("LIVENESS", f"{result.liveness_score}%",
               result.liveness_score / 100, ry + 8, l_col)

        # EAR
        e_col = self.C_ORANGE if result.ear < EYE_AR_THRESH else self.TEXT_PRI
        _gauge("EYE OPEN", f"{result.ear:.2f}",
               result.ear / 0.40, ry + 30, e_col)

        # Head pose
        pose_bad = (abs(result.yaw) > YAW_THRESHOLD or
                    abs(result.pitch) > PITCH_THRESHOLD)
        p_col = self.C_RED if pose_bad else self.TEXT_SEC
        cv2.putText(frame, "YAW",   (rx, ry + 52), fnt, 0.29, self.TEXT_SEC, 1)
        cv2.putText(frame, f"{result.yaw:+.1f}°", (rx + 188, ry + 52), fnt, 0.29, p_col, 1)
        cv2.putText(frame, "PITCH", (rx, ry + 64), fnt, 0.29, self.TEXT_SEC, 1)
        cv2.putText(frame, f"{result.pitch:+.1f}°", (rx + 188, ry + 64), fnt, 0.29, p_col, 1)

        cv2.line(frame, (rx - 14, 8), (rx - 14, B - 8), (60, 60, 60), 1)

        # ── Challenge pill ────────────────────────────────────
        if challenge_msg:
            msg_w = 320
            mx, my = w // 2 - msg_w // 2, h - 72
            ov2 = frame.copy()
            cv2.rectangle(ov2, (mx, my), (mx + msg_w, my + 44), (0, 0, 0), -1)
            cv2.addWeighted(ov2, 0.65, frame, 0.35, 0, frame)
            self._capsule(frame, mx + msg_w // 2, my + 22, msg_w, 44, self.C_ORANGE, 2)
            (cw, _), _ = cv2.getTextSize(challenge_msg, fnt, 0.46, 1)
            cv2.putText(frame, challenge_msg,
                        (mx + (msg_w - cw) // 2, my + 28), fnt, 0.46, (255, 255, 255), 1)

        # ── Bottom log ────────────────────────────────────────
        if log_lines:
            cv2.putText(frame, f"> {list(log_lines)[0]}",
                        (18, h - 14), fnt, 0.29, self.TEXT_SEC, 1)
        hint = "[Q] Quit  [F] Full  [0-4] Set GT"
        cv2.putText(frame, hint, (w - 222, h - 14), fnt, 0.28, self.TEXT_SEC, 1)


# ─────────────────────────────────────────────────────────────
# Main monitor
# ─────────────────────────────────────────────────────────────

class EngagementMonitor:
    WIN_NAME = "Engagement Monitor — MAE Ready"

    def __init__(self) -> None:
        self._engine    = FaceEngine()
        self._challenge = ChallengeSystem()
        self._ui        = _UI()

        self._focus_time:   float = 0.0
        self._fps:          float = 0.0
        self._prev_ts:      float = time.time()
        self._fullscreen:   bool  = False

        # GT state for MAE evaluation
        self._gt:      Tuple[float, float] = (0.0, 0.0)
        self._gt_name: str                 = "0 · Straight (0, 0)"

        # Log lines for on-screen display
        self._log_lines: deque = deque(maxlen=4)
        self._log("SYS", "Ready — CSV logging active")
        self._log("SYS", "Keys 0-4 to set GT scenario")

        # CSV file
        self._csv_path = Path(CSV_LOG_FILE)
        self._csv_file = self._csv_path.open("w", newline="", encoding="utf-8", buffering=1)
        self._csv_w    = csv.writer(self._csv_file)
        self._csv_w.writerow([
            "timestamp",
            "yaw_pred", "pitch_pred", "roll_pred",
            "yaw_gt",   "pitch_gt",
            "EAR",
            "liveness",
            "engagement_status",
        ])

    # ── Lifecycle ─────────────────────────────────────────────

    def run(self) -> None:
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

        if not cap.isOpened():
            print("[ERR] Cannot open camera.")
            return

        cv2.namedWindow(self.WIN_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN_NAME, 1280, 720)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue

                # ── Timing ───────────────────────────────────
                now      = time.time()
                dt       = now - self._prev_ts
                self._fps      = 1.0 / dt if dt > 0 else 0.0
                self._prev_ts  = now

                # ── CV pipeline ───────────────────────────────
                result, annotated = self._engine.process(frame)

                if result.is_focused:
                    self._focus_time += dt

                # ── Challenge ─────────────────────────────────
                ch_msg = self._challenge.update(
                    result.ear,
                    (result.pitch, result.yaw, result.roll),
                    self._engine.blink_buffer,
                )

                # ── CSV write ─────────────────────────────────
                if result.face_found:
                    self._csv_w.writerow([
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                        f"{result.yaw:.4f}",
                        f"{result.pitch:.4f}",
                        f"{result.roll:.4f}",
                        f"{self._gt[0]:.4f}",
                        f"{self._gt[1]:.4f}",
                        f"{result.ear:.4f}",
                        result.liveness_score,
                        result.status,
                    ])

                # ── Draw UI ───────────────────────────────────
                self._ui.render(
                    annotated,
                    result,
                    ch_msg,
                    self._focus_time,
                    self._fps,
                    self._gt_name,
                    self._log_lines,
                )

                cv2.imshow(self.WIN_NAME, annotated)

                # ── Key handling ──────────────────────────────
                key = cv2.waitKey(1) & 0xFF
                if key in GT_SCENARIOS:
                    self._gt, self._gt_name = GT_SCENARIOS[key]
                    self._log("GT", f"Scenario → {self._gt_name}")
                elif key in (ord("q"), 27):
                    break
                elif key == ord("f"):
                    self._toggle_fullscreen()

        finally:
            cap.release()
            cv2.destroyAllWindows()
            self._csv_file.close()
            self._engine.close()
            print(f"\n[SYS] Session ended.")
            print(f"[SYS] Focus time : {_fmt_time(self._focus_time)}")
            print(f"[SYS] Log saved  : {self._csv_path.resolve()}")

    # ── Private ───────────────────────────────────────────────

    def _toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        flag = (cv2.WINDOW_FULLSCREEN if self._fullscreen
                else cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.WIN_NAME, cv2.WND_PROP_FULLSCREEN, flag)

    def _log(self, level: str, msg: str) -> None:
        entry = f"[{level}] {time.strftime('%H:%M:%S')} | {msg}"
        self._log_lines.appendleft(entry)
        print(entry)


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        EngagementMonitor().run()
    except KeyboardInterrupt:
        print("\n[SYS] Interrupted.")
    except Exception as exc:
        print(f"[FATAL] {exc}")
        sys.exit(1)
