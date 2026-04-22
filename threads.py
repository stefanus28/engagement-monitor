# threads.py — QThread workers for camera feed and screen monitoring
# ===================================================================

from __future__ import annotations

import time
from datetime import datetime

import cv2
import numpy as np

from PyQt5.QtCore  import QThread, pyqtSignal
from PyQt5.QtGui   import QImage

from challenge    import ChallengeSystem
from classifier   import classify_app
from config       import CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH
from db           import insert_log
from face_engine  import FaceEngine, FaceResult

try:
    import pygetwindow as gw
    HAS_GW = True
except ImportError:
    HAS_GW = False
    print("[WARN] pygetwindow not installed — active-window tracking disabled.")

try:
    from PIL import ImageGrab
    HAS_GRAB = True
except ImportError:
    HAS_GRAB = False
    print("[WARN] Pillow not installed — screen capture disabled.")


def _fmt_time(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s   = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ─────────────────────────────────────────────────────────────
# Camera / Face Thread
# ─────────────────────────────────────────────────────────────

class CameraThread(QThread):
    """
    Signals
    -------
    frame_signal  : QImage   — annotated camera frame
    data_signal   : (focus_timer: str, status: str,
                     liveness: int, challenge_msg: str)
    """
    frame_signal = pyqtSignal(QImage)
    data_signal  = pyqtSignal(str, str, int, str)

    def __init__(self) -> None:
        super().__init__()
        self._running   = True
        self._engine    = FaceEngine()
        self._challenge = ChallengeSystem()

        self.total_real_duration: float = 0.0
        self.focused_duration:    float = 0.0
        self._prev_ts: float = time.time()

    # ── QThread override ──────────────────────────────────────

    def run(self) -> None:
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 30)

        if not cap.isOpened():
            print("[CAM] Cannot open camera.")
            return

        print("[CAM] Thread started.")

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                now  = time.time()
                dt   = now - self._prev_ts
                self._prev_ts = now
                self.total_real_duration += dt

                result, annotated = self._engine.process(frame)

                if result.is_focused:
                    self.focused_duration += dt

                ch_msg = self._challenge.update(
                    result.ear,
                    (result.pitch, result.yaw, result.roll),
                    self._engine.blink_buffer,
                )

                # Emit frame
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
                self.frame_signal.emit(qimg)

                # Emit data
                self.data_signal.emit(
                    _fmt_time(self.focused_duration),
                    result.status,
                    result.liveness_score,
                    ch_msg,
                )

                # ~30 fps
                elapsed = time.time() - now
                sleep_t = max(0.0, 0.033 - elapsed)
                time.sleep(sleep_t)

        except Exception as e:
            print(f"[CAM ERROR] {e}")
        finally:
            cap.release()
            self._engine.close()
            print("[CAM] Thread stopped.")

    def stop(self) -> None:
        self._running = False


# ─────────────────────────────────────────────────────────────
# Screen / Active-Window Thread
# ─────────────────────────────────────────────────────────────

class ScreenThread(QThread):
    """
    Signals
    -------
    screen_signal : QImage  — downscaled screenshot
    window_signal : (window_title: str, category: str)
    """
    screen_signal = pyqtSignal(QImage)
    window_signal = pyqtSignal(str, str)

    def __init__(self, session_id: int) -> None:
        super().__init__()
        self._running    = True
        self._session_id = session_id
        self._log_tick   = 0    # log to DB every N iterations

    def run(self) -> None:
        print("[APP] Screen thread started.")
        tick = 0

        try:
            while self._running:
                # ── Active window ─────────────────────────────
                title    = ""
                category = "unknown"

                if HAS_GW:
                    try:
                        win = gw.getActiveWindow()
                        if win:
                            title    = win.title
                            category = classify_app(title)
                            self.window_signal.emit(title, category)
                    except Exception:
                        pass

                # Log to DB every 10 ticks (~2 s)
                if title and tick % 10 == 0:
                    try:
                        insert_log(self._session_id, title, "", category, 10)
                    except Exception:
                        pass

                # ── Screenshot every 20 ticks (~4 s) ─────────
                if HAS_GRAB and tick % 20 == 0:
                    try:
                        pil = ImageGrab.grab()
                        pil = pil.resize((800, 450)).convert("RGB")
                        data = pil.tobytes("raw", "RGB")
                        qimg = QImage(data, 800, 450, 2400, QImage.Format_RGB888)
                        self.screen_signal.emit(qimg)
                    except Exception:
                        pass

                tick += 1
                time.sleep(0.2)   # 5 checks/s

        except Exception as e:
            print(f"[APP ERROR] {e}")
        finally:
            print("[APP] Screen thread stopped.")

    def stop(self) -> None:
        self._running = False
