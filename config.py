# config.py — Centralized configuration for Engagement Monitor
# ============================================================

# ── Face Detection ─────────────────────────────────────────
FACE_DETECTION_CONFIDENCE = 0.7   # raised from 0.5 for better precision
FACE_TRACKING_CONFIDENCE  = 0.7   # raised from 0.5 for better precision
MAX_NUM_FACES = 1
REFINE_LANDMARKS = True            # enables iris + lip refinement

# ── Eye Aspect Ratio (EAR) ──────────────────────────────────
EYE_AR_THRESH        = 0.22        # tightened: blink is more decisive
EYE_AR_CONSEC_FRAMES = 2           # fast-blink also counts

# ── Head-Pose Thresholds (degrees) ──────────────────────────
YAW_THRESHOLD   = 28.0
PITCH_THRESHOLD = 22.0

# ── Anti-Spoofing ────────────────────────────────────────────
NO_BLINK_SPOOF_THRESHOLD = 15      # seconds without blink → suspect
MICRO_MOTION_THRESHOLD   = 0.04    # lowered: catches subtler motion
FRAME_DIFF_THRESHOLD     = 1.8     # pixel diff to mark frame as live
STATIC_FRAME_LIMIT       = 25      # frames before spoof flag

# ── Liveness Score Bands ─────────────────────────────────────
LIVENESS_SCORE_VERIFIED = 75
LIVENESS_SCORE_SUSPECT  = 45

# ── Challenge System ─────────────────────────────────────────
CHALLENGE_INTERVAL = 45.0   # seconds between challenges
CHALLENGE_WINDOW   = 5.0    # seconds to respond

# ── 3-D Face Model Points (mm, canonical) ────────────────────
import numpy as np
MODEL_3D_POINTS = np.array([
    (  0.0,    0.0,    0.0),   # Nose tip
    (  0.0, -330.0,  -65.0),   # Chin
    (-225.0,  170.0, -135.0),  # Left eye left corner
    ( 225.0,  170.0, -135.0),  # Right eye right corner
    (-150.0, -150.0, -125.0),  # Left mouth corner
    ( 150.0, -150.0, -125.0),  # Right mouth corner
], dtype=np.float64)

# ── MediaPipe Landmark Indices ───────────────────────────────
NOSE_TIP_IDX              = 1
CHIN_IDX                  = 152
LEFT_EYE_OUTER_IDX        = 263
RIGHT_EYE_OUTER_IDX       = 33
LEFT_MOUTH_CORNER_IDX     = 291
RIGHT_MOUTH_CORNER_IDX    = 61

LEFT_EYE_INDICES  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

POSE_LANDMARK_INDICES = [
    NOSE_TIP_IDX,
    CHIN_IDX,
    LEFT_EYE_OUTER_IDX,
    RIGHT_EYE_OUTER_IDX,
    LEFT_MOUTH_CORNER_IDX,
    RIGHT_MOUTH_CORNER_IDX,
]

# ── Camera ───────────────────────────────────────────────────
CAMERA_INDEX  = 0
FRAME_WIDTH   = 1280
FRAME_HEIGHT  = 720
TARGET_FPS    = 30

# ── App Classifier ───────────────────────────────────────────
PRODUCTIVE_PATTERNS = [
    "vscode", "code", "pycharm", "python", "terminal",
    "cmd", "excel", "word", "powerpoint", "notepad",
    "sublime", "spyder", "visual studio", "jupyter",
    "intellij", "android studio", "xcode", "vim", "nvim",
]

NON_PRODUCTIVE_PATTERNS = [
    "youtube", "facebook", "instagram", "twitter", "tiktok",
    "spotify", "netflix", "twitch", "game", "steam", "discord",
    "reddit", "9gag", "tinder",
]

# ── Database ─────────────────────────────────────────────────
DB_FILE = "karyawan.db"

# ── CSV Logging ──────────────────────────────────────────────
CSV_LOG_FILE = "engagement_log.csv"

# ── GT Scenarios for MAE evaluation ─────────────────────────
GT_SCENARIOS = {
    ord('0'): ((  0.0,  0.0), "0 · Straight  (0, 0)"),
    ord('1'): (( 30.0,  0.0), "1 · Right     (+30, 0)"),
    ord('2'): ((-30.0,  0.0), "2 · Left      (-30, 0)"),
    ord('3'): ((  0.0, 20.0), "3 · Down      (0, +20)"),
    ord('4'): ((  0.0,-20.0), "4 · Up        (0, -20)"),
}
