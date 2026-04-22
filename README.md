# Employee Engagement Monitor

Real-time employee focus tracking using **MediaPipe FaceMesh** + **PyQt5**.

```
┌─────────────────────────────────────────────────────────────┐
│  ENGAGE         [FOCUSED]        00:14:32          LIVENESS  │
│  30 FPS                                            EYE OPEN  │
│  GT: Straight                                      HEAD YAW  │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│              [live face mesh overlay]                       │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## Features

| Module | What it does |
|---|---|
| `face_engine.py` | High-precision MediaPipe face detection, EAR blink detection, PnP head-pose, liveness scoring |
| `engagement_monitor.py` | Standalone OpenCV monitor with CSV logging for MAE evaluation |
| `main_app.py` | Full PyQt5 app — Login → Live Monitor → Session Report → Dashboard |
| `challenge.py` | Periodic liveness challenges (blink / head-turn) |
| `classifier.py` | Productive vs non-productive app classification |
| `db.py` | SQLite persistence with parameterized queries + WAL mode |
| `config.py` | All tunable constants in one place |

---

## Precision improvements over baseline

- Detection confidence raised to **0.7** (from 0.5) — fewer false positives
- PnP now uses `f = w × 1.05` focal approximation — improves yaw/pitch accuracy
- Euler angles normalized to `(−180, 180)` — eliminates gimbal-lock artifacts
- EAR threshold tightened to **0.22** + only 2 consecutive closed frames needed
- Micro-motion threshold lowered to **0.04** — catches subtler real-face motion
- Static-frame spoof counter: **25 frames** (was 30) — faster spoof detection
- All SQL is **parameterized** — no f-string SQL injection risk

---

## Quick start

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3a. Run standalone CV monitor (MAE evaluation mode)
python engagement_monitor.py

# 3b. Run full Qt app
python main_app.py
```

### Standalone monitor keys

| Key | Action |
|-----|--------|
| `0` | GT: Straight (0°, 0°) |
| `1` | GT: Right (+30°, 0°) |
| `2` | GT: Left (−30°, 0°) |
| `3` | GT: Down (0°, +20°) |
| `4` | GT: Up (0°, −20°) |
| `F` | Toggle fullscreen |
| `Q` / `ESC` | Quit |

---

## Project structure

```
engagement_monitor/
├── config.py               # All constants & thresholds
├── face_engine.py          # FaceEngine class (CV pipeline)
├── challenge.py            # ChallengeSystem class
├── classifier.py           # App activity classifier
├── db.py                   # SQLite persistence layer
├── threads.py              # CameraThread, ScreenThread (Qt)
├── engagement_monitor.py   # Standalone OpenCV app (MAE mode)
├── main_app.py             # Full PyQt5 application
├── requirements.txt
├── .gitignore
└── README.md
```

---

## CSV log format (MAE evaluation)

```
timestamp, yaw_pred, pitch_pred, roll_pred, yaw_gt, pitch_gt, EAR, liveness, engagement_status
```

Compute MAE in Python:
```python
import pandas as pd
df = pd.read_csv("engagement_log.csv")
yaw_mae   = (df["yaw_pred"]   - df["yaw_gt"]).abs().mean()
pitch_mae = (df["pitch_pred"] - df["pitch_gt"]).abs().mean()
print(f"Yaw MAE: {yaw_mae:.2f}°  |  Pitch MAE: {pitch_mae:.2f}°")
```

---

## Requirements

- Python 3.9+
- Webcam
- Windows / macOS / Linux

---

## License

MIT
