# main_app.py — PyQt5 Employee Engagement Monitor
# =================================================
"""
Pages
-----
  LoginPage      → authenticate / auto-create user
  MonitorPage    → live webcam + screen activity
  ReportPage     → full session summary + app-usage table
  DashboardPage  → today's usage bar chart
"""

from __future__ import annotations

import sys
from datetime import datetime

from PyQt5.QtCore    import Qt, QTimer, pyqtSlot
from PyQt5.QtGui     import QColor, QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMainWindow, QMessageBox, QPushButton,
    QSizePolicy, QStackedWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from db      import (
    calculate_productivity, close_session, create_session,
    create_user, get_logs_for_session, get_today_app_usage,
    get_user, init_db,
)
from threads import CameraThread, ScreenThread


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _fmt(s: float) -> str:
    h, rem = divmod(int(s), 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


STYLE_CARD = (
    "background:#f8fafc; border:1px solid #e2e8f0;"
    "border-radius:10px; padding:12px;"
)
STYLE_BTN_PRIMARY = (
    "background:#1e293b; color:white; font-weight:bold;"
    "border-radius:8px; font-size:14px; padding:8px;"
)
STYLE_BTN_SECONDARY = (
    "background:white; color:#1e293b; font-weight:bold;"
    "border:2px solid #1e293b; border-radius:8px; font-size:13px;"
)


# ─────────────────────────────────────────────────────────────
# Matplotlib canvas
# ─────────────────────────────────────────────────────────────

class MplCanvas(FigureCanvas):
    def __init__(self, w=6, h=4, dpi=100):
        fig    = Figure(figsize=(w, h), dpi=dpi, facecolor="#f8fafc")
        self.ax = fig.add_subplot(111)
        super().__init__(fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)


# ─────────────────────────────────────────────────────────────
# Pages
# ─────────────────────────────────────────────────────────────

class LoginPage(QWidget):
    def __init__(self, main_win: "MainWindow") -> None:
        super().__init__()
        self._main = main_win
        self._build()

    def _build(self) -> None:
        self.setStyleSheet("background:white;")
        outer = QVBoxLayout(self)
        outer.setAlignment(Qt.AlignCenter)

        card = QFrame()
        card.setFixedWidth(380)
        card.setStyleSheet(
            "background:#f8fafc; border:2px solid #1e293b;"
            "border-radius:14px;"
        )
        v = QVBoxLayout(card)
        v.setSpacing(16)
        v.setContentsMargins(36, 36, 36, 36)

        title = QLabel("EMPLOYEE MONITOR")
        title.setFont(QFont("Georgia", 18, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color:#1e293b;")
        v.addWidget(title)

        sub = QLabel("Engagement & Productivity Tracking")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("color:#64748b; font-size:12px;")
        v.addWidget(sub)

        self._user_in = QLineEdit()
        self._user_in.setPlaceholderText("Username")
        self._user_in.setFixedHeight(44)
        self._user_in.setStyleSheet(
            "border:1.5px solid #cbd5e1; border-radius:8px;"
            "padding:6px; font-size:14px; color:#1e293b;"
        )
        v.addWidget(self._user_in)

        self._pass_in = QLineEdit()
        self._pass_in.setPlaceholderText("Password")
        self._pass_in.setEchoMode(QLineEdit.Password)
        self._pass_in.setFixedHeight(44)
        self._pass_in.setStyleSheet(self._user_in.styleSheet())
        v.addWidget(self._pass_in)
        self._pass_in.returnPressed.connect(self._login)

        btn_login = QPushButton("SIGN IN")
        btn_login.setFixedHeight(48)
        btn_login.setStyleSheet(STYLE_BTN_PRIMARY)
        btn_login.clicked.connect(self._login)
        v.addWidget(btn_login)

        btn_dash = QPushButton("VIEW DASHBOARD")
        btn_dash.setFixedHeight(36)
        btn_dash.setStyleSheet(STYLE_BTN_SECONDARY)
        btn_dash.clicked.connect(self._main.show_dashboard)
        v.addWidget(btn_dash)

        outer.addWidget(card)

    def _login(self) -> None:
        user = self._user_in.text().strip()
        pw   = self._pass_in.text()
        if not user:
            QMessageBox.warning(self, "Error", "Username cannot be empty.")
            return
        if get_user(user, pw):
            self._main.show_monitor(user)
        else:
            create_user(user, pw)
            QMessageBox.information(
                self, "Account Created",
                f"Welcome, {user}! Your account has been created."
            )
            self._main.show_monitor(user)


# ─────────────────────────────────────────────────────────────

class MonitorPage(QWidget):
    def __init__(self, main_win: "MainWindow", username: str) -> None:
        super().__init__()
        self._main       = main_win
        self._username   = username
        self._session_id = create_session(username)
        self._cam_th:    CameraThread | None = None
        self._scr_th:    ScreenThread | None = None
        self._active_app = ""
        self._last_status = ""
        self._last_liveness = 0
        self._build()
        self._start_threads()

    def _build(self) -> None:
        self.setStyleSheet("background:#f1f5f9;")
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # ── LEFT: feeds ───────────────────────────────────────
        left = QVBoxLayout()

        # Webcam
        cam_card = QFrame()
        cam_card.setStyleSheet("background:#000; border-radius:8px;")
        cam_v = QVBoxLayout(cam_card)
        cam_label = QLabel("WEBCAM")
        cam_label.setStyleSheet("color:#94a3b8; font-size:11px; padding:4px;")
        self._cam_lbl = QLabel()
        self._cam_lbl.setAlignment(Qt.AlignCenter)
        self._cam_lbl.setMinimumSize(480, 300)
        self._cam_lbl.setStyleSheet("background:#111;")
        cam_v.addWidget(cam_label)
        cam_v.addWidget(self._cam_lbl)
        left.addWidget(cam_card, stretch=3)

        # Screen
        scr_card = QFrame()
        scr_card.setStyleSheet("background:#000; border-radius:8px;")
        scr_v = QVBoxLayout(scr_card)
        scr_label = QLabel("SCREEN ACTIVITY")
        scr_label.setStyleSheet("color:#94a3b8; font-size:11px; padding:4px;")
        self._scr_lbl = QLabel()
        self._scr_lbl.setAlignment(Qt.AlignCenter)
        self._scr_lbl.setMinimumSize(480, 200)
        self._scr_lbl.setStyleSheet("background:#000;")
        self._app_lbl = QLabel("Active app: —")
        self._app_lbl.setStyleSheet("color:#94a3b8; font-size:11px; padding:4px;")
        scr_v.addWidget(scr_label)
        scr_v.addWidget(self._scr_lbl)
        scr_v.addWidget(self._app_lbl)
        left.addWidget(scr_card, stretch=2)

        # STOP button
        btn_stop = QPushButton("⏹  END SESSION")
        btn_stop.setFixedHeight(52)
        btn_stop.setStyleSheet(
            "background:#dc2626; color:white; font-weight:bold;"
            "font-size:15px; border-radius:8px;"
        )
        btn_stop.clicked.connect(self._stop)
        left.addWidget(btn_stop)

        root.addLayout(left, stretch=3)

        # ── RIGHT: stats panel ────────────────────────────────
        panel = QFrame()
        panel.setFixedWidth(280)
        panel.setStyleSheet(
            "background:white; border:1px solid #e2e8f0; border-radius:10px;"
        )
        pv = QVBoxLayout(panel)
        pv.setContentsMargins(18, 18, 18, 18)
        pv.setSpacing(14)

        pv.addWidget(self._stat_label(f"👤  {self._username}", 15, bold=True))
        pv.addWidget(self._sep())

        pv.addWidget(self._stat_label("Current Time", 11, color="#64748b"))
        self._clock_lbl = QLabel("00:00:00")
        self._clock_lbl.setFont(QFont("Courier New", 22, QFont.Bold))
        self._clock_lbl.setStyleSheet("color:#4f46e5;")
        pv.addWidget(self._clock_lbl)

        pv.addWidget(self._stat_label("Focus Time", 11, color="#64748b"))
        self._timer_lbl = QLabel("00:00:00")
        self._timer_lbl.setFont(QFont("Courier New", 22, QFont.Bold))
        self._timer_lbl.setStyleSheet("color:#10b981;")
        pv.addWidget(self._timer_lbl)

        pv.addWidget(self._sep())
        self._status_lbl   = QLabel("Status: —")
        self._liveness_lbl = QLabel("Liveness: —")
        self._challenge_lbl = QLabel("")
        self._challenge_lbl.setWordWrap(True)
        self._challenge_lbl.setStyleSheet("color:#d97706; font-weight:bold;")
        for w in (self._status_lbl, self._liveness_lbl, self._challenge_lbl):
            pv.addWidget(w)

        pv.addStretch()
        root.addWidget(panel)

        # Clock timer
        self._clock_timer = QTimer()
        self._clock_timer.timeout.connect(
            lambda: self._clock_lbl.setText(datetime.now().strftime("%H:%M:%S"))
        )
        self._clock_timer.start(1000)

    def _sep(self) -> QFrame:
        f = QFrame()
        f.setFrameShape(QFrame.HLine)
        f.setStyleSheet("color:#e2e8f0;")
        return f

    @staticmethod
    def _stat_label(text, size=13, bold=False, color="#1e293b") -> QLabel:
        lbl = QLabel(text)
        lbl.setFont(QFont("Arial", size, QFont.Bold if bold else QFont.Normal))
        lbl.setStyleSheet(f"color:{color};")
        return lbl

    def _start_threads(self) -> None:
        self._cam_th = CameraThread()
        self._cam_th.frame_signal.connect(self._on_frame)
        self._cam_th.data_signal.connect(self._on_data)
        self._cam_th.start()

        self._scr_th = ScreenThread(self._session_id)
        self._scr_th.screen_signal.connect(self._on_screen)
        self._scr_th.window_signal.connect(self._on_window)
        self._scr_th.start()

    @pyqtSlot(QImage)
    def _on_frame(self, img: QImage) -> None:
        px = QPixmap.fromImage(img).scaled(
            self._cam_lbl.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self._cam_lbl.setPixmap(px)

    @pyqtSlot(QImage)
    def _on_screen(self, img: QImage) -> None:
        px = QPixmap.fromImage(img).scaled(
            self._scr_lbl.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self._scr_lbl.setPixmap(px)

    @pyqtSlot(str, str)
    def _on_window(self, title: str, category: str) -> None:
        self._active_app = title
        short = title[:42] + "…" if len(title) > 42 else title
        self._app_lbl.setText(f"Active app: {short}  [{category}]")

    @pyqtSlot(str, str, int, str)
    def _on_data(self, timer: str, status: str, liveness: int, ch: str) -> None:
        self._timer_lbl.setText(timer)
        self._last_status   = status
        self._last_liveness = liveness

        color_map = {
            "Focused":    "#10b981",
            "Drowsy":     "#f59e0b",
            "Distracted": "#ef4444",
            "Spoof":      "#dc2626",
        }
        col = color_map.get(status, "#64748b")
        self._status_lbl.setText(f"Status: {status}")
        self._status_lbl.setStyleSheet(f"color:{col}; font-weight:bold; font-size:14px;")

        self._liveness_lbl.setText(f"Liveness: {liveness}%")
        self._challenge_lbl.setText(ch)

    def _stop(self) -> None:
        reply = QMessageBox.question(
            self, "End Session?", "Are you sure you want to end the session?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self._clock_timer.stop()
        if self._cam_th:
            self._cam_th.stop()
        if self._scr_th:
            self._scr_th.stop()

        total_real = getattr(self._cam_th, "total_real_duration", 0.0)
        focused    = getattr(self._cam_th, "focused_duration",    0.0)
        prod_s, _, prod_pct = calculate_productivity(self._session_id)

        close_session(
            self._session_id,
            total_real, focused, self._last_liveness,
            self._active_app, self._last_status,
            prod_s, prod_pct,
        )

        self._main.show_report(
            self._session_id,
            self._username,
            total_real,
            focused,
            prod_pct,
            self._last_liveness,
            self._last_status,
        )


# ─────────────────────────────────────────────────────────────

class ReportPage(QWidget):
    def __init__(
        self,
        main_win: "MainWindow",
        session_id: int,
        username: str,
        total_real: float,
        focused: float,
        prod_pct: float,
        liveness: int,
        final_status: str,
    ) -> None:
        super().__init__()
        self._main = main_win
        self._build(session_id, username, total_real, focused,
                    prod_pct, liveness, final_status)

    def _build(
        self, session_id, username, total_real,
        focused, prod_pct, liveness, final_status,
    ) -> None:
        self.setStyleSheet("background:#f8fafc;")
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 20, 28, 20)
        root.setSpacing(16)

        # Header
        hdr = QLabel(f"SESSION REPORT — {username.upper()}")
        hdr.setFont(QFont("Georgia", 20, QFont.Bold))
        hdr.setAlignment(Qt.AlignCenter)
        hdr.setStyleSheet("color:#1e293b; padding:8px;")
        root.addWidget(hdr)

        # Summary cards
        cards_row = QHBoxLayout()
        for label, value, color in [
            ("Total Work Time",    _fmt(total_real), "#334155"),
            ("Focused Time",       _fmt(focused),    "#059669"),
            ("Productivity Score", f"{prod_pct:.1f}%", "#d97706"),
            ("Final Status",       final_status,     "#4f46e5"),
        ]:
            card = QFrame()
            card.setStyleSheet(STYLE_CARD)
            cv = QVBoxLayout(card)
            lbl = QLabel(label)
            lbl.setStyleSheet("color:#64748b; font-size:12px;")
            val = QLabel(value)
            val.setFont(QFont("Courier New", 17, QFont.Bold))
            val.setStyleSheet(f"color:{color};")
            cv.addWidget(lbl)
            cv.addWidget(val)
            cards_row.addWidget(card)
        root.addLayout(cards_row)

        # Table
        tbl_title = QLabel("APP USAGE LOG")
        tbl_title.setStyleSheet("font-weight:bold; color:#1e293b; font-size:13px;")
        root.addWidget(tbl_title)

        self._table = QTableWidget()
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["Time", "Application", "Category", "Duration (s)"])
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._table.setAlternatingRowColors(True)
        self._table.setStyleSheet(
            "background:white; border-radius:8px;"
            "gridline-color:#e2e8f0; font-size:13px;"
            "alternate-background-color:#f8fafc;"
        )
        self._load_table(session_id)
        root.addWidget(self._table)

        # Back button
        btn = QPushButton("DONE — Back to Login")
        btn.setFixedHeight(52)
        btn.setStyleSheet(STYLE_BTN_PRIMARY)
        btn.clicked.connect(self._main.show_login)
        root.addWidget(btn, alignment=Qt.AlignRight)

    def _load_table(self, session_id: int) -> None:
        rows = get_logs_for_session(session_id)
        self._table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            try:
                ts = datetime.fromisoformat(r["timestamp"]).strftime("%H:%M:%S")
            except Exception:
                ts = r["timestamp"]

            cat   = (r["category"] or "unknown").capitalize()
            items = [
                QTableWidgetItem(ts),
                QTableWidgetItem((r["window_title"] or "")[:55]),
                QTableWidgetItem(cat),
                QTableWidgetItem(str(r["duration_s"])),
            ]

            # Color-code category column
            if r["category"] == "productive":
                items[2].setBackground(QColor("#ecfdf5"))
                items[2].setForeground(QColor("#047857"))
            elif r["category"] == "non-productive":
                items[2].setBackground(QColor("#fef2f2"))
                items[2].setForeground(QColor("#b91c1c"))

            for j, item in enumerate(items):
                self._table.setItem(i, j, item)


# ─────────────────────────────────────────────────────────────

class DashboardPage(QWidget):
    def __init__(self, main_win: "MainWindow") -> None:
        super().__init__()
        self._main = main_win
        self._build()

    def _build(self) -> None:
        self.setStyleSheet("background:#f8fafc;")
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 16, 24, 16)

        hdr = QLabel("TODAY'S PRODUCTIVITY DASHBOARD")
        hdr.setFont(QFont("Georgia", 16, QFont.Bold))
        hdr.setAlignment(Qt.AlignCenter)
        hdr.setStyleSheet("color:#1e293b; padding:8px;")
        root.addWidget(hdr)

        self._canvas = MplCanvas(w=9, h=5, dpi=100)
        root.addWidget(self._canvas)

        btn_row = QHBoxLayout()
        for label, slot in [
            ("↻ Refresh", self._plot),
            ("← Back",    self._main.show_login),
        ]:
            btn = QPushButton(label)
            btn.setFixedHeight(38)
            btn.setStyleSheet(STYLE_BTN_SECONDARY)
            btn.clicked.connect(slot)
            btn_row.addWidget(btn)
        root.addLayout(btn_row)

        self._plot()

    def _plot(self) -> None:
        rows = get_today_app_usage()
        self._canvas.ax.clear()
        self._canvas.figure.set_facecolor("#f8fafc")
        self._canvas.ax.set_facecolor("#f8fafc")

        if rows:
            labels = [r[0][:40] if r[0] else "Unknown" for r in rows[:12]]
            values = [r[1] / 60.0 for r in rows[:12]]
            bars = self._canvas.ax.barh(labels[::-1], values[::-1],
                                        color="#3b82f6", height=0.6)
            self._canvas.ax.set_xlabel("Minutes", color="#334155")
            self._canvas.ax.set_title(
                f"Top Applications — {datetime.now().strftime('%Y-%m-%d')}",
                color="#1e293b", fontsize=12,
            )
            for spine in self._canvas.ax.spines.values():
                spine.set_edgecolor("#e2e8f0")
        else:
            self._canvas.ax.text(0.5, 0.5, "No data for today.",
                                 ha="center", va="center", color="#94a3b8")

        self._canvas.ax.tick_params(colors="#334155")
        self._canvas.draw()


# ─────────────────────────────────────────────────────────────
# Main Window
# ─────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Employee Engagement Monitor")
        self.resize(1400, 800)
        self.setStyleSheet("background:white;")

        self._stack = QStackedWidget()
        self.setCentralWidget(self._stack)

        self._login_page = LoginPage(self)
        self._stack.addWidget(self._login_page)

        self._monitor_page:  MonitorPage   | None = None
        self._report_page:   ReportPage    | None = None
        self._dashboard_page: DashboardPage | None = None

    def show_login(self) -> None:
        self.showNormal()
        self.resize(1400, 800)
        self._stack.setCurrentWidget(self._login_page)

    def show_monitor(self, username: str) -> None:
        if self._monitor_page:
            self._stack.removeWidget(self._monitor_page)
            self._monitor_page.deleteLater()
        self._monitor_page = MonitorPage(self, username)
        self._stack.addWidget(self._monitor_page)
        self._stack.setCurrentWidget(self._monitor_page)

    def show_report(
        self, session_id, username, total_real,
        focused, prod_pct, liveness, final_status,
    ) -> None:
        if self._report_page:
            self._stack.removeWidget(self._report_page)
            self._report_page.deleteLater()
        self._report_page = ReportPage(
            self, session_id, username,
            total_real, focused, prod_pct, liveness, final_status,
        )
        self._stack.addWidget(self._report_page)
        self._stack.setCurrentWidget(self._report_page)
        self.showMaximized()

    def show_dashboard(self) -> None:
        if self._dashboard_page:
            self._stack.removeWidget(self._dashboard_page)
            self._dashboard_page.deleteLater()
        self._dashboard_page = DashboardPage(self)
        self._stack.addWidget(self._dashboard_page)
        self._stack.setCurrentWidget(self._dashboard_page)


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

def main() -> None:
    init_db()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
