"""
RUA 版本 — 视觉采集 + 轻量视觉外骨骼 (Visual Prompting Overlay)
================================================================
纯 OpenCV / CPU, 不做任何深度学习检测:
  - CameraStream: 后台线程持续抓帧 (USB 摄像头 / IP 摄像头)
  - draw_overlay: 在画面上叠加
      · 6×4 半透明网格标尺, 格子编号 A1..F4 (列 A-F 左→右, 行 1-4 上→下)
      · 画面底边的四关节角度 + 安全余量角标
      · 顶边状态角标 (STABLE / MOVING / E-STOP)
  - frame_diff: 动作前后画面变化比例 (判断舵机是否卡死/空转)
"""
from __future__ import annotations

import base64
import threading
import time
from typing import Optional

from . import config as cfg

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None
    np = None


class CameraStream:
    """后台抓帧线程; 摄像头打不开时返回占位帧, 不阻塞服务."""

    def __init__(self, index: int = cfg.CAMERA_INDEX, url: Optional[str] = None):
        self.index = index
        self.url = url
        self._cap = None
        self._frame = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.ok = False
        self.last_error = ""

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                src = self.url if self.url else self.index
                try:
                    self._cap = cv2.VideoCapture(src)
                    if self.url:
                        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    else:
                        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.FRAME_WIDTH)
                        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)
                except Exception as exc:
                    self.last_error = str(exc)
                    self._cap = None
                if self._cap is None or not self._cap.isOpened():
                    self.ok = False
                    time.sleep(1.5)
                    continue
                self.ok = True
                self.last_error = ""
            grabbed, frame = self._cap.read()
            if not grabbed or frame is None:
                self.ok = False
                time.sleep(0.05)
                continue
            with self._lock:
                self._frame = frame
            time.sleep(0.01)

    def read(self):
        with self._lock:
            if self._frame is not None:
                return self._frame.copy()
        return placeholder(self.last_error or "NO CAMERA")

    @property
    def is_open(self) -> bool:
        return bool(self.ok)

    def close(self) -> None:
        self._running = False
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


# ══════════════════════════════════════════════════════════════════════════════
# 占位帧 / 编码
# ══════════════════════════════════════════════════════════════════════════════

def placeholder(text: str = "NO CAMERA"):
    img = np.full((cfg.FRAME_HEIGHT, cfg.FRAME_WIDTH, 3), 28, dtype=np.uint8)
    cv2.putText(img, text, (40, cfg.FRAME_HEIGHT // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (190, 190, 190), 2, cv2.LINE_AA)
    return img


def encode_jpeg(frame, quality: int = cfg.JPEG_QUALITY) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return b""
    return buf.tobytes()


def frame_to_b64(frame, quality: int = 82) -> str:
    return base64.b64encode(encode_jpeg(frame, quality)).decode("ascii")


def frame_diff(prev, curr) -> float:
    """动作前后画面变化比例 (0.0-1.0): 灰度绝对差 > 12 的像素占比."""
    if prev is None or curr is None:
        return 0.0
    try:
        a = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        if a.shape != b.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]))
        # 降采样后比较, 抑制传感器噪声
        a = cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, (b.shape[1] // 2, b.shape[0] // 2), interpolation=cv2.INTER_AREA)
        diff = cv2.absdiff(a, b)
        changed = int((diff > 12).sum())
        total = max(1, diff.shape[0] * diff.shape[1])
        return round(changed / total, 5)
    except Exception:
        return 0.0


# ══════════════════════════════════════════════════════════════════════════════
# 视觉提示叠加
# ══════════════════════════════════════════════════════════════════════════════

_COL_BG = (18, 20, 24)
_COL_GRID = (235, 235, 235)
_COL_OK = (120, 220, 130)
_COL_WARN = (60, 190, 250)
_COL_DANGER = (70, 70, 240)
_COL_TEXT = (240, 240, 240)


def _safety_color_margin(joint: str, value: int) -> tuple[tuple[int, int, int], float]:
    """返回 (颜色, 余量比例 0-1): 越靠近软限位越红."""
    lo, hi = cfg.SOFT_LIMITS[joint]
    span = max(1, hi - lo)
    margin = min(value - lo, hi - value) / (span / 2.0)
    margin = max(0.0, min(1.0, margin))
    if margin < 0.12:
        return _COL_DANGER, margin
    if margin < 0.3:
        return _COL_WARN, margin
    return _COL_OK, margin


def draw_overlay(frame, joints: Optional[dict] = None, *,
                 status: str = "STABLE", step: Optional[int] = None,
                 estop: bool = False, enabled: bool = True):
    """在画面上叠加网格标尺 + 关节 HUD; 纯 CPU 毫秒级."""
    if not enabled:
        return frame.copy()
    img = frame.copy()
    h, w = img.shape[:2]
    joints = joints or dict(cfg.HOME_ANGLES)

    # ── 半透明网格 (6×4) ─────────────────────────────────────────────
    layer = img.copy()
    cols, rows = cfg.GRID_COLS, cfg.GRID_ROWS
    for c in range(1, cols):
        x = int(w * c / cols)
        cv2.line(layer, (x, 0), (x, h), _COL_GRID, 1, cv2.LINE_AA)
    for r in range(1, rows):
        y = int(h * r / rows)
        cv2.line(layer, (0, y), (w, y), _COL_GRID, 1, cv2.LINE_AA)
    img = cv2.addWeighted(layer, 0.28, img, 0.72, 0)

    # 格子编号 (A1..F4)
    for c in range(cols):
        for r in range(rows):
            x0 = int(w * c / cols)
            y0 = int(h * r / rows)
            label = f"{chr(ord('A') + c)}{r + 1}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            lx, ly = x0 + 6, y0 + 6
            cv2.rectangle(img, (lx, ly), (lx + tw + 8, ly + th + 8), _COL_BG, -1)
            cv2.putText(img, label, (lx + 4, ly + th + 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, _COL_TEXT, 1, cv2.LINE_AA)
    # 列/行轴标尺
    for c in range(cols):
        cx = int(w * (c + 0.5) / cols)
        cv2.putText(img, chr(ord('A') + c), (cx - 6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, _COL_TEXT, 1, cv2.LINE_AA)
    for r in range(rows):
        cy = int(h * (r + 0.5) / rows)
        cv2.putText(img, str(r + 1), (6, cy + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, _COL_TEXT, 1, cv2.LINE_AA)

    # ── 底部 HUD: 四关节角度 + 安全余量 ──────────────────────────────
    hud_h = 58
    bar = img.copy()
    cv2.rectangle(bar, (0, h - hud_h), (w, h), _COL_BG, -1)
    img = cv2.addWeighted(bar, 0.82, img, 0.18, 0)
    seg = w // 4
    for i, joint in enumerate(cfg.JOINTS):
        val = int(joints.get(joint, cfg.HOME_ANGLES[joint]))
        lo, hi = cfg.SOFT_LIMITS[joint]
        color, margin = _safety_color_margin(joint, val)
        x0 = i * seg + 10
        cv2.putText(img, cfg.JOINT_CN.get(joint, joint), (x0, h - hud_h + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (185, 190, 200), 1, cv2.LINE_AA)
        cv2.putText(img, f"{val}°", (x0 + 46, h - hud_h + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        # 安全余量条: 软限位区间 [lo, hi], 当前值位置
        bx0, bx1 = x0, x0 + seg - 24
        by = h - 16
        cv2.line(img, (bx0, by), (bx1, by), (75, 80, 90), 4, cv2.LINE_AA)
        span = max(1, hi - lo)
        pos = bx0 + int((bx1 - bx0) * max(0.0, min(1.0, (val - lo) / span)))
        cv2.line(img, (bx0, by), (pos, by), color, 4, cv2.LINE_AA)
        cv2.circle(img, (pos, by), 4, _COL_TEXT, -1, cv2.LINE_AA)
        cv2.putText(img, f"余量{int(margin * 100)}%", (bx1 - 72, h - hud_h + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)

    # ── 顶部角标: 状态 / 步号 ──────────────────────────────────────────
    badge = "E-STOP" if estop else status.upper()
    badge_col = _COL_DANGER if estop else (_COL_WARN if status.upper() == "MOVING" else _COL_OK)
    (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
    bx1 = w - 12
    bx0 = bx1 - bw - 18
    cv2.rectangle(img, (bx0, 8), (bx1, 8 + bh + 12), _COL_BG, -1)
    cv2.rectangle(img, (bx0, 8), (bx1, 8 + bh + 12), badge_col, 1)
    cv2.putText(img, badge, (bx0 + 9, 8 + bh + 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, badge_col, 2, cv2.LINE_AA)
    if step is not None:
        t = f"STEP {step}"
        cv2.putText(img, t, (10, h - hud_h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, _COL_TEXT, 1, cv2.LINE_AA)
    return img
