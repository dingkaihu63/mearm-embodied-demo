"""
RUA 版本 — Flask + SocketIO 单屏研究控制台
==========================================
页面: templates/rua.html (左: 单路视觉 + 四关节仪表盘, 右: RUA 思维链/物理回执流,
      顶: E-STOP / HOME / 模式开关, 底: 任务输入 + 最大步数 + 导出日志)

状态推送: SocketIO 事件 `rua_state`; 同时保留 GET /api/state 轮询兜底.
所有指令走 HTTP POST (fetch), 前端不依赖任何外部 CDN.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from typing import Optional

from flask import Flask, Response, jsonify, render_template, request
from flask_socketio import SocketIO, emit

from . import config as cfg
from .hardware import ArmHardware
from .harness import RuaHarness, tool_specs
from .loop import TaskRunner
from .memory import ReflectionMemory
from .vlm import VLMClient, VLMError
from .vision import CameraStream, draw_overlay, encode_jpeg, frame_diff, frame_to_b64


# ══════════════════════════════════════════════════════════════════════════════
# 视觉适配层: 把 CameraStream 包装成 TaskRunner 需要的接口
# ══════════════════════════════════════════════════════════════════════════════

class VisionAdapter:
    def __init__(self, camera: CameraStream):
        self.camera = camera

    def raw(self):
        return self.camera.read()

    def overlay(self, joints: dict, *, status: str = "STABLE", step: Optional[int] = None,
                estop: bool = False, enabled: bool = True):
        return draw_overlay(self.raw(), joints, status=status, step=step,
                            estop=estop, enabled=enabled)

    @staticmethod
    def b64(frame) -> str:
        return frame_to_b64(frame, quality=82)

    @staticmethod
    def diff(prev, curr) -> float:
        return frame_diff(prev, curr)

    def describe(self) -> dict:
        return {"camera_ok": self.camera.is_open, "error": self.camera.last_error}


class _UnavailableVLM:
    """VLM 初始化失败时的占位, 让人工调试模式仍可使用."""
    def __init__(self, error: str):
        self.error = error

    def describe(self) -> dict:
        return {"provider": "none", "model": "—", "base_url": "", "vision_model": "—",
                "vision_base_url": "", "error": self.error}

    def decide(self, *args, **kwargs):
        raise VLMError(f"VLM 不可用: {self.error}")

    def reflect(self, *args, **kwargs):
        return []


# ══════════════════════════════════════════════════════════════════════════════
# 应用装配
# ══════════════════════════════════════════════════════════════════════════════

def create_app(*, port: Optional[str] = None, cam: int = cfg.CAMERA_INDEX,
               ip_cam: Optional[str] = None, simulate: bool = False):
    app = Flask(__name__, template_folder="../templates")
    app.config["SECRET_KEY"] = "mearm-rua-console"
    socketio = SocketIO(app, async_mode="threading", cors_allowed_origins="*")

    hardware = ArmHardware(port=port, simulate=simulate)
    camera = CameraStream(index=cam, url=ip_cam)
    camera.start()
    vision = VisionAdapter(camera)
    memory = ReflectionMemory()
    harness = RuaHarness(hardware)

    vlm = None
    vlm_error = ""
    try:
        vlm = VLMClient()
    except Exception as exc:
        vlm_error = str(exc)
    vlm_obj = vlm if vlm is not None else _UnavailableVLM(vlm_error)

    wake = threading.Event()

    def notify(_snap: Optional[dict] = None) -> None:
        wake.set()

    runner = TaskRunner(harness, vlm_obj, memory, vision, on_update=notify)

    def build_state() -> dict:
        snap = runner.snapshot()
        snap.update({
            "hardware": hardware.describe(),
            "vlm": vlm_obj.describe(),
            "vision": vision.describe(),
            "reflections": memory.snapshot(),
            "safety": harness.describe_safety(),
            "tools": tool_specs(),
            "serial_log": hardware.serial_log()[-24:],
            "config": {
                "default_task": cfg.DEFAULT_TASK,
                "grid_cols": cfg.GRID_COLS,
                "grid_rows": cfg.GRID_ROWS,
                "max_step_deg": cfg.MAX_STEP_DEG,
                "soft_limits": {k: list(v) for k, v in cfg.SOFT_LIMITS.items()},
                "max_steps_cap": cfg.MAX_STEPS_CAP,
            },
        })
        return snap

    # ── SocketIO ──────────────────────────────────────────────────────
    @socketio.on("connect")
    def _on_connect():
        emit("rua_state", build_state())

    def broadcast_loop() -> None:
        while True:
            wake.wait(timeout=0.9)
            wake.clear()
            try:
                if not runner.running and hardware.connected:
                    hardware.query_status()
                socketio.emit("rua_state", build_state())
            except Exception:
                pass

    threading.Thread(target=broadcast_loop, daemon=True, name="rua-broadcast").start()

    # ── 页面 & 视频流 ─────────────────────────────────────────────────
    @app.route("/")
    def index():
        return render_template("rua.html", default_task=cfg.DEFAULT_TASK)

    def _mjpeg(overlay: bool):
        while True:
            frame = vision.raw()
            if overlay:
                snap_state = runner.snapshot()
                status = "MOVING" if snap_state.get("running") else "STABLE"
                frame = draw_overlay(frame, snap_state.get("joints"), status=status,
                                     step=snap_state.get("step") or None,
                                     estop=bool(snap_state.get("estop_latched")))
            jpg = encode_jpeg(frame, cfg.JPEG_QUALITY)
            if jpg:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            time.sleep(0.04)

    @app.route("/video/raw")
    def video_raw():
        return Response(_mjpeg(False), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/video/overlay")
    def video_overlay():
        return Response(_mjpeg(True), mimetype="multipart/x-mixed-replace; boundary=frame")

    # ── 状态 & 导出 ───────────────────────────────────────────────────
    @app.route("/api/state")
    def api_state():
        return jsonify(build_state())

    @app.route("/api/export")
    def api_export():
        state = build_state()
        payload = {
            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": state.get("vlm"),
            "task": state.get("task"),
            "result": state.get("result"),
            "steps": state.get("steps"),
            "reflections": state.get("reflections"),
            "safety": state.get("safety"),
        }
        resp = Response(json.dumps(payload, ensure_ascii=False, indent=2),
                        mimetype="application/json; charset=utf-8")
        resp.headers["Content-Disposition"] = "attachment; filename=rua_trace.json"
        return resp

    # ── 任务控制 ──────────────────────────────────────────────────────
    def _body() -> dict:
        return request.get_json(silent=True) or {}

    @app.route("/api/task/start", methods=["POST"])
    def api_start():
        b = _body()
        ok, err = runner.start(b.get("task", ""), b.get("max_steps"), b.get("mode"))
        wake.set()
        return jsonify({"ok": ok, "error": err})

    @app.route("/api/task/stop", methods=["POST"])
    def api_stop():
        runner.stop()
        return jsonify({"ok": True})

    @app.route("/api/step/approve", methods=["POST"])
    def api_approve():
        b = _body()
        ok = runner.approve(bool(b.get("approved", False)))
        wake.set()
        return jsonify({"ok": ok})

    @app.route("/api/mode", methods=["POST"])
    def api_mode():
        mode = _body().get("mode", "step")
        ok = runner.set_mode(mode)
        wake.set()
        return jsonify({"ok": ok, "mode": runner.mode})

    @app.route("/api/estop", methods=["POST"])
    def api_estop():
        receipt = runner.estop()
        wake.set()
        return jsonify({"ok": True, "receipt": receipt})

    @app.route("/api/home", methods=["POST"])
    def api_home():
        receipt = runner.home_now()
        wake.set()
        return jsonify({"ok": receipt.get("status") == "executed", "receipt": receipt})

    @app.route("/api/manual/jog", methods=["POST"])
    def api_manual_jog():
        b = _body()
        try:
            delta = float(b.get("delta", 0))
        except (TypeError, ValueError):
            delta = 0.0
        receipt = runner.manual_jog(str(b.get("joint", "")), delta)
        wake.set()
        return jsonify({"ok": receipt.get("status") in ("executed", "interrupted_by_estop"),
                        "receipt": receipt})

    @app.route("/api/manual/gripper", methods=["POST"])
    def api_manual_gripper():
        receipt = runner.manual_gripper(str(_body().get("state", "open")))
        wake.set()
        return jsonify({"ok": receipt.get("status") == "executed", "receipt": receipt})

    # ── 物理反思经验本 ────────────────────────────────────────────────
    @app.route("/api/reflections", methods=["GET", "POST"])
    def api_reflections():
        if request.method == "POST":
            b = _body()
            if "lessons" in b:
                memory.replace_all(b.get("lessons") or [])
            elif b.get("text"):
                memory.add(str(b["text"]), source_task="manual")
            wake.set()
        return jsonify(memory.snapshot())

    @app.route("/api/reflections/clear", methods=["POST"])
    def api_reflections_clear():
        memory.clear()
        wake.set()
        return jsonify(memory.snapshot())

    return app, socketio, runner, hardware, camera


# ══════════════════════════════════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════════════════════════════════

def _auto_detect_cam() -> int:
    try:
        import cv2
        for idx in range(4):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                cap.release()
                return idx
            cap.release()
    except Exception:
        pass
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="MeArm RUA 极简研究原型 — 控制台")
    parser.add_argument("--port", default=None, help="Arduino 串口 (如 COM3); 省略则模拟模式")
    parser.add_argument("--sim", action="store_true", help="强制模拟模式 (不连接串口)")
    parser.add_argument("--cam", default=str(cfg.CAMERA_INDEX),
                        help="摄像头索引 (默认 0, 可用 auto 自动搜索)")
    parser.add_argument("--ip-cam", default=None, help="手机 IP 摄像头 URL")
    parser.add_argument("--host", default=cfg.WEB_HOST, help="绑定地址 (默认 0.0.0.0)")
    parser.add_argument("--web-port", type=int, default=cfg.WEB_PORT, help="Web 端口 (默认 5000)")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    cam = _auto_detect_cam() if args.cam == "auto" else int(args.cam)
    app, socketio, runner, hardware, camera = create_app(
        port=None if args.sim else args.port, cam=cam, ip_cam=args.ip_cam, simulate=args.sim,
    )

    print("""
    ╔══════════════════════════════════════════════════╗
    ║   🤖 MeArm RUA — Robot-Use Agent 极简研究原型     ║
    ║   Safe Hardware Harness · Single VLM Loop        ║
    ╚══════════════════════════════════════════════════╝
    """)
    print(f"  🌐 控制台: http://localhost:{args.web_port}")
    print(f"  🔌 硬件:   {'模拟模式' if hardware.simulated else hardware.port}")
    print(f"  🧠 模型:   {cfg.VLM_PROVIDER} / {cfg.VLM_MODEL}  (视觉: {cfg.VLM_VISION_MODEL})")
    print("  按 Ctrl+C 退出\n")

    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://localhost:{args.web_port}")).start()
    try:
        socketio.run(app, host=args.host, port=args.web_port, debug=False,
                     allow_unsafe_werkzeug=True)
    except KeyboardInterrupt:
        print("\n正在关闭…")
    finally:
        camera.close()
        hardware.close()


if __name__ == "__main__":
    main()
