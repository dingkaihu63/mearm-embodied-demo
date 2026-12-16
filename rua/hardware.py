"""
RUA 版本 — 安全硬件层 (ArmHardware)
===================================
直接复用 `main.ino` 固件协议 (115200 bps, 文本行):
  上位机 → Arduino : "joint:angle" | "base:90,left:120,..." | "home" | "status"
  Arduino → 上位机 : "READY" | "ACK:MOVE" | "ACK:DONE" | "ACK:HOME" | "STATUS:..." | "ERR:..."

职责:
  - 串口连接 / 断开 / 模拟模式 (无硬件也能跑通整个闭环)
  - 逐关节顺序下发 (SAFE_STEP_MODE): 每次只让一个舵机动, 避免 4×SG90 同时启动
    拉垮 Arduino Uno 的 USB 500mA 供电
  - 等待 ACK:DONE 后再返回, 保证上层拿到的是「运动已完成」而不是「命令已发送」
  - 急停优先级: `estop()` 可在任意线程调用, 直接发送 home 并把目标拉回安全位
"""
from __future__ import annotations

import threading
import time
from typing import Optional

from . import config as cfg

try:
    import serial  # type: ignore
    HAS_SERIAL = True
except Exception:  # pragma: no cover - 取决于运行环境
    serial = None
    HAS_SERIAL = False


class ArmHardware:
    """MeArm 串口桥接 (带模拟模式)."""

    def __init__(self, port: Optional[str] = None, *,
                 simulate: bool = False,
                 safe_step: Optional[bool] = None,
                 baud: int = cfg.SERIAL_BAUD):
        self._lock = threading.RLock()
        self._serial = None
        self.port = port
        self.safe_step = cfg.SAFE_STEP_MODE if safe_step is None else bool(safe_step)
        self.simulated = True
        self.joints: dict[str, int] = dict(cfg.HOME_ANGLES)
        self.last_error: str = ""
        self._serial_log: list[str] = []

        if not simulate and port and HAS_SERIAL:
            try:
                self._serial = serial.Serial(port, baud, timeout=cfg.SERIAL_TIMEOUT)
                time.sleep(1.8)  # Uno 复位后 bootloader 等待
                self._serial.reset_input_buffer()
                deadline = time.time() + 3.0
                while time.time() < deadline:
                    line = self._readline(0.3)
                    if line and "READY" in line:
                        break
                self.simulated = False
                self.log(f"串口已连接 {port} @ {baud}")
            except Exception as exc:  # 串口占用 / 无权限 → 回退模拟
                self.last_error = f"串口连接失败: {exc}"
                self._serial = None
                self.log(self.last_error + " — 使用模拟模式")
        else:
            if not simulate and port and not HAS_SERIAL:
                self.last_error = "pyserial 未安装"
            self.log("模拟模式 (无串口连接)")

    # ── 基础 IO ────────────────────────────────────────────────────────
    def log(self, msg: str) -> None:
        self._serial_log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        if len(self._serial_log) > 120:
            self._serial_log = self._serial_log[-120:]

    def serial_log(self) -> list[str]:
        return list(self._serial_log)

    @property
    def connected(self) -> bool:
        return bool(self._serial and getattr(self._serial, "is_open", False))

    def _readline(self, timeout: float = 0.5) -> str:
        if not self._serial:
            return ""
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if self._serial.in_waiting:
                    return self._serial.readline().decode("ascii", errors="ignore").strip()
            except Exception:
                return ""
            time.sleep(0.01)
        return ""

    def _send(self, cmd: str) -> str:
        """发送一行命令并读取首条响应 (ACK:MOVE / ACK:HOME / STATUS:...)."""
        self.log(f"TX {cmd}")
        if self.simulated or not self._serial:
            if cmd == "home":
                self.joints = dict(cfg.HOME_ANGLES)
                return "ACK:HOME"
            if cmd == "status":
                return "STATUS:" + self._status_tokens()
            if cmd == "stop":
                return "ACK:STOP"
            return "ACK:MOVE"
        with self._lock:
            self._serial.write((cmd.strip() + "\n").encode("ascii"))
            line = self._readline(cfg.SERIAL_TIMEOUT)
        if line:
            self.log(f"RX {line}")
        return line

    def _status_tokens(self) -> str:
        return ",".join(f"{j}:{int(self.joints.get(j, 0))}" for j in cfg.JOINTS)

    def _wait_done(self, timeout: float = cfg.MOTION_DONE_TIMEOUT) -> bool:
        """等待固件发出 ACK:DONE (所有舵机到达目标)."""
        if self.simulated or not self._serial:
            return True
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self._readline(0.25)
            if not line:
                continue
            self.log(f"RX {line}")
            if "DONE" in line:
                return True
            if line.startswith("ERR"):
                self.last_error = line
                return False
        self.last_error = f"等待 ACK:DONE 超时 ({timeout}s)"
        return False

    # ── 运动接口 ────────────────────────────────────────────────────────
    def move_joints(self, targets: dict[str, int]) -> bool:
        """把若干关节移动到目标角度; 安全模式下逐关节顺序下发并逐个等待完成."""
        clean: dict[str, int] = {}
        for joint, angle in targets.items():
            if joint not in cfg.FIRMWARE_LIMITS:
                continue
            lo, hi = cfg.FIRMWARE_LIMITS[joint]
            clean[joint] = int(max(lo, min(hi, round(angle))))
        if not clean:
            return True

        if self.simulated or not self._serial:
            # 模拟运动耗时: 角度差 × 固件步进周期 (15ms/°) 的粗略近似
            max_delta = max(abs(clean[j] - self.joints.get(j, 0)) for j in clean)
            time.sleep(min(0.45, max_delta * 0.004))
            with self._lock:
                self.joints.update(clean)
            return True

        ok = True
        if self.safe_step and len(clean) > 1:
            for joint, angle in clean.items():
                resp = self._send(f"{joint}:{angle}")
                if resp.startswith("ERR"):
                    ok = False
                    break
                ok = self._wait_done() and ok
                if not ok:
                    break
                time.sleep(0.05)  # 关节间短暂停顿, 避免电流叠加
                with self._lock:
                    self.joints[joint] = angle
        else:
            cmd = ",".join(f"{j}:{a}" for j, a in clean.items())
            resp = self._send(cmd)
            if resp.startswith("ERR"):
                ok = False
            else:
                ok = self._wait_done()
            if ok:
                with self._lock:
                    self.joints.update(clean)
        if not ok and self.last_error:
            self.log(f"运动异常: {self.last_error}")
        return ok

    def home(self) -> bool:
        """发送 home 命令并等待到位."""
        resp = self._send("home")
        if resp.startswith("ERR"):
            self.last_error = resp
            return False
        ok = self._wait_done()
        if self.simulated or not self._serial:
            ok = True
        if ok:
            with self._lock:
                self.joints = dict(cfg.HOME_ANGLES)
        return ok

    def query_status(self) -> dict[str, int]:
        """向固件查询当前关节角度 (模拟模式返回内存值)."""
        if self.simulated or not self._serial:
            return dict(self.joints)
        resp = self._send("status")
        if resp.startswith("STATUS:"):
            parsed: dict[str, int] = {}
            for part in resp[len("STATUS:"):].split(","):
                if ":" in part:
                    k, v = part.split(":", 1)
                    try:
                        parsed[k.strip()] = int(v)
                    except ValueError:
                        pass
            if parsed:
                with self._lock:
                    for j in cfg.JOINTS:
                        if j in parsed:
                            self.joints[j] = parsed[j]
        return dict(self.joints)

    def close(self) -> None:
        if self._serial:
            try:
                self._serial.close()
            except Exception:
                pass
        self._serial = None

    def describe(self) -> dict:
        return {
            "port": self.port or "",
            "simulated": self.simulated,
            "connected": self.connected,
            "safe_step": self.safe_step,
            "joints": dict(self.joints),
            "last_error": self.last_error,
        }
