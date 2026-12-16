"""
RUA 版本 — Hardware-Safe Agentic Harness
========================================
VLM 与机械臂之间不可绕过的安全中介层: VLM 永远拿不到串口, 只能调用 4 个
任务无关的原子工具.

4 个原子工具:
  1. step_joint(joint, delta_deg)   — 相对步进 (base/left/right, 单次 |delta| ≤ 15°)
  2. set_gripper(state)             — 夹爪开合 ("open" / "close")
  3. safe_home()                    — 安全回零 (并解除急停锁存)
  4. finish_task(success, summary)  — 结束任务并汇报

四道硬安全防线:
  ① Delta Clamping        单次每关节最多转 MAX_STEP_DEG (默认 15°)
  ② 软限位 + 桌面防撞包络   SOFT_LIMITS + z_height_mm() 几何保护
  ③ 电气过载保护           逐关节顺序下发 (hardware.SAFE_STEP_MODE), 急停最高优先级
  ④ 动作防抖 / 稳定门控     execute() 内等待 SETTLE_MS, 之后才允许截下一帧

双向物理回执:
  每次执行返回结构化 receipt: 请求值 vs 实际值、是否截断、触发了哪条防线、
  执行前后关节角、耗时、画面变化幅度(frame_diff)与是否疑似卡死(stalled).
  被拦截/截断/卡死都会原样回传给 VLM, 让物理约束参与下一步推理.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from . import config as cfg

STEP_TOOL_JOINTS = ("base", "left", "right")


class _SimHardware:
    """无硬件时的最小桩, 供单元测试/离线演示使用."""

    def __init__(self):
        self.joints = dict(cfg.HOME_ANGLES)

    def move_joints(self, targets: dict[str, int]) -> bool:
        self.joints.update(targets)
        return True

    def home(self) -> bool:
        self.joints = dict(cfg.HOME_ANGLES)
        return True


def tool_specs() -> list[dict]:
    """4 个原子工具的 JSON Schema (同时用于 VLM 提示与 /api/state 展示)."""
    return [
        {
            "name": "step_joint",
            "description": "相对步进: 让单个关节转动一个小增量. 单次每关节最多 ±15°, 会被软限位与桌面防撞包络截断.",
            "parameters": {
                "type": "object",
                "properties": {
                    "joint": {"type": "string", "enum": list(STEP_TOOL_JOINTS)},
                    "delta_deg": {
                        "type": "number",
                        "description": "角度增量(度), 正=数值增大方向, 负=减小方向; 建议 ±5~±15",
                    },
                },
                "required": ["joint", "delta_deg"],
            },
        },
        {
            "name": "set_gripper",
            "description": "夹爪开合: open=张开(90°), close=闭合(0°).",
            "parameters": {
                "type": "object",
                "properties": {"state": {"type": "string", "enum": ["open", "close"]}},
                "required": ["state"],
            },
        },
        {
            "name": "safe_home",
            "description": "安全回零: 所有关节回到 HOME(base/left/right=90°, claw=25°), 并解除急停锁存.",
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "name": "finish_task",
            "description": "结束当前任务并汇报结果. 成功或确认无法继续时调用.",
            "parameters": {
                "type": "object",
                "properties": {
                    "success": {"type": "boolean"},
                    "summary": {"type": "string", "description": "一句话说明任务结果(中文, ≤60字)"},
                },
                "required": ["success", "summary"],
            },
        },
    ]


TOOL_NAMES = tuple(t["name"] for t in tool_specs())


@dataclass
class HarnessPlan:
    """校验后的执行计划 (尚未接触硬件)."""
    tool: str
    requested: dict = field(default_factory=dict)
    args: dict = field(default_factory=dict)       # 规范化后的参数
    target: dict = field(default_factory=dict)     # 将要下发的关节目标 (空 = 无运动)
    valid: bool = True
    blocked: bool = False
    reasons: list[str] = field(default_factory=list)
    clamped: bool = False
    preview: str = ""

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "requested": dict(self.requested),
            "args": dict(self.args),
            "target": dict(self.target),
            "valid": self.valid,
            "blocked": self.blocked,
            "clamped": self.clamped,
            "reasons": list(self.reasons),
            "preview": self.preview,
        }


class RuaHarness:
    def __init__(self, hardware=None, *,
                 settle_ms: Optional[int] = None,
                 max_step_deg: Optional[float] = None):
        self.hardware = hardware if hardware is not None else _SimHardware()
        self.settle_ms = cfg.SETTLE_MS if settle_ms is None else int(settle_ms)
        self.max_step_deg = cfg.MAX_STEP_DEG if max_step_deg is None else float(max_step_deg)
        self._lock = threading.RLock()
        self._estop_event = threading.Event()
        self._estop_latched = False

    # ── 只读属性 ────────────────────────────────────────────────────────
    @property
    def joints(self) -> dict[str, int]:
        return {j: int(self.hardware.joints.get(j, cfg.HOME_ANGLES[j])) for j in cfg.JOINTS}

    @property
    def estop_latched(self) -> bool:
        return self._estop_latched

    @property
    def estop_event(self) -> threading.Event:
        return self._estop_event

    def describe_safety(self) -> dict:
        return {
            "tools": tool_specs(),
            "joints": list(cfg.JOINTS),
            "firmware_limits": {k: list(v) for k, v in cfg.FIRMWARE_LIMITS.items()},
            "soft_limits": {k: list(v) for k, v in cfg.SOFT_LIMITS.items()},
            "home": dict(cfg.HOME_ANGLES),
            "max_step_deg": self.max_step_deg,
            "z_max_mm": cfg.Z_MAX_MM,
            "z_min_mm": cfg.Z_MIN_MM,
            "table_clearance_mm": cfg.TABLE_CLEARANCE_MM,
            "table_far_clearance_mm": cfg.TABLE_FAR_CLEARANCE_MM,
            "far_reach_left_deg": cfg.FAR_REACH_LEFT_DEG,
            "settle_ms": self.settle_ms,
            "safe_step_mode": bool(getattr(self.hardware, "safe_step", True)),
            "stall_frame_diff": cfg.STALL_FRAME_DIFF,
            "estop_latched": self._estop_latched,
            "invariants": [
                "delta_clamping: 单次每关节最多旋转 %.0f°" % self.max_step_deg,
                "soft_limits: 四个关节角度钳制在软限位内",
                "table_guard: 右臂下压受离台高度包络限制 (常规 %.0fmm / 远伸 %.0fmm)" % (
                    cfg.TABLE_CLEARANCE_MM, cfg.TABLE_FAR_CLEARANCE_MM),
                "power: 安全模式下逐关节顺序下发, 单次只动一个舵机",
                "estop: 急停最高优先级, 直接回零并锁存, 仅 safe_home 解除",
                "settle: 每次运动完成后等待 %dms 稳定再采样" % self.settle_ms,
                "feedback: 截断/拦截/卡死 全部结构化回传给 VLM",
            ],
        }

    # ══════════════════════════════════════════════════════════════════
    # 校验 (dry-run) — Step Mode 预览与执行前都必须经过这里
    # ══════════════════════════════════════════════════════════════════
    def validate(self, tool: str, arguments: Optional[dict] = None) -> HarnessPlan:
        args = arguments if isinstance(arguments, dict) else {}
        plan = HarnessPlan(tool=tool, requested=dict(args), args=dict(args))

        if tool not in TOOL_NAMES:
            plan.valid = False
            plan.blocked = True
            plan.reasons.append(f"unknown_tool:{tool}")
            plan.preview = f"未知工具 {tool}"
            return plan

        if self._estop_latched and tool not in ("safe_home", "finish_task"):
            plan.valid = False
            plan.blocked = True
            plan.reasons.append("estop_latched: 急停锁存中，请先执行安全回零")
            plan.preview = "急停锁存中 — 仅允许 safe_home / finish_task"
            return plan

        if tool == "finish_task":
            raw_ok = args.get("success", False)
            ok = raw_ok if isinstance(raw_ok, bool) else str(raw_ok).lower() in ("1", "true", "yes")
            summary = str(args.get("summary", "") or "").strip()[:200]
            plan.args = {"success": ok, "summary": summary}
            plan.preview = f"结束任务: {'成功' if ok else '未完成'} — {summary or '(无说明)'}"
            return plan

        if tool == "safe_home":
            plan.target = dict(cfg.HOME_ANGLES)
            plan.preview = "安全回零 → base/left/right=90°, claw=25°"
            return plan

        if tool == "set_gripper":
            state = str(args.get("state", "")).strip().lower()
            if state in ("开", "张开", "open", "1", "true"):
                state = "open"
            elif state in ("合", "闭合", "close", "0", "false"):
                state = "close"
            if state not in ("open", "close"):
                plan.valid = False
                plan.blocked = True
                plan.reasons.append("invalid_gripper_state: 需要 open 或 close")
                plan.preview = "夹爪参数无效"
                return plan
            target_angle = cfg.GRIPPER_OPEN_ANGLE if state == "open" else cfg.GRIPPER_CLOSE_ANGLE
            current = self.joints["claw"]
            plan.args = {"state": state, "angle": target_angle}
            plan.target = {"claw": target_angle}
            if current == target_angle:
                plan.valid = False
                plan.blocked = True
                plan.reasons.append(f"already_{state}: 夹爪已处于该状态")
                plan.preview = f"夹爪已在 {state} 位置"
                return plan
            plan.preview = f"夹爪 {'张开' if state == 'open' else '闭合'}: {current}° → {target_angle}°"
            return plan

        if tool == "step_joint":
            return self._validate_step_joint(plan)

        plan.valid = False
        plan.blocked = True
        plan.reasons.append("unhandled_tool")
        return plan

    def _validate_step_joint(self, plan: HarnessPlan) -> HarnessPlan:
        args = plan.requested
        joint = args.get("joint")
        delta_raw = args.get("delta_deg", args.get("delta"))
        if joint == "claw":
            plan.valid = False
            plan.blocked = True
            plan.reasons.append("use_set_gripper: 夹爪请使用 set_gripper 工具")
            plan.preview = "夹爪不能走 step_joint"
            return plan
        if joint not in STEP_TOOL_JOINTS:
            plan.valid = False
            plan.blocked = True
            plan.reasons.append(f"invalid_joint: {joint}")
            plan.preview = "无效关节"
            return plan
        if isinstance(delta_raw, bool) or not isinstance(delta_raw, (int, float)) or not math.isfinite(delta_raw):
            plan.valid = False
            plan.blocked = True
            plan.reasons.append("invalid_delta: delta_deg 必须是数字")
            plan.preview = "角度增量无效"
            return plan
        delta = float(delta_raw)
        if abs(delta) < 1e-6:
            plan.valid = False
            plan.blocked = True
            plan.reasons.append("zero_delta: 增量为 0")
            plan.preview = "增量为 0，无动作"
            return plan

        before = self.joints
        current = before[joint]
        reasons: list[str] = []

        # ① Delta Clamping
        clamped_delta = delta
        if abs(delta) > self.max_step_deg:
            clamped_delta = math.copysign(self.max_step_deg, delta)
            reasons.append(f"delta_clamped: 请求 {delta:+g}° → 截断为 {clamped_delta:+g}°")

        target = current + int(round(clamped_delta))

        # ② 软限位
        lo, hi = cfg.SOFT_LIMITS[joint]
        if target < lo:
            target = lo
            reasons.append(f"soft_limit_clamped: {joint} 下限 {lo}°")
        elif target > hi:
            target = hi
            reasons.append(f"soft_limit_clamped: {joint} 上限 {hi}°")
        if target == current:
            reason = ("soft_limit_reached" if any(r.startswith("soft_limit") for r in reasons)
                      else "no_effective_motion")
            plan.valid = False
            plan.blocked = True
            plan.reasons.extend(reasons)
            plan.reasons.append(f"{reason}: 当前 {current}°, 无法继续向该方向移动")
            plan.preview = f"{joint} 已在限位/无法移动 ({current}°)"
            return plan

        # ②b 桌面防撞包络
        if joint == "left" and target > cfg.FAR_REACH_LEFT_DEG:
            height = cfg.z_height_mm(before["right"])
            if height < cfg.TABLE_FAR_CLEARANCE_MM:
                blocked_target = int(math.floor(cfg.FAR_REACH_LEFT_DEG))
                reasons.append(
                    f"table_guard_far_reach: 远伸(>{cfg.FAR_REACH_LEFT_DEG:.0f}°)需离台≥"
                    f"{cfg.TABLE_FAR_CLEARANCE_MM:.0f}mm, 当前仅 {height:.0f}mm"
                )
                target = min(target, max(blocked_target, current)) if current <= blocked_target else current
                if target == current:
                    plan.valid = False
                    plan.blocked = True
                    plan.reasons.extend(reasons)
                    plan.reasons.append("blocked_by_table_guard: 已拦截")
                    plan.preview = "桌面防撞包络拦截: 当前高度不足以继续远伸"
                    return plan

        if joint == "right" and target > current:
            far = before["left"] > cfg.FAR_REACH_LEFT_DEG
            clearance = cfg.TABLE_FAR_CLEARANCE_MM if far else cfg.TABLE_CLEARANCE_MM
            max_right = int(math.floor(cfg.max_right_for_clearance(clearance)))
            if target > max_right:
                new_target = max(current, min(target, max_right))
                reasons.append(
                    f"table_guard: 下压被拦截 (需离台≥{clearance:.0f}mm, 右臂上限 {max_right}°"
                    f"{' 远伸' if far else ''})"
                )
                if new_target == current:
                    plan.valid = False
                    plan.blocked = True
                    plan.reasons.extend(reasons)
                    plan.reasons.append("blocked_by_table_guard: 已拦截")
                    plan.preview = f"桌面防撞拦截: 右臂 {current}° 已到当前可达最低点"
                    return plan
                target = new_target

        if target == current:
            plan.valid = False
            plan.blocked = True
            plan.reasons.extend(reasons)
            plan.reasons.append("no_effective_motion")
            plan.preview = "无有效位移"
            return plan

        plan.args = {"joint": joint, "delta_deg": target - current}
        plan.target = {joint: int(target)}
        plan.reasons.extend(reasons)
        plan.clamped = bool(reasons)
        plan.preview = f"{joint}: {current}° → {target}° (Δ{target - current:+d}°)"
        if reasons:
            plan.preview += "  [截断/限位: " + "; ".join(reasons) + "]"
        return plan

    # ══════════════════════════════════════════════════════════════════
    # 执行
    # ══════════════════════════════════════════════════════════════════
    def execute(self, tool: Optional[str] = None, arguments: Optional[dict] = None, *,
                plan: Optional[HarnessPlan] = None) -> dict:
        """校验并执行一个工具调用; 返回结构化物理回执 (receipt)."""
        plan = plan if plan is not None else self.validate(tool or "", arguments)
        t0 = time.time()
        before = self.joints

        if plan.blocked or not plan.valid:
            return self._receipt(
                plan, t0, before, before,
                status="blocked", blocked=True, executed={},
                message="被安全护栏拦截，未执行: " + "; ".join(plan.reasons),
            )

        if plan.tool == "finish_task":
            ok = bool(plan.args.get("success"))
            return self._receipt(
                plan, t0, before, before,
                status="finished", blocked=False,
                executed={"success": ok, "summary": plan.args.get("summary", "")},
                message=f"任务结束({'成功' if ok else '未完成'}): {plan.args.get('summary', '')}",
            )

        with self._lock:
            if plan.tool == "safe_home":
                ok = bool(self.hardware.home())
                if ok:
                    self._estop_latched = False
                    self._estop_event.clear()
                time.sleep(max(0, self.settle_ms) / 1000.0)  # ④ 回零后同样等待结构稳定
                after = self.joints
                return self._receipt(
                    plan, t0, before, after,
                    status="executed" if ok else "error",
                    executed={"target": dict(cfg.HOME_ANGLES)},
                    message="已安全回零，急停锁存解除" if ok else "回零失败（固件未确认）",
                )

            if self._estop_latched or self._estop_event.is_set():
                return self._receipt(
                    plan, t0, before, before,
                    status="blocked", blocked=True, executed={},
                    message="急停锁存中，动作被拦截",
                )

            if plan.tool == "step_joint":
                joint, target = next(iter(plan.target.items()))
                ok = bool(self.hardware.move_joints({joint: int(target)}))
                time.sleep(max(0, self.settle_ms) / 1000.0)  # ④ 动作防抖 / 稳定门控
                after = self.joints
                interrupted = self._estop_event.is_set()
                status = "interrupted_by_estop" if interrupted else ("executed" if ok else "error")
                executed = {"joint": joint, "angle": after.get(joint), "delta_deg": after.get(joint, 0) - before[joint]}
                msg = self._motion_message(joint, before[joint], after.get(joint), int(target), plan, ok, interrupted)
                return self._receipt(plan, t0, before, after, status=status,
                                     clamped=plan.clamped, executed=executed, message=msg)

            if plan.tool == "set_gripper":
                target = int(plan.args["angle"])
                ok = bool(self.hardware.move_joints({"claw": target}))
                time.sleep(max(0, self.settle_ms) / 1000.0)
                after = self.joints
                interrupted = self._estop_event.is_set()
                status = "interrupted_by_estop" if interrupted else ("executed" if ok else "error")
                state_cn = "张开" if plan.args["state"] == "open" else "闭合"
                msg = f"夹爪{state_cn}: {before['claw']}° → {after.get('claw')}°" if ok else "夹爪动作失败（固件未确认）"
                if interrupted:
                    msg += "；急停已触发"
                return self._receipt(plan, t0, before, after, status=status,
                                     executed={"state": plan.args["state"], "angle": after.get("claw")},
                                     message=msg)

        return self._receipt(plan, t0, before, before, status="error",
                             executed={}, message="未处理的工具")

    # ── 急停: 最高优先级, 任何时刻可调用 ────────────────────────────────
    def estop(self) -> dict:
        t0 = time.time()
        before = self.joints
        self._estop_event.set()
        self._estop_latched = True
        try:
            self.hardware.home()
        except Exception:
            pass
        after = self.joints
        return {
            "tool": "estop",
            "requested": {},
            "executed": {"target": dict(cfg.HOME_ANGLES)},
            "status": "estop",
            "clamped": False,
            "blocked": False,
            "reasons": [],
            "estop_latched": True,
            "joints_before": before,
            "joints_after": after,
            "frame_diff": None,
            "stalled": False,
            "duration_ms": int((time.time() - t0) * 1000),
            "message": "🛑 急停触发：已中断当前动作并回零，需执行安全回零解除锁存",
        }

    # ── 内部辅助 ──────────────────────────────────────────────────────
    def _receipt(self, plan: HarnessPlan, t0: float, before: dict, after: dict, *,
                 status: str, executed: dict, message: str,
                 clamped: bool = False, blocked: bool = False) -> dict:
        return {
            "tool": plan.tool,
            "requested": dict(plan.requested),
            "executed": executed,
            "status": status,
            "clamped": bool(clamped),
            "blocked": bool(blocked),
            "reasons": list(plan.reasons),
            "estop_latched": self._estop_latched,
            "joints_before": dict(before),
            "joints_after": dict(after),
            "frame_diff": None,   # 由闭环在截取下一帧后回填
            "stalled": False,
            "duration_ms": int((time.time() - t0) * 1000),
            "message": message,
        }

    @staticmethod
    def _motion_message(joint: str, before: Optional[int], after: Optional[int],
                        target: int, plan: HarnessPlan, ok: bool, interrupted: bool) -> str:
        cn = cfg.JOINT_CN.get(joint, joint)
        if interrupted:
            return f"动作被急停中断：{cn} 当前 {after}°"
        if not ok:
            return f"固件未确认完成：{cn} 期望 {target}°，实际 {after}°"
        msg = f"{cn} {before}° → {after}° (Δ{(after or 0) - (before or 0):+d}°)"
        if plan.clamped:
            msg += "；注意触发安全截断/限位: " + "; ".join(plan.reasons)
        return msg
