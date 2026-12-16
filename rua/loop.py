"""
RUA 版本 — Observe → Reason → Act → Verify 闭环状态机
=====================================================
- 单步审批模式 (step): VLM 算出下一步 → 界面高亮预览 → 人工批准后才执行
- 全自动闭环模式 (auto): 直接执行, 直到 finish_task / 步数耗尽 / 急停
- 上下文压缩: 每次只给 VLM 最新一帧图像; 更早步骤只保留极简纯文本轨迹
- 物理反思: 任务结束后由 VLM 提炼 1-2 条教训写入 ReflectionMemory
- 手动调试: manual_jog / manual_gripper / manual_home 与 RUA 共用同一 Harness
"""
from __future__ import annotations

import copy
import threading
import time
from typing import Callable, Optional

from . import config as cfg

MAX_TIMELINE_ENTRIES = 80


class TaskRunner:
    def __init__(self, harness, vlm, memory, vision, *,
                 on_update: Optional[Callable[[dict], None]] = None,
                 auto_reflect: Optional[bool] = None,
                 settle_wait: float = 0.0):
        self.harness = harness
        self.vlm = vlm
        self.memory = memory
        self.vision = vision
        self.on_update = on_update
        self.auto_reflect = cfg.AUTO_REFLECT if auto_reflect is None else bool(auto_reflect)
        self.settle_wait = settle_wait

        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._approval_event = threading.Event()
        self._approval_choice: Optional[bool] = None
        self._thread: Optional[threading.Thread] = None

        self.mode: str = cfg.DEFAULT_MODE if cfg.DEFAULT_MODE in ("step", "auto") else "step"
        self.task: str = ""
        self.max_steps: int = cfg.MAX_STEPS_DEFAULT
        self.step_index: int = 0
        self.running: bool = False
        self.awaiting_approval: bool = False
        self.pending: Optional[dict] = None
        self.steps: list[dict] = []
        self.status_text: str = "空闲 — 等待任务"
        self.last_error: str = ""
        self.last_reflection: list[str] = []
        self.result: Optional[dict] = None

    # ══════════════════════════════════════════════════════════════════
    # 状态快照 / 通知
    # ══════════════════════════════════════════════════════════════════
    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy({
                "mode": self.mode,
                "task": self.task,
                "max_steps": self.max_steps,
                "step": self.step_index,
                "running": self.running,
                "awaiting_approval": self.awaiting_approval,
                "pending": self.pending,
                "steps": self.steps[-MAX_TIMELINE_ENTRIES:],
                "status_text": self.status_text,
                "last_error": self.last_error,
                "last_reflection": self.last_reflection,
                "result": self.result,
                "joints": self.harness.joints,
                "estop_latched": self.harness.estop_latched,
            })

    def _emit(self) -> None:
        if self.on_update:
            try:
                self.on_update(self.snapshot())
            except Exception:
                pass

    def _set_status(self, text: str) -> None:
        with self._lock:
            self.status_text = text
        self._emit()

    # ══════════════════════════════════════════════════════════════════
    # 任务控制
    # ══════════════════════════════════════════════════════════════════
    def set_mode(self, mode: str) -> bool:
        if mode not in ("step", "auto"):
            return False
        with self._lock:
            self.mode = mode
        self._emit()
        return True

    def start(self, task: str, max_steps: Optional[int] = None,
              mode: Optional[str] = None) -> tuple[bool, str]:
        task = (task or "").strip()
        if not task:
            return False, "任务描述不能为空"
        with self._lock:
            if self.running:
                return False, "已有任务在运行"
            if self.harness.estop_latched:
                return False, "急停锁存中，请先执行安全回零"
            if mode in ("step", "auto"):
                self.mode = mode
            try:
                steps = int(max_steps) if max_steps is not None else cfg.MAX_STEPS_DEFAULT
            except (TypeError, ValueError):
                steps = cfg.MAX_STEPS_DEFAULT
            self.max_steps = max(1, min(cfg.MAX_STEPS_CAP, steps))
            self.task = task
            self.step_index = 0
            self.steps = []
            self.pending = None
            self.awaiting_approval = False
            self.last_error = ""
            self.last_reflection = []
            self.result = None
            self.status_text = "任务启动中…"
            self.running = True
            self._cancel.clear()
            self._approval_event.clear()
            self._approval_choice = None
            self._thread = threading.Thread(target=self._run, args=(task, self.max_steps),
                                            daemon=True, name="rua-loop")
            self._thread.start()
        self._emit()
        return True, ""

    def stop(self) -> None:
        """请求优雅停止当前任务 (不触发急停, 当前步执行完后退出)."""
        self._cancel.set()
        if self.awaiting_approval:
            self._approval_choice = False
            self._approval_event.set()
        with self._lock:
            if self.running:
                self.status_text = "正在停止…"
        self._emit()

    def approve(self, approved: bool) -> bool:
        with self._lock:
            if not self.awaiting_approval:
                return False
            self._approval_choice = bool(approved)
            self._approval_event.set()
        return True

    def estop(self) -> dict:
        """界面 / 硬件急停: 立即中断, 最高优先级."""
        receipt = self.harness.estop()
        self._cancel.set()
        if self.awaiting_approval:
            self._approval_choice = False
            self._approval_event.set()
        with self._lock:
            self.pending = None
            self.awaiting_approval = False
            self.last_error = "急停触发"
            self.status_text = "🛑 急停已触发 — 请检查现场后安全回零"
            self._append_entry({
                "kind": "system", "step": None, "status": "estop",
                "timestamp": time.strftime("%H:%M:%S"),
                "receipt": receipt,
                "title": "🛑 急停 (E-STOP)",
            })
        self._emit()
        return receipt

    # ══════════════════════════════════════════════════════════════════
    # 手动调试 (与 RUA 共享同一 Harness, 第一阶段验证安全底座用)
    # ══════════════════════════════════════════════════════════════════
    def _manual_guard(self) -> Optional[str]:
        with self._lock:
            if self.running:
                return "任务运行中，无法手动操作"
        return None

    def _manual_run(self, tool: str, arguments: dict) -> dict:
        err = self._manual_guard()
        if err:
            return {"tool": tool, "status": "blocked", "blocked": True, "clamped": False,
                    "reasons": [err], "message": "被拒绝: " + err, "requested": arguments,
                    "executed": {}, "joints_after": self.harness.joints}
        before_raw = self.vision.raw()
        plan = self.harness.validate(tool, arguments)
        receipt = self.harness.execute(plan=plan)
        if receipt["status"] not in ("blocked", "error", "finished", "estop"):
            try:
                after_raw = self.vision.raw()
                diff = self.vision.diff(before_raw, after_raw)
                receipt["frame_diff"] = diff
                receipt["stalled"] = bool(receipt["status"] == "executed" and diff < cfg.STALL_FRAME_DIFF)
                if receipt["stalled"]:
                    receipt["message"] += f"；画面变化仅 {diff * 100:.2f}%，疑似卡死/空转"
            except Exception:
                pass
        with self._lock:
            self._append_entry({
                "kind": "manual", "step": None, "timestamp": time.strftime("%H:%M:%S"),
                "status": receipt.get("status", "unknown"),
                "requested": {"tool": tool, "arguments": arguments},
                "receipt": receipt, "title": "手动调试",
            })
        self._emit()
        return receipt

    def home_now(self) -> dict:
        """安全回零: 任务运行中也可用 (取消当前任务并立即回零, 解除急停锁存)."""
        was_running = self.running
        if was_running:
            self._cancel.set()
            if self.awaiting_approval:
                self._approval_choice = False
                self._approval_event.set()
        t0 = time.time()
        plan = self.harness.validate("safe_home", {})
        receipt = self.harness.execute(plan=plan)
        receipt["duration_ms"] = int((time.time() - t0) * 1000)
        with self._lock:
            self._append_entry({
                "kind": "manual", "step": None, "timestamp": time.strftime("%H:%M:%S"),
                "status": receipt.get("status", "unknown"),
                "requested": {"tool": "safe_home", "arguments": {}},
                "receipt": receipt,
                "title": "安全回零 (HOME)" + (" · 已取消运行中任务" if was_running else ""),
            })
            if not was_running:
                self.status_text = "已安全回零 — 等待任务"
        self._emit()
        return receipt

    def manual_jog(self, joint: str, delta: float) -> dict:
        return self._manual_run("step_joint", {"joint": joint, "delta_deg": delta})

    def manual_gripper(self, state: str) -> dict:
        return self._manual_run("set_gripper", {"state": state})

    def manual_home(self) -> dict:
        return self._manual_run("safe_home", {})

    # ══════════════════════════════════════════════════════════════════
    # 闭环主循环
    # ══════════════════════════════════════════════════════════════════
    def _run(self, task: str, max_steps: int) -> None:
        history: list[str] = []
        last_receipt: Optional[dict] = None
        success: Optional[bool] = None
        summary = ""
        try:
            for step in range(1, max_steps + 1):
                if self._cancel.is_set() or self.harness.estop_latched:
                    break
                with self._lock:
                    self.step_index = step
                    self.status_text = f"第 {step} 步：观察画面 → 请求 VLM 决策…"
                self._emit()

                raw_before = self.vision.raw()
                overlay = self.vision.overlay(self.harness.joints, status="STABLE",
                                              step=step, estop=False)
                image_b64 = self.vision.b64(overlay)

                decision = self.vlm.decide(
                    task, image_b64, step=step, max_steps=max_steps,
                    history=history, last_receipt=last_receipt,
                    reflections=self.memory.format_for_prompt(),
                )
                if self._cancel.is_set() or self.harness.estop_latched:
                    break
                plan = self.harness.validate(decision.tool, decision.arguments)

                entry: dict = {
                    "kind": "step",
                    "step": step,
                    "timestamp": time.strftime("%H:%M:%S"),
                    "status": "pending",
                    "decision": decision.to_dict(),
                    "requested": {"tool": decision.tool, "arguments": decision.arguments},
                    "plan": plan.to_dict(),
                    "receipt": None,
                }

                # ── 单步审批模式 ──────────────────────────────────────
                if self.mode == "step":
                    entry["status"] = "awaiting_approval"
                    self._approval_event.clear()
                    with self._lock:
                        self.pending = copy.deepcopy(entry)
                        self.awaiting_approval = True
                        self.status_text = f"第 {step} 步：等待人工批准 — {plan.preview}"
                    self._emit()
                    self._approval_event.wait()
                    approved = bool(self._approval_choice)
                    with self._lock:
                        self.awaiting_approval = False
                        self.pending = None
                    if self._cancel.is_set() or self.harness.estop_latched:
                        entry["status"] = "aborted"
                        entry["receipt"] = {"tool": decision.tool, "status": "aborted",
                                            "message": "任务被停止/急停中断，未执行"}
                        self._append_entry(entry)
                        break
                    if not approved:
                        entry["status"] = "rejected"
                        entry["receipt"] = {"tool": decision.tool, "status": "rejected",
                                            "blocked": True, "clamped": False,
                                            "message": "用户拒绝执行此步，请重新规划"}
                        self._append_entry(entry)
                        history.append(
                            f"第{step}步：{decision.tool}({_short_args(decision.arguments)}) 被用户拒绝，未执行"
                        )
                        last_receipt = {"tool": decision.tool, "status": "rejected",
                                        "message": "用户拒绝执行此步"}
                        continue

                # ── 执行 + 验证 ───────────────────────────────────────
                with self._lock:
                    self.status_text = f"第 {step} 步：执行 {decision.tool}…"
                self._emit()

                fresh_before = self.vision.raw()
                receipt = self.harness.execute(plan=plan)
                if receipt.get("status") not in ("blocked", "error", "finished", "estop"):
                    if self.settle_wait:
                        time.sleep(self.settle_wait)
                    try:
                        after_raw = self.vision.raw()
                        diff = self.vision.diff(fresh_before, after_raw)
                        receipt["frame_diff"] = diff
                        receipt["stalled"] = bool(receipt.get("status") == "executed" and
                                                  diff < cfg.STALL_FRAME_DIFF)
                        if receipt["stalled"]:
                            receipt["message"] += f"；画面变化仅 {diff * 100:.2f}%，疑似卡死/空转"
                    except Exception:
                        pass

                entry["receipt"] = receipt
                entry["status"] = receipt.get("status", "unknown")
                entry["joints_after"] = self.harness.joints
                self._append_entry(entry)

                last_receipt = _compact_receipt(receipt)
                history.append(_compress_step(step, decision, receipt))

                if decision.tool == "finish_task" and receipt.get("status") == "finished":
                    success = bool(plan.args.get("success"))
                    summary = str(plan.args.get("summary", ""))
                    break

            else:
                success = False
                summary = f"达到最大步数 {max_steps}，自动停机"
                self._append_entry({
                    "kind": "system", "step": max_steps,
                    "timestamp": time.strftime("%H:%M:%S"),
                    "status": "budget_exhausted",
                    "title": f"⏹ 步数预算耗尽 ({max_steps})",
                    "receipt": {"status": "budget_exhausted", "message": summary},
                })

            if self._cancel.is_set() and success is None:
                success = False
                summary = summary or ("急停中断" if self.harness.estop_latched else "用户停止")
        except Exception as exc:  # VLM 调用失败 / 解析失败 / 其他异常
            success = False
            summary = f"闭环异常: {exc}"
            with self._lock:
                self.last_error = str(exc)
            self._append_entry({
                "kind": "system", "step": self.step_index,
                "timestamp": time.strftime("%H:%M:%S"),
                "status": "error",
                "title": "⚠ 闭环异常",
                "receipt": {"status": "error", "message": str(exc)},
            })
        finally:
            with self._lock:
                self.running = False
                self.awaiting_approval = False
                self.pending = None
                self.result = {"success": bool(success), "summary": summary}
                if self.harness.estop_latched:
                    self.status_text = "🛑 急停中断 — 请安全回零"
                elif success:
                    self.status_text = f"✅ 任务完成 — {summary}"
                else:
                    self.status_text = f"⏹ 任务结束 — {summary}"
            self._emit()

            # ── 物理反思: 提炼经验写入经验本 ─────────────────────────
            if self.auto_reflect and history and not self.harness.estop_latched:
                with self._lock:
                    self.status_text += "（正在提炼物理经验…）"
                try:
                    lessons = self.vlm.reflect(task, history, success=success)
                    if lessons:
                        self.memory.add_many(lessons, source_task=task)
                        with self._lock:
                            self.last_reflection = list(lessons)
                            self.status_text = f"✅ 任务完成 — {summary}（已记录 {len(lessons)} 条经验）" \
                                if success else f"⏹ 任务结束 — {summary}（已记录 {len(lessons)} 条经验）"
                except Exception:
                    pass
                self._emit()

    # ── 内部 ──────────────────────────────────────────────────────────
    def _append_entry(self, entry: dict) -> None:
        with self._lock:
            self.steps.append(entry)
            if len(self.steps) > MAX_TIMELINE_ENTRIES:
                self.steps = self.steps[-MAX_TIMELINE_ENTRIES:]


# ══════════════════════════════════════════════════════════════════════════════
# 上下文压缩辅助
# ══════════════════════════════════════════════════════════════════════════════

def _short_args(args: dict) -> str:
    parts = []
    for k, v in (args or {}).items():
        if isinstance(v, float):
            parts.append(f"{k}={v:+g}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def _compact_receipt(receipt: dict) -> dict:
    """回传给 VLM 的物理回执 (去掉冗余字段, 控制 token)."""
    keys = ("tool", "requested", "executed", "status", "clamped", "blocked",
            "reasons", "frame_diff", "stalled", "message", "joints_after",
            "estop_latched", "duration_ms")
    return {k: receipt.get(k) for k in keys if k in receipt}


def _compress_step(step: int, decision, receipt: dict) -> str:
    """单步轨迹极简文本摘要 (历史轨迹只保留这种文本, 不保留旧图)."""
    msg = str(receipt.get("message", ""))[:80]
    diff = receipt.get("frame_diff")
    diff_txt = f"，画面变化{float(diff) * 100:.1f}%" if isinstance(diff, (int, float)) else ""
    extra = ""
    if receipt.get("stalled"):
        extra = " [疑似卡死]"
    obs = (decision.observation or "").replace("\n", " ")[:60]
    return (f"第{step}步：{decision.tool}({_short_args(decision.arguments)}) → "
            f"{receipt.get('status', '?')}: {msg}{diff_txt}{extra}；画面：{obs}")
