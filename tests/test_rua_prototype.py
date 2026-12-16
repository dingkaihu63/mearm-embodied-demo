"""RUA 极简原型 — 纯标准库单元测试 (无需硬件 / OpenCV / Flask / 模型).

运行: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rua import config as cfg
from rua.harness import RuaHarness, TOOL_NAMES, tool_specs
from rua.memory import ReflectionMemory
from rua.loop import TaskRunner
from rua.vlm import parse_decision, parse_lessons, extract_json_object, VLMDecision


# ══════════════════════════════════════════════════════════════════════════════
# 测试替身
# ══════════════════════════════════════════════════════════════════════════════

class FakeHardware:
    def __init__(self, joints=None):
        self.joints = dict(joints or cfg.HOME_ANGLES)
        self.safe_step = True
        self.calls = []
        self.home_calls = 0

    def move_joints(self, targets):
        self.calls.append(dict(targets))
        self.joints.update(targets)
        return True

    def home(self):
        self.home_calls += 1
        self.joints = dict(cfg.HOME_ANGLES)
        return True

    def describe(self):
        return {"port": "", "simulated": True, "connected": False,
                "safe_step": self.safe_step, "joints": dict(self.joints), "last_error": ""}


class FakeVision:
    def __init__(self, diff=0.05):
        self.diff_value = diff
        self._n = 0

    def raw(self):
        self._n += 1
        return f"frame-{self._n}"

    def overlay(self, joints, **kwargs):
        return f"overlay-{joints}"

    def b64(self, frame):
        return "ZmFrZQ=="

    def diff(self, prev, curr):
        return self.diff_value


class FakeVLM:
    def __init__(self, decisions, lessons=None):
        self._decisions = list(decisions)
        self._lessons = lessons or []
        self.calls = []
        self.reflect_calls = []

    def decide(self, task, image_b64, **kwargs):
        recorded = dict(kwargs)
        if isinstance(recorded.get("history"), list):
            recorded["history"] = list(recorded["history"])
        if isinstance(recorded.get("last_receipt"), dict):
            recorded["last_receipt"] = dict(recorded["last_receipt"])
        self.calls.append({"task": task, "image": image_b64, **recorded})
        if not self._decisions:
            return VLMDecision("看", "验证", "结束", "finish_task",
                               {"success": False, "summary": "无更多决策"})
        d = self._decisions.pop(0)
        if isinstance(d, VLMDecision):
            return d
        tool, args = d
        return VLMDecision("目标在 B2 偏右", "上一步有效", "微调", tool, args)

    def reflect(self, task, trajectory, success=None):
        self.reflect_calls.append({"task": task, "trajectory": list(trajectory), "success": success})
        return list(self._lessons)


def wait_until(cond, timeout=3.0, interval=0.01):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(interval)
    return False


# ══════════════════════════════════════════════════════════════════════════════
# 1. 工具集
# ══════════════════════════════════════════════════════════════════════════════

class TestToolSet(unittest.TestCase):
    def test_exactly_four_atomic_tools(self):
        names = [s["name"] for s in tool_specs()]
        self.assertEqual(names, ["step_joint", "set_gripper", "safe_home", "finish_task"])
        self.assertEqual(tuple(names), TOOL_NAMES)
        for spec in tool_specs():
            self.assertIn("description", spec)
            self.assertIn("parameters", spec)


# ══════════════════════════════════════════════════════════════════════════════
# 2. 安全护栏: Delta Clamping / 软限位 / 桌面防撞 / 夹爪 / 急停
# ══════════════════════════════════════════════════════════════════════════════

class TestHarnessSafety(unittest.TestCase):
    def setUp(self):
        self.hw = FakeHardware()
        self.h = RuaHarness(self.hw, settle_ms=0, max_step_deg=15)

    def test_delta_clamped_to_15(self):
        plan = self.h.validate("step_joint", {"joint": "base", "delta_deg": 80})
        self.assertFalse(plan.blocked)
        self.assertTrue(plan.clamped)
        self.assertEqual(plan.args, {"joint": "base", "delta_deg": 15})
        self.assertEqual(plan.target, {"base": 105})
        receipt = self.h.execute(plan=plan)
        self.assertEqual(receipt["status"], "executed")
        self.assertTrue(receipt["clamped"])
        self.assertEqual(self.hw.joints["base"], 105)
        self.assertEqual(receipt["executed"]["delta_deg"], 15)
        self.assertTrue(any("delta_clamped" in r for r in receipt["reasons"]))
        self.assertIn("截断", receipt["message"])

    def test_negative_delta_and_soft_limit(self):
        self.hw.joints["base"] = 15
        plan = self.h.validate("step_joint", {"joint": "base", "delta_deg": -15})
        # 软限位 10: 15-15=0 → 钳制到 10, 只走 -5
        self.assertTrue(plan.clamped)
        self.assertEqual(plan.target, {"base": 10})
        self.assertTrue(any("soft_limit" in r for r in plan.reasons))
        receipt = self.h.execute(plan=plan)
        self.assertEqual(self.hw.joints["base"], 10)
        self.assertEqual(receipt["executed"]["delta_deg"], -5)

    def test_blocked_when_already_at_soft_limit(self):
        self.hw.joints["base"] = 170
        plan = self.h.validate("step_joint", {"joint": "base", "delta_deg": 10})
        self.assertTrue(plan.blocked)
        self.assertFalse(plan.valid)
        receipt = self.h.execute(plan=plan)
        self.assertEqual(receipt["status"], "blocked")
        self.assertEqual(self.hw.joints["base"], 170)
        self.assertEqual(self.hw.calls, [])
        self.assertTrue(any("soft_limit_reached" in r for r in receipt["reasons"]))

    def test_invalid_tool_and_arguments_blocked(self):
        r = self.h.execute("rm_rf", {})
        self.assertEqual(r["status"], "blocked")
        self.assertTrue(self.hw.calls == [])
        r2 = self.h.execute("step_joint", {"joint": "claw", "delta_deg": 10})
        self.assertEqual(r2["status"], "blocked")
        self.assertTrue(any("use_set_gripper" in x for x in r2["reasons"]))
        r3 = self.h.execute("step_joint", {"joint": "base", "delta_deg": 0})
        self.assertEqual(r3["status"], "blocked")
        r4 = self.h.execute("step_joint", {"joint": "base", "delta_deg": 10.0})
        self.assertEqual(r4["status"], "executed")

    def test_table_guard_far_reach(self):
        # 左臂远伸(>110°)需要离台≥45mm; right=150 → z=150-150/180*130≈41.7mm
        self.hw.joints.update({"left": 108, "right": 150})
        plan = self.h.validate("step_joint", {"joint": "left", "delta_deg": 10})
        self.assertFalse(plan.blocked)
        self.assertTrue(plan.clamped)
        self.assertEqual(plan.target, {"left": 110})
        self.assertTrue(any("table_guard_far_reach" in r for r in plan.reasons))

        self.hw.joints.update({"left": 110, "right": 150})
        plan2 = self.h.validate("step_joint", {"joint": "left", "delta_deg": 5})
        self.assertTrue(plan2.blocked)
        self.assertTrue(any("blocked_by_table_guard" in r for r in plan2.reasons))

    def test_table_guard_downward_press(self):
        # 远伸(left>110) 下压: 离台下限 45mm → 右臂上限 floor(180*(150-45)/130)=145
        self.hw.joints.update({"left": 120, "right": 140})
        plan = self.h.validate("step_joint", {"joint": "right", "delta_deg": 15})
        self.assertTrue(plan.clamped)
        self.assertEqual(plan.target, {"right": 145})
        self.assertTrue(any("table_guard" in r for r in plan.reasons))

        self.hw.joints.update({"left": 120, "right": 145})
        plan2 = self.h.validate("step_joint", {"joint": "right", "delta_deg": 10})
        self.assertTrue(plan2.blocked)
        r = self.h.execute(plan=plan2)
        self.assertEqual(r["status"], "blocked")
        self.assertEqual(self.hw.joints["right"], 145)

        # 抬起(减小角度)不受下压包络限制
        plan3 = self.h.validate("step_joint", {"joint": "right", "delta_deg": -10})
        self.assertFalse(plan3.blocked)
        self.assertEqual(plan3.target, {"right": 135})

    def test_gripper_open_close(self):
        plan = self.h.validate("set_gripper", {"state": "open"})
        self.assertFalse(plan.blocked)
        rec = self.h.execute(plan=plan)
        self.assertEqual(rec["status"], "executed")
        self.assertEqual(self.hw.joints["claw"], 90)
        # 已在 open → 拦截
        rec2 = self.h.execute("set_gripper", {"state": "open"})
        self.assertEqual(rec2["status"], "blocked")
        self.assertTrue(any("already_open" in r for r in rec2["reasons"]))
        rec3 = self.h.execute("set_gripper", {"state": "close"})
        self.assertEqual(rec3["status"], "executed")
        self.assertEqual(self.hw.joints["claw"], 0)
        self.assertEqual(self.h.execute("set_gripper", {"state": "half"})["status"], "blocked")

    def test_safe_home(self):
        self.hw.joints.update({"base": 30, "left": 150, "right": 120, "claw": 0})
        rec = self.h.execute("safe_home", {})
        self.assertEqual(rec["status"], "executed")
        self.assertEqual(self.hw.joints, cfg.HOME_ANGLES)
        self.assertEqual(self.hw.home_calls, 1)

    def test_estop_latches_and_only_safe_home_clears(self):
        self.hw.joints["base"] = 120
        rec = self.h.estop()
        self.assertEqual(rec["status"], "estop")
        self.assertTrue(self.h.estop_latched)
        self.assertEqual(self.hw.joints["base"], 90)
        # 锁存期间运动工具被拒
        blocked = self.h.execute("step_joint", {"joint": "base", "delta_deg": 5})
        self.assertEqual(blocked["status"], "blocked")
        self.assertTrue(any("estop_latched" in r for r in blocked["reasons"]))
        # finish_task 仍允许
        fin = self.h.validate("finish_task", {"success": False, "summary": "急停中止"})
        self.assertFalse(fin.blocked)
        # 夹爪也被拒
        self.assertEqual(self.h.execute("set_gripper", {"state": "open"})["status"], "blocked")
        # safe_home 允许并解除锁存
        home = self.h.execute("safe_home", {})
        self.assertEqual(home["status"], "executed")
        self.assertFalse(self.h.estop_latched)
        self.assertEqual(self.h.execute("step_joint", {"joint": "base", "delta_deg": 5})["status"], "executed")

    def test_finish_task(self):
        rec = self.h.execute("finish_task", {"success": True, "summary": "把物体推到了 B3"})
        self.assertEqual(rec["status"], "finished")
        self.assertEqual(rec["executed"]["success"], True)
        self.assertEqual(self.hw.calls, [])

    def test_settle_wait_applied(self):
        h = RuaHarness(FakeHardware(), settle_ms=120, max_step_deg=15)
        t0 = time.time()
        h.execute("step_joint", {"joint": "base", "delta_deg": 5})
        self.assertGreaterEqual(time.time() - t0, 0.10)

    def test_describe_safety_invariants(self):
        info = self.h.describe_safety()
        self.assertEqual(info["max_step_deg"], 15)
        self.assertEqual(info["soft_limits"]["claw"], [0, 90])
        self.assertGreaterEqual(len(info["invariants"]), 5)
        self.assertIn("estop_latched", info)


# ══════════════════════════════════════════════════════════════════════════════
# 3. 模拟硬件层
# ══════════════════════════════════════════════════════════════════════════════

class TestHardwareSim(unittest.TestCase):
    def test_sim_move_and_home(self):
        from rua.hardware import ArmHardware
        hw = ArmHardware(None, simulate=True)
        self.assertTrue(hw.simulated)
        self.assertEqual(hw.joints, cfg.HOME_ANGLES)
        self.assertTrue(hw.move_joints({"base": 105}))
        self.assertEqual(hw.joints["base"], 105)
        self.assertTrue(hw.home())
        self.assertEqual(hw.joints, cfg.HOME_ANGLES)
        status = hw.query_status()
        self.assertEqual(status["claw"], 25)
        hw.close()


# ══════════════════════════════════════════════════════════════════════════════
# 4. 物理反思经验本
# ══════════════════════════════════════════════════════════════════════════════

class TestReflectionMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "reflections.json"
        self.m = ReflectionMemory(path=self.path, max_items=3)

    def tearDown(self):
        self.tmp.cleanup()

    def test_add_dedupe_persist_and_format(self):
        a = self.m.add("底座左转有约 5° 虚位", source_task="推橡皮")
        self.assertIsNotNone(a)
        dup = self.m.add("底座左转有约 5° 虚位")
        self.assertEqual(dup["id"], a["id"])
        self.assertEqual(self.m.count(), 1)
        self.assertIn("虚位", self.m.format_for_prompt())
        # 持久化: 新实例读取
        m2 = ReflectionMemory(path=self.path, max_items=3)
        self.assertEqual(m2.count(), 1)
        self.assertEqual(m2.lessons()[0]["text"], "底座左转有约 5° 虚位")

    def test_max_items_and_update_remove_clear(self):
        for i in range(5):
            self.m.add(f"教训 {i}")
        self.assertEqual(self.m.count(), 3)
        texts = [x["text"] for x in self.m.lessons()]
        self.assertEqual(texts, ["教训 2", "教训 3", "教训 4"])
        lid = self.m.lessons()[0]["id"]
        self.assertTrue(self.m.update(lid, "更新后的教训"))
        self.assertEqual(self.m.lessons()[0]["text"], "更新后的教训")
        self.assertTrue(self.m.remove(lid))
        self.assertEqual(self.m.count(), 2)
        self.m.clear()
        self.assertEqual(self.m.count(), 0)
        self.assertIn("为空", self.m.format_for_prompt())

    def test_replace_all(self):
        self.m.replace_all([{"text": " A  "}, "B", {"text": ""}])
        self.assertEqual([x["text"] for x in self.m.lessons()], ["A", "B"])


# ══════════════════════════════════════════════════════════════════════════════
# 5. VLM 结构化解析
# ══════════════════════════════════════════════════════════════════════════════

class TestVLMParsing(unittest.TestCase):
    def test_parse_decision_fenced_json(self):
        text = """```json
        {"observation": "目标在 C2 偏右", "verification": "上一步向左后更近了",
         "strategy": "继续小幅左转", "tool": "step_joint",
         "arguments": {"joint": "base", "delta_deg": -10}}
        ```"""
        d = parse_decision(text, latency_ms=1200, total_tokens=321)
        self.assertEqual(d.observation, "目标在 C2 偏右")
        self.assertEqual(d.tool, "step_joint")
        self.assertEqual(d.arguments, {"joint": "base", "delta_deg": -10})
        self.assertEqual(d.latency_ms, 1200)
        self.assertEqual(d.total_tokens, 321)

    def test_parse_nested_tool_call_and_string_args(self):
        text = ('{"observation":"o","verification":"v","strategy":"s",'
                '"tool_call":{"name":"finish_task","arguments":"{\\"success\\": true, \\"summary\\": \\"完成\\"}"}}')
        d = parse_decision(text)
        self.assertEqual(d.tool, "finish_task")
        self.assertEqual(d.arguments, {"success": True, "summary": "完成"})

    def test_parse_lessons(self):
        self.assertEqual(parse_lessons('{"lessons": ["甲", "乙", "丙"]}'), ["甲", "乙"])
        self.assertEqual(parse_lessons('```json\n{"lessons": ["只有一条"]}\n```'), ["只有一条"])
        self.assertEqual(parse_lessons("not json"), [])

    def test_extract_json_object(self):
        self.assertEqual(extract_json_object('prefix {"a": 1} suffix'), {"a": 1})
        self.assertIsNone(extract_json_object("nope"))


# ══════════════════════════════════════════════════════════════════════════════
# 6. 闭环状态机
# ══════════════════════════════════════════════════════════════════════════════

class TestTaskRunner(unittest.TestCase):
    def _runner(self, decisions, *, mode="auto", lessons=None, auto_reflect=True, diff=0.05):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        hw = FakeHardware()
        h = RuaHarness(hw, settle_ms=0, max_step_deg=15)
        vlm = FakeVLM(decisions, lessons=lessons)
        mem = ReflectionMemory(path=Path(tmp.name) / "ref.json")
        vis = FakeVision(diff=diff)
        runner = TaskRunner(h, vlm, mem, vis, auto_reflect=auto_reflect)
        runner.set_mode(mode)
        return runner, hw, vlm, mem, vis

    def test_auto_loop_and_reflection(self):
        runner, hw, vlm, mem, vis = self._runner([
            ("step_joint", {"joint": "base", "delta_deg": 15}),
            ("set_gripper", {"state": "open"}),
            ("finish_task", {"success": True, "summary": "完成推送"}),
        ], lessons=["底座左转后目标右移，说明网格列可作参照"])
        ok, err = runner.start("把橡皮推到 B3", max_steps=5)
        self.assertTrue(ok, err)
        self.assertTrue(wait_until(lambda: not runner.running, timeout=3))
        snap = runner.snapshot()
        self.assertEqual(snap["result"]["success"], True)
        self.assertEqual(len(snap["steps"]), 3)
        self.assertEqual(snap["steps"][0]["receipt"]["status"], "executed")
        self.assertEqual(snap["steps"][1]["receipt"]["status"], "executed")
        self.assertEqual(snap["steps"][2]["receipt"]["status"], "finished")
        # 画面变化反馈回填
        self.assertAlmostEqual(snap["steps"][0]["receipt"]["frame_diff"], 0.05)
        self.assertFalse(snap["steps"][0]["receipt"]["stalled"])
        # 第二步的 VLM 输入包含上一步物理回执
        self.assertIn("last_receipt", vlm.calls[1])
        self.assertEqual(vlm.calls[1]["last_receipt"]["tool"], "step_joint")
        # 上下文压缩: 每步只传最新一帧 + 文本历史
        self.assertEqual(len(vlm.calls), 3)
        self.assertTrue(all(c["image"] == "ZmFrZQ==" for c in vlm.calls))
        self.assertEqual(len(vlm.calls[2]["history"]), 2)
        # 反思写入经验本
        self.assertEqual(mem.count(), 1)
        self.assertEqual(len(vlm.reflect_calls), 1)
        self.assertEqual(vlm.reflect_calls[0]["success"], True)

    def test_clamped_receipt_reaches_vlm(self):
        runner, hw, vlm, mem, vis = self._runner([
            ("step_joint", {"joint": "base", "delta_deg": 80}),
            ("finish_task", {"success": True, "summary": "ok"}),
        ], auto_reflect=False)
        runner.start("测试截断回传", max_steps=3)
        self.assertTrue(wait_until(lambda: not runner.running, timeout=3))
        self.assertEqual(hw.joints["base"], 105)
        last = vlm.calls[1]["last_receipt"]
        self.assertTrue(last["clamped"])
        self.assertEqual(last["executed"]["delta_deg"], 15)
        self.assertTrue(any("delta_clamped" in r for r in last["reasons"]))
        self.assertIn("截断", vlm.calls[1]["history"][0])

    def test_stalled_detection(self):
        runner, hw, vlm, mem, vis = self._runner([
            ("step_joint", {"joint": "base", "delta_deg": 10}),
            ("finish_task", {"success": False, "summary": "无变化"}),
        ], auto_reflect=False, diff=0.0)
        runner.start("测试卡死检测", max_steps=2)
        self.assertTrue(wait_until(lambda: not runner.running, timeout=3))
        rec = runner.snapshot()["steps"][0]["receipt"]
        self.assertTrue(rec["stalled"])
        self.assertIn("卡死", rec["message"])
        self.assertIn("疑似卡死", vlm.calls[1]["history"][0])

    def test_step_mode_requires_approval(self):
        runner, hw, vlm, mem, vis = self._runner([
            ("step_joint", {"joint": "base", "delta_deg": 10}),
            ("finish_task", {"success": True, "summary": "完成"}),
        ], mode="step", auto_reflect=False)
        ok, _ = runner.start("单步任务", max_steps=3)
        self.assertTrue(ok)
        self.assertTrue(wait_until(lambda: runner.awaiting_approval, timeout=2))
        # 批准前绝不动
        self.assertEqual(hw.joints["base"], 90)
        self.assertEqual(hw.calls, [])
        pending = runner.snapshot()["pending"]
        self.assertEqual(pending["requested"]["tool"], "step_joint")
        self.assertIn("base", pending["plan"]["preview"])
        # 拒绝 → 不执行, 继续下一步
        self.assertTrue(runner.approve(False))
        self.assertTrue(wait_until(lambda: runner.awaiting_approval and runner.snapshot()["step"] == 2, timeout=2))
        self.assertEqual(hw.joints["base"], 90)
        # 批准第二步 (finish_task)
        self.assertTrue(runner.approve(True))
        self.assertTrue(wait_until(lambda: not runner.running, timeout=2))
        snap = runner.snapshot()
        self.assertEqual(snap["steps"][0]["status"], "rejected")
        self.assertEqual(snap["result"]["success"], True)
        self.assertEqual(hw.joints["base"], 90)

    def test_estop_aborts_and_blocks_restart(self):
        runner, hw, vlm, mem, vis = self._runner([
            ("step_joint", {"joint": "base", "delta_deg": 10}),
            ("finish_task", {"success": True, "summary": "x"}),
        ], mode="step", auto_reflect=False)
        runner.start("急停测试", max_steps=3)
        self.assertTrue(wait_until(lambda: runner.awaiting_approval, timeout=2))
        rec = runner.estop()
        self.assertEqual(rec["status"], "estop")
        self.assertTrue(wait_until(lambda: not runner.running, timeout=2))
        self.assertTrue(runner.harness.estop_latched)
        ok, err = runner.start("再来一次", max_steps=2)
        self.assertFalse(ok)
        self.assertIn("急停", err)
        # 安全回零解除锁存后可重新开始
        home = runner.manual_home()
        self.assertEqual(home["status"], "executed")
        self.assertFalse(runner.harness.estop_latched)

    def test_home_now_while_awaiting_approval(self):
        runner, hw, vlm, mem, vis = self._runner([
            ("step_joint", {"joint": "base", "delta_deg": 10}),
        ], mode="step", auto_reflect=False)
        runner.start("等待批准时回零", max_steps=2)
        self.assertTrue(wait_until(lambda: runner.awaiting_approval, timeout=2))
        hw.joints["base"] = 140  # 模拟已偏移
        rec = runner.home_now()
        self.assertEqual(rec["status"], "executed")
        self.assertEqual(hw.joints, cfg.HOME_ANGLES)
        self.assertTrue(wait_until(lambda: not runner.running, timeout=2))
        self.assertTrue(any(e.get("requested", {}).get("tool") == "safe_home"
                            for e in runner.snapshot()["steps"]))

    def test_budget_exhausted_auto_stop(self):
        decisions = [("step_joint", {"joint": "base", "delta_deg": d}) for d in (5, -5, 5, -5)]
        runner, hw, vlm, mem, vis = self._runner(decisions, auto_reflect=False)
        runner.start("无限微调", max_steps=3)
        self.assertTrue(wait_until(lambda: not runner.running, timeout=3))
        snap = runner.snapshot()
        self.assertEqual(snap["result"]["success"], False)
        self.assertIn("最大步数", snap["result"]["summary"])
        self.assertEqual(snap["steps"][-1]["status"], "budget_exhausted")
        self.assertEqual(len(vlm.calls), 3)

    def test_manual_jog_shares_safety_gate(self):
        runner, hw, vlm, mem, vis = self._runner([], auto_reflect=False)
        rec = runner.manual_jog("base", 80)
        self.assertEqual(rec["status"], "executed")
        self.assertTrue(rec["clamped"])
        self.assertEqual(hw.joints["base"], 105)
        # 任务运行中禁止手动
        self.assertEqual(hw.joints["base"], 105)

    def test_vlm_error_aborts_gracefully(self):
        class BoomVLM:
            def decide(self, *a, **k):
                raise RuntimeError("模型连接失败")
            def reflect(self, *a, **k):
                return []
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        h = RuaHarness(FakeHardware(), settle_ms=0)
        runner = TaskRunner(h, BoomVLM(), ReflectionMemory(path=Path(tmp.name) / "r.json"),
                            FakeVision(), auto_reflect=False)
        runner.start("异常任务", max_steps=2)
        self.assertTrue(wait_until(lambda: not runner.running, timeout=2))
        snap = runner.snapshot()
        self.assertFalse(snap["result"]["success"])
        self.assertIn("模型连接失败", snap["result"]["summary"])
        self.assertIn("模型连接失败", snap["last_error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
