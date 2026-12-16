"""
RUA 版本 — 单一多模态大脑 (VLMClient)
=====================================
只保留一个 OpenAI 兼容多模态接口, 复用 .env 配置:
  - 本地 (默认): Ollama + Qwen3.5-2B (`qwen3.5:2b`, 原生多模态, 一个模型兼顾文本+视觉)
  - 云端: DeepSeek `deepseek-flash` (V4.1-Flash-1214, 支持图像) 或 Moonshot `kimi-k3.1-pro`
  - 也可以文本走云端、视觉走另一个多模态端点 (经典版 VISION_API_* 变量)

强制输出四段结构化内容 + 唯一一个原子工具调用:
  {"observation": "...", "verification": "...", "strategy": "...",
   "tool": "step_joint|set_gripper|safe_home|finish_task", "arguments": {...}}

本模块只依赖标准库 (openai 在实例化时才导入), 解析函数可独立测试.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from . import config as cfg
from .harness import tool_specs


class VLMError(RuntimeError):
    pass


@dataclass
class VLMDecision:
    observation: str
    verification: str
    strategy: str
    tool: str
    arguments: dict = field(default_factory=dict)
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    raw: str = ""

    def to_dict(self) -> dict:
        return {
            "observation": self.observation,
            "verification": self.verification,
            "strategy": self.strategy,
            "tool": self.tool,
            "arguments": dict(self.arguments),
            "latency_ms": self.latency_ms,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            },
        }


# ══════════════════════════════════════════════════════════════════════════════
# 提示词
# ══════════════════════════════════════════════════════════════════════════════

def _tools_text() -> str:
    lines = []
    for spec in tool_specs():
        props = spec["parameters"].get("properties", {})
        args = ", ".join(f"{k}:{v.get('type','any')}" for k, v in props.items()) or "无"
        enums = {k: v["enum"] for k, v in props.items() if "enum" in v}
        enum_txt = f" 取值 {enums}" if enums else ""
        lines.append(f"- {spec['name']}({args}): {spec['description']}{enum_txt}")
    return "\n".join(lines)


def build_system_prompt() -> str:
    return f"""\
你是 MeArm V1.0 桌面机械臂的 Robot-Use Agent (RUA) 大脑。
你看不到串口, 也不能直接写舵机指令; 你只能通过 4 个原子工具操作机械臂:
{_tools_text()}

【画面约定】
- 画面 640×480, 已叠加 6 列 × 4 行半透明网格: 列 A-F 从左到右, 行 1-4 从上到下.
  每个格子左上角有编号 (如 B2), 请用格子编号描述物体位置, 例如 "目标在 C2 格子偏右下".
- 画面边缘叠加当前关节角度与安全余量: base/left/right 单位度 (0-180), claw 0-90 (90 张开, 0 闭合).
- 机械臂坐标系 (供理解转向效果): base 增大 = 逆时针/向左转; left 增大 = 向前伸;
  right 增大 = 向下压低 (越接近桌面). 以上方向需结合画面验证, 不要凭空假设.

【安全硬约束 (机械臂侧强制执行, 你无法绕过)】
- step_joint 单次每关节增量会被截断到 ±{cfg.MAX_STEP_DEG:.0f}° 以内, 请求更大也会被截断;
- 关节有软限位; 右臂下压受桌面防撞包络限制 (远伸时更严); 触发截断/拦截时回执会告诉你真实执行结果;
- 每次动作后机械臂会等待约 {cfg.SETTLE_MS}ms 稳定, 并回传动作前后画面变化比例; 若画面几乎没变,
  receipt 会标记 stalled=true (可能舵机卡住/虚位/目标已被移走), 你需要换策略或先用画面确认.

【输出格式 — 只输出一个合法 JSON 对象, 不要 markdown 代码块或额外文字】
{{
  "observation": "对当前画面与目标的相对位置描述 (中文, 1-2 句)",
  "verification": "对上一步动作实际效果的验证; 首步写 '无上一步'",
  "strategy": "本步调整策略与理由 (中文, 1 句)",
  "tool": "step_joint | set_gripper | safe_home | finish_task",
  "arguments": {{... 与所选工具参数一致 ...}}
}}

【行为准则】
1. 每轮只调用一个工具; 先用 observation/verification 看清当前状态再决定动作.
2. 动作要小步走: 每次 ±5~±15°, 用多轮微调逼近目标, 不要一次要求 80°.
3. 任务完成, 或确认当前条件下无法完成时, 必须调用 finish_task(success, summary).
4. 尽量参考「物理反思经验」中的历史教训 (虚位、抓取失败模式等).
5. 若上一步回执显示 blocked / clamped / stalled, 在 verification 中说明并调整策略, 不要重复同样的错误动作.
6. 若用户任务涉及移动目标、遮挡或相机视角变化, 以当前最新画面为准重新规划.
"""


def build_user_prompt(task: str, *, step: int, max_steps: int,
                      history: Optional[list[str]] = None,
                      last_receipt: Optional[dict] = None,
                      reflections: str = "") -> str:
    hist = "\n".join(history[-8:]) if history else "（尚无历史）"
    receipt = json.dumps(last_receipt, ensure_ascii=False) if last_receipt else "（首步，无上一步回执）"
    return f"""\
【任务】{task}

【进度】第 {step} / {max_steps} 步
【上一步物理回执】{receipt}
【历史轨迹摘要】
{hist}

【物理反思经验（来自经验本）】
{reflections or "（空）"}

请根据当前带网格的画面, 输出四段结构化 JSON 与唯一一个工具调用。"""


REFLECT_SYSTEM_PROMPT = """\
你是 MeArm 机械臂的物理经验记录员. 根据一次任务的任务描述、闭环轨迹与结果,
提炼 1-2 条简短的「这台机械臂的物理脾气/教训」, 必须是可复用到其他任务的通用经验
(如虚位、限位、抓取策略、视角与网格的对应关系、卡死征兆), 不要复述任务流水账.
只输出 JSON: {"lessons": ["教训1", "教训2"]}, 每条不超过 60 字, 没有可总结的就返回 {"lessons": []}.
"""


# ══════════════════════════════════════════════════════════════════════════════
# 纯函数: JSON 解析 (可单测)
# ══════════════════════════════════════════════════════════════════════════════

_RE_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> Optional[dict]:
    """从模型文本中容错提取一个 JSON 对象."""
    if not text:
        return None
    raw = text.strip()
    candidates: list[str] = [raw]
    m = _RE_FENCE.search(raw)
    if m:
        candidates.append(m.group(1).strip())
    start, end = raw.find("{"), raw.rfind("}")
    if 0 <= start < end:
        candidates.append(raw[start:end + 1])
    for cand in candidates:
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    return None


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "; ".join(str(x).strip() for x in value if str(x).strip())
    return str(value).strip()


def parse_decision(text: str, *, latency_ms: int = 0,
                   prompt_tokens: int = 0, completion_tokens: int = 0,
                   total_tokens: int = 0) -> VLMDecision:
    """把模型输出解析为 VLMDecision; 失败抛 VLMError."""
    data = extract_json_object(text)
    if data is None:
        raise VLMError("模型回复不是合法 JSON: " + (text or "")[:160])

    # 兼容嵌套 tool_call 写法
    tool = data.get("tool")
    arguments = data.get("arguments", data.get("args", {}))
    nested = data.get("tool_call") or data.get("action")
    if isinstance(nested, dict):
        tool = nested.get("name", tool)
        arguments = nested.get("arguments", nested.get("args", arguments))
    if not tool:
        raise VLMError("JSON 缺少 tool 字段: " + (text or "")[:160])
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except Exception:
            arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}

    return VLMDecision(
        observation=_as_text(data.get("observation", data.get("观察"))),
        verification=_as_text(data.get("verification", data.get("验证"))),
        strategy=_as_text(data.get("strategy", data.get("策略"))),
        tool=str(tool).strip(),
        arguments=dict(arguments),
        latency_ms=int(latency_ms),
        prompt_tokens=int(prompt_tokens or 0),
        completion_tokens=int(completion_tokens or 0),
        total_tokens=int(total_tokens or 0),
        raw=(text or "")[:4000],
    )


def parse_lessons(text: str) -> list[str]:
    data = extract_json_object(text)
    if not data:
        return []
    raw = data.get("lessons", data.get("教训", []))
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        s = " ".join(str(item).split())
        if s:
            out.append(s[:120])
    return out[:2]


# ══════════════════════════════════════════════════════════════════════════════
# 客户端
# ══════════════════════════════════════════════════════════════════════════════

class VLMClient:
    def __init__(self, *, api_key: Optional[str] = None, base_url: Optional[str] = None,
                 model: Optional[str] = None,
                 vision_api_key: Optional[str] = None, vision_base_url: Optional[str] = None,
                 vision_model: Optional[str] = None):
        try:
            from openai import OpenAI  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise VLMError(f"openai 包未安装: {exc}") from exc

        self.provider = cfg.VLM_PROVIDER
        self.model = model or cfg.VLM_MODEL
        self.base_url = base_url or cfg.VLM_BASE_URL
        self._client = OpenAI(
            api_key=api_key or cfg.VLM_API_KEY,
            base_url=self.base_url,
            timeout=cfg.VLM_TIMEOUT,
        )
        self.vision_model = vision_model or cfg.VLM_VISION_MODEL
        self.vision_base_url = vision_base_url or cfg.VLM_VISION_BASE_URL
        if (vision_api_key or cfg.VLM_VISION_API_KEY) == (api_key or cfg.VLM_API_KEY) and \
                self.vision_base_url == self.base_url:
            self._vision_client = self._client
        else:
            self._vision_client = OpenAI(
                api_key=vision_api_key or cfg.VLM_VISION_API_KEY,
                base_url=self.vision_base_url,
                timeout=cfg.VLM_TIMEOUT,
            )

        self.system_prompt = build_system_prompt()

    def describe(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "vision_model": self.vision_model,
            "vision_base_url": self.vision_base_url,
        }

    # ── 单步决策 ──────────────────────────────────────────────────────
    def decide(self, task: str, image_b64: str, *, step: int, max_steps: int,
               history: Optional[list[str]] = None,
               last_receipt: Optional[dict] = None,
               reflections: str = "") -> VLMDecision:
        user_text = build_user_prompt(
            task, step=step, max_steps=max_steps,
            history=history, last_receipt=last_receipt, reflections=reflections,
        )
        content = [
            {"type": "text", "text": user_text},
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{image_b64}", "detail": "low"}},
        ]
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": content},
        ]
        t0 = time.time()
        resp = self._chat(vision=True, messages=messages, stream=False)
        latency_ms = int((time.time() - t0) * 1000)

        msg = resp.choices[0].message
        text = (getattr(msg, "content", None) or "").strip()
        usage = getattr(resp, "usage", None)
        return parse_decision(
            text,
            latency_ms=latency_ms,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
        )

    # ── 任务结束后的反思提炼 ──────────────────────────────────────────
    def reflect(self, task: str, trajectory: list[str], *,
                success: Optional[bool] = None) -> list[str]:
        if not trajectory:
            return []
        result = "成功" if success else ("未完成" if success is False else "未知")
        user = (
            f"任务: {task}\n结果: {result}\n闭环轨迹:\n" + "\n".join(trajectory[-12:]) +
            "\n请提炼 1-2 条可复用的物理教训, 只输出 JSON."
        )
        try:
            resp = self._chat(
                vision=False,
                messages=[
                    {"role": "system", "content": REFLECT_SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            return parse_lessons(text)
        except Exception:
            return []

    # ── 底层调用 ──────────────────────────────────────────────────────
    def _chat(self, *, vision: bool, messages: list[dict], stream: bool = False):
        client = self._vision_client if vision else self._client
        model = self.vision_model if vision else self.model
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": cfg.VLM_TEMPERATURE,
            "max_tokens": cfg.VLM_MAX_TOKENS,
        }
        if cfg.VLM_JSON_MODE:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as exc:
            # 部分本地/兼容端点不支持 response_format 或该参数组合: 去掉后重试一次
            msg = str(exc).lower()
            retriable = ("response_format" in msg or "json_object" in msg or
                         "format" in msg or "400" in msg or "invalid" in msg)
            if cfg.VLM_JSON_MODE and retriable:
                kwargs.pop("response_format", None)
                try:
                    return client.chat.completions.create(**kwargs)
                except Exception as exc2:
                    raise VLMError(f"VLM 调用失败: {exc2}") from exc2
            raise VLMError(f"VLM 调用失败: {exc}") from exc
