"""
RUA 版本配置 — 仅依赖标准库.

配置来源优先级: 进程环境变量 > 仓库根目录 .env > 默认值.
兼容经典版 .env 变量名 (OLLAMA_* / LLM_API_* / VISION_API_*),
同时提供 RUA 专属前缀 (RUA_VLM_*) 以便单独覆盖.

2026-12 模型版本备注:
  - 本地默认: Qwen3.5-2B (`ollama pull qwen3.5:2b`) — 2.27B 稠密、原生多模态
    (文本+图像输入)、262K 上下文、支持工具调用、Apache 2.0; 一个模型同时
    承担文本推理与视觉理解, 无需再安装 llava / YOLO / PyTorch.
  - 更适合跑 Agent 的本地替代: qwen3.5:4b (轻量 Agent 基座), qwen3.5:9b.
  - 云端文本/视觉: DeepSeek `deepseek-flash` (V4.1-Flash-1214, 已支持图像理解;
    旧名 deepseek-chat 已于 2026-07-24 弃用), 或 Moonshot `kimi-k3.1-pro`
    (K2 系列含 kimi-k2.6 计划 2026-12 底下线).
  - SmolVLA (lerobot/smolvla_base, 450M) 不是对话大脑, 而是可选的底层 VLA
    技能策略 (System 1), 需要先在自采数据上微调; 本极简版默认不启用.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


# ─── 轻量 .env 加载 (不引入 python-dotenv) ────────────────────────────────────
def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception:
        pass


_load_env_file(REPO_ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _env_num(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# ══════════════════════════════════════════════════════════════════════════════
# 机械本体 / 安全参数 (与 main.ino 固件坐标系一致: HOME=90°, 夹爪 0-90)
# ══════════════════════════════════════════════════════════════════════════════

JOINTS: tuple[str, ...] = ("base", "left", "right", "claw")
JOINT_CN = {"base": "底座", "left": "左臂", "right": "右臂", "claw": "夹爪"}

# 固件硬限位 (main.ino: MIN_ANGLE/MAX_ANGLE/MIN_CLAW/MAX_CLAW)
FIRMWARE_LIMITS: dict[str, tuple[int, int]] = {
    "base": (0, 180),
    "left": (0, 180),
    "right": (0, 180),
    "claw": (0, 90),
}

# 软件软限位: 在固件硬限位内再留安全余量, Harness 拒绝越界并把目标钳制到边界
SOFT_LIMITS: dict[str, tuple[int, int]] = {
    "base": (int(_env_num("RUA_SOFT_BASE_MIN", 10)), int(_env_num("RUA_SOFT_BASE_MAX", 170))),
    "left": (int(_env_num("RUA_SOFT_LEFT_MIN", 5)), int(_env_num("RUA_SOFT_LEFT_MAX", 175))),
    "right": (int(_env_num("RUA_SOFT_RIGHT_MIN", 5)), int(_env_num("RUA_SOFT_RIGHT_MAX", 165))),
    "claw": (0, 90),
}

HOME_ANGLES: dict[str, int] = {"base": 90, "left": 90, "right": 90, "claw": 25}

# 夹爪工具语义 (main.ino: cmd=0 完全闭合, cmd=90 完全张开)
GRIPPER_OPEN_ANGLE = 90
GRIPPER_CLOSE_ANGLE = 0

# ─── 第一道防线: 单步幅度截断 (Delta Clamping) ────────────────────────────────
MAX_STEP_DEG = _env_num("RUA_MAX_STEP_DEG", 15.0)

# ─── 第二道防线: 软限位 + 桌面防撞包络 ────────────────────────────────────────
# 解耦机构近似: right=0 → 末端最高 Z_MAX, right=180 → 最低 Z_MIN (距台面 mm)
Z_MAX_MM = _env_num("RUA_Z_MAX_MM", 150.0)
Z_MIN_MM = _env_num("RUA_Z_MIN_MM", 20.0)
TABLE_CLEARANCE_MM = _env_num("RUA_TABLE_CLEARANCE_MM", 30.0)       # 常规最低离台高度
TABLE_FAR_CLEARANCE_MM = _env_num("RUA_TABLE_FAR_CLEARANCE_MM", 45.0)  # 远伸时的最低离台高度
FAR_REACH_LEFT_DEG = _env_num("RUA_FAR_REACH_LEFT_DEG", 110.0)     # left 超过此角度视为远伸

# ─── 第三道防线: 电气过载保护 ────────────────────────────────────────────────
# 复用 main.ino 的逐关节轮转步进; 上位机在安全模式下也逐个关节下发, 并等待 ACK:DONE.
SAFE_STEP_MODE = _env_bool("RUA_SAFE_STEP_MODE", True)
SERIAL_BAUD = int(_env_num("RUA_SERIAL_BAUD", 115200))
SERIAL_TIMEOUT = _env_num("RUA_SERIAL_TIMEOUT", 2.0)

# ─── 第四道防线: 动作防抖 / 稳定门控 / 卡死检测 ───────────────────────────────
SETTLE_MS = int(_env_num("RUA_SETTLE_MS", 450))               # 步进完成后等待结构稳定 (300-500ms)
STALL_FRAME_DIFF = _env_num("RUA_STALL_FRAME_DIFF", 0.002)     # 画面变化低于此值视为疑似卡死
MOTION_DONE_TIMEOUT = _env_num("RUA_MOTION_DONE_TIMEOUT", 8.0)

# ─── 任务预算 ────────────────────────────────────────────────────────────────
MAX_STEPS_DEFAULT = int(_env_num("RUA_MAX_STEPS", 8))
MAX_STEPS_CAP = 20
DEFAULT_MODE = _env("RUA_DEFAULT_MODE", "step")  # step=单步审批, auto=全自动闭环
DEFAULT_TASK = _env("RUA_DEFAULT_TASK", "把桌面上的物体移到网格 B2 附近")

# ══════════════════════════════════════════════════════════════════════════════
# 视觉 / 界面
# ══════════════════════════════════════════════════════════════════════════════

CAMERA_INDEX = int(_env_num("RUA_CAMERA_INDEX", 0))
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
JPEG_QUALITY = 78
OVERLAY_ENABLED_DEFAULT = True

# 网格标尺: 6 列 (A-F) × 4 行 (1-4, 自上而下)
GRID_COLS = 6
GRID_ROWS = 4

# ══════════════════════════════════════════════════════════════════════════════
# VLM (单一 OpenAI 兼容多模态接口)
# ══════════════════════════════════════════════════════════════════════════════

# 统一入口: 显式 RUA_VLM_* 优先; 否则走云端 (LLM_API_KEY) 或本地 Ollama
_rua_key = _env("RUA_VLM_API_KEY")
_rua_base = _env("RUA_VLM_BASE_URL")
_rua_model = _env("RUA_VLM_MODEL")
_legacy_cloud_key = _env("LLM_API_KEY")

if _rua_key or _legacy_cloud_key:
    VLM_PROVIDER = "cloud"
    VLM_API_KEY = _rua_key or _legacy_cloud_key
    VLM_BASE_URL = _rua_base or _env("RUA_VLM_BASE_URL") or _env("LLM_API_BASE_URL") or "https://api.deepseek.com"
    VLM_MODEL = _rua_model or _env("RUA_VLM_MODEL") or _env("LLM_API_MODEL") or "deepseek-flash"
else:
    VLM_PROVIDER = "ollama"
    VLM_API_KEY = "ollama"
    VLM_BASE_URL = _rua_base or _env("OLLAMA_BASE_URL") or "http://localhost:11434/v1"
    VLM_MODEL = _rua_model or _env("OLLAMA_MODEL") or "qwen3.5:2b"

# 视觉专用端点: 仅在云端文本 + 独立视觉 Key (经典版 VISION_API_KEY / RUA_VLM_VISION_*) 时分离
_vkey = _env("RUA_VLM_VISION_API_KEY") or (_env("VISION_API_KEY") if VLM_PROVIDER == "cloud" else "")
if _vkey and _vkey != VLM_API_KEY:
    VLM_VISION_API_KEY = _vkey
    VLM_VISION_BASE_URL = (_env("RUA_VLM_VISION_BASE_URL") or _env("VISION_API_BASE_URL")
                           or "https://api.moonshot.cn/v1")
    VLM_VISION_MODEL = _env("RUA_VLM_VISION_MODEL") or _env("VISION_API_MODEL") or "kimi-k3.1-pro"
else:
    VLM_VISION_API_KEY = VLM_API_KEY
    VLM_VISION_BASE_URL = VLM_BASE_URL
    VLM_VISION_MODEL = VLM_MODEL

VLM_TEMPERATURE = _env_num("RUA_VLM_TEMPERATURE", 0.15)
VLM_MAX_TOKENS = int(_env_num("RUA_VLM_MAX_TOKENS", 700))
VLM_TIMEOUT = _env_num("RUA_VLM_TIMEOUT", 90.0)
VLM_JSON_MODE = _env_bool("RUA_VLM_JSON_MODE", True)

# ══════════════════════════════════════════════════════════════════════════════
# 物理反思经验本 + 服务
# ══════════════════════════════════════════════════════════════════════════════

AUTO_REFLECT = _env_bool("RUA_AUTO_REFLECT", True)
MAX_REFLECTIONS = int(_env_num("RUA_MAX_REFLECTIONS", 30))
REFLECTIONS_PATH = Path(_env("RUA_REFLECTIONS_PATH", str(REPO_ROOT / "memory" / "rua_reflections.json")))
PROMPT_REFLECTION_LIMIT = int(_env_num("RUA_PROMPT_REFLECTION_LIMIT", 10))

WEB_HOST = _env("RUA_HOST", "0.0.0.0")
WEB_PORT = int(_env_num("RUA_WEB_PORT", 5000))


def z_height_mm(right_deg: float) -> float:
    """由右臂(高度轴)角度估算末端离台高度 (mm). 线性近似, 用于桌面防撞包络."""
    right_deg = max(0.0, min(180.0, float(right_deg)))
    return Z_MAX_MM - (right_deg / 180.0) * (Z_MAX_MM - Z_MIN_MM)


def max_right_for_clearance(clearance_mm: float) -> float:
    """给定离台高度下限, 返回右臂允许的最大角度 (角度越大越低)."""
    span = max(1e-6, Z_MAX_MM - Z_MIN_MM)
    ratio = (Z_MAX_MM - clearance_mm) / span
    return max(0.0, min(180.0, ratio * 180.0))
