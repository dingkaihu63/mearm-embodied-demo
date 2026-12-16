"""
MeArm RUA (Robot-Use Agent) — 极简研究原型
=========================================
与经典版 (`mearm_controller/`) 并存, 互不依赖.

四块结构:
  rua/hardware.py  — 安全硬件层 (串口 / 模拟 / 急停 / 逐关节步进)
  rua/harness.py   — Agentic Harness (4 个原子工具 + 四道安全防线 + 物理回执)
  rua/vlm.py       — 单一 OpenAI 兼容多模态大脑 (本地 Qwen3.5-2B / 云端 VLM)
  rua/loop.py      — Observe → Reason → Act → Verify 闭环状态机
  rua/vision.py    — OpenCV 采集 + 网格标尺/关节 HUD 叠加
  rua/memory.py    — 物理反思经验本 (JSON)
  rua/server.py    — Flask + SocketIO 三栏研究台
"""
