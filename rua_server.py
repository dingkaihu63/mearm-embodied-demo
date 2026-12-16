"""RUA 版本入口脚本.

用法:
  python rua_server.py                         # 模拟硬件 + 本地 Ollama(qwen3.5:2b)
  python rua_server.py --port COM3             # 连接 Arduino 机械臂
  python rua_server.py --port COM3 --cam 0     # 指定摄像头
"""
from __future__ import annotations

import sys

from rua.server import main

if __name__ == "__main__":
    sys.exit(main())
