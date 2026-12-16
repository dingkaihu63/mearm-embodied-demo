# RUA — Robot-Use Agent 极简研究原型

> `rua_server.py` · 与经典版 `workbench_server.py` 并存，互不影响。
> 核心原则：**砍掉一切展示型外设，把仓库压缩为「安全硬件层 + Agentic Harness + 单一 VLM 闭环 + 可视化研究台」四块。**

---

## 1. 它是什么

RUA（Robot-Use Agent）指：**通用多模态大模型不针对机械臂做专项训练，而是像操作电脑一样，通过一层 Harness 读取画面、调用工具、观察结果、自我纠错地操作机器人。**

本原型把 MeArm 4 自由度桌面机械臂做成一个最小 RUA 实验台：

- **大脑只有一个**：任意 OpenAI 兼容多模态模型（本地 `qwen3.5:2b`，或云端 `deepseek-flash` / `kimi-k3.1-pro` 一键切换）
- **动作只有 4 个原子工具**：相对步进、夹爪开合、安全回零、结束任务
- **模型永远拿不到串口**：所有输出必须穿过确定性安全闸门
- **闭环四拍**：Observe（带网格的画面 + 回执）→ Reason（四段式 JSON）→ Act（Harness 执行）→ Verify（静止后拍新图比对）

### 与经典版的关系

| 项目 | 经典版 (`mearm_controller/`) | RUA 版 (`rua/`) |
|---|---|---|
| 定位 | 大作业展示：语音/手势/视觉/LLM 全栈 Demo | 极简 RUA 研究原型：单 VLM 视觉闭环 |
| 依赖 | Flask、SocketIO、OpenCV、PyAudio、Vosk、edge-tts、MediaPipe、PyTorch、Ultralytics、scikit-learn 等 | **Flask/SocketIO、OpenCV、PySerial、OpenAI SDK**（+ opencv 自带 numpy） |
| 决策 | 30 条关键词 → 视觉 LLM → 文本 LLM 三层意图路由 | 单一 VLM 闭环，每步一个工具调用 |
| 动作 | 绝对坐标 IK + 硬编码抓取序列 + 若干专用动作 | 4 个任务无关原子工具（相对步进为主） |
| 安全 | 安全模式、急停回零、冷却/迟滞、忙态保护 | 继承并升级为**四道硬防线 + 双向物理回执** |
| 记忆 | TF-IDF 聊天画像 + 空间记忆 | 极简**物理反思经验本**（JSON，VLM 自动提炼） |
| 入口 | `python workbench_server.py` | `python rua_server.py` |
| 固件 | `main.ino` | **复用同一份 `main.ino`，零修改** |

经典版的全部代码、文档、`main.ino`、`servo_zero.ino`、`servo_test.py` 均原样保留。

---

## 2. 减法清单与保留项

| 原模块 / 功能 | RUA 版处理 | 理由 |
|---|---|---|
| Vosk 语音、Edge-TTS、MediaPipe 手势 | 删除（经典版仍保留） | 外围交互，与控制核心无关；统一用文本下发任务 |
| 人脸检测、性别识别、握手/打招呼 | 删除 | 写死的业务演示，违背 RUA 任务无关、零样本范式 |
| YOLOv8s、PyTorch/CUDA、HSV 颜色抓取 | 删除 | 视觉定位全部交给多模态 VLM，不再维护专用检测模型 |
| 三层意图路由（30 条关键词） | 删除 | 取消规则分流，统一由单一 VLM 闭环决策 |
| `mearm_learner` TF-IDF 聊天画像 | **重写**为物理反思经验本 `rua/memory.py` | 放弃对话偏好，只沉淀机械臂的物理脾气 |
| `main.ino` / `servo_zero.ino` / `servo_test.py` | **原样保留** | 0–180° 统一坐标系、`HOME=90°`、调零流程与供电安全底座扎实 |
| 安全步进、急停回零、串口通信 | **保留并升级**为 `rua/hardware.py` + `rua/harness.py` | 成为 VLM 与机械臂之间不可绕过的安全中介层 |
| Flask + SocketIO Web 工作台 | **重写并瘦身** `templates/rua.html` | 去掉三路视频流与闲聊界面，改为单屏三栏闭环控制台 |

---

## 3. 架构：四块与一次闭环

```
┌─────────────────────────────────────────────────────────────────────┐
│  ④ 可视化研究台  templates/rua.html  (Flask + SocketIO, 单屏三栏)     │
│  顶栏: E-STOP · HOME · Step/Auto 模式   底栏: 任务输入 · 步数预算 · 导出│
│  左: 单路画面(网格叠加/原始) + 视觉稳定性 + 四关节安全仪表盘 + 手动微调  │
│  右: RUA 思维链卡片 + 物理回执流 + 物理反思经验本抽屉                 │
└───────────────▲───────────────────────────────────┬─────────────────┘
                │ 状态推送 rua_state / 轮询         │ HTTP 指令
┌───────────────┴───────────────────────────────────▼─────────────────┐
│  ③ RUA 闭环  rua/loop.py                                            │
│   Observe ──▶ Reason ──▶ [Step Mode 人工批准] ──▶ Act ──▶ Verify     │
│      ▲                                                      │       │
│      └──────────── 最新一帧 + 极简文本轨迹 + 物理回执 ◀───────┘       │
│   任务结束/失败 → VLM 提炼 1-2 条物理教训 → 经验本 → 下次任务注入      │
└───────────────▲───────────────────────────────────┬─────────────────┘
                │ 带网格/关节HUD 的 JPEG + 四段JSON  │ 4 个原子工具调用
┌───────────────┴───────────────────────────────────▼─────────────────┐
│  ② Agentic Harness  rua/harness.py  (VLM 无法绕过)                   │
│   工具: step_joint · set_gripper · safe_home · finish_task           │
│   四道防线: Delta Clamping ≤15° / 软限位+桌面防撞 / 逐关节步进 / 稳定门控│
│   双向回执: 请求 vs 实际 · clamped · blocked · reasons · frame_diff   │
└───────────────▲───────────────────────────────────┬─────────────────┘
                │ 当前角度 / ACK:DONE               │ 单关节顺序命令
┌───────────────┴───────────────────────────────────▼─────────────────┐
│  ① 安全硬件层  rua/hardware.py  ──串口 115200──▶  main.ino (未改动)   │
│   串口 / 模拟模式 · 逐关节等待 ACK:DONE · 急停直接 home 最高优先级      │
└─────────────────────────────────────────────────────────────────────┘
```

### 目录

```
mearm-embodied-demo/
├── rua/                        # ★ RUA 极简研究原型
│   ├── config.py               #   配置 (.env 轻量解析, 无 python-dotenv)
│   ├── hardware.py             #   ① 安全硬件层 (串口/模拟/急停)
│   ├── harness.py              #   ② Agentic Harness (4 工具 + 四道防线 + 回执)
│   ├── vision.py               #   OpenCV 采集 + 6×4 网格标尺 + 关节 HUD + frame_diff
│   ├── vlm.py                  #   单一 OpenAI 兼容多模态客户端 + 四段 JSON 解析
│   ├── loop.py                 #   ③ 闭环状态机 (Step/Auto + 手动调试 + 反思触发)
│   ├── memory.py               #   物理反思经验本 (JSON, 人类可读可编辑)
│   └── server.py               #   ④ Flask + SocketIO 控制台
├── templates/rua.html          #   RUA 单屏三栏控制台
├── rua_server.py               #   RUA 入口
├── requirements-rua.txt        #   仅 4 类核心依赖
├── RUA.md                      #   本文件
├── tests/test_rua_prototype.py #   30 个纯标准库单元测试 (无需硬件/模型)
└── （以下为原经典版，原样保留）
    mearm_controller/ · mearm_learner/ · templates/workbench.html
    main.ino · servo_zero.ino · servo_test.py · workbench_server.py
    requirements.txt · README.md(经典内容见文末) · 技术文档.md · ...
```

---

## 4. 安全护栏：Hardware-Safe Agentic Harness

### 4.1 四个原子工具（任务无关）

| 工具 | 参数 | 语义 |
|---|---|---|
| `step_joint` | `joint` ∈ {base, left, right}，`delta_deg` | **相对步进**，一次只微调一个关节；不要求绝对坐标与逆解 |
| `set_gripper` | `state` ∈ {open, close} | 夹爪张开（90°）/ 闭合（0°） |
| `safe_home` | — | 安全回零到 `HOME = (90, 90, 90, 25)`，并解除急停锁存 |
| `finish_task` | `success` ∈ bool，`summary` | 结束任务并汇报结果 |

为什么不给绝对坐标：单目无深度 + SG90 精度差 + 亚克力虚位，绝对 IK 的误差远大于相对微调；小步走还能让 VLM 每步从画面看到效果，天然形成闭环反馈。

### 4.2 四道硬安全防线

1. **单步幅度截断（Delta Clamping）**：`|delta_deg| > 15°` 一律截断为 ±15°，并在回执标记 `delta_clamped: 请求 +80° → 截断为 +15°`。
2. **软限位 + 桌面防撞包络**：
   - 软限位：`base 10–170°`、`left 5–175°`、`right 5–165°`、`claw 0–90°`；
   - 高度模型：`z = 150 − (right/180)×130 mm`；
   - 右臂下压时，常规要求 `z ≥ 30mm`（`right ≤ 166°`），左臂远伸（`left > 110°`）要求 `z ≥ 45mm`（`right ≤ 145°`）；
   - 已到边界仍要求下压 / 远伸 → **直接拦截**（`blocked_by_table_guard`）；远伸时高度不足也会拦 `left` 继续前伸。
3. **电气过载保护（继承经典版）**：
   - 固件本身 15ms 周期轮转单舵机步进；上位机 `SAFE_STEP_MODE` 再逐关节下发、逐关节等待 `ACK:DONE`；
   - **急停 E-STOP**：最高优先级，任何时刻可触发，直接 `home` 并**锁存**；锁存期间仅允许 `safe_home` / `finish_task`，必须人工安全回零才能继续。
4. **动作防抖与稳定门控 + 卡死检测**：
   - 每次运动后等待 `SETTLE_MS`（默认 450ms）再截取下一帧；
   - 比对动作前后原始画面的变化像素比例 `frame_diff`；若已下发运动但变化 `< 0.2%` → 回执标记 `stalled=true`（疑似卡死/空转/虚位）。

### 4.3 双向物理回执（Receipt）

Harness 不只执行，还会把结构化物理状态返回给 VLM 与界面：

```json
{
  "tool": "step_joint",
  "requested": {"joint": "base", "delta_deg": 80},
  "executed": {"joint": "base", "angle": 105, "delta_deg": 15},
  "status": "executed",
  "clamped": true,
  "blocked": false,
  "reasons": ["delta_clamped: 请求 +80° → 截断为 +15°"],
  "joints_before": {"base": 90, "left": 90, "right": 90, "claw": 25},
  "joints_after": {"base": 105, "left": 90, "right": 90, "claw": 25},
  "frame_diff": 0.0312,
  "stalled": false,
  "duration_ms": 512,
  "message": "底座 90° → 105° (Δ+15°)；注意触发安全截断/限位: ..."
}
```

`clamped / blocked / reasons / frame_diff / stalled / message` 会压缩后作为下一步 VLM 的 `上一步物理回执` 输入，让底层物理约束直接参与高层推理。

---

## 5. 单一 VLM 闭环与上下文压缩

### 5.1 强制四段结构化输出

模型每步只能输出一个 JSON：

```json
{
  "observation": "目标橡皮在 C2 格子右下，夹爪在画面左下边缘",
  "verification": "上一步底座左转 15° 后，夹爪向目标靠近约半格",
  "strategy": "继续左转 10°，避免越过目标",
  "tool": "step_joint",
  "arguments": {"joint": "base", "delta_deg": -10}
}
```

解析器容错处理 markdown 代码块、嵌套 `tool_call`、字符串化 `arguments`；任何不合法的回复都会被 Loop 记为 `error` 并安全停机，不会触发运动。

### 5.2 Lean 上下文压缩

- 每次请求**只发送最新一帧**带叠加的画面（JPEG 约 640×480，`detail=low`）；
- 更早步骤的图片全部丢弃，只保留极简文本轨迹，例如：
  `第2步：step_joint(joint=base, delta_deg=+15) → executed: 底座 90° → 105° (Δ+15°)，画面变化 3.1%；画面：目标在 C2 偏右`
- 上一步只传压缩后的回执（去掉 `joints_before` 等冗余字段）。

### 5.3 轻量视觉外骨骼（纯 OpenCV，无深度学习）

- 6 列 × 4 行半透明网格，每格左上角编号 `A1 … F4`（列 A–F 左→右，行 1–4 上→下）；
- 顶边状态角标 `STABLE / MOVING / E-STOP` 与当前 `STEP n`；
- 底边四关节 HUD：当前角度 + 软限位余量条（绿/琥珀/红表示余量高/中/低）；
- 前端可一键切换「网格叠加 / 原始画面」。

### 5.4 物理反思记忆（重构 `mearm_learner`）

- 文件：`memory/rua_reflections.json`（人类可读，可在界面抽屉中查看、编辑、清空）；
- 每次任务结束/失败后，VLM 额外做一次纯文本提炼，输出 1–2 条可复用的「物理脾气」教训，例如：
  - `底座向左存在约 5° 齿轮虚位，向左微调需要多给 5°`
  - `夹爪闭合到 120° 附近容易把轻物体弹飞，抓取前先半开对准`
- 下次任务开始时，最近 10 条经验自动注入系统提示；
- 设计上刻意不做聊天记录检索、不做向量库——只保留这一份轻量文档。

---

## 6. 可视化前端（单屏三栏研究控制台）

- **顶栏**：模型/串口/急停锁存状态灯；`单步审批 Step` ↔ `全自动 Auto` 切换；绿色 `HOME`；醒目红色 `E-STOP`。
- **左栏**：
  - 单路实时画面（MJPEG），网格叠加 / 原始切换，画面角标显示 `STABLE · 已静止可采样` 等状态；
  - 四关节安全仪表盘：横向进度条 + 软限位安全区 + 当前角度 + 余量颜色；每个关节带 `−15 / −5 / +5 / +15` 手动微调按钮，夹爪为 `张开 / 闭合`（与 RUA 走同一安全闸门，用于第一阶段联调）；
  - 底部状态条：串口连接/模拟、逐关节步进开关、单步截断、稳定门控、桌面防撞高度。
- **右栏**：按时间滚动的闭环卡片——每步展示 Observation / Verification / Strategy、`REQUEST` 原始工具调用、`EXECUTED / BLOCKED / CLAMPED` 实际执行与安全截断原因、画面变化比例、耗时与 Token；顶部可打开**物理反思经验本抽屉**。
  - **Step Mode** 下，VLM 的下一步会先以高亮卡片预览（含 `SAFETY GATE ▸ 将执行/将被拦截: preview`），点击「✓ 批准执行」机械臂才真正动作；「✕ 拒绝并重规划」会把拒绝原因写入历史让 VLM 下一步换策略。
- **底栏**：自然语言任务输入框、最大步数预算（1–20）、`开始任务` / `停止`、状态文本、`导出轨迹`（下载 `rua_trace.json`：模型、任务、每步思维链与回执、经验本、安全参数）。

### 主要 HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 控制台页面 |
| GET | `/video/overlay`、`/video/raw` | MJPEG 视频流 |
| GET | `/api/state` | 完整状态快照（轮询兜底） |
| GET | `/api/export` | 导出本次轨迹 JSON |
| POST | `/api/task/start` | `{task, max_steps, mode}` 启动闭环 |
| POST | `/api/task/stop` | 请求停止当前任务 |
| POST | `/api/step/approve` | `{approved: bool}` 单步审批 |
| POST | `/api/mode` | `{mode: "step"\|"auto"}` |
| POST | `/api/estop`、`/api/home` | 急停 / 安全回零 |
| POST | `/api/manual/jog`、`/api/manual/gripper` | 手动微调（同安全闸门） |
| GET/POST | `/api/reflections`、`/api/reflections/clear` | 读取 / 保存 / 清空经验本 |

SocketIO 事件 `rua_state` 负责实时推送；若浏览器无法加载 socket.io 客户端脚本，前端自动降级为 1.5s 轮询 `/api/state`，功能不受影响。

---

## 7. 模型选型与 API 版本（2026-12）

### 7.1 大脑：本地 Qwen3.5-2B（默认）或云端 VLM

| 方案 | 模型 | 说明 |
|---|---|---|
| **本地默认** | **Qwen3.5-2B** (`ollama pull qwen3.5:2b`，约 2.7–3.1GB) | 2.27B 稠密、**原生多模态**（文本+图像+视频入、文本出）、262K 上下文、支持工具调用、Apache 2.0；默认非思考模式；8GB 显存/16GB 内存余量充足。**一个模型同时做文本推理 + 视觉理解**，不再需要 llava / YOLO / PyTorch |
| 本地进阶 | `qwen3.5:4b` / `qwen3.5:9b` | 4B 官方定位「轻量 Agent 基座」；9B 需更大显存（建议 ≥12GB） |
| 云端强 VLM | **`deepseek-flash`**（DeepSeek-V4.1-Flash-1214） | 旧名 `deepseek-chat`/`deepseek-reasoner` 已于 2026-07-24 弃用；`deepseek-flash` 已支持图像理解，可与文本共用 Key；另有 `deepseek-v4-pro`（不支持图像） |
| 云端视觉备选 | **`kimi-k3.1-pro`**（Moonshot） | K2 系列（含 `kimi-k2.6`）计划 2026-12 底下线，迁移到 K3.1 Pro（原生视觉，1M 上下文） |

配置示例（`.env`）：

```ini
# 本地 Qwen3.5-2B（默认，无需 Key）
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen3.5:2b
OLLAMA_VISION_MODEL=qwen3.5:2b

# 或云端 DeepSeek（设了 Key 自动切换）
# LLM_API_KEY=sk-...
# LLM_API_BASE_URL=https://api.deepseek.com
# LLM_API_MODEL=deepseek-flash

# 或独立视觉端点
# VISION_API_KEY=sk-...
# VISION_API_BASE_URL=https://api.moonshot.cn/v1
# VISION_API_MODEL=kimi-k3.1-pro
```

> 提示：2B 本地模型适合低成本验证闭环与离线演示；若桌面任务更复杂、空间定位要求更高，建议第二阶段先在 Step Mode 下换云端旗舰 VLM 验证上限，再回到本地小模型对比差距。

### 7.2 SmolVLA 的定位（可选 System 1 技能插件）

**SmolVLA 不是对话/规划大脑**，不应替换 Qwen3.5-2B 的 RUA 位置：

- `lerobot/smolvla_base`：约 450M（SmolVLM2-500M 主干 + ~100M flow-matching 动作专家），输入多视角 RGB + 本体状态 + 语言指令，输出 50 步连续动作块（默认 6 维），可在消费级 GPU 甚至 CPU 上推理；
- 与当前 MeArm（4 舵机、单摄像头、无关节编码器、自研固件）**不直接兼容**，需要先采集 ≥30 条一致示教 episode 微调，且通常要在 Linux/WSL2 + Python 3.10/3.11 安装 `lerobot[smolvla]`；
- 合理分工：**RUA（Qwen3.5-2B）负责观察、推理、拆步与纠错；微调后的 SmolVLA 作为某个高频子技能（例如「对准并夹起」）的底层策略**。极简版暂不启用，`requirements-rua.txt` 不包含 lerobot。

---

## 8. 快速开始

```bash
# 1) 只装 4 类核心依赖
pip install -r requirements-rua.txt

# 2) 准备大脑（二选一）
#    A. 本地: 安装 Ollama 后拉取 Qwen3.5-2B
ollama pull qwen3.5:2b
#    B. 云端: 在 .env 中设置 LLM_API_KEY / LLM_API_MODEL=deepseek-flash

# 3) 烧录固件（沿用经典版 main.ino，未改动）
#    Arduino IDE 打开 main.ino → Uno → 上传

# 4) 启动（默认连 COM3 时加 --port COM3；不加则模拟模式）
python rua_server.py                 # 模拟硬件 + 摄像头 0
python rua_server.py --port COM3     # 连接真实机械臂
python rua_server.py --port COM3 --cam 0
```

打开 `http://localhost:5000`。首次使用建议：

1. 先在左侧关节面板用 `−15 / −5 / +5 / +15` 手动微调，确认画面网格、软限位截断、桌面防撞、`E-STOP` / `HOME` 与供电稳定（无需 VLM，第一阶段验证）；
2. 顶栏选 `单步审批 Step`，输入任务如「把桌面上的橡皮推到网格 B3 区域」，逐步审查 VLM 的观察与动作预览；
3. 确认稳定后再切 `全自动 Auto` 跑完整闭环。

测试（不需要硬件/模型/OpenCV）：

```bash
python -m unittest discover -s tests -v     # 30 tests
```

---

## 9. 分阶段落地验证路线

1. **第一阶段：安全底座与控制台联调（不接 VLM）**
   - 只保留 `main.ino`、Harness、三栏前端；
   - 用手动按钮验证四关节软限位、单步截断（请求 +80 只会动 15°）、逐关节顺序步进供电安全、急停响应与回锁存、网格叠加是否稳定顺滑。
   - 通过标准：请求越界只走边界量并出现 `clamped/blocked` 回执；`E-STOP` 后任何运动按钮都被拒绝，直到 `HOME`。
2. **第二阶段：接入 VLM 跑通单步审批闭环**
   - Step Mode 下先用视觉空间定位更强的云端旗舰 VLM 验证上限；
   - 开放词汇任务（触碰、拨动、夹起任意日用品），观察 VLM 能否正确读懂网格编号与 Harness 的限位回执，以及「拒绝并重规划」是否促使其换策略。
3. **第三阶段：全自动闭环与物理反思验证**
   - 切 Auto Loop，专门测试三个体现 RUA 价值的场景：
     - **执行中途人为挪走目标** → VLM 是否根据新画面纠偏；
     - **故意改变摄像头摆放角度** → 零样本适应；
     - **经验本记录 SG90 虚位/卡死教训后，重复同一任务步数是否明显减少**。

---

## 10. 已知边界

- 单目相机 + 线性高度近似（`z = 150 − right/180×130mm`）只用于桌面防撞包络，不是精确几何；真实桌面高度/相机安装变化后应通过 `RUA_Z_MAX_MM` / `RUA_Z_MIN_MM` / `RUA_TABLE_CLEARANCE_MM` 等环境变量重新标定。
- `frame_diff` 是像素变化比例，光照突变、摄像头抖动或背景移动会造成误判；`stalled` 只是提示信号，交给 VLM 结合画面判断。
- 无位置/力反馈：若舵机失步或机械卡住，固件仍会在到达目标计数后发 `ACK:DONE`；此时 `stalled` 与画面核对是主要的兜底手段。
- 模拟模式下 `ArmHardware` 不执行真实限位电控，只验证逻辑；上台前务必在真机上完成第一阶段验证。
