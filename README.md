<!--
  MeArm RUA — Robot-Use Agent 极简研究原型
  Safe Hardware Harness · Single VLM Loop · Observe → Reason → Act → Verify
-->
<p align="center">
  <img src="https://img.shields.io/badge/Mode-RUA%20Prototype-4cc2ff?style=flat-square" alt="RUA">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Deps-4%20Core%20Packages-success" alt="Deps">
  <img src="https://img.shields.io/badge/VLM-Qwen3.5--2B%20%7C%20DeepSeek%20Flash%20%7C%20Kimi%20K3.1-8b5cf6" alt="VLM">
  <img src="https://img.shields.io/badge/Arduino-Uno%20R3-teal?logo=arduino&logoColor=white" alt="Arduino">
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License">
</p>

<h1 align="center">🦾 MeArm RUA — Robot-Use Agent 极简研究原型</h1>

<p align="center">
  <b>安全硬件层 + Agentic Harness + 单一 VLM 闭环 + 可视化研究台</b><br>
  <code>python rua_server.py</code> &nbsp;·&nbsp; 仅 Flask/SocketIO · OpenCV · PySerial · OpenAI SDK
</p>

> **仓库包含两个版本，互不影响：**
> - **★ RUA 版（本文重点，推荐）** — 极简 Robot-Use Agent 研究原型：4 个任务无关原子工具、四道硬安全防线、单一多模态 VLM 闭环、单屏三栏控制台。入口 `rua_server.py`，详见 [RUA.md](RUA.md)。
> - **🧩 经典版（Legacy，原样保留）** — 原「MeArm 具身智能演示台」：语音/手势/YOLO/三层意图路由/TF-IDF 自学习完整 Demo。入口 `workbench_server.py`，原文完整保留在 [README 文末](#-经典版legacy完整具身交互演示)。

---

## 📖 目录（RUA 版）

- [🎯 设计原则：砍掉展示外设，只留四块](#-设计原则砍掉展示外设只留四块)
- [✨ RUA 功能矩阵](#-rua-功能矩阵)
- [🧠 模型推荐与 API 版本（2026-12）](#-模型推荐与-api-版本2026-12)
- [🧱 硬件与固件](#-硬件与固件)
- [📦 环境要求（仅 4 类核心包）](#-环境要求仅-4-类核心包)
- [🚀 RUA 快速开始](#-rua-快速开始)
- [🛡️ 安全护栏：Hardware-Safe Agentic Harness](#️-安全护栏hardware-safe-agentic-harness)
- [🔄 单一 VLM 闭环：Observe → Reason → Act → Verify](#-单一-vlm-闭环observe--reason--act--verify)
- [🖥️ 可视化研究台：单屏三栏](#️-可视化研究台单屏三栏)
- [💾 物理反思经验本](#-物理反思经验本)
- [🗺️ 分阶段落地验证路线](#️-分阶段落地验证路线)
- [🗂️ RUA 目录结构](#️-rua-目录结构)
- [🧪 测试与已知边界](#-测试与已知边界)
- [🧩 经典版（Legacy）完整内容](#-经典版legacy完整具身交互演示)

---

## 🎯 设计原则：砍掉展示外设，只留四块

**RUA（Robot-Use Agent）**：通用多模态大模型不做机械臂专项训练，而是像操作电脑一样——看画面、调用工具、观察结果、自我纠错地操作机器人。它和 VLA 不是替代关系：VLA 是训练分布内又快又稳的「技能」（System 1），RUA 是零样本理解新指令、拆步规划、失败恢复的「大脑」（System 2）。

本仓库把原来的「大作业演示台」压成四块：

```
┌──────────────────────────────────────────────────────────────────────┐
│ ④ 可视化研究台   templates/rua.html   Flask + SocketIO 单屏三栏        │
│    顶栏 E-STOP/HOME/模式 · 左 单路视觉+关节仪表盘 · 右 思维链+回执流    │
└──────────────▲──────────────────────────────────┬────────────────────┘
               │ rua_state 推送 / /api/state      │ HTTP 指令
┌──────────────┴──────────────────────────────────▼────────────────────┐
│ ③ 单一 VLM 闭环   rua/loop.py                                        │
│    每轮只给最新一帧图 + 文本轨迹 + 上一步物理回执                      │
│    Observe → Reason →（Step Mode 人工批准）→ Act → Verify → 反思       │
└──────────────▲──────────────────────────────────┬────────────────────┘
               │ 带网格/HUD 的 JPEG + 四段 JSON   │ 唯一一个工具调用
┌──────────────┴──────────────────────────────────▼────────────────────┐
│ ② Agentic Harness   rua/harness.py   （VLM 不可绕过）                 │
│    4 工具: step_joint / set_gripper / safe_home / finish_task         │
│    四道防线: Delta Clamping · 软限位+桌面防撞 · 逐关节供电 · 稳定门控   │
│    双向回执: 请求 vs 实际 · clamped/blocked/reasons · frame_diff/stalled│
└──────────────▲──────────────────────────────────┬────────────────────┘
               │ 关节角 / ACK:DONE                │ 单关节顺序命令
┌──────────────┴──────────────────────────────────▼────────────────────┐
│ ① 安全硬件层   rua/hardware.py ──串口 115200──▶ main.ino（原样复用）   │
│    串口/模拟模式 · 逐关节等待到位 · E-STOP 最高优先级直接 home          │
└──────────────────────────────────────────────────────────────────────┘
```

### 极简减法清单：砍掉什么、留下什么

| 原仓库模块 / 功能 | RUA 版处理 | 理由 |
|---|---|---|
| Vosk 语音、Edge-TTS、MediaPipe 手势 | **彻底删除**（经典版保留） | 外围交互包装；前端统一文本下发任务 |
| 人脸检测、性别识别、握手/打招呼 | **彻底删除** | 写死的业务演示，违背 RUA 任务无关零样本范式 |
| YOLOv8s、PyTorch/CUDA、HSV 颜色抓取 | **彻底删除** | 视觉定位交给多模态 VLM，不再维护检测模型与重型算力 |
| 三层意图路由（30 条关键词规则） | **彻底删除** | 取消规则拦截与多路分流，统一由单一 VLM 闭环决策 |
| `mearm_learner`（TF-IDF 聊天画像） | **推倒重写** → `rua/memory.py` | 放弃对话偏好记忆，改为极轻量**物理反思经验本**（JSON） |
| `main.ino`、`servo_zero.ino`、`servo_test.py` | **原样保留** | 0–180° / HOME=90° 坐标系、调零流程、固件安全底座扎实 |
| 安全步进、急停回零、串口通信 | **保留并升级** → `rua/hardware.py` + `rua/harness.py` | 成为 VLM 与机械臂之间不可绕过的**安全中介层** |
| Flask + SocketIO Web 工作台 | **保留并瘦身** → `templates/rua.html` | 去掉三路视频流与闲聊界面，改为单屏三栏 RUA 控制台 |

---

## ✨ RUA 功能矩阵

### 🧠 单一 VLM 闭环
| 功能 | 说明 |
|---|---|
| **统一多模态接口** | 任意 OpenAI 兼容 VLM：本地 `qwen3.5:2b` / 云端 `deepseek-flash` / `kimi-k3.1-pro` 一键切换 |
| **四段结构化输出** | 强制输出 `observation` / `verification` / `strategy` + 唯一一个工具调用 |
| **Lean 上下文压缩** | 只保留最新一帧图像；旧步骤仅保留极简纯文本轨迹 + 压缩回执 |
| **Step / Auto 双模式** | Step Mode 每步预览待批；Auto Mode 全自动闭环，步数耗尽自动停机 |
| **物理反思经验本** | 任务结束由 VLM 提炼 1–2 条物理教训，JSON 持久化，下次任务自动注入 |
| **手动微调** | 界面 `±5/±15` 按钮与 RUA 共用同一 Harness，第一阶段无 VLM 也能验证安全底座 |

### 👁️ 轻量视觉外骨骼（纯 OpenCV / CPU）
| 功能 | 说明 |
|---|---|
| **6×4 网格标尺** | 半透明网格，格子编号 `A1–F4`（列 A–F 左→右，行 1–4 上→下），给 VLM 稳定空间参照 |
| **关节 HUD** | 底边四关节角度 + 软限位余量条，颜色随余量由绿→琥珀→红 |
| **状态角标** | 顶边 `STABLE / MOVING / E-STOP` 与 `STEP n` |
| **画面变化检测** | 动作前后原始帧像素变化比例 `frame_diff`，判断舵机卡死/空转 |
| **单路 MJPEG** | 网格叠加 / 原始画面一键切换 |

### 🛡️ 安全 & 硬件
| 功能 | 说明 |
|---|---|
| **4 个原子工具** | `step_joint` 相对步进 · `set_gripper` 夹爪开合 · `safe_home` 安全回零 · `finish_task` 结束任务 |
| **Delta Clamping** | 无论 VLM 要求多大增量，单次每关节最多 ±15° |
| **软限位 + 桌面防撞** | 关节软限位 + 几何离台高度包络（常规 30mm / 远伸 45mm），下压与远伸自动截断或拦截 |
| **电气过载保护** | 保留固件轮转步进 + 上位机逐关节下发等待 `ACK:DONE`，避免 4×SG90 同时启动拉垮 USB 供电 |
| **E-STOP 急停锁存** | 最高优先级，直接中断并回零；锁存期间仅允许 `safe_home` / `finish_task`，人工回零后恢复 |
| **稳定门控 + 卡死检测** | 动作完成等待 450ms 再采样；画面变化 <0.2% 标记 `stalled` 并回传 VLM |
| **模拟模式** | 无串口/无硬件自动降级模拟，整条闭环可离线跑通 |

---

## 🧠 模型推荐与 API 版本（2026-12）

### 大脑：本地优先 Qwen3.5-2B，云端可选旗舰 VLM

| 方案 | 模型 | 推荐理由 |
|---|---|---|
| **本地默认** | **Qwen3.5-2B** (`ollama pull qwen3.5:2b`) | 2.27B 稠密、**原生多模态**（文本+图像+视频入、文本出）、262K 上下文、支持工具调用、Apache 2.0；默认非思考模式。**一个模型同时承担文本推理与视觉理解**，无需 llava / YOLO / PyTorch；8GB 显存或 16GB 内存即可 |
| 本地进阶 | `qwen3.5:4b` / `qwen3.5:9b` | 4B 是官方「轻量 Agent 基座」；9B 需更大显存（约 ≥12GB） |
| 云端文本+视觉 | **`deepseek-flash`**（DeepSeek-V4.1-Flash-1214） | 旧名 `deepseek-chat`/`deepseek-reasoner` 已于 2026-07-24 弃用；`deepseek-flash` 已支持图像理解，可一个 Key 同时做文本与视觉；`deepseek-v4-pro` 不支持图像 |
| 云端视觉备选 | **`kimi-k3.1-pro`**（Moonshot） | K2 系列（含旧版 `kimi-k2.6`）计划 2026-12 底下线，迁移到 Kimi K3.1 Pro（原生视觉，1M 上下文） |

```ini
# .env —— 方案 A：本地 Qwen3.5-2B（默认，无需 Key）
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen3.5:2b
OLLAMA_VISION_MODEL=qwen3.5:2b

# 方案 B：云端 DeepSeek（设置 LLM_API_KEY 后自动切换并覆盖本地）
# LLM_API_KEY=sk-your-key
# LLM_API_BASE_URL=https://api.deepseek.com
# LLM_API_MODEL=deepseek-flash

# 方案 C：独立视觉端点（例如文本 DeepSeek + 视觉 Moonshot）
# VISION_API_KEY=sk-your-moonshot-key
# VISION_API_BASE_URL=https://api.moonshot.cn/v1
# VISION_API_MODEL=kimi-k3.1-pro
```

> 💡 提示：本地 2B 适合低成本验证闭环与离线演示；若开放词汇桌面任务较难，第二阶段可先用云端旗舰 VLM 在 Step Mode 下建立上限，再评估本地小模型差距。

### SmolVLA 等 VLA 的位置：可调用的 System 1 技能，不是 RUA 大脑

- `lerobot/smolvla_base`：约 **450M**（SmolVLM2-500M 主干 + ~100M flow-matching 动作专家），输入多视角 RGB + 本体状态 + 语言指令，输出 50 步连续动作块；单卡可微调，推理可到 CPU。
- **不能直接替换 Qwen3.5-2B**：它不擅长时间推理、任务拆解与失败恢复，且是给 SO-100/SO-101 等 LeRobot 机械臂训练的，本 MeArm（4 舵机、单目、无编码器）需先采 ≥30 条一致示教轨迹微调，并通常要在 Linux/WSL2 + Python 3.10/3.11 单独安装 `lerobot[smolvla]`。
- 正确的混合范式：**RUA（Qwen3.5-2B）负责观察、拆步、纠错；微调后的 SmolVLA 作为某个高频子技能的底层策略插件**。极简版默认不启用，`requirements-rua.txt` 不包含 lerobot。

### API 版本变更速查

| 组件 | 旧（仓库原值） | 现（2026-12） |
|---|---|---|
| 本地 Ollama 模型 | `qwen2.5:7b` + `llava` | **`qwen3.5:2b`**（一个模型兼顾文本+视觉，可选 `qwen3.5:4b/9b`） |
| DeepSeek 模型名 | `deepseek-chat`（已弃用） | **`deepseek-flash`**（V4.1-Flash-1214）或 `deepseek-v4-pro` |
| Moonshot 视觉模型 | `kimi-k2.6`（K2 系列将下线） | **`kimi-k3.1-pro`** |

---

## 🧱 硬件与固件

> RUA 版**复用经典版 `main.ino` 固件与全部硬件**，引脚、协议、坐标系不变（`HOME = base/left/right 90°, claw 25°`）。完整接线细节与组装步骤见 [经典版硬件搭建](#-硬件搭建)。

| 类别 | 物料 | 数量 | 备注 |
|------|------|:---:|------|
| 🔩 结构 | MeArm V1.0 亚克力套件 | 1 | 3mm 激光切割 |
| 🔌 主控 | Arduino Uno R3 / Nano | 1 | 或兼容板 |
| ⚙️ 舵机 | SG90 9g 微型舵机 | 4 | 底座 D11 / 左臂 D10 / 右臂 D9 / 夹爪 D6 |
| 📷 摄像头 | USB 摄像头 | 1 | 笔记本自带或手机 IP 摄像头 |
| 🔋 电源 | 5-6V DC / 2A+ | 1 | **强烈建议外接** |
| 🎤 可选（仅经典版） | USB 麦克风 | 1 | RUA 版不需要语音硬件 |

```text
Arduino Uno USB 5V 只能提供 ~500mA；四个 SG90 同时启动峰值 > 1A → Uno 重启或舵机无力。
✅ 必须外接 5-6V DC / 2A+ 电源，与 Arduino GND 共地。
✅ RUA 版安全模式下上位机逐关节下发、每个关节等待到位后再发下一个，进一步降低瞬时电流。
```

固件协议（`main.ino`，115200 bps，文本行）：

```
Python → Arduino : "base:105" | "base:90,left:95" | "home" | "status"
Arduino → Python : READY | ACK:MOVE | ACK:DONE | ACK:HOME | STATUS:base:..,left:..,right:..,claw:.. | ERR:..
```

---

## 📦 环境要求（仅 4 类核心包）

| 组件 | 版本 | 说明 |
|------|:---:|------|
| 🐍 Python | 3.10+ | 与经典版一致 |
| 🌐 Flask + Flask-SocketIO | ≥3.0 / ≥5.3 | Web 控制台 + `rua_state` 实时推送（`async_mode=threading`） |
| 👁️ OpenCV (`opencv-python`) | ≥4.8 | 采集、网格/HUD 叠加、画面变化检测（自带 numpy） |
| 🔌 PySerial | ≥3.5 | Arduino 串口；未安装/无硬件自动模拟模式 |
| 🧠 OpenAI SDK (`openai`) | ≥1.0 | 访问任意 OpenAI 兼容 VLM 端点 |
| 🖥️ 浏览器 | 任意现代浏览器 | 单屏三栏控制台 |

```bash
pip install -r requirements-rua.txt
```

**不再需要**：Vosk、PyAudio、edge-tts、pygame、MediaPipe、PyTorch、Ultralytics、scikit-learn、eventlet、python-dotenv。无需下载 YOLO 权重、Vosk 语音模型或 llava 视觉模型。

---

## 🚀 RUA 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/dingkaihu63/mearm-embodied-demo.git
cd mearm-embodied-demo
pip install -r requirements-rua.txt
```

### 2. 准备 VLM（本地或云端二选一）

```bash
# A. 本地：安装 Ollama 后拉取 Qwen3.5-2B（约 2.7-3.1GB，原生多模态）
ollama pull qwen3.5:2b

# B. 云端：复制 .env.example 为 .env，填写 LLM_API_KEY（DeepSeek deepseek-flash）
#    或设置 VISION_API_* 使用 kimi-k3.1-pro
```

> 模型文件不随仓库分发；**只装你打算用的那一个模型即可**，不需要再下载 YOLO / Vosk / llava / PyTorch 权重。

### 3. 烧录固件（沿用原 `main.ino`，未改动）

Arduino IDE 打开 `main.ino` → 选择 Arduino Uno + COM 端口 → 上传。首次组装先用 `servo_zero.ino` / `servo_test.py` 调零。

### 4. 启动 RUA 控制台

```bash
# 模拟模式（无硬件，整条闭环/手动调试均可跑）
python rua_server.py

# 连接真实机械臂
python rua_server.py --port COM3

# 指定摄像头 / 自动搜索 / 手机 IP 摄像头
python rua_server.py --port COM3 --cam 0
python rua_server.py --port COM3 --cam auto
python rua_server.py --port COM3 --ip-cam http://192.168.1.5:8080/video
```

浏览器打开 **http://localhost:5000**。

### 5. 第一次使用建议顺序

1. **不接 VLM 先验安全底座**：在左侧关节面板点 `−15 / −5 / +5 / +15`，确认越界请求只会走边界量并出现 `clamped/blocked` 回执；点 `E-STOP` 后所有运动按钮被拒，直到 `HOME` 回零解除锁存。
2. **切到「单步审批 Step」**：在底栏输入任务（如 `把桌面上的橡皮推到网格 B3 区域`），观察右侧每步的 观察/验证/策略 与安全闸门预览，点「批准执行 / 拒绝并重规划」。
3. **稳定后切「全自动 Auto」**：跑完整闭环，结束后在「物理反思经验本」查看 VLM 沉淀的物理教训。

### 6. 运行测试（纯标准库，无需硬件/模型）

```bash
python -m unittest discover -s tests -v     # 30 tests
```

---

## 🛡️ 安全护栏：Hardware-Safe Agentic Harness

RUA 让大模型直接「操作」物理机械臂，最大风险是空间幻觉（一次要求旋转 80°、或把夹爪怼进桌面）。因此 Harness 是 VLM 与机械臂之间**不可绕过**的硬约束中间件：VLM 永远拿不到串口，只能调用 4 个任务无关原子工具。

### 4 个极简正交原子工具

| 工具 | 参数 | 语义 |
|---|---|---|
| **`step_joint`** | `joint` ∈ {base, left, right}, `delta_deg` | **相对步进**：一次只微调一个关节；不要求绝对坐标/逆解，规避单目无深度 + SG90 精度差 + 亚克力虚位 |
| **`set_gripper`** | `state` ∈ {open, close} | 夹爪张开（90°）/ 闭合（0°） |
| **`safe_home`** | — | 安全回零 `HOME=(90,90,90,25)`，并解除急停锁存 |
| **`finish_task`** | `success`, `summary` | 结束任务并汇报状态 |

### 四道硬安全防线

1. **单步幅度截断（Delta Clamping）**：无论 VLM 输出多大增量，单次每关节强制 ≤ **15°**（`RUA_MAX_STEP_DEG`），防亚克力臂杆高速撞击。
2. **软限位 + 桌面防撞包络**：`base 10–170°`、`left 5–175°`、`right 5–165°`、`claw 0–90°`；高度近似 `z = 150 − (right/180)×130 mm`，下压时常规需离台 ≥30mm、远伸（`left>110°`）需 ≥45mm；触边继续下压/远伸直接 `blocked_by_table_guard`。
3. **电气过载保护（继承原安全模式）**：固件轮转单舵机步进；上位机 `SAFE_STEP_MODE` 逐关节顺序下发并逐关节等待 `ACK:DONE`，避免 4×SG90 同时启动拉爆 Uno 的 500mA USB 供电；**E-STOP** 最高优先级，随时直接 `home` 并锁存。
4. **动作防抖与稳定门控**：每步运动后等待 **450ms**（300–500ms 可调）让亚克力结构停稳，再截取下一帧；`frame_diff` 比较前后帧像素变化，若已下发运动但变化 <0.2% → 回执 `stalled=true`（疑似卡死/空转），交给 VLM 换策略。

### 双向物理回执（Bidirectional Feedback）

每次调用返回结构化 `receipt`：请求值 vs 实际值、`clamped / blocked / reasons`、执行前后关节角、耗时、`frame_diff` 与 `stalled`。截断、拦截、卡死都不会被静默吞掉，而是压缩后喂回给 VLM 下一步推理。

```json
{
  "tool": "step_joint",
  "requested": {"joint": "base", "delta_deg": 80},
  "executed": {"joint": "base", "angle": 105, "delta_deg": 15},
  "status": "executed",
  "clamped": true,
  "blocked": false,
  "reasons": ["delta_clamped: 请求 +80° → 截断为 +15°"],
  "frame_diff": 0.0312,
  "stalled": false,
  "duration_ms": 512,
  "message": "底座 90° → 105° (Δ+15°)；注意触发安全截断/限位: delta_clamped: 请求 +80° → 截断为 +15°"
}
```

---

## 🔄 单一 VLM 闭环：Observe → Reason → Act → Verify

每轮只做四拍：

1. **Observe**：截取当前带网格 + 关节 HUD 的画面，连同结构化回执与文本历史摘要发给 VLM；
2. **Reason**：VLM 强制输出四段 JSON：
   ```json
   {
     "observation": "目标橡皮在 C2 格子右下，夹爪在画面左下边缘",
     "verification": "上一步底座左转 15° 后，夹爪向目标靠近约半格",
     "strategy": "继续左转 10°，避免越过目标",
     "tool": "step_joint",
     "arguments": {"joint": "base", "delta_deg": -10}
   }
   ```
3. **Act**：Harness 校验（dry-run）→ Step Mode 先预览待批 / Auto Mode 直接执行 → 等待稳定 450ms；
4. **Verify**：拍新图计算 `frame_diff`，回填回执，进入下一轮；直到 `finish_task`、步数耗尽（1–20 可设）或急停。

**Lean 上下文压缩**：每次只发送最新一帧图像；更早步骤的图片全部丢弃，只保留极简文本轨迹，例如
`第2步：step_joint(joint=base, delta_deg=+15) → executed: 底座 90° → 105° (Δ+15°)，画面变化 3.1%；画面：目标在 C2 偏右`
——显著压低 Token 与延迟，也避免历史视觉信息干扰当前判断。

**视觉外骨骼（纯 OpenCV，不做检测）**：6 列 × 4 行半透明网格，格子左上角编号 `A1…F4`；底边叠加四关节角度与软限位余量角标；顶边状态角标 `STABLE / MOVING / E-STOP` 与 `STEP n`。

---

## 🖥️ 可视化研究台：单屏三栏

| 区域 | 内容 |
|---|---|
| **顶栏** | 模型 / 串口 / 急停锁存状态灯；`单步审批 Step` ↔ `全自动 Auto` 模式开关；绿色 **HOME**；醒目红色 **E-STOP** |
| **左栏 · 视觉区** | 实时单路画面（MJPEG），一键切换「网格叠加 / 原始画面」，角标显示 `STABLE · 已静止可采样` / `MOVING · 闭环运行中` / `E-STOP` |
| **左栏 · 关节仪表盘** | 四条横向进度条显示 `Base / Left / Right / Claw` 当前角度，红/琥珀/绿表示软限位余量；每关节 `−15 / −5 / +5 / +15` 手动微调（夹爪为 张开/闭合）；底部串口状态、逐关节步进、单步截断、稳定门控、桌面防撞参数 |
| **右栏 · 思维链与回执流** | 每步卡片：`observation / verification / strategy`、`REQUEST` 原始工具调用、`EXECUTED / CLAMPED / BLOCKED` 实际动作、`frame_diff` / `clamped` / `stalled` 徽章、耗时与 Token；Step Mode 下待批卡片高亮显示「将执行 / 将被拦截」预览与「✓ 批准执行 / ✕ 拒绝并重规划」；顶部按钮打开**物理反思经验本**抽屉（查看、编辑、清空） |
| **底栏** | 自然语言任务输入框、最大步数预算（1–20）、`开始任务` / `停止`、状态文本、`导出轨迹`（下载 `rua_trace.json` 图文日志） |

**接口一览**：`GET /api/state`、`GET /api/export`、`POST /api/task/start|stop`、`POST /api/step/approve`、`POST /api/mode`、`POST /api/estop|home`、`POST /api/manual/jog|gripper`、`GET/POST /api/reflections`、`POST /api/reflections/clear`；视频流 `GET /video/overlay`、`/video/raw`。SocketIO 事件 `rua_state` 推送状态；若客户端脚本加载失败自动降级为轮询 `/api/state`。

---

## 💾 物理反思经验本

重构自旧版 `mearm_learner`，彻底放弃聊天记录检索，只保留一份人类可读的 JSON 文档（`memory/rua_reflections.json`），沉淀机械臂的**物理脾气与错误经验残差**：

- 示例：`底座向左存在约 5° 齿轮虚位，向左微调时需多给 5°`、`夹爪闭合到 120° 附近容易把轻质物体弹飞`；
- 每次任务结束/失败后，VLM 提炼 1–2 条简短教训追加进去（最多保留 30 条，自动去重）；
- 下次任务开始时取最近 10 条注入系统提示，构成最小化的物理自迭代闭环；
- 可在界面抽屉中直接查看、手动编辑、清空，便于对照经验积累前后成功率/步数变化。

---

## 🗺️ 分阶段落地验证路线

1. **第一阶段：安全底座与可视化控制台联调（不接 VLM）**
   完成减法清理，只留 `main.ino`、Harness 校验层与三栏前端；通过前端手动微调按钮验证四关节软限位、单步截断、逐关节顺序步进、急停响应、网格叠加画面是否稳定。
   通过标准：越界请求只动边界量并出现 `clamped/blocked` 回执；`E-STOP` 后运动全被拒，直到 `HOME` 解除锁存。
2. **第二阶段：接入 VLM 跑通单步审批闭环**
   挂载多模态 VLM（建议先用视觉空间定位强的云端旗舰验证上限），开启 **Step Mode** 跑开放词汇任务（触碰、拨动、抓取任意未见过的日用品），观察 VLM 能否看懂网格标尺并正确理解 Harness 的限位回执。
3. **第三阶段：开启全自动闭环与物理反思验证**
   切 **Auto Loop**，专门测试三个能体现 RUA 价值的场景：**执行中途人为挪走目标后的动态纠偏**、**故意改变摄像头摆放角度后的零样本适应**、**经验本记录 SG90 虚位教训后重复同一任务步数是否明显减少**。

---

## 🗂️ RUA 目录结构

```
mearm-embodied-demo/
├── rua/                        # ★ RUA 极简研究原型
│   ├── config.py               #   配置 (.env 轻量解析; Qwen3.5-2B/DeepSeek/Kimi 自动适配)
│   ├── hardware.py             #   ① 安全硬件层 (串口/模拟/逐关节步进/急停)
│   ├── harness.py              #   ② Agentic Harness (4 工具 + 四道防线 + 物理回执)
│   ├── vision.py               #   OpenCV 采集 + 6×4 网格标尺 + 关节 HUD + frame_diff
│   ├── vlm.py                  #   单一 VLM 客户端 + 四段 JSON 解析 + 反思提炼
│   ├── loop.py                 #   ③ 闭环状态机 (Step/Auto + 手动调试 + 反思触发)
│   ├── memory.py               #   物理反思经验本 (JSON)
│   └── server.py               #   ④ Flask + SocketIO 控制台
├── templates/rua.html          #   RUA 单屏三栏控制台
├── rua_server.py               #   RUA 入口脚本
├── requirements-rua.txt        #   仅 4 类核心依赖
├── RUA.md                      #   RUA 原型设计文档
├── tests/test_rua_prototype.py #   30 个纯标准库单元测试
│
├── （以下原经典版完整保留，未改动）
├── mearm_controller/           #   经典版核心控制 (16 模块)
├── mearm_learner/              #   经典版 TF-IDF 自学习
├── templates/workbench.html    #   经典版 Web 仪表盘
├── main.ino / servo_zero.ino / servo_test.py
├── workbench_server.py         #   经典版入口
├── requirements.txt            #   经典版依赖
├── DEPENDENCIES.md · 技术文档.md · MeArm工作台系统手册.md · 测试教程.md
└── README.md                   #   本文件（RUA 版 + 经典版原文）
```

---

## 🧪 测试与已知边界

- **单元测试**：`python -m unittest discover -s tests -v` 覆盖 4 工具 schema、Delta Clamping、软限位、桌面防撞（远伸/下压）、夹爪、安全回零、急停锁存、模拟硬件、经验本、VLM JSON 解析、Auto/Step 闭环、拒绝重规划、卡死检测、预算耗尽、异常中止等 30 项。
- **单目 + 线性高度近似**：`z = 150 − right/180×130mm` 仅用于桌面防撞包络，不是精确几何；桌面/相机安装变化后请通过 `RUA_Z_MAX_MM` / `RUA_Z_MIN_MM` / `RUA_TABLE_CLEARANCE_MM` 等环境变量重新标定。
- **`frame_diff` 局限**：光照突变、摄像头抖动或背景移动会造成误判；`stalled` 只是提示，由 VLM 结合画面判断。
- **无位置/力反馈**：舵机失步或机械卡住时固件仍会在计数到位后发 `ACK:DONE`；`stalled` 与画面核对是主要兜底。
- **模拟模式**：只验证逻辑与闭环，不代替真机第一阶段安全联调。

---

## 🧩 经典版（Legacy）：完整具身交互演示

> 以下为原「MeArm 具身智能演示台」README 原文，**完整保留**。
> 经典版代码、文档与入口 `workbench_server.py` 均未改动；其中默认模型仍写作 `qwen2.5:7b` / `deepseek-chat` / `kimi-k2.6`，新的本地/云端模型推荐（**Qwen3.5-2B**、`deepseek-flash`、`kimi-k3.1-pro`）与依赖更新见上方 RUA 章节及新版 `.env.example`。

---

<!--
  MeArm Embodied Intelligence Demo
  Perception -> Reasoning -> Action | Voice · Gesture · Vision · LLM · Arduino · TTS
-->
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.11%2B-cu128?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/CUDA-12.8-green?logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/Ultralytics-8.4-purple?logo=yolo&logoColor=white" alt="Ultralytics">
  <img src="https://img.shields.io/badge/Arduino-Uno%20R3-teal?logo=arduino&logoColor=white" alt="Arduino">
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License">
  <img src="https://img.shields.io/badge/Platform-Win11-blue?logo=windows&logoColor=white" alt="Platform">
</p>

<h1 align="center">🦾 MeArm 具身智能演示台</h1>

<p align="center">
  <b>感知 → 推理 → 行动</b>：全栈运行的具身智能最小闭环<br>
  Voice &nbsp;·&nbsp; Gesture &nbsp;·&nbsp; Vision &nbsp;·&nbsp; LLM &nbsp;·&nbsp; Serial &nbsp;·&nbsp; TTS
</p>

<p align="center">
  <i>💬 "抓红色那个" "拿杯子" "你好" "再见" &nbsp;|&nbsp; ✋ 握拳 · 张开手掌 · 食指指向</i>
</p>

---

## 📖 目录

- [💡 项目简介](#-项目简介)
- [✨ 功能矩阵](#-功能矩阵)
- [🧱 硬件搭建](#-硬件搭建)
- [📦 环境要求](#-环境要求)
- [🚀 快速开始](#-快速开始)
- [🧠 LLM 配置](#-llm-配置)
- [⌨️ 命令行参数](#️-命令行参数)
- [🎮 使用指南](#-使用指南)
- [🏗️ 系统架构](#️-系统架构)
- [🗂️ 项目结构](#️-项目结构)
- [🔧 配置参考](#-配置参考)
- [🐛 故障排查](#-故障排查)
- [📄 许可 & 致谢](#-许可--致谢)

---

## 💡 项目简介

**具身智能 (Embodied Intelligence)** 的核心命题：智能不能只活在抽象符号里——它需要一具身体，去**感知**物理世界、**理解**上下文、并**付诸行动**。

本项目用不到 **300 元** 的硬件，搭建了完整的具身智能最小闭环：

| 环节 | 含义 | 实现 | 位置 |
|:---:|------|------|:---:|
| 👁️ **感知** | 看见、听见、察觉手势 | 摄像头 + 麦克风 + MediaPipe | 本地 |
| 🧠 **推理** | 理解意图、做出决策 | Ollama / 云端 LLM | 本地/云端 |
| 🦾 **行动** | 执行物理动作 | Arduino + 4×SG90 舵机 | 本地 |
| 🔊 **反馈** | 自然的语音回应 | Edge-TTS 神经网络合成 | 本地 |

> 🎯 **定位**：可运行、可修改、可理解的动手 Demo——适合用来理解「AI × 机器人」的工作方式。

---

## ✨ 功能矩阵

### 🧠 智能交互

| 功能 | 说明 |
|------|------|
| **LLM 意图解析** | Ollama / 云端 API 自适应，NL → 结构化动作 |
| **三层意图架构** | 关键词快匹配 → 多模态视觉 → 纯文本 LLM |
| **离线语音识别** | Vosk 中/英文双模型并行，无需联网 |
| **手势控制** | MediaPipe 21 点手部关键点，6 种手势 |
| **语音合成播报** | Edge-TTS 神经网络语音，自然口语回复 |
| **自学习闭环** | TF-IDF 交互记忆 → 用户画像 → Prompt 增强 |
| **空间记忆** | 每次放置自动记录 (物体/坐标/时间)，支持上下文查询 |

### 👁️ 视觉感知

| 功能 | 说明 |
|------|------|
| **YOLOv8s 检测** | 80 类物体，CUDA 加速 ~5ms/帧 |
| **HSV 颜色定位** | 红/绿/蓝/黄四色，始终运行，不依赖 GPU |
| **API 视觉回退** | 无 GPU 时自动切换到视觉 LLM |
| **三路 MJPEG 流** | 检测标注 / 原始画面 / HSV 掩膜 |

### 🛡️ 安全 & 控制

| 功能 | 说明 |
|------|------|
| **安全模式** | 逐关节步进，防 USB 过载重启 |
| **LLM 增强 IK** | 目标超出范围 → LLM 推理替代坐标 → 自动缩回 |
| **紧急停止** | 一键回零，即时中断所有运动 |
| **冷却 & 迟滞** | 手势/语音双重去重，避免误触发 |

---

## 🧱 硬件搭建

### 物料清单

> **图纸参考**：[Instructables: MeArm V1.0](https://www.instructables.com/MeArm-Robot-Arm-Your-Robot-V10/) — 含激光切割 DXF 图纸和装配步骤。

| 类别 | 物料 | 数量 | 备注 |
|------|------|:---:|------|
| 🔩 结构 | MeArm V1.0 亚克力套件 | 1 | 3mm 激光切割 |
| 🔌 主控 | Arduino Uno R3 / Nano | 1 | 或兼容板 |
| ⚙️ 舵机 | SG90 9g 微型舵机 | 4 | 底座/左臂/右臂/夹爪 |
| 📷 摄像头 | USB 摄像头 | 1 | 笔记本自带或手机 IP 摄像头 |
| 🎤 麦克风 | USB / 3.5mm | 1 | 语音识别用 |
| 🔋 电源 | 5-6V DC / 2A+ | 1 | **强烈建议外接** |
| 📎 紧固件 | M3 螺丝+螺母 | 若干 | M3×6/8/10/12/20mm |
| 🔧 可选 | Arduino 传感器扩展板 | 1 | 简化接线 |

### 舵机接线

| 舵机 | 功能 | Arduino 引脚 |
|------|------|:-----------:|
| 底座 (base) | 水平旋转 | **D11** |
| 左侧 (left) | 肩关节升降 | **D10** |
| 右侧 (right) | 肘关节伸缩 | **D9** |
| 夹爪 (claw) | 开合抓取 | **D6** |

> ⚠️ **组装前先校准舵机**：运行 `servo_test.py` 将每个舵机调到中位，再安装臂杆，避免卡死或扫齿。

### ⚡ 电源警告

```
Arduino Uno USB 5V 只能提供 ~500mA。
四个 SG90 同时启动峰值 > 1A → USB 供电会导致 Uno 重启或舵机无力。

✅ 必须外接 5-6V DC / 2A+ 电源，与 Arduino GND 共地。
   安全模式下逐关节步进可降低瞬时电流，但仍建议外接电源。
```

---

## 📦 环境要求

### 软件版本

| 组件 | 最低 | 推荐 | 说明 |
|------|:---:|:---:|------|
| 🐍 Python | 3.10 | **3.10** (Conda) | 虚拟环境推荐 |
| 🔥 PyTorch | 2.0 | **2.11+cu128** | CUDA 12.8, RTX 5060 |
| 🎯 Ultralytics | 8.0 | **8.4** | YOLOv8s |
| 🔧 CUDA | 11.8 | **12.8** | GPU 加速 (可选) |
| 🖥️ Ollama | latest | latest | 本地 LLM |
| 📦 Arduino IDE | 1.8+ | 2.x | 烧录固件 |

### Python 依赖

```bash
# 核心 (必装)
flask>=3.0.0 flask-socketio>=5.3.0   # Web 服务 + WebSocket
openai>=1.0.0 python-dotenv>=1.0.0   # LLM 客户端 + 配置

# 视觉 (必装)
opencv-python>=4.8.0 numpy>=1.24.0

# 串口 (必装)
pyserial>=3.5

# 语音识别 (必装)
vosk>=0.3.45 pyaudio>=0.2.14

# 语音合成 (必装)
edge-tts>=6.1.0 pygame>=2.5.0

# 手势识别 (必装)
mediapipe>=0.10.0

# YOLO 物体检测 (推荐，有 GPU 时)
torch>=2.0.0 ultralytics>=8.0.0

# 自学习 (可选)
scikit-learn>=1.3.0
```

### 模型文件清单

> 模型文件**不包含在仓库中**，请按指引下载。

| 模型 | 大小 | 用途 | 必装 | 安装 |
|------|------|------|:---:|------|
| **Vosk 中文语音** | ~44 MB | 中文离线 ASR | ✅ | `wget` 解压到 `models/` |
| **Vosk 英文语音** | ~41 MB | 英文离线 ASR | ✅ | `wget` 解压到 `models/` |
| **MediaPipe 手势** | ~7.5 MB | 21 关键点检测 | ✅ | `wget` 到 `models/` |
| **Ollama LLM** | ~4-8 GB | 意图解析+回复 | ✅ | `ollama pull qwen2.5:7b` |
| **YOLOv8s** | ~22 MB | 80 类物体检测 | ⭐ | 首次运行自动下载 |
| **Ollama 视觉** | ~4-7 GB | 多模态理解 | ○ | `ollama pull llava` |
| **Vosk 中文大** | ~1.4 GB | 高精度中文 ASR | ○ | `wget` 解压 |

> ✅ 必装 &nbsp; ⭐ 推荐 &nbsp; ○ 可选

---

## 🚀 快速开始

### 1. 克隆 & 安装

```bash
git clone https://github.com/dingkaihu63/mearm-embodied-demo.git
cd mearm-embodied-demo

# 推荐 Conda 虚拟环境
conda create -n py310 python=3.10 -y
conda activate py310
pip install -r requirements.txt

# 有 NVIDIA GPU 时 (推荐)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 2. 下载模型

```bash
mkdir -p models

# Vosk 中文语音 (必装)
wget https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip
unzip vosk-model-small-cn-0.22.zip -d models/ && rm vosk-model-small-cn-0.22.zip

# Vosk 英文语音 (必装)
wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
unzip vosk-model-small-en-us-0.15.zip -d models/ && rm vosk-model-small-en-us-0.15.zip

# MediaPipe 手势 (必装)
wget -O models/hand_landmarker.task   https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

### 3. 安装 Ollama & 拉取模型

从 [ollama.com](https://ollama.com) 下载安装，然后：

```bash
ollama pull qwen2.5:7b        # 必装 — 中文意图解析

# 可选视觉模型
ollama pull llava             # 多模态画面理解 (无 GPU 回退)
```

### 4. 烧录 Arduino 固件

Arduino IDE 打开 `main.ino` → 选择 **Arduino Uno** + COM 端口 → 上传。

### 5. 配置 (可选)

```bash
cp .env.example .env
# 编辑 .env 按需修改 (LLM 提供者/模型路径/串口)
```

### 6. 启动

```bash
# 模拟模式 (无硬件)
python workbench_server.py

# 连接机械臂
python workbench_server.py --port COM3

# 完整模式
python workbench_server.py --port COM3 --cam auto

# 关键词模式 (无需 LLM)
python workbench_server.py --no-llm
```

浏览器自动打开 → **http://localhost:5000**

---

## 🧠 LLM 配置

### 方案 A：本地 Ollama (默认)

```bash
# .env
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_VISION_MODEL=llava:latest   # 可选
```

### 方案 B：云端 API

```bash
# .env
LLM_API_KEY=sk-your-deepseek-key
LLM_API_BASE_URL=https://api.deepseek.com
LLM_API_MODEL=deepseek-chat
```

### 方案 C：混合模式

```bash
# .env
LLM_API_KEY=sk-your-deepseek-key    # 文本用 DeepSeek
OLLAMA_VISION_MODEL=llava:latest    # 视觉用 Ollama
```

### 云端多模态视觉

```bash
# .env
VISION_API_KEY=sk-your-moonshot-key
VISION_API_BASE_URL=https://api.moonshot.cn/v1
VISION_API_MODEL=kimi-k2.6
```

### 意图解析三层架构

```
用户输入 (语音/手势/文本)
        │
        ▼
┌─ 第一层：关键词快匹配 ──────────────────┐
│  30 条规则 · 13 类别 · < 1ms · 零 API    │
│  命中 (置信度 ≥0.5) → 直接执行 ✅         │
└──────────┬──────────────────────────────┘
           │ 未命中
           ▼
┌─ 第二层：多模态视觉解析 ─────────────────┐
│  摄像头画面 + 语音 → 视觉 LLM            │
│  命中 → 执行 ｜ 未配置 → 跳过            │
└──────────┬──────────────────────────────┘
           │ 未命中
           ▼
┌─ 第三层：纯文本 LLM 解析 ────────────────┐
│  自然语言 → JSON 意图 → 执行             │
│  失败 → 友好回复                         │
└──────────────────────────────────────────┘
```

---

## ⌨️ 命令行参数

```
用法: python workbench_server.py [选项]

硬件连接:
  --port PORT          Arduino 串口 (如 COM3)
  --cam INDEX          摄像头索引 (0=默认, auto=自动搜索)
  --ip-cam URL         手机 IP 摄像头 URL

LLM 配置:
  --ollama-url URL     Ollama API 地址
  --api-key KEY        云端 LLM API Key
  --api-base-url URL   云端 LLM API 地址
  --vision-api-key KEY 云端视觉 API Key
  --no-llm             仅关键词规则模式

服务:
  --host HOST          绑定地址 (默认 0.0.0.0)
  --web-port PORT      Web 端口 (默认 5000)
  --no-browser         不自动打开浏览器

其他:
  --no-voice           禁用语音识别
  --unsafe             关闭安全模式 (需外接电源)
```

---

## 🎮 使用指南

### 🎤 语音指令

| 类别 | 示例 | 效果 |
|------|------|------|
| 🙋 社交 | `"你好"` `"早上好"` | 打招呼 |
| 🙏 礼貌 | `"谢谢"` `"辛苦了"` | 语音回复 |
| 👋 告别 | `"再见"` `"拜拜"` `"bye"` | 挥手告别 |
| 🎯 颜色抓取 | `"抓红色"` `"拿蓝色那个"` `"捡绿色"` | 抓取指定颜色 |
| 🎯 物体抓取 | `"抓杯子"` `"拿苹果"` `"捡瓶子"` | YOLO 识别抓取 |
| 🔄 旋转 | `"左转"` `"右转"` | 底座旋转 |
| 📐 升降 | `"抬高"` `"放低"` `"举起来"` | 手臂升降 |
| ↔️ 伸缩 | `"前伸"` `"后缩"` `"收回来"` | 肘部伸缩 |
| ✋ 夹爪 | `"张开"` `"闭合"` `"抓住"` | 夹爪开合 |
| 🏠 回零 | `"回家"` `"回零"` `"home"` | 回到初始位 |
| 🛑 停止 | `"停止"` `"暂停"` `"停"` | 停止运动 |
| 📊 状态 | `"你怎么样"` `"看到什么"` `"状态"` | 状态查询 |
| 🔍 空间查询 | `"刚才放的是什么"` `"把刚刚放的东西拿回来"` | 上下文记忆 |
| ❓ 帮助 | `"帮助"` `"你能做什么"` | 功能说明 |

> 💡 30 条关键词规则覆盖 13 个类别 + 空间记忆上下文查询，断网也能用。

### ✋ 手势控制

| 手势 | 触发动作 |
|------|------|
| 🖐️ 五指张开 | 问候打招呼 |
| ✊ 握拳 | 抓取 (配合语音指定) |
| ☝️ 食指指向 | 指向方向 |
| 👍 竖大拇指 | 点赞回应 |
| ✌️ 剪刀手 | 庆祝 |
| 👋 挥手 | 再见 |

### 🌐 Web 仪表盘

| 面板 | 功能 |
|------|------|
| 📷 三路摄像头 | 检测标注 / 原始 / HSV 掩膜 — 标签页切换 |
| 🎚️ 关节滑块 | base/left/right/claw 实时控制 |
| 🎯 检测结果 | 物体列表 + 一键抓取按钮 |
| 🕹️ 快捷按钮 | 回零 · 夹爪 · 手势 · 急停 |
| 🎨 HSV 调节 | 弹窗在线调参，实时预览 |
| 🔌 串口监视 | TX(蓝)/RX(绿) 双向收发 |
| 📋 事件日志 | 最近 200 条，可展开 |
| 💬 语音交互 | 文本输入框 + 语音开关 |
| ✋ 手势开关 | 一键启停 |

---

## 🏗️ 系统架构

### 感知 → 推理 → 行动 闭环

```
┌──────────────────────────────────────────────────┐
│                   感知 Perception                  │
│  🎤 Vosk 语音  │  ✋ MediaPipe 手势  │  👁️ YOLO+HSV+API │
└──────────────────────┬───────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────┐
│                   推理 Reasoning                   │
│  📝 关键词快匹配 (30条)  →  🧠 LLM 意图解析        │
│  📐 LLM 增强逆运动学 (解析解 + 三层降级)           │
└──────────────────────┬───────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────┐
│                   行动 Action                      │
│  🦾 Arduino 四舵机  →  🔊 Edge-TTS 语音回复       │
│  🌐 Flask WebSocket 实时推送                      │
└──────────────────────┬───────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────┐
│                   学习 Learning                    │
│  💾 TF-IDF 交互记忆 → 👤 用户画像 → 📈 Prompt 增强 │
│  📍 空间记忆 (物体-坐标-时间) → 上下文引用查询     │
└──────────────────────────────────────────────────┘
```

### 视觉三层检测

```
摄像头画面 (640×480)
    │
    ├─ 第 1 层：YOLOv8s (CUDA ~5ms, 每 3 帧)
    │   └─ 可用 → 80 类检测 ✅
    │
    ├─ 第 2 层：HSV 颜色检测 (始终运行)
    │   └─ 红/绿/蓝/黄 四色定位
    │
    └─ 第 3 层：API 视觉回退 (无 GPU, 每 15 帧)
        └─ Ollama vision / 云端视觉 API
```

### 空间记忆

每次 pick-and-place 操作自动记录：物体、颜色、抓取坐标、放置坐标、时间戳。

| 能力 | 示例 | 说明 |
|------|------|------|
| 📍 上下文抓取 | `"把刚刚放的东西拿回来"` | 自动查找最后放置的物体 |
| 🔍 位置查询 | `"刚才放的是什么"` | 口头回复物体位置 |
| 💾 自动记录 | 每次操作后 | 存于 `memory/spatial_memory.json` |
| 🌐 API 查询 | `GET /api/spatial-memory` | 获取完整历史 |

```json
// memory/spatial_memory.json 示例
{
  "records": [{
    "time_str": "12:30:15",
    "object_desc": "红色杯子",
    "color": "red", "class_name": "cup",
    "pick_x": 50, "pick_y": 100,
    "drop_x": 0,  "drop_y": 120
  }]
}
```

> 💡 空间记忆使机械臂理解 "刚刚"、"上次"、"那个" 等上下文指代。

### 通信协议

```
Python ── TX (115200bps) ──▶ Arduino
       base:90,left:120,right:80
       home / status

Arduino ── RX ────────────▶ Python
       READY
       ACK:MOVE → ACK:DONE
       STATUS:base:90,left:90,right:90,claw:25
       ERR:SYNTAX / ERR:BUF_OVERFLOW
```

---

## 🗂️ 项目结构

```
mearm-embodied-demo/
│
├── mearm_controller/          # 🧠 核心控制 (16 模块)
│   ├── server.py              #   主入口 & 后台线程
│   ├── config.py              #   全局配置 & 环境变量
│   ├── shared_state.py        #   线程安全共享状态
│   ├── llm_parser.py          #   LLM 意图解析 (Ollama/云端自适应)
│   ├── ik_llm.py              #   LLM 增强逆运动学
│   ├── arm_ik.py              #   解析 IK 求解器
│   ├── arm_serial.py          #   Arduino 串口桥接
│   ├── vision.py              #   视觉管线
│   ├── vision_yolo.py         #   YOLOv8s 检测器
│   ├── vision_api.py          #   API 视觉回退
│   ├── spatial_memory.py      #   空间记忆 (物体坐标→自动记录)
│   ├── voice_listener.py      #   Vosk 语音识别
│   ├── gesture_recognizer.py  #   MediaPipe 手势识别
│   ├── speaker.py             #   Edge-TTS 语音合成
│   ├── routes.py              #   Flask 路由 & SocketIO
│   └── __init__.py
│
├── mearm_learner/             # 🧠 自学习模块
│   ├── memory.py              #   TF-IDF 交互记忆
│   ├── learner.py             #   用户画像分析
│   ├── adapter.py             #   Prompt 动态增强
│   └── __init__.py
│
├── templates/
│   └── workbench.html         # 🌐 Web 仪表盘
│
├── models/                    # 📦 模型文件 (自行下载)
├── memory/                    # 💾 交互记忆 (运行时生成)
│
├── main.ino                   # 🔌 Arduino 固件
├── servo_zero.ino             # 🔧 舵机调零程序 (组装校准用)
├── workbench_server.py        # 🚀 入口脚本
├── servo_test.py              # 🔧 舵机校准工具
├── run_workbench.bat          # 🪟 Windows 启动
│
├── requirements.txt           # 📦 Python 依赖
├── .env.example               # ⚙️ 环境变量模板
├── .gitignore
│
├── README.md                  # 📖 本文件
├── DEPENDENCIES.md            # 📥 模型下载详解
├── MeArm工作台系统手册.md     # 📘 系统操作手册
├── 技术文档.md                # 📕 技术设计文档
└── 测试教程.md                # 📗 首次测试教程
```

---

## 🔧 配置参考

| 变量 | 默认值 | 说明 |
|------|--------|------|
| **本地 Ollama** | | |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | API 地址 |
| `OLLAMA_MODEL` | `qwen2.5:7b` | 文本模型 |
| `OLLAMA_VISION_MODEL` | (空) | 视觉模型 (`llava`) |
| **云端 API** | | |
| `LLM_API_KEY` | (空) | 设置后自动切换云端 |
| `LLM_API_BASE_URL` | `https://api.deepseek.com` | API 地址 |
| `LLM_API_MODEL` | `deepseek-chat` | 文本模型名 |
| `VISION_API_KEY` | (空) | 视觉 API Key |
| `VISION_API_BASE_URL` | `https://api.moonshot.cn/v1` | 视觉 API 地址 |
| `VISION_API_MODEL` | `kimi-k2.6` | 视觉模型名 |
| `VISION_API_TEMPERATURE` | `1.0` | 视觉 temperature |
| **Vosk** | | |
| `VOSK_MODEL_CN` | `models/vosk-model-small-cn` | 中文 ASR |
| `VOSK_MODEL_EN` | `models/vosk-model-small-en-us-0.15` | 英文 ASR |
| **YOLO** | | |
| `YOLO_MODEL` | `yolov8s.pt` | 模型文件 |
| `YOLO_DEVICE` | `cuda:0` | 推理设备 |
| `YOLO_ENABLED` | `True` | 启用开关 |
| **其他** | | |
| `FLASK_SECRET_KEY` | (自动生成) | Flask 密钥 |
| `SERIAL_PORT` | (空) | 默认串口 |

---

## 🐛 故障排查

| 现象 | 可能原因 | 解决方法 |
|------|---------|---------|
| 🔌 串口连不上 | IDE 占用/端口号错 | 关闭 Arduino IDE，确认 COM 号 |
| ⚡ 机械臂不动 | USB 供电不足 | **外接 5V 2A+ 电源** |
| 📷 摄像头黑屏 | 索引错误 | `--cam auto` 自动搜索 |
| 🎯 YOLO 不工作 | 缺 torch/ultralytics | `pip install torch ultralytics` |
| 🎤 语音无反应 | 麦克风未接 | 检查录音设备 |
| 🤖 LLM 不响应 | Ollama 未启动 | `ollama serve` |
| ⏱️ 舵机抖动 | 角度超限 | 控制在 0-180° (claw 0-90°) |
| 🔴 ERR:SYNTAX | 固件不匹配 | 重新烧录 `main.ino` |
| 🟡 识别不到物体 | 光线/HSV 偏差 | Web UI → HSV 弹窗调参 |
| 🟠 手势误触发 | 光照变化 | 调整摄像头角度 |
| 🔵 ERR:BUF_OVERFLOW | 发送过快 | 增大 `SAFE_JOINT_DELAY` |
| 🔑 云端 API 不工作 | Key/网络问题 | 检查 Key 和代理设置 |

---

## 📄 许可 & 致谢

### 许可证

**MIT License** — 自由使用、修改和分发。

### 开源组件

| 项目 | 用途 | 许可 |
|------|------|------|
| [OpenCV](https://opencv.org) | 图像处理 | Apache 2.0 |
| [MediaPipe](https://developers.google.com/mediapipe) | 手势检测 | Apache 2.0 |
| [Vosk](https://alphacephei.com/vosk) | 语音识别 | Apache 2.0 |
| [Ultralytics](https://docs.ultralytics.com) | YOLO 检测 | AGPL-3.0 |
| [PyTorch](https://pytorch.org) | 深度学习 | BSD |
| [Ollama](https://ollama.com) | 本地 LLM | MIT |
| [Edge-TTS](https://github.com/rany2/edge-tts) | 语音合成 | GPL 3.0 |
| [Flask](https://flask.palletsprojects.com) | Web 框架 | BSD |
| [MeArm](https://mearm.com) | 机械臂设计 | CC-BY-SA |

### 模型来源

| 模型 | 来源 |
|------|------|
| Vosk 语音模型 | [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) |
| MediaPipe 手势 | [Google MediaPipe](https://storage.googleapis.com/mediapipe-models) |
| YOLOv8s | [Ultralytics](https://docs.ultralytics.com) (首次运行自动下载) |

---

<p align="center">
  <br>
  <i>🦾 Built with curiosity · Powered by open source · 2026</i>
</p>
