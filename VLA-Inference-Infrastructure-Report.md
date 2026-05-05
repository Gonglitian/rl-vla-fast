# VLA 模型推理基础设施 (Infra) 全面调研报告

> 调研日期: 2026-05-03  
> 覆盖范围: Dexmo Real-Time VLA 系列、RTC 技术、SmolVLA 异步推理、VLA RL Post-training (SimpleVLA-RL/vERL)、模型量化、前向推理加速、RL Rollout 加速

---

## 目录

1. [核心问题与背景](#1-核心问题与背景)
2. [Dexmo (元力零机) Real-Time VLA 系列](#2-dexmo-元力零机-real-time-vla-系列)
3. [RTC (Real-Time Chunking) 技术](#3-rtc-real-time-chunking-技术)
4. [SmolVLA (Hugging Face)](#4-smolvla-hugging-face)
5. [VLA 推理加速技术全景](#5-vla-推理加速技术全景)
6. [推理引擎与框架](#6-推理引擎与框架)
7. [模型压缩: 蒸馏、量化、剪枝](#7-模型压缩-蒸馏量化剪枝)
8. [边缘部署策略](#8-边缘部署策略)
9. [异步/流式推理架构](#9-异步流式推理架构)
10. [VLA 强化学习 (RL) 全景](#10-vla-强化学习-rl-全景)
11. [VLA 模型量化技术深度](#11-vla-模型量化技术深度)
12. [VLA 前向推理加速技术](#12-vla-前向推理加速技术)
13. [RL Rollout 加速技术](#13-rl-rollout-加速技术)
14. [总结与趋势](#14-总结与趋势)

---

## 1. 核心问题与背景

VLA (Vision-Language-Action) 模型将大模型引入机器人控制，核心挑战是**推理延迟**:

| 模型 | 参数 | 推理速度 (RTX 4090) | 需求 |
|------|------|---------------------|------|
| OpenVLA | 7.5B | ~3 Hz | ≥10 Hz 实时控制 |
| RT-2 | 55B | ~1 Hz | ≥20 Hz 流畅操控 |
| π₀ | ~3B | ~5 Hz | ≥30 Hz 力控级 |
| SmolVLA | 450M | ~20 Hz | 可部署于消费级 GPU |

**核心矛盾**: 大模型参数 → 高延迟 → 机器人卡顿/抖动 → 动作不平滑 → 任务失败。

三大技术方向解决这个问题:
1. **GPU 内核级优化** (Dexmo Realtime-VLA 路线)
2. **异步推理 + 动作块拼接** (RTC 路线)
3. **小模型 + 高效架构** (SmolVLA 路线)

---

## 2. Dexmo (元力零机) Real-Time VLA 系列

**Dexmo** 是一个包含模型架构 (DM0, DexVLA)、推理优化 (Realtime-VLA) 和工具链 (Dexbotic) 的全栈 VLA 生态。

### 2.1 Realtime-VLA V1

| 属性 | 详情 |
|------|------|
| 论文 | [arXiv:2510.26742](https://arxiv.org/abs/2510.26742) (2025.10) |
| 代码 | [github.com/dexmal/realtime-vla](https://github.com/dexmal/realtime-vla) |
| 许可 | MIT |

**核心成就**: 在单张 RTX 4090 上跑 π₀ 级多目 VLA，达到 **30Hz 帧率、480Hz 轨迹频率**。

#### 四大优化策略 (Bag of Strategies)

1. **CUDA Graph** — 捕获整个推理图，消除所有 CPU 开销
2. **计算图变换** — 减少 MAC 总量和 kernel launch 次数
3. **内存和 Tensor 操作重排** — 更好地利用 kernel 内并行度
4. **24 GEMM-like 操作分解** — 将 VLA 拆解为 24 个基础矩阵运算，每个用自定义 Triton kernel 优化

#### 全流式推理范式 (Full Streaming Inference)

提出 VLA 有两个频率层:

```
慢循环 (30Hz):  VLM 处理图像帧 → 生成 KV Cache
快循环 (480Hz): Action Expert 运行 → 处理高频传感器信号
```

- 轨迹 Buffer: 480 节点/秒，可异步更新和检索
- AE 流: 480Hz，从 (1) 上一轮 AE 输出 (2) 高频传感器 (3) 最新 VLM KV Cache 获取输入
- 两个重叠反馈环并行运行
- 快循环最快仅需 **2ms**
- 慢循环反馈最低 **1/30s**

#### 实测验证

**接笔实验** (Falling Pen Catch):
- 两个垂直抓手，上方释放笔，下方接住
- 30 FPS 720p USB 相机，30cm 行程
- 10 次连续试验 **100% 成功率**
- 端到端延迟 < 200ms

#### 推理延迟 Benchmarks (RTX 4090)

| 模型 | 1 View | 2 Views | 3 Views |
|------|--------|---------|---------|
| π₀ Triton | 20.0ms | 27.3ms | 36.8ms |
| π₀.₅ Triton | 22.1ms | 29.2ms | 38.9ms |
| DM0 Triton | — | — | 55.8ms |

---

### 2.2 Realtime-VLA V2

| 属性 | 详情 |
|------|------|
| 论文 | [arXiv:2603.26360](https://arxiv.org/abs/2603.26360) (2026.03) |
| 代码 | [github.com/dexmal/realtime-vla-v2](https://github.com/dexmal/realtime-vla-v2) |

V1 聚焦 GPU 推理速度，V2 聚焦**完整端到端部署 Pipeline** — 标定、动作执行、控制、以及学习型速度选择。

**核心结果**: 机器人执行速度约为标准基线的 **3 倍**，与人类操作速度相当，接近轻量臂的硬件极限。

#### Client-Server 架构 (四阶段 Pipeline)

```
Server (GPU 机器):
  VLA Model → Speed Adaptation Model → Temporal Optimization → [网络] → Client

Client (机器人端):
  [网络] → Spatial Optimization (MPC) → Control & Feedback → Robot
```

1. **Speed Adaptation Model** — 学习型模型，预测给定 VLA 轨迹在不破坏精度约束下的最大可行加速倍率
2. **Temporal Optimization** — 二次规划问题 (基于 Δtᵢ⁻¹)，重新分配动作块内的加速度峰值，保证平滑
3. **Spatial Optimization (Client 端)** — 使用 **acados MPC SQP-RTI 模式**，低延迟重复重规划
4. **Control & Feedback** — 每个执行 tick 跟踪和估计机器人状态

**关键特点**: 轨迹后处理是**模型透明的**，无需重新训练 VLA，与 RTC 类异步技术兼容。

---

### 2.3 DM0: 具身原生 VLA 模型

| 属性 | 详情 |
|------|------|
| 论文 | [arXiv:2602.14974](https://arxiv.org/abs/2602.14974) |
| 规模 | 2.4B 参数，32D action space，最多 3 views |

**哲学**: 不采用 "适配互联网预训练模型" 路线，而是**从零开始训练**，将异构数据 (网络文本、自动驾驶、具身交互) 平等对待。

三阶段训练:
1. **Pretraining** — 大规模统一 VLM 预训练
2. **Mid-Training** — 构建 Flow-matching Action Expert。**混合梯度策略**: 具身数据不反向传播到 VLM，保护通用表征
3. **Post-Training** — 特定任务微调

**创新**:
- **混合梯度策略** — 解耦 action expert 学习与 VLM 语义保持
- **Embodied Spatial Scaffolding (ESS)** — 生成空间 Chain-of-Thought 推理

---

### 2.4 Dexbotic: VLA 开发工具箱

| 属性 | 详情 |
|------|------|
| 技术报告 | [arXiv:2510.23511](https://arxiv.org/abs/2510.23511) |
| 代码 | [github.com/dexmal/dexbotic](https://github.com/dexmal/dexbotic) (881★, MIT) |

统一 PyTorch 工具箱，支持 π₀, CogACT, OpenVLA-OFT, MemVLA, DM0, GR00T-N1 等模型。分层配置 + 工厂注册 + 入口派发架构。支持 UR5, Franka, ALOHA, WidowX, AIRBOT W1 等机器人。

---

## 3. RTC (Real-Time Chunking) 技术

### 3.1 什么是 RTC

在 VLA 文献中，RTC 指 **Real-Time Chunking** — 一套推理时和训练时的算法，使扩散/流匹配型 VLA 的动作块策略能平滑、异步执行。

**核心问题**: VLA 模型参数量大 (3B-55B)，单次前向推理延迟 50-300ms+。如果同步执行 (推理 → 执行 → 等待 → 推理...)，会导致:

- **动作等待 (Stalling)**: chunk 间机器人停顿
- **动作跳跃 (Jumping)**: 新 chunk 可能与前一个不衔接
- **分布偏移**: 训练数据中没有停顿态

### 3.2 RTC 核心方法 (Black et al., NeurIPS 2025)

将异步 chunk 切换建模为 **inpainting 问题**: 在执行当前 chunk 时生成下一个，冻结确定执行的前缀动作，通过 flow-matching 去噪中的 **prefix guidance** 修复剩余部分。

| 论文 | 贡献 | 期刊 |
|------|------|------|
| [RTC (Inference-Time)](https://arxiv.org/abs/2506.07339) | 推理时异步 chunking via inpainting，无需重训练 | NeurIPS 2025 |
| [Training-Time RTC](https://arxiv.org/abs/2512.05964) | 训练时模拟推理延迟，直接在训练中条件化前缀 | arXiv 2025.12 |
| [VLASH](https://arxiv.org/abs/2512.01031) | 基于未来状态感知的异步推理，>30Hz on RTX 5090，2.03× 加速 | arXiv 2025.12 |
| [A2C2](https://arxiv.org/abs/2509.23224) | 轻量动作块校正头，每步运行，+23% 成功率 | arXiv 2025 |
| [StreamingVLA](https://arxiv.org/abs/2603.28565) | 动作流匹配 + 自适应早期观测，2.4× 加速 | arXiv 2026.03 |
| [FASTER](https://arxiv.org/abs/2603.19199) | 视野感知调度，10× 近端去噪压缩，乒乓球 demo | arXiv 2026.03 |

**关键组织**: Physical Intelligence (Kevin Black, Sergey Levine 等) 是 RTC 的原创者和主力推动者。Intel 已集成 OpenVINO 加速版 π₀.₅ + RTC。

### 3.3 WebRTC / 通信层协议

VLA 模型推理层面 (模型到机器人) 主流用 **WebSocket/TCP/ZMQ**，而非 WebRTC。WebRTC 主要用于:

| 用途 | 代表项目 |
|------|----------|
| 人机远程操控的视频流 | Phantom Bridge (WebRTC + ROS2) |
| 浏览器遥操 | stretch_web_teleop, teleopros2 |
| 云端视觉推理流 | Roboflow WebRTC Inference SDK |

---

## 4. SmolVLA (Hugging Face)

| 属性 | 详情 |
|------|------|
| 论文 | [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) (2025.06) |
| 代码 | [github.com/huggingface/lerobot](https://github.com/huggingface/lerobot) |
| 许可 | Apache 2.0 |

### 4.1 设计理念

**450M 参数**的紧凑 VLA，目标是**消费级硬件可训练可部署**，性能接近 10× 大的模型。

- 全部使用**公开社区数据集** (LeRobot Community Datasets)
- 开源完整训练/推理配方
- 可在 SO-100, SO-101, LeKiwi 等开源硬件上部署

### 4.2 异步推理架构 (Client-Server)

```
RobotClient ←→ PolicyServer
     │               │
     │  observation   │
     ├───────────────►│  (可跨网络)
     │                │
     │   action chunk │
     │◄───────────────┤
     │                │
  [执行中]     [并行计算下一个 chunk]
```

三个关键机制:
1. **Early Trigger**: 当动作队列长度低于阈值 (如 50-60%)，立即发送新观测请求下一个 chunk
2. **解耦线程**: 机器人控制循环持续消费队列，推理在独立非阻塞线程/进程中运行
3. **Chunk Fusion**: 重叠动作用加权平均合并，避免块边界抖动

#### 异步 vs 同步实测

| 指标 | 同步 | 异步 |
|------|------|------|
| 任务成功率 | ~78% | ~78% |
| 平均任务时间 | 13.75s | **9.7s** (~30% 更快) |
| 固定时间吞吐 | 9 cubes | **19 cubes** (2×) |

### 4.3 架构

- **VLM Backbone**: SmolVLM-2 (~350M)，SigLIP 编码 → pixel-shuffle 降采样 → 仅 64 tokens/帧
- **Action Expert**: 紧凑 Transformer (~100M)，Flow Matching 目标，self-attention + cross-attention 交错
- **关键优化**: Layer Skipping (从 VLM 中间层提取特征，减半 LLM 计算)，Flow Matching 替代自回归解码

### 4.4 性能

| 硬件 | 推理速度 |
|------|----------|
| RTX 4090 | ~20 Hz (15-30 Hz) |
| A100 | ~30 Hz |
| CPU | 可行 |
| 显存占用 | ~2 GB (vs π₀ 的 ~14 GB) |

| Benchmark | SmolVLA (450M) | OpenVLA (7.5B) |
|-----------|----------------|-----------------|
| LIBERO 平均 | 82.8-87.3% | 91.9% |
| 真实机器人 (SO100) | 78.3% avg | — |

**限制**: 长周期任务 (LIBERO-Long 63% vs OpenVLA 86.5%) 受限于小 VLM 的时序推理能力。

---

## 5. VLA 推理加速技术全景

### 5.1 加速技术分类

| 类别 | 技术 | 加速比 | 代表工作 |
|------|------|--------|----------|
| **系统级** | CUDA Graph, 算子融合, Triton Kernel | 5× vs naīve PyTorch | Dexmo Realtime-VLA |
| **KV-Cache** | 跨帧 token 复用, KV 压缩 | 1.34-1.93× | VLA-Cache, EfficientVLA |
| **解码** | 并行解码, 投机解码 | 1.22-2.52× | PD-VLA, Spec-VLA, KERV |
| **架构** | 非自回归动作预测, 小 backbone | 6-7× | EVLA, SmolVLA |
| **模型压缩** | 量化, 蒸馏, 层剪枝 | 2-9× | QuantVLA, Shallow-π |
| **调度** | 异步推理, 跨请求流水线 | 1.58-2.55× | ActionFlow, VLASH |

### 5.2 VLA-Perf (NVIDIA, 2026)

首个系统性的基于 Roofline 的 VLA 推理性能分析模型。覆盖 π₀, OpenVLA 在 A100/H100/B100/Jetson/RTX 4090 的性能建模。

| 论文 | [arXiv:2602.18397](https://arxiv.org/abs/2602.18397) |
|------|------|
| 代码 | [github.com/NVlabs/vla-perf](https://github.com/NVlabs/vla-perf) |

**15 条关键发现** (节选):
- 异步推理对高频控制至关重要: WiFi 7 + 云端推理，异步可达 314 Hz vs 同步仅 43 Hz (B100)
- 扩散/流匹配动作头比自回归解码快 102× (chunk size 50: 3.2ms vs 327.6ms on B100)
- 长上下文代价巨大: B100 在 1K 历史步为 11.7 Hz，到 10K 步降至 1.2 Hz

---

## 6. 推理引擎与框架

### 6.1 通用 LLM 引擎

| 引擎 | 特点 | 适用场景 |
|------|------|----------|
| **vLLM** | Continuous batching, PagedAttention, 多模态支持 | 高并发服务、快速迭代 |
| **TensorRT-LLM** | FP8/INT4 量化, Kernel 融合, 编译优化 | 单请求低延迟、边缘部署 |
| **NanoLLM** | INT4/FP8 OpenVLA, MLC + TensorRT 视觉编码器 | Jetson Orin 边缘 |

### 6.2 VLA 专用框架

| 框架 | 特点 | 链接 |
|------|------|------|
| **FluxVLA Engine** | 全栈平台，Triton 融合 kernel + CUDA Graph，GR00T 5× 加速，π₀.₅ 9.6× 加速 | [GitHub](https://github.com/FluxVLA/FluxVLA) |
| **VLAgents** | Gymnasium 风格 API，共享内存 (仿真) + 网络流 (机器人)，支持 7 种策略 | [arXiv:2601.11250](https://arxiv.org/abs/2601.11250) |
| **VLA-RAIL** | 即插即用中间件，ZMQ 协议，五次多项式混合轨迹后处理 | [arXiv:2512.24673](https://arxiv.org/abs/2512.24673) |
| **Dexbotic** | 统一 PyTorch 工具箱，支持 π₀/OpenVLA/GR00T-N1 等 8+ 模型 | [GitHub](https://github.com/dexmal/dexbotic) |
| **VLASH** | LeRobot 集成，异步未来状态感知，动作量化 2× 加速 | [GitHub](https://github.com/mit-han-lab/vlash) |
| **OpenPI Server** | WebSocket 流式传输，批处理多机器人请求 | [GitHub](https://github.com/Physical-Intelligence/openpi) |
| **RoboVLMs** | 30 行代码实现 VLM→VLA 转换，支持多 backbone | Nature MI |

---

## 7. 模型压缩: 蒸馏、量化、剪枝

### 7.1 知识蒸馏

| 工作 | 方法 | 加速比 | 论文 |
|------|------|--------|------|
| **Shallow-π** (Samsung) | π₀/π₀.₅ 从 18→6 层联合蒸馏，动作-token attention 蒸馏 | >2×, <1% SR 下降 | [arXiv:2601.20262](https://arxiv.org/abs/2601.20262) |
| **EVLA** | Qwen2-0.5B + SigLIP + DINOv2 (1B total)，非自回归动作预测 | 7× vs OpenVLA | [arXiv:2507.14049](https://arxiv.org/abs/2507.14049) |
| **VLA-0-Smol** | VLA-0 蒸馏到 500M SmolVLM-2，94.1% LIBERO | — | [项目页](https://robot-learning-collective.github.io/vla-0-smol) |

### 7.2 量化

| 工作 | 方法 | 效果 |
|------|------|------|
| **QuantVLA** | 首个 VLA PTQ 框架，含首个量化 DiT 动作头，选择性量化 (int 线性层, FP Attention) | 70% 相对内存节省 |
| **AutoQVLA** | 动作中心、通道级位分配 ({0,2,4,8,16} bit/channel) | OpenVLA-OFT 在 29.2% VRAM |
| **LiteVLA-Edge** | GGUF Q4_K_M 量化 on Jetson AGX Orin | 150.5ms (~6.6 Hz)，220% 改进 |

### 7.3 OpenVLA 量化基准 (Jetson AI Lab)

| 量化 | 精度 | 延迟 | FPS |
|------|------|------|-----|
| FP16 | 95.3% | 840 ms | 1.19 |
| FP8 | 95.2% | 471 ms | 2.12 |
| INT4 | 90.1% | 336 ms | 2.97 |

---

## 8. 边缘部署策略

### 8.1 硬件性能对比

| 平台 | 峰值性能 | 真实 VLA 表现 |
|------|----------|---------------|
| Jetson AGX Thor (128GB) | 最新代 | π₀ at 19 Hz (VLA-Perf 建模) |
| Jetson AGX Orin (64GB) | ~275 TOPS | OpenVLA INT4: ~3 Hz; VOTE-MLP4: 55.57 Hz; Shallow-π: ~10 Hz |
| RTX 4090 (24GB) | 消费级 GPU | π₀ Triton: 27.3ms (2 views); SmolVLA: ~20 Hz |
| RTX 5090 (32GB) | 消费级 GPU | π₀ Triton: 24ms (2 views); π₀.₅ + VLASH: >30 Hz |
| B100 | 数据中心 | π₀: 9.6 Hz |
| Raspberry Pi 4 | CPU-only | LiteVLA 4-bit: ~2 min/推理 |

### 8.2 核心发现 (Cross-Platform Scaling of VLAs)

- 现代边缘 (Jetson Orin MAX) 可超越旧代数据中心 GPU (V100)
- Thor 提供 Orin 5× 算力但 e2e 仅 1.4× 改善 → **内存瓶颈确认**
- **架构选择** (chunked decoding > autoregressive) 比硬件代际更重要

### 8.3 部署建议 (VLA-Perf 分析)

1. ≥10 Hz 实时 → 使用 GPU 服务器，非 Jetson 本地 (>1B 模型)
2. 扩散动作头在大 chunk 下比自回归解码好得多
3. CUDA 级优化 (CUDA Graph + 算子融合) 可达 5× vs naīve PyTorch
4. 异步推理 + 动作块是实现 >30 Hz 控制的关键
5. RTX 4090 + WiFi 7 云端推理 > Jetson 本地推理
6. 100 Hz 需要 B100 级硬件或多 GPU + 模型级优化

---

## 9. 异步/流式推理架构 — 完整对比

| 工作 | 方法 | 加速比 | 是否需要重训练 | 论文 |
|------|------|--------|----------------|------|
| **Naive Async** | 纯重叠推理+执行 | 1.5-2× | 否 | — |
| **RTC (Inference-Time)** | Inpainting 前缀引导 | 1.5-2× | 否 (额外 +21ms) | NeurIPS 2025 |
| **Training RTC** | 训练时注入延迟 | 同 RTC | 是 (微调) | arXiv 2025.12 |
| **VLASH** | 未来状态感知异步 | 2.03× | 是 (微调) | [arXiv:2512.01031](https://arxiv.org/abs/2512.01031) |
| **StreamingVLA** | 动作流匹配 + 自适应早期观测 | 2.4× | 是 (微调) | [arXiv:2603.28565](https://arxiv.org/abs/2603.28565) |
| **Full Streaming (Dexmo)** | VLM 30Hz + AE 480Hz 双循环 | 480Hz 轨迹 | 是 (架构重构) | [arXiv:2510.26742](https://arxiv.org/abs/2510.26742) |
| **ActionFlow** | 跨请求流水线 (KV Ring Buffer) | 2.55× FPS | 否 | [arXiv:2512.20276](https://arxiv.org/abs/2512.20276) |
| **FASTER** | 视野感知调度，10× 近端去噪 | — | 否 | [arXiv:2603.19199](https://arxiv.org/abs/2603.19199) |
| **AsyncVLA** | 远程 VLA + 边缘 Adapter (76M) | 处理 6s 延迟 | 是 | [arXiv:2602.13476](https://arxiv.org/abs/2602.13476) |
| **DuoCore-FS** | 快路径 25-30Hz + 慢 VLM 1-3Hz | 30Hz 全身控制 | 是 | [arXiv:2512.20188](https://arxiv.org/abs/2512.20188) |
| **PD-VLA** | 并行不动点迭代替代自回归 | 2.52× | 否 | [arXiv:2503.02310](https://arxiv.org/abs/2503.02310) |

### 分布式训练流水线

| 工作 | 架构 | 特点 |
|------|------|------|
| **Anyscale Ray** | Ray Data + Ray Train | CPU 视频解码 + GPU 训练解耦，反压感知 |
| **RL-VLA³** | 3 级异步: 环境交互 + 策略生成 + 训练更新 | 解耦 GPU 分配，微批量流水线 |
| **LingBot-VLA** | FSDP + HSDP + FlexAttention + torch.compile | 261 samples/sec/GPU |

---

## 附录 A: 关键项目与论文速查表

### A.1 VLA 推理加速

| 项目 | 组织 | 关键指标 | 链接 |
|------|------|----------|------|
| Realtime-VLA V1 | Dexmo | 30Hz/480Hz, RTX 4090 | [arXiv:2510.26742](https://arxiv.org/abs/2510.26742) |
| Realtime-VLA V2 | Dexmo | 3× 执行速度，人类水平 | [arXiv:2603.26360](https://arxiv.org/abs/2603.26360) |
| DM0 | Dexmo | 2.4B, 55.8ms RTX 5090 | [arXiv:2602.14974](https://arxiv.org/abs/2602.14974) |
| DexVLA | Dexmo | 1B Diffusion Expert, 60Hz | [arXiv:2502.05855](https://arxiv.org/abs/2502.05855) |
| RTC | Physical Intelligence | 异步 Chunking Inpainting | [arXiv:2506.07339](https://arxiv.org/abs/2506.07339) |
| VLASH | MIT HAN Lab | >30Hz, 2.03×, RTX 5090 | [arXiv:2512.01031](https://arxiv.org/abs/2512.01031) |
| StreamingVLA | gen-robot | 2.4×, 6.5× halting 减少 | [arXiv:2603.28565](https://arxiv.org/abs/2603.28565) |
| ActionFlow | — | 2.55× FPS, KV Ring Buffer | [arXiv:2512.20276](https://arxiv.org/abs/2512.20276) |
| PD-VLA | — | 2.52×, 不需要训练 | [arXiv:2503.02310](https://arxiv.org/abs/2503.02310) |
| Spec-VLA | — | 1.22-1.42×, 投机解码 | [arXiv:2507.22424](https://arxiv.org/abs/2507.22424) |
| KERV | — | 卡尔曼滤波修正投机解码 | [arXiv:2603.01581](https://arxiv.org/abs/2603.01581) |

### A.2 模型压缩

| 项目 | 方法 | 效果 | 链接 |
|------|------|------|------|
| Shallow-π | 18→6 层蒸馏 | >2× 加速 | [arXiv:2601.20262](https://arxiv.org/abs/2601.20262) |
| EVLA | 小 backbone + 非自回归 | 7× vs OpenVLA | [arXiv:2507.14049](https://arxiv.org/abs/2507.14049) |
| QuantVLA | 首个 VLA PTQ | 70% VRAM 节省 | [arXiv:2602.20309](https://arxiv.org/abs/2602.20309) |
| VLA-Cache | 跨帧 KV 复用 | 1.7×, +15% CF | [arXiv:2502.02175](https://arxiv.org/abs/2502.02175) |
| EfficientVLA | 层剪枝+视觉 Token 选择+时序缓存 | 1.93× | [arXiv:2506.10100](https://arxiv.org/abs/2506.10100) |

### A.3 框架与基础设施

| 框架 | 类型 | 链接 |
|------|------|------|
| Dexbotic | VLA 训练工具箱 | [GitHub](https://github.com/dexmal/dexbotic) |
| FluxVLA Engine | VLA 推理引擎 | [GitHub](https://github.com/FluxVLA/FluxVLA) |
| VLAgents | 策略服务 | [arXiv:2601.11250](https://arxiv.org/abs/2601.11250) |
| VLA-RAIL | 异步中间件 | [arXiv:2512.24673](https://arxiv.org/abs/2512.24673) |
| VLAb (HuggingFace) | SmolVLA 预训练套件 | [GitHub](https://github.com/huggingface/VLAb) |
| VLA-Perf (NVIDIA) | 性能建模与分析 | [GitHub](https://github.com/NVlabs/vla-perf) |
| OpenPI | π 模型推理服务 | [GitHub](https://github.com/Physical-Intelligence/openpi) |
| RoboVLMs | VLM→VLA 研究框架 | Nature MI 2025 |

---

## 10. VLA 强化学习 (RL) 全景

VLA 的强化学习 Post-training 是 2025-2026 最活跃的方向之一。核心流程: **SFT 预训练 VLA → RL 微调 (PPO/GRPO) → 在仿真环境中 rollout 收集轨迹 → 根据成功率 reward 更新策略**。

### 10.1 核心框架: vERL (Volcano Engine RL)

| 属性 | 详情 |
|------|------|
| 全称 | Volcano Engine Reinforcement Learning (aka HybridFlow) |
| 论文 | [arXiv:2409.19256](https://arxiv.org/abs/2409.19256) (EuroSys 2025) |
| 代码 | [github.com/verl-project/verl](https://github.com/verl-project/verl) (20.9K★, Apache 2.0) |
| 开发者 | ByteDance Seed → 社区项目 |
| 文档 | [verl.ai](https://verl.ai/) |

vERL 是目前 VLA RL 的**事实标准基础设施** — 几乎所有 VLA+RL 工作都基于它构建。它本身是通用 LLM RL post-training 框架，但已被广泛适配到 VLA 场景。

**核心特性:**
- **Hybrid-controller**: 灵活的数据流编程模型，几行代码定义 GRPO/PPO
- **3D-HybridEngine**: 消除训练/推理阶段转换时的内存冗余和通信开销
- **多推理引擎集成**: vLLM, SGLang, HF Transformers 用于 rollout
- **Flexible device mapping**: 集中、分离、混合 GPU 分配模式
- **原生 VLA 支持**: `verl/experimental/vla/` 模块, `EnvLoop` 管理模型与矢量仿真器的交互
- **verl-vla**: [github.com/verl-project/verl-vla](https://github.com/verl-project/verl-vla) — 独立 VLA 训练仓库，支持 π₀.₅ via Libero/IsaacSim/LeRobot
- **异步/Off-policy**: `fully_async_policy`, `transfer_queue`, `one_step_off_policy` 实验性模块

### 10.2 SimpleVLA-RL (ICLR 2026)

| 属性 | 详情 |
|------|------|
| 论文 | [arXiv:2509.09674](https://arxiv.org/abs/2509.09674) |
| 代码 | [github.com/PRIME-RL/SimpleVLA-RL](https://github.com/PRIME-RL/SimpleVLA-RL) (1534★, MIT) |

**这是 VLA RL 的标杆工作**，直接在 vERL 上构建。

- **Base model**: OpenVLA-OFT (LLaMA2-7B backbone)
- **RL 算法**: GRPO (Group Relative Policy Optimization)，去掉 KL 散度正则化以节省内存和加速训练
- **Reward**: 纯二元结果 (1=成功, 0=失败)
- **并行化**: 多环境并行渲染 + 分布式训练/推理 (8× NVIDIA A800 80GB)

**核心结果:**
| 指标 | 值 |
|------|-----|
| LIBERO 平均 | 91% → **99.1%** |
| LIBERO-Long | 17.1% → **91.7%** (仅 1 个 demo!) |
| RoboTwin | 39% → **70%** (+80% 相对提升) |
| 1 demo + RL vs 500 demos + RL | 仅 2.2% 差距 (96.9% vs 99.1%) |

**关键发现:**
- **"Pushcut" 现象**: RL 训练中发现 SFT 数据中不存在的新动作模式
- **先决条件**: SFT 模型必须有非零成功率才能受益于 RL
- **探索策略**: 高温度采样 + 自适应 upper-clip + 动态 rollout 分配

### 10.3 其他重要 VLA+RL 工作

| 工作 | 算法 | 核心创新 | 论文 |
|------|------|----------|------|
| **RIPT-VLA** | RLOO-based PPO (critic-free) | 动态采样, 15 步收敛, 97.5% LIBERO | [arXiv:2505.17016](https://arxiv.org/abs/2505.17016) |
| **VLA-RL** | PPO + Learned Process Reward | vLLM 加速推理, 推理缩放定律 | [arXiv:2505.18719](https://arxiv.org/abs/2505.18719) |
| **VLA-R1** | GRPO + Verifiable Rewards | VLA-CoT-13K 数据集, 可验证奖励 | [arXiv:2510.01623](https://arxiv.org/abs/2510.01623) |
| **VLA-RFT** | GRPO (基于 vERL) | World Model 替代物理仿真器, <400 步 | [arXiv:2510.00406](https://arxiv.org/abs/2510.00406) |
| **RobustVLA** | Online RL | Jacobian/Smoothness 正则化增强鲁棒性 | [arXiv:2511.01331](https://arxiv.org/abs/2511.01331) |
| **LifeLong-RFT** | Chunk-level RFT | 无需环境交互, 多维过程奖励 (MDPR) | [arXiv:2602.10503](https://arxiv.org/abs/2602.10503) |
| **RL-Co** | RL + SFT Auxiliary Loss | 仿真-真实协同训练, OpenVLA +24% | [arXiv:2602.12628](https://arxiv.org/abs/2602.12628) |
| **RLinf-VLA** | PPO/GRPO 统一框架 | 3 GPU 分配模式, 1.61-1.88× 速度提升 | [arXiv:2510.06710](https://arxiv.org/abs/2510.06710) |
| **RL-VLA³** | 多算法 | 3 级全异步架构, 最高 126.67% 吞吐提升 | [arXiv:2602.05765](https://arxiv.org/abs/2602.05765) |
| **AcceRL** | GIPO (异步 PPO) | World Model 绕过仿真器, 200× 采样效率 | [arXiv:2603.18464](https://arxiv.org/abs/2603.18464) |

### 10.4 VLA RL 的 Data Rollout 瓶颈

这是**核心系统工程挑战**。VLA Rollout 与 LLM 的本质区别:

```
LLM RL:  一次自回归生成 → 生成答案
VLA RL:  多轮闭环交互 (视觉观测 → 动作 → 新状态 → 重复)
```

**三大延迟来源:**
1. **步级长尾**: 物理仿真器每步计算时间可变
2. **Episode 长尾**: 有些任务提前结束, 有些拖很久才失败
3. **集群级长尾**: GPU 等待最慢的仿真器节点

**缓解技术总结:**

| 框架 | 技术 | 加速效果 |
|------|------|----------|
| **SimpleVLA-RL** | 多环境并行渲染 + vERL 分布式 | 统一训练-推理-渲染 |
| **RLinf-VLA** | 混合细粒度流水线 (集中/分离/混合) | 1.61-1.88× |
| **RL-VLA³** | 3 级异步 (环境/策略流/训练全解耦) | 最高 126.67% |
| **AcceRL** | World Model 生成合成轨迹 | 200× 采样效率, >94% GPU 利用率 |
| **VLA-RL** | GPU 均衡矢量环境 + vLLM 加速 | 环境+rollout 时间大幅缩减 |

### 10.5 vLLM + VLA RL 集成

vLLM 是 VLA RL rollout 加速的**核心推理引擎**:

| 使用方式 | 详情 |
|----------|------|
| **VLA-RL 模式**: 1 GPU 专用于 vLLM 推理, 其余用于训练 |
| **vERL 集成**: vLLM ≥0.8.2 推荐, CUDA Graph + sleep/wake 模式 |
| **VLAC 发现**: vLLM 与 PyTorch 产生的动作概率有显著差异 (重要性比 0.4-1.8×), 导致 ~60% PPO 数据不可用 → 解决方案: vLLM 快速推理 + PyTorch 重新计算 log-prob |

**vLLM rollout 核心优化:**
- PagedAttention: <4% KV cache 浪费 → 极大 batch size
- Continuous batching: per-token 而非 per-sequence 调度
- Sleep/Wake 模式: 训练时释放 KV cache + 权重, rollout 时恢复
- CUDA IPC 权重同步: 零拷贝同 GPU 权重传递

---

## 11. VLA 模型量化技术深度

量化为 VLA RL 训练带来的核心收益: **降低单卡显存 → 更大 batch size → 更快 RL 训练收敛**。

### 11.1 量化精度对比

| 精度 | VRAM vs BF16 | 精度影响 | 最适合 |
|------|-------------|----------|--------|
| **FP8 W8A8** | ~2× | 几乎无损 (OpenVLA FP8: 95.2% vs FP16: 95.3%) | Hopper/Ada (H100, RTX 4090) |
| **INT8 W8A8** | ~2× | 1-3% 下降 | Ampere/旧 GPU |
| **INT4 W4A16** | ~4× | 2-5% 下降 | 消费级 GPU |
| **NVFP4 W4A4** | ~4× | 极小 | Blackwell (B200) |
| **NF4 (QLoRA)** | ~4× | 2-3% 下降 | QLoRA 微调 |

### 11.2 VLA 模型显存分析

| 模型 | 参数 | BF16 VRAM | 量化后 VRAM | 备注 |
|------|------|-----------|-------------|------|
| OpenVLA | 7.5B | 15-16.8GB | FP8: ~7.7GB, INT4: ~7.0GB | Llama-7B backbone |
| OpenVLA-OFT | 7.5B | ~14GB | FP8: ~7GB, NVFP4: ~4.4GB | MLP 动作头 |
| π₀ | ~3.3B | ~6.7GB (BF16) / ~13.6GB (FP32) | — | PaliGemma + Action Expert |
| π₀.₅ | ~3.5B | ~7GB | — | 改进 π₀ |
| SmolVLA | 450M | ~2GB | — | 消费级 GPU 可训练 |
| BitVLA | 3.0B | **1.4GB** (W1.58) | — | 原生 1-bit 模型 |

### 11.3 关键量化工作

| 工作 | 方法 | 效果 | 论文 |
|------|------|------|------|
| **QuantVLA** (CVPR'26) | 首个 VLA PTQ 框架, W4A8, 含首个量化 DiT 动作头 | ~70% 节省, 1.22× 加速 | [arXiv:2602.20309](https://arxiv.org/abs/2602.20309) |
| **AutoQVLA** | 通道级 bit 分配 {0,2,4,8,16}, 统一量化+剪枝 | 29.2% VRAM, 1.49× 加速 | [arXiv:2602.03782](https://arxiv.org/abs/2602.03782) |
| **BitVLA** | 全 1-bit 原生 VLA (ternary {-1,0,1}) | **11× 内存**, 4.4× 延迟 | [arXiv:2506.07530](https://arxiv.org/abs/2506.07530) |
| **SQAP-VLA** | 量化感知剪枝 (W4A4 + token pruning) | 73% VRAM 节省, 1.93× | [arXiv:2509.09090](https://arxiv.org/abs/2509.09090) |

### 11.4 量化 + RL 结合方案 (QLoRA 模式)

**核心理念**: 量化模型权重 + LoRA 适配器 + RL 训练 = 单消费级 GPU 可运行。

| 方案 | 效果 | 来源 |
|------|------|------|
| **QeRL** (NVIDIA) | NVFP4 + LoRA + RL, 1.2-1.5× 加速, **量化噪声增加探索熵** | [arXiv:2510.11696](https://arxiv.org/abs/2510.11696) |
| **4-bit OpenVLA + LoRA + PPO** | RTX 3090 上 12 并行环境 + batch 12, ~17h/120 iter | [haonanyu.blog](https://haonanyu.blog/post/openvla_rl/) |
| **QLoRA for VLA** | 4-bit NF4 + LoRA, 8GB VRAM 可训练 3.1B VLA | [arXiv:2512.11921](https://arxiv.org/abs/2512.11921) |
| **open-pi-zero** | `quantize=True + lora=True`, BF16 仅 6.7GB VRAM | [GitHub](https://github.com/allenzren/open-pi-zero) |

**推荐 QLoRA RL 技术栈:**
```
INT4/NF4 量化 VLA Backbone
  + LoRA 适配器 (BF16/FP32)
  + PPO/GRPO RL 算法
  + Gradient Checkpointing
  + Flash Attention 2
= 单张消费级 GPU 完整 RL 训练
```

### 11.5 量化格式选择指南

| 场景 | 格式 | 原因 |
|------|------|------|
| GPU 集群 (vLLM/SGLang) | AWQ + Marlin | 最快吞吐, 最佳质量 |
| GPU 集群 (旧) | GPTQ + Marlin | 模型库更广 |
| CPU/边缘/Jetson | GGUF Q4_K_M | CPU 原生支持 |
| QLoRA 微调 | bitsandbytes NF4 | 原生 QLoRA 支持 |
| FP8 训练/推理 | llm-compressor / TorchAO | Hopper 架构最优 |

---

## 12. VLA 前向推理加速技术

### 12.1 技术全景: 按影响力分级

| Level | 技术 | 典型加速比 | 实现复杂度 | 适合场景 |
|-------|------|-----------|-----------|----------|
| **Base** | Flash Attention 2 + torch.compile + BF16 | 2-3× | 低 (配置变更) | 所有场景 |
| **L1** | CUDA Graph | 1.3-2× (p99: 3-4×) | 中 | 确定性低延迟 |
| **L2** | Triton Fused Kernels | 3-15× (算子级) | 高 (模型特定) | 深度优化 |
| **L3** | APC (自动前缀缓存) | 1.3-4× | 低 (配置) | 多轨迹 RL |
| **L4** | Dynamic Batching / Async Pipeline | 1.59-2.27× | 高 | 吞吐扩展 |
| **L5** | Speculative Decoding | 1.22-4.5× | 中-高 | 自回归 VLA |
| **L6** | TensorRT-LLM | 2-5× | 高 | 特定硬件部署 |

### 12.2 CUDA Graph 深度分析

CUDA Graph 预录制 GPU kernel 序列，**无 CPU 参与回放**，消除每步 kernel launch 开销。

| 项目 | 做法 | 加速比 |
|------|------|--------|
| **Dexmo Realtime-VLA** | 将整个计算图简化为 24 GEMM-like 操作 + CUDA Graph | 30Hz/480Hz on RTX 4090 |
| **FluxVLA** | GR00T: 展平权重为 dict, 旁路 nn.Module 开销; π₀.₅: 整个 pipeline 捕获为单 CUDA Graph | GR00T: 5.96→32.6 FPS (5.47×); π₀.₅: 2.2→21.2 FPS (9.64×) |
| **Reflex-VLA** | ONNX Runtime + CUDA Graph, `--cuda-graphs` 标志 | 270.85→207.74 ms (1.30×), p99 304→212 ms |

**关键洞察**: CUDA Graph 的更大价值在于**延迟确定性** (p99/jitter 改善) 而非单纯平均速度。

### 12.3 Operator/Kernel Fusion 详解

**FluxVLA Triton Fused Kernels**:
- **Norm Fusion**: `add_residual_layer_norm_kernel` — residual add + LayerNorm/AdaNorm/RMSNorm 在一个 kernel
- **Attention + RoPE**: `matmul_rope_qkv` — QKV 线性投影 + 分割 + RoPE, 替代 3+ 独立操作
- **Gated MLP**: `qwen3_mlp_gate_up_silu_kernel` — gate proj + up proj + SiLU + element-wise multiply
- **cublasLt GEMM + Bias + Residual**: 单次 kernel launch 完成 matmul, bias, 可选 residual

**vLLM 内置融合 (可迁移到 VLA)**:
- AllReduce + RMSNorm: 5-20% 提速 (Hopper/Blackwell)
- Attention + Quant: 3-7% — 消除 FP attention 输出往返
- SiLU+Mul + Quant: ~8%

### 12.4 Flash Attention / FlexAttention

| 使用 | 详情 |
|------|------|
| OpenVLA | 默认使用 Flash Attention 2 (`flash-attn==2.5.5`) |
| EVLA (Edge VLA) | 指出 FlexAttention 预期可以进一步超越 FA2 (7× vs OpenVLA) |
| FlashVLA | Token-aware action reuse + visual token pruning, 55.7% FLOPs 节省, 82.7→52.9 ms |

### 12.5 torch.compile

- **PyTorch 官方**: HuggingFace 模型 ~1.5-2× 训练加速
- **BLURR**: torch.compile + BF16 + prefix KV cache → **9.5×** 延迟缩减 for π₀ (162→17ms on H100)
- **Mode 选择**: `mode="reduce-overhead"` 使用 CUDA Graph 进一步消除开销
- **动态形状**: `torch.compile(model, dynamic=True)` 处理不同观测尺寸

### 12.6 TensorRT 加速 VLA

| 项目 | 详情 |
|------|------|
| **TensorRT-OpenVLA** (RAIL Berkeley) | 编译 Llama 2 backbone 到 TRT-LLM 引擎, FP8 支持 |
| **FluxVLA ONNX Export** | 分解导出 `vlm_prefix.onnx` + `expert_denoise.onnx` |
| **TensorRT Edge-LLM** (NVIDIA) | VLM 完整量化+构建, Jetson/DRIVE 平台 |

### 12.7 KV-Cache 优化专项

| 技术 | 做法 | 加速比 |
|------|------|--------|
| **VLA-Cache** (NeurIPS'25) | 跨帧静态视觉 token 复用, 层自适应 | 1.7×, +15% 控制频率 |
| **KV-Efficient VLA** | LSTM gating 区块压缩 | 24.6% FLOPs, 1.34× |
| **EfficientVLA** | 层剪枝 + 视觉 token 选择 + 时序缓存 | 1.93×, 28.9% FLOPs |
| **BLURR Prefix KV** | 指令前缀一次处理 + 缓存, 后续仅注入视觉 tokens | 9.5× e2e on π₀ |

### 12.8 Speculative / Parallel Decoding for VLA

| 技术 | 做法 | 加速比 | 论文 |
|------|------|--------|------|
| **Spec-VLA** | 动作空间 token 相似度松弛接受, Top-K 近似 | 1.22-1.42× | [arXiv:2507.22424](https://arxiv.org/abs/2507.22424) |
| **KERV** | 卡尔曼滤波修正投机解码误差, 动态阈值 | 27-37% | [arXiv:2603.01581](https://arxiv.org/abs/2603.01581) |
| **PD-VLA** | 并行不动点迭代替代自回归 (training-free) | 2.52× | [arXiv:2503.02310](https://arxiv.org/abs/2503.02310) |

---

## 13. RL Rollout 加速技术

### 13.1 核心问题

VLA RL 中，**Rollout 生成占据 70-90% 的迭代时间**。Rollout 的长尾效应 (不同 episode 长度差异大) 导致 GPU 空闲等待。

### 13.2 推理引擎加速 Rollout

| 引擎 | 核心优化 | 推荐度 |
|------|----------|--------|
| **vLLM** | PagedAttention, Continuous Batching, CUDA Graph, Chunked Prefill, Sleep/Wake, CUDA IPC 权重同步 | ⭐⭐⭐ |
| **SGLang** | RadixAttention (自动前缀去重), 细粒度 sleep/wake, 确定性推理模式, Model Gateway | ⭐⭐⭐ |
| **TensorRT-LLM** | 分离式 prefill/decode 服务, RDMA KV 交换, 最大硬件效率 | ⭐⭐ |

### 13.3 异步 Rollout-Training Pipeline

**核心思想**: Rollout 和 Training 异步执行，消除同步屏障。

| 框架 | 实现 | 加速 |
|------|------|------|
| **vERL fully_async** | `fully_async_policy` 模块, `transfer_queue` 零拷贝, `one_step_off_policy` | 2-5× end-to-end |
| **OpenRLHF Async** | `--train.async_enable`, `partial_rollout`: vLLM pause/resume 同步 | 3-5× 吞吐 |
| **RL-VLA³** | 3 级异步: 环境交互 + 策略流生成 + 训练更新全解耦 | 最高 126.67% |
| **ROLL Flash** | 细粒度并行 + rollout-train 解耦, 队列调度 | 2.24-2.72× |

### 13.4 Prefix Caching for RL Rollout

**这是 Rollout 加速的关键“免费午餐”** — 多轨迹从同一观测采样时共享 KV cache。

**场景**: GRPO 的每步:
```
同一观测图像 → N 条不同采样轨迹
→ Vision token KV cache 只需计算一次
→ 所有 N 条轨迹共享
```

| 实现 | 机制 |
|------|------|
| **vLLM APC** | 哈希 KV block, 自动检测和复用共享前缀 |
| **SGLang RadixAttention** | Trie 前缀缓存, 自动去重 |
| **BLURR PrefixKV** | 指令一次性处理缓存, 后续仅注入新视觉 token |

**GRPO + Prefix Caching 效果:**
- 视觉 token 的 Prefill 开销从 N× → 1×
- GPU 利用率大幅提升
- 可实现 50%+ 的 rollout 时间缩减

### 13.5 Speculative Decoding for RL Rollout

| 工作 | 方法 | 加速比 | 论文 |
|------|------|--------|------|
| **FastGRPO** | 并发感知动态 draft tree + 在线 draft 学习 | 2.35-2.72× e2e | [arXiv:2509.21792](https://arxiv.org/abs/2509.21792) |
| **ReSpec** | 自适应 SD + drafter 演进 + reward-weighted 适配 | 最高 4.5× | [arXiv:2510.26475](https://arxiv.org/abs/2510.26475) |
| **SPEC-RL** | 复用上轮轨迹作为隐性 draft | 2-3× rollout | [arXiv:2509.23232](https://arxiv.org/abs/2509.23232) |
| **SRT** | 树状 per-prompt cache, GPU 空闲期跑 ahead 生成 | 最高 2.08× | [arXiv:2601.09083](https://arxiv.org/abs/2601.09083) |
| **NeMo + EAGLE-3** (NVIDIA) | 在线训练 Eagle3 draft, 无损 | 1.8× rollout, 1.4× e2e | [Blog](https://research.nvidia.com/labs/nemotron/rl-speculative-decoding/) |

**关键洞察**: 投机解码在 RL 中 acceptance rate 低于纯文本推理，但 draft-policy 对齐 (在线 adapt) 可以显著提升。

### 13.6 Multi-GPU Rollout 策略

| 策略 | 使用场景 | 详情 |
|------|----------|------|
| **Data Parallel (DP)** | 推荐首选 | 更多 vLLM 副本 = 更高吞吐, 小 TP 大 DP |
| **Tensor Parallel (TP)** | 单卡装不下模型 | NVLink/IB 高带宽互联 |
| **Pipeline Parallel (PP)** | 单节点装不下 | TP 内节点 + PP 跨节点 |
| **Hybrid (3D)** | 大规模 | vERL 3D-HybridEngine: DP+TP+PP+SP |

**vERL 最佳实践**: DP 优先于 TP → 更小的 TP size → 更多 vLLM 副本 → 更高 rollout 吞吐。

### 13.7 推荐 VLA RL Rollout 加速路线图

| 优先级 | 技术 | 预期效果 | 实现难度 |
|--------|------|----------|----------|
| **P0** | vLLM/SGLang 推理引擎 + APC | 3-9× rollout 吞吐 | 低 (配置级) |
| **P0** | 异步 Rollout-Training Pipeline | 2-5× e2e | 中 (vERL fully_async 原生) |
| **P1** | 量化 (FP8/INT4) + LoRA | 2-4× VRAM → 更大 batch | 中 |
| **P1** | 前缀缓存 (APC) | 30-50% 多轨迹 | 低 (vLLM 配置) |
| **P1** | 动态/选择性 Rollout (跳过无信息 prompt) | 2-2.4× rollout | 低-中 |
| **P2** | 投机解码 (FastGRPO/SRT) | 1.8-4.5× 生成 | 高 (需要训练 draft) |
| **P2** | 分离式服务 (Rollout/Train GPU 分离) | 资源隔离 | 高 (基础设施) |
| **P3** | CUDA Graph for Generation | 1.3-1.5× | 低 (配置标志) |

---

## 14. 总结与趋势

### 14.1 五大技术路线

| 路线 | 代表 | 核心理念 | 适用场景 |
|------|------|----------|----------|
| **GPU 内核级优化** | Dexmo Realtime-VLA | Triton Kernel + CUDA Graph + 计算图分解 | 最大化已有模型推理速度 |
| **异步推理** | RTC, VLASH, StreamingVLA | 重叠推理与执行，训练时/推理时处理延迟 | 通用提升，兼容已有模型 |
| **小模型+高效架构** | SmolVLA, EVLA, VLA-0-Smol | 轻量化模型，消费级硬件可训练可部署 | 资源受限场景 |

### 15.1 五大技术路线

| 路线 | 代表 | 核心理念 | 适用场景 |
|------|------|----------|----------|
| **GPU 内核级优化** | Dexmo Realtime-VLA | Triton Kernel + CUDA Graph + 计算图分解 | 最大化已有模型推理速度 |
| **异步推理** | RTC, VLASH, StreamingVLA | 重叠推理与执行，训练时/推理时处理延迟 | 通用提升，兼容已有模型 |
| **小模型+高效架构** | SmolVLA, EVLA, VLA-0-Smol | 轻量化模型，消费级硬件可训练可部署 | 资源受限场景 |
| **RL Post-training** | SimpleVLA-RL, RIPT-VLA | GRPO/PPO 增强 VLA，显著提升成功率 | 提升模型能力 |
| **量化+LoRA** | QuantVLA, QeRL, QLoRA | 降低显存，增大 RL batch size | 消费级 GPU RL 训练 |

### 14.2 关键技术趋势

1. **从离散 Chunking 走向全流式**: Dexmo 的 480Hz 全流式范式是最激进的方向，将 VLA 从中级控制扩展到覆盖完整控制栈
2. **Client-Server 架构成为标配**: 所有最新工作 (Dexmo V2, SmolVLA, VLA-RAIL, VLASH) 都采用 GPU 服务器 + 机器人客户端的分离架构
3. **RL 成为 VLA 后训练标配**: SimpleVLA-RL 证明 RL 可以将 <20% 成功率提升到 >90%，仅需极少量 demo 数据
4. **vERL 是基础设施核心**: 几乎所有 VLA+RL 工作都基于 vERL 构建，vLLM/SGLang 是标配 rollout 引擎
5. **量化+LoRA 解锁消费级 GPU RL**: 4-bit 量化 + LoRA + PPO 可在单张 RTX 3090 上跑完整 RL 训练
6. **Prefix Caching 是 Rollout 加速的"免费午餐"**: APC/RadixAttention 在多轨迹采样中可将 Prefill 成本从 N× 降为 1×
7. **训练时 RTC 逐步取代推理时 RTC**: 训练时注入延迟可在推理时完全消除 inpainting 开销
8. **投机/并行解码进入 VLA**: Spec-VLA 和 KERV 将 LLM 领域的投机解码适配到 VLA，FastGRPO 加速 RL rollout

### 14.3 开放问题

1. **多机器人并发推理**: 如何在一个 GPU 上高效服务多个 VLA 请求？
2. **VLA 训练数据质量**: Green-VLA 等数据流水线能否进一步提升小模型的性能？
3. **安全关键场景**: ≥100Hz 的控制对力控和灵巧操作至关重要，当前仅 B100 级硬件可达
4. **网络延迟鲁棒性**: 5G/WiFi 7 的抖动对异步推理的影响需要更多研究
5. **VLA RL 的样本效率**: 当前仍需数万 step 的 RL 训练，World Model 方案 (VLA-RFT, AcceRL) 可能加速
6. **vLLM vs PyTorch 一致性**: VLAC 发现 vLLM 与 PyTorch 的动作概率差异导致 ~60% PPO 数据不可用

### 14.4 推荐阅读优先级

1. ⭐⭐⭐ Dexmo Realtime-VLA V1: VLA 推理加速的标杆工作
2. ⭐⭐⭐ SimpleVLA-RL: VLA RL post-training 的标杆工作
3. ⭐⭐⭐ VLA-Perf (NVIDIA): 理解 VLA 推理系统设计的必读分析
4. ⭐⭐⭐ RTC (Black et al., NeurIPS 2025): 异步推理的基础工作
5. ⭐⭐ SmolVLA: 小模型路线的最佳实践
6. ⭐⭐ QuantVLA / AutoQVLA: VLA 量化的深度工作
7. ⭐⭐ FastGRPO / SPEC-RL: RL rollout 投机加速
8. ⭐ Flow-based VLA 全景 (π₀, π₀.₅, DM0, DexVLA): 理解 VLA 模型架构基础

---

*报告由多智能体并行搜索生成，覆盖 8 个维度 (Dexmo / RTC / SmolVLA / VLA 推理全景 / VLA RL / 量化 / 前向加速 / Rollout 加速)，引用论文 80+ 篇。*
