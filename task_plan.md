# Task Plan: RL-VLA-Fast — 高性能 VLA 强化学习框架

## Goal
自研一套基于 vERL Fork 的高性能 VLA RL Post-training 框架，在训练速度和显存效率上显著超越 SimpleVLA-RL，首个 MVP 使用 OpenVLA + LIBERO + GRPO 验证。

## Current Phase
Phase 4 (环境就绪, 模型加载通过, 待完成完整前向推理)

## Phases

### Phase 1: Code Survey & File Organization
- [ ] Clone vERL 仓库到 `references/verl/`
- [ ] Clone SimpleVLA-RL 仓库到 `references/SimpleVLA-RL/`
- [ ] Clone FluxVLA 仓库到 `references/FluxVLA/`
- [ ] Clone Dexmo realtime-vla 仓库到 `references/realtime-vla/`
- [ ] Clone Dexmo realtime-vla-v2 仓库到 `references/realtime-vla-v2/`
- [ ] 规划项目顶层目录结构
- [ ] 创建 `.gitignore`, `README.md` 骨架
- [ ] 写出 `references/README.md` 说明各参考仓库的作用
- **Status:** in_progress

### Phase 2: Reference Code Deep-Dive
- [x] 精读 vERL 的 VLA 相关模块
- [x] 精读 SimpleVLA-RL 的 VLA 扩展
- [x] 精读 FluxVLA 的 Triton kernel 加速
- [x] 精读 Dexmo 的 CUDA Graph + 流式推理
- [x] 记录可复用模块到 `findings.md`
- **Status:** complete

### Phase 3: Core Framework Skeleton
- [x] 实现 Config 系统 (OmegaConf + dataclasses)
- [x] 实现 Environment 模块 (LIBERO, 无 TF 依赖)
- [x] 实现 Reward 模块 (Binary + Dense)
- [x] 实现 Rollout 模块 (并行环境交互)
- [x] 实现 Trainer 模块 (GRPO + PPO clip)
- [x] 实现 Model Wrapper (Q化 + LoRA + torch.compile)
- [x] 编写 MVP 配置和训练脚本
- **Status:** complete

### Phase 4: MVP Implementation & Verification
- [x] 配置 conda 环境 (rl-vla-fast: PyTorch 2.5.1, FlashAttn 2.8, PEFT 0.19, bitsandbytes 0.49)
- [x] 确认路径: Checkpoint, LIBERO, 数据集, 数据盘
- [x] 集成 OpenVLA-OFT 模型定义 (复制 SimpleVLA-RL 的 standalone modeling_prismatic, 修复 transformers 5.7 兼容)
- [x] 模型成功加载到 GPU4 (7.5B params, ~0.1s weight loading)
- [x] 完整前向推理验证通过 (Action shape: (1, 8, 7), ~40GB VRAM)
- [ ] 实现 LIBERO 数据集加载器
- [ ] 实现 GRPO 完整训练循环 (action log-prob + trajectory)
- [ ] 在 GPU4 跑通 QLoRA 模式
- [ ] 验证训练 loss 下降
- **Status:** in_progress

### Phase 3: Core Framework Skeleton
- [ ] Fork vERL 到项目 `src/rl_vla_fast/` 目录
- [ ] 创建框架架构设计文档 (`docs/architecture.md`)
- [ ] 实现 VLA Rollout 模块 (基于 vLLM/SGLang，支持 Prefix Caching)
- [ ] 实现 Environment 模块 (LIBERO 环境管理、多环境并行)
- [ ] 实现 Reward 模块 (二元成功奖励、可选过程奖励)
- [ ] 实现 GRPO 训练循环 (去掉 KL 散度的简化版)
- [ ] 集成量化支持 (QLoRA 模式: INT4/NF4 + LoRA)
- [ ] 集成加速技术 (torch.compile, Flash Attention 2, CUDA Graph 可选)
- [ ] 编写配置系统 (YAML-based, 兼容 vERL 风格)
- **Status:** pending

### Phase 4: MVP Implementation & Verification
- [ ] 配置 OpenVLA-OFT + LIBERO benchmark 环境
- [ ] 实现 MVP 训练脚本 (`scripts/train_libero.sh`)
- [ ] 在单卡 RTX 4090 上跑通 QLoRA + GRPO 训练流程
- [ ] 在 8×A800 集群上跑通完整训练
- [ ] 验证训练结果: 与 SimpleVLA-RL baseline 对比
- [ ] 记录 benchmark 数据到 `progress.md`
- **Status:** pending

### Phase 5: Optimization & Documentation
- [ ] 应用优化技术 (Prefix Caching, speculative decoding, fused kernels)
- [ ] 编写最终 benchmark report
- [ ] 编写 `README.md` 使用文档
- [ ] Git commit 并推送
- **Status:** pending

## Key Questions
1. vERL 的 VLA 模块和 SimpleVLA-RL 的扩展之间有哪些重复？哪些可以直接继承？
2. FluxVLA 的 Triton fused kernels 能否直接适配到 OpenVLA 的 LLaMA backbone？
3. Prefix Caching (APC) 在 GRPO 多轨迹采样场景中，vLLM vs SGLang 哪个更成熟？
4. QLoRA (NF4 + LoRA) 在 RTX 4090 上跑 OpenVLA-7B GRPO 的显存和速度预估？
5. SimpleVLA-RL 的 "pushcut" 现象是否在我们的框架中可复现？
6. vLLM vs PyTorch 动作概率不一致问题 (VLAC 发现 ~60% 数据不可用) 如何规避？

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| 基于 vERL Fork 开发 | vERL 是社区标准基础设施 (20.9K★), SimpleVLA-RL/RIPT-VLA/VLA-RFT 都基于它 |
| LIBERO 作为 MVP 仿真环境 | 最标准 VLA benchmark, SimpleVLA-RL 等主要工作都使用它 |
| GRPO 作为 RL 算法 | 去掉 KL 散度的简化版 GRPO 已被 SimpleVLA-RL 证明有效, 显存更省 |
| OpenVLA-OFT 作为 base model | OFT 的并行 MLP 解码比自回归快 25-50×, 是当前最优选择 |
| 支持双模式部署 | 消费级 (QLoRA) 和集群级 (8×RTX 6000 Ada) 都支持 |
| 先跑通再优化 | MVP 优先验证流程正确性, Phase 5 再系统优化 |
| 新建 conda env `rl-vla-fast` | libero 旧 env 版本太旧, 无法升级; 新 env 含 PyTorch 2.5.1 + FlashAttn 2.8 |
| 数据存 `/data2/vla-reasoning/proj/vla-infra/` | outputs / checkpoints / logs 统一管理 |

## Path Configuration
| 资源 | 路径 |
|------|------|
| Conda env | `rl-vla-fast` (PyTorch 2.5.1, Python 3.10) |
| OpenVLA-OFT 4in1 checkpoint | `/data3/zhixu/P_Bench/checkpoints/openvla_oft/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` |
| OpenVLA base (7B) | `/data3/zhixu/P_Bench/checkpoints/openvla_libero_finetuned/openvla-7b-finetuned-libero-10` |
| Prismatic VLA code | `/data3/zhixu/P_Bench/VLAs/openvla_oft/prismatic/` |
| LIBERO package | `/data3/zhixu/P_Bench/VLAs/vla0_repo/libs/LIBERO/` |
| LIBERO datasets | `/data2/vla-reasoning/autofocus-3d/reconvla_data/` |
| Output/Checkpoint dir | `/data2/vla-reasoning/proj/vla-infra/` |
| GPU | 8× NVIDIA RTX 6000 Ada (48GB each) |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
|       | 1       |            |

## Notes
- 更新阶段状态: pending → in_progress → complete
- 每个重要技术决策都更新到 `findings.md`
- 每次执行后更新 `progress.md`
- 克隆的 reference repos 不应被 git 跟踪 (加入 .gitignore)
- 核心框架代码放在 `src/rl_vla_fast/`, 不要平铺在项目根目录
