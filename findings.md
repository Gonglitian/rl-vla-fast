# Findings & Decisions

## Requirements
- 自研 RL VLA 框架，基于 vERL Fork
- 目标：训练速度 + 显存效率双优化
- MVP: OpenVLA-OFT + LIBERO + GRPO
- 支持双模式: 单卡 RTX 4090 (QLoRA) + 8×A800 集群
- 参考主流框架: vERL, SimpleVLA-RL, FluxVLA, Dexmo realtime-vla
- 必须 git push，需要整洁的项目结构

## Research Findings
- vERL 的 VLA 支持在 `verl/experimental/vla/` 目录，核心类是 `EnvLoop`
- SimpleVLA-RL 扩展了 vERL 的 `ray_trainer_vla.py` 和 `vla_rollout/` 模块
- FluxVLA 的 Triton kernels 在 `fluxvla/ops/triton/`，主要优化: Norm Fusion, Attention+RoPE, Gated MLP
- Dexmo 的 24-GEMM 分解 + CUDA Graph 是最激进的加速方案
- Prefix Caching: vLLM APC (自动哈希) vs SGLang RadixAttention (Trie 前缀缓存)
- QLoRA for VLA 已在论文中证明可行 (arXiv:2512.11921)
- vLLM 与 PyTorch 动作概率差异需要解决 (VLAC 发现)

### Phase 2 Deep-Dive Findings

#### vERL 源码发现
- vERL 的 `verl/experimental/vla/` 模块在最新分支上**已被移除** — SimpleVLA-RL 是事实标准
- GRPO 实现极其简单: `compute_grpo_outcome_advantage()` ~20 行, 无 Critic, 无需 Reference Model
- Rollout 流程: `BaseRollout` → `ServerAdapter` → vLLM/SGLang/TensorRT-LLM
- 配置系统: OmegaConf/YAML + Hydra 组合, `omega_conf_to_dataclass()` 转换
- `AsyncRolloutRequest` Pydantic schema 支持多模态输入, 可直接适配 VLA

#### SimpleVLA-RL 源码发现
- RobHFRollout (1131 行) 是核心: LIBERO 用 multiprocessing.Process + Queue, RoboTwin 用 ThreadPoolExecutor
- 关键瓶颈:
  1. **只用 HuggingFace forward (无 vLLM)**: FSDP summon 每次推理都做, ~80% 训练时间在 rollout
  2. **TensorFlow 依赖**: `crop_and_resize()` 用了 TF, ~500MB GPU 显存被 TF 占用
  3. **num_steps_wait=10**: 每个 episode 有 10 步无意义仿真
  4. **无 gradient checkpointing**: 所有激活值全存储
- OpenVLA-OFT 的 parallel MLP 头**无法直接使用 vLLM 的 generate API** — 需要自定义 forward
- 动作生成: OFT 预测 56 tokens (8 chunks × 7 dim) 一次性并行输出

#### FluxVLA Triton 源码发现
- **~70% 的 Triton kernel 是模型无关的**, 可直接适配 LLaMA-7B:
  - `scaled_matmul_rope_qkv` — RMSNorm + QKV + RoPE 融合
  - `qwen3_mlp_gate_up_silu_kernel` — Gate+Up+SiLU (LLaMA 同样模式)
  - `rms_norm_kernel` / `qwen3_rmsnorm_kernel` — RMSNorm
  - `matmul_small_bias_silu` / `matmul_small_bias_gelu` — 融合激活
- CUDA Graph 模式 (通用):
  1. 预分配所有 persistent buffers
  2. Warmup 3 次让 cuBLAS 自动调优
  3. 在独立 stream 上 `capture_begin()` → forward → `capture_end()`
  4. 推理时: copy inputs → `graph.replay()` → read outputs

#### Dexmo Realtime-VLA 源码发现
- 24-GEMM 分解: Vision (27 layers × 4 GEMM) + LLM (18 layers × 4 GEMM) + AE (18 layers × 4 GEMM × 10 denoising)
- 全流式推理: VLM KV cache 写一次, AE 480Hz 读取同一份 cache
- CUDA Graph 捕获**整个模型前向**为单个 graph
- V2 的 Client-Server 架构: HTTP + pickle 通信, 动作预填充 (RTC), MPC 轨迹优化

### 关键技术决策
- **Rollout 引擎**: 使用 vLLM batch forward (非 generate API) + PyTorch 重算 log-prob (避免 VLAC 的不一致问题)
- **移除 TF 依赖**: 用纯 PyTorch/PIL 实现 `crop_and_resize()`
- **配置 num_steps_wait=0**: LIBERO 环境无需预热的 dummy 步骤
- **启用 gradient checkpointing**: 减少 actor update 的显存占用
- **最小文件集**: 30 个核心文件即可运行 OpenVLA + LIBERO + GRPO

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| vERL Fork 开发 | 社区标准 (20.9K★), SimpleVLA-RL 等以此为基 |
| vLLM 优先 (SGLang 作为可选) | vLLM 与 vERL 集成更成熟, APC 开箱即用 |
| QLoRA 模式 (NF4 + LoRA) | 单 RTX 4090 上跑 7B VLA RL 的唯一可行方案 |
| PyTorch log-prob 重算 | 避免 vLLM/PyTorch 不一致问题 (VLAC 教训) |
| YAML 配置系统 | 与 vERL 风格兼容, 方便实验管理 |
| 模块化架构 (4 模块) | Env / Rollout / Reward / Trainer 解耦, 便于分别优化 |
| 移植 FluxVLA Triton kernels | ~70% 模型无关, 可直接适配 LLaMA-7B |
| 替换 TF crop_and_resize | 移除 ~500MB GPU 显存浪费, 用纯 PyTorch 实现 |
| num_steps_wait=0 | LIBERO 环境无需预热 dummy 步骤 |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| torch.compile 破坏 unnorm_key 传递 | 推理用 raw_model, compile 只用于训练 forward |
| NF4 + LoRA 后 bf16/float 混合精度错误 | 递归转换所有未量化层到 bf16 |
| prepare_model_for_kbit_training 改变模型输出 | 零 LoRA 初始化时 action 差异达 1.06 |
| predict_action 返回 tuple 非 tensor | result[0] 是 numpy action |
| 双摄像头时 num_images_in_input 默认为 1 | set_num_images_in_input(2) 在 weight 加载后调用 |
| 动作太小且机器人几乎不动 | 执行 ALL 8 个 chunks (open-loop) + 双摄像头 |
| 0% zero-shot | 根本原因: 缺少 (1) 双摄像头 (2) open-loop 执行 (3) 中心裁剪 |
| 20% zero-shot (官方路径) | 待加 center_crop 验证到 >90% |

## Resources
- vERL: https://github.com/verl-project/verl
- SimpleVLA-RL: https://github.com/PRIME-RL/SimpleVLA-RL
- FluxVLA: https://github.com/FluxVLA/FluxVLA
- Dexmo realtime-vla: https://github.com/dexmal/realtime-vla
- Dexmo realtime-vla-v2: https://github.com/dexmal/realtime-vla-v2
- VLA 调研报告: VLA-Inference-Infrastructure-Report.md

### Environment Setup
- Conda env: `rl-vla-fast` (Python 3.10, PyTorch 2.5.1+cu121)
- Key packages: FlashAttn 2.8.3, PEFT 0.19.1, bitsandbytes 0.49.2, Triton 3.1.0
- LIBERO: installed from `/data3/zhixu/P_Bench/VLAs/vla0_repo/libs/LIBERO/`

### Path Map
| Resource | Path |
|----------|------|
| Conda env | `rl-vla-fast` |
| OpenVLA-OFT 4in1 | `/data3/zhixu/P_Bench/checkpoints/openvla_oft/openvla-7b-oft-finetuned-libero-spatial-object-goal-10/` |
| OpenVLA base | `/data3/zhixu/P_Bench/checkpoints/openvla_libero_finetuned/openvla-7b-finetuned-libero-10/` |
| Prismatic code | `/data3/zhixu/P_Bench/VLAs/openvla_oft/prismatic/` |
| LIBERO datasets | `/data2/vla-reasoning/autofocus-3d/reconvla_data/` |
| Our outputs | `/data2/vla-reasoning/proj/vla-infra/outputs/` |
| Our checkpoints | `/data2/vla-reasoning/proj/vla-infra/checkpoints/` |
| GPU | 8× RTX 6000 Ada (48GB) |

## Visual/Browser Findings
---
*Update this file after every 2 view/browser/search operations*
