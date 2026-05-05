"""
Configuration system for RL-VLA-Fast.

Uses OmegaConf + dataclasses, compatible with vERL-style CLI overrides.
"""

from dataclasses import dataclass, field
from typing import Optional, List
from omegaconf import OmegaConf


@dataclass
class EnvironmentConfig:
    task_suite_name: str = "libero_10"
    num_envs: int = 8
    max_episode_steps: int = 512
    num_steps_wait: int = 0       # No dummy warmup (SimpleVLA-RL uses 10, unnecessary)
    camera_names: List[str] = field(default_factory=lambda: ["agentview"])
    center_crop: bool = True
    unnorm_key: Optional[str] = "libero_10"


@dataclass
class ModelConfig:
    vla_model_name: str = "openvla-oft"     # openvla-oft | openvla
    base_model_path: str = "openvla/openvla-7b"
    action_token_len: int = 7               # Action dimension
    action_chunks_len: int = 8              # Number of action chunks to predict
    num_images_in_input: int = 1
    use_proprio: bool = False
    proprio_dim: int = 8
    freeze_vision_encoder: bool = False


@dataclass
class QuantizationConfig:
    enabled: bool = False
    load_in_4bit: bool = False              # NF4 QLoRA-style
    load_in_8bit: bool = False              # bitsandbytes INT8
    fp8_rollout: bool = False               # vLLM FP8 inference
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_quant_type: str = "nf4"


@dataclass
class LoRAConfig:
    enabled: bool = False
    r: int = 64
    alpha: int = 128
    dropout: float = 0.0
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])


@dataclass
class RolloutConfig:
    name: str = "hf"                        # hf | vllm | sglang
    n_samples: int = 8                      # GRPO samples per prompt
    temperature: float = 1.6
    top_p: float = 1.0
    top_k: int = -1                         # -1 means disabled
    max_new_tokens: int = 128
    enable_prefix_caching: bool = True      # vLLM APC
    micro_batch_size: int = 1
    tensor_model_parallel_size: int = 1
    gpu_memory_utilization: float = 0.7


@dataclass
class OptimizerConfig:
    lr: float = 5e-6
    betas: List[float] = field(default_factory=lambda: [0.9, 0.999])
    weight_decay: float = 0.0


@dataclass
class PPOConfig:
    ppo_mini_batch_size: int = 128
    ppo_micro_batch_size: int = 8
    traj_mini_batch_size: int = 16
    clip_ratio_high: float = 0.28
    clip_ratio_low: float = 0.2
    entropy_coeff: float = 0.0
    grad_clip: float = 1.0
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)


@dataclass
class GRPOConfig:
    adv_estimator: str = "grpo"
    norm_adv_by_std_in_grpo: bool = True
    epsilon: float = 1e-6
    use_kl_in_reward: bool = False          # GRPO removes KL divergence
    kl_coef: float = 0.0


@dataclass
class DataConfig:
    task_suite_name: str = "libero_10"
    num_trials_per_task: int = 50
    train_batch_size: int = 64
    val_batch_size: int = -1                # -1 = all validation tasks
    filter_accuracy: bool = True
    accuracy_lower_bound: float = 0.1
    accuracy_upper_bound: float = 0.9


@dataclass
class TrainerConfig:
    n_gpus_per_node: int = 8
    nnodes: int = 1
    total_epochs: int = 100
    save_freq: int = 25
    test_freq: int = 4
    project_name: str = "rl-vla-fast"
    experiment_name: str = "libero_grpo"
    use_wandb: bool = True
    output_dir: str = "outputs"
    checkpoint_dir: str = "checkpoints"


@dataclass
class RLVLAConfig:
    env: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    data: DataConfig = field(default_factory=DataConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)


def load_config(config_path: str, cli_overrides: Optional[List[str]] = None) -> RLVLAConfig:
    """
    Load a YAML config file with optional CLI overrides.

    Args:
        config_path: Path to YAML config file
        cli_overrides: List of key=value strings for CLI overrides

    Returns:
        Structured config dataclass
    """
    base_config = OmegaConf.structured(RLVLAConfig)
    if config_path:
        file_config = OmegaConf.load(config_path)
        base_config = OmegaConf.merge(base_config, file_config)
    if cli_overrides:
        override_config = OmegaConf.from_dotlist(cli_overrides)
        base_config = OmegaConf.merge(base_config, override_config)
    schema = OmegaConf.structured(RLVLAConfig)
    merged = OmegaConf.merge(schema, base_config)
    return OmegaConf.to_object(merged)


def save_config(cfg: RLVLAConfig, path: str):
    """Save config to YAML file."""
    OmegaConf.save(OmegaConf.structured(cfg), path)
