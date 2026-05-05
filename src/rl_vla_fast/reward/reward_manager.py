"""
Reward management for VLA RL training.

Supports:
- Binary outcome reward (default for GRPO)
- Extensible for process rewards and verifiable rewards
"""

from dataclasses import dataclass
from typing import Dict, Optional
import torch


@dataclass
class RewardOutput:
    """Structured reward output for GRPO advantage computation."""
    rewards: torch.Tensor          # (batch_size,) scalar rewards
    info: Optional[Dict] = None    # Additional diagnostics


class BinaryOutcomeReward:
    """Simple binary reward: 1=success, 0=failure.

    This is the reward function used by SimpleVLA-RL and most VLA RL works.
    """

    def __init__(self, success_reward: float = 1.0, failure_reward: float = 0.0):
        self.success_reward = success_reward
        self.failure_reward = failure_reward

    def __call__(self, done_flags: torch.Tensor) -> RewardOutput:
        """Convert done flags to binary rewards.

        Args:
            done_flags: (batch_size,) boolean tensor indicating episode completion

        Returns:
            RewardOutput with scalar rewards
        """
        rewards = torch.where(
            done_flags,
            torch.full_like(done_flags.float(), self.success_reward),
            torch.full_like(done_flags.float(), self.failure_reward),
        )
        return RewardOutput(rewards=rewards)


class StepDenseReward:
    """Dense step-level reward for each environment step.

    Can be used with value-function-based RL (PPO with critic).
    """

    def __init__(self, success_reward: float = 1.0, step_penalty: float = 0.0):
        self.success_reward = success_reward
        self.step_penalty = step_penalty

    def __call__(
        self,
        done_flags: torch.Tensor,
        step_indices: torch.Tensor,
        max_steps: int,
    ) -> RewardOutput:
        """Compute step-level dense rewards.

        Args:
            done_flags: (batch_size,) boolean
            step_indices: (batch_size,) current step index
            max_steps: maximum episode steps

        Returns:
            RewardOutput with step-level rewards
        """
        rewards = torch.full_like(done_flags.float(), self.step_penalty)
        rewards = torch.where(done_flags, self.success_reward, rewards)
        return RewardOutput(rewards=rewards)


def create_reward_function(reward_type: str = "binary", **kwargs) -> callable:
    """Factory function for creating reward functions.

    Args:
        reward_type: "binary" | "dense" | "custom"
        **kwargs: Additional args passed to reward constructor

    Returns:
        Callable reward function
    """
    reward_registry = {
        "binary": BinaryOutcomeReward,
        "dense": StepDenseReward,
    }
    if reward_type not in reward_registry:
        raise ValueError(f"Unknown reward type: {reward_type}. "
                         f"Available: {list(reward_registry.keys())}")
    return reward_registry[reward_type](**kwargs)
