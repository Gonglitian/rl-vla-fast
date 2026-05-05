"""
VLA Rollout module for parallel environment interaction and action generation.

Handles:
- Multi-environment parallel rollout (multiprocessing or threading)
- VLA forward pass for action generation
- Action normalization/denormalization
- Optional vLLM batch inference integration
- Video recording for validation
"""

import gc
import threading
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..config.config import RolloutConfig, ModelConfig, EnvironmentConfig


class VLARollout:
    """VLA rollout manager for RL training.

    Coordinates parallel environment stepping with VLA model inference.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        model_config: ModelConfig,
        rollout_config: RolloutConfig,
        env_config: EnvironmentConfig,
    ):
        self.model = model
        self.model_config = model_config
        self.rollout_config = rollout_config
        self.env_config = env_config

        self.action_token_len = model_config.action_token_len
        self.action_chunks_len = model_config.action_chunks_len
        self.temperature = rollout_config.temperature

        # Thread pool for parallel env stepping
        self._env_thread_pool = None
        self._env_lock = threading.Lock()

    def _process_images(
        self,
        observations: List[Dict[str, np.ndarray]],
        image_processor: callable,
    ) -> torch.Tensor:
        """Process raw observations into model-ready pixel values.

        Args:
            observations: List of observation dicts from env workers
            image_processor: VLA model's image processor

        Returns:
            (num_envs, C, H, W) pixel value tensor
        """
        images = []
        for obs in observations:
            # Take primary camera view
            primary_cam = self.env_config.camera_names[0]
            img = obs[primary_cam]
            if isinstance(img, np.ndarray):
                img = torch.from_numpy(img).permute(2, 0, 1)  # HWC -> CHW
            images.append(img)

        pixel_values = torch.stack(images).to(self.model.device, dtype=torch.bfloat16)
        return pixel_values

    def _generate_actions(
        self,
        pixel_values: torch.Tensor,
        task_description: str,
        language_instruction: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate actions using the VLA model.

        Args:
            pixel_values: Processed image tensor
            task_description: LIBERO task description
            language_instruction: Optional language instruction override

        Returns:
            (actions, log_probs) — (num_envs, action_chunks_len, action_token_len)
        """
        self.model.eval()

        with torch.no_grad():
            # Use the model's generate_action or forward method
            if hasattr(self.model, 'generate_action'):
                actions = self.model.generate_action(
                    pixel_values=pixel_values,
                    language_instruction=language_instruction or task_description,
                    temperature=self.temperature,
                )
            else:
                # Fallback: use forward pass
                output = self.model(
                    pixel_values=pixel_values,
                    language_instruction=language_instruction or task_description,
                )
                actions = output[0]  # First output is actions

        return actions

    def _dequantize_actions(self, discrete_actions: torch.Tensor) -> torch.Tensor:
        """Dequantize discrete action tokens to continuous values.

        For OpenVLA-OFT: actions are already continuous from MLP head.
        For OpenVLA: actions are discrete tokens that need dequantization.
        """
        # OpenVLA-OFT outputs continuous actions directly
        if hasattr(self.model.model, 'action_norm_stats') and self.model.model.action_norm_stats is not None:
            stats = self.model.model.action_norm_stats
            q01 = stats["q01"]
            q99 = stats["q99"]
            discrete_actions = discrete_actions * (q99 - q01) + q01
        return discrete_actions

    def rollout_single_task(
        self,
        task_id: int,
        task_description: str,
        init_states: List[np.ndarray],
        image_processor: callable,
        max_steps: int = 512,
        save_video: bool = False,
        video_path: Optional[str] = None,
    ) -> List[Dict]:
        """Run rollout for a single task with multiple parallel environments.

        Args:
            task_id: LIBERO task ID
            task_description: Task description string
            init_states: Initial environment states (one per parallel env)
            image_processor: VLA model's image processor
            max_steps: Maximum steps per episode
            save_video: Whether to save rollout videos

        Returns:
            List of trajectory dicts with keys: actions, rewards, success, step_count
        """
        from ..env.env_manager import LiberoEnvManager

        env_ids = list(range(len(init_states)))
        num_envs = len(env_ids)

        trajectories = []
        all_actions = []
        all_rewards = []
        all_success = []
        all_step_counts = []

        with LiberoEnvManager(
            task_suite_name=self.env_config.task_suite_name,
            task_ids=[task_id] * num_envs,
            camera_names=self.env_config.camera_names,
            center_crop=self.env_config.center_crop,
            num_steps_wait=self.env_config.num_steps_wait,
            max_episode_steps=max_steps,
        ) as (env_manager, initial_obs):
            observations = initial_obs
            done = np.zeros(num_envs, dtype=bool)
            step = 0

            while not done.all() and step < max_steps:
                # Process images
                pixel_values = self._process_images(observations, image_processor)

                # Generate actions
                actions = self._generate_actions(pixel_values, task_description)

                # Dequantize and normalize for environment
                actions_np = self._dequantize_actions(actions).cpu().numpy()
                actions_np = actions_np[:, 0, :]  # Take first action chunk

                # Step environments
                next_observations, rewards, new_done = env_manager.step(actions_np)

                all_actions.append(actions_np)
                observations = next_observations
                done = done | new_done
                step += 1

        # Compile trajectories
        for i in range(num_envs):
            trajectories.append({
                "task_id": task_id,
                "actions": np.array([a[i] for a in all_actions]),
                "success": float(done[i] and rewards[i] > 0.5),  # Binary success
                "reward": float(rewards[i]),
                "step_count": len(all_actions),
            })

        return trajectories

    def rollout_batch(
        self,
        task_ids: List[int],
        task_descriptions: List[str],
        task_init_states: List[List[np.ndarray]],
        image_processor: callable,
        n_samples: int = 1,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Batch rollout for RL training — generate n_samples trajectories per task.

        Args:
            task_ids: Unique task IDs
            task_descriptions: Task descriptions
            task_init_states: Initial states per task (list of lists)
            image_processor: VLA image processor
            n_samples: Number of rollout samples per task (for GRPO)

        Returns:
            (all_actions, all_rewards, all_successes)
        """
        all_actions = []
        all_rewards = []
        all_successes = []

        for task_id, description, init_states in zip(task_ids, task_descriptions, task_init_states):
            # Repeat for n_samples parallel envs
            env_init_states = init_states * n_samples

            trajectories = self.rollout_single_task(
                task_id=task_id,
                task_description=description,
                init_states=env_init_states,
                image_processor=image_processor,
                max_steps=self.env_config.max_episode_steps,
            )

            for traj in trajectories:
                all_actions.append(torch.tensor(traj["actions"]))
                all_rewards.append(traj["reward"])
                all_successes.append(traj["success"])

        return (
            all_actions,
            torch.tensor(all_rewards, dtype=torch.float32),
            torch.tensor(all_successes, dtype=torch.float32),
        )

    def cleanup(self):
        """Release resources."""
        torch.cuda.empty_cache()
        gc.collect()
        if self._env_thread_pool is not None:
            self._env_thread_pool.shutdown()
