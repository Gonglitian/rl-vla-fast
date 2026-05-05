"""
OpenVLA-OFT model wrapper for RL training.

Uses standalone modeling_prismatic.py (adapted from SimpleVLA-RL)
— NO dependency on the full prismatic package chain.

Key fix: Uses OpenVLAForActionPrediction (not PrismaticForConditionalGeneration)
which contains generate_action_verl and predict_action.
"""

import os
import json
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import numpy as np

from .modeling_prismatic import OpenVLAForActionPrediction, OpenVLAConfig
from .processing_prismatic import PrismaticImageProcessor


class OpenVLAOFTModel(nn.Module):
    """OpenVLA-OFT wrapper with quantization and LoRA support."""

    def __init__(
        self,
        checkpoint_path: str,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        use_torch_compile: bool = False,
        attn_implementation: str = "flash_attention_2",
    ):
        super().__init__()

        print(f"Loading OpenVLA-OFT from {checkpoint_path}...")

        # Load config
        config = OpenVLAConfig.from_pretrained(checkpoint_path, ignore_mismatched_sizes=True)

        # Create model from our class
        self.model = OpenVLAForActionPrediction(config).bfloat16()

        # Load weights (after config/model created, before compile)
        from safetensors.torch import load_file
        with open(os.path.join(checkpoint_path, "model.safetensors.index.json")) as f:
            weight_index = json.load(f)
        state_dict = {}
        for fname in set(weight_index["weight_map"].values()):
            part = load_file(os.path.join(checkpoint_path, fname))
            state_dict.update(part)
        head_path = os.path.join(checkpoint_path, "action_head--300000_checkpoint.pt")
        if os.path.exists(head_path):
            head_state = torch.load(head_path, map_location="cpu", weights_only=True)
            state_dict.update(head_state)
        self.model.load_state_dict(state_dict, strict=False)

        # Keep raw model reference (torch.compile breaks custom method kwargs)
        self.raw_model = self.model

        # Load image processor
        self.processor = PrismaticImageProcessor.from_pretrained(checkpoint_path)

        # Load tokenizer (from base OpenVLA checkpoint which has full tokenizer)
        base_ckpt = "/data3/zhixu/P_Bench/checkpoints/openvla_libero_finetuned/openvla-7b-finetuned-libero-10"
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(base_ckpt, trust_remote_code=True)
        self.pad_token_id = self.tokenizer.pad_token_id or 0

        # Load action stats
        self._load_dataset_stats(checkpoint_path)

        # Keep raw model for generate_action_verl (torch.compile breaks kwargs)
        self.raw_model = self.model
        if use_torch_compile and not load_in_4bit:
            self.model = torch.compile(self.model, dynamic=True, mode="reduce-overhead")

        print(f"Model ready: {self.get_total_parameters():,} params")

    def _load_dataset_stats(self, checkpoint_path: str):
        stats_path = os.path.join(checkpoint_path, "dataset_statistics.json")
        if os.path.exists(stats_path):
            with open(stats_path) as f:
                stats = json.load(f)
            for key in stats:
                if "libero" in key and "action" in stats[key]:
                    action_stats = stats[key]["action"]
                    self.action_stats = {
                        "q01": torch.tensor(action_stats["q01"], dtype=torch.float32),
                        "q99": torch.tensor(action_stats["q99"], dtype=torch.float32),
                    }
                    break
            else:
                self.action_stats = {"q01": torch.zeros(1), "q99": torch.ones(1)}
        else:
            self.action_stats = {"q01": torch.zeros(1), "q99": torch.ones(1)}

    def process_image(self, image):
        """Process a PIL image into 6-channel pixel_values tensor.

        Args:
            image: PIL Image or list of PIL Images

        Returns:
            torch.Tensor of shape (B, 6, 224, 224)
        """
        if not isinstance(image, list):
            image = [image]
        result = self.processor.preprocess(image)
        pixel_values = result["pixel_values"]
        return torch.from_numpy(pixel_values).to(self.device, dtype=torch.bfloat16)

    def tokenize(self, instruction: str):
        """Tokenize instruction into input_ids.

        Args:
            instruction: Task description string

        Returns:
            dict with input_ids and attention_mask tensors (B=1)
        """
        prompt = f"OUT: {instruction}\nASSISTANT:"
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
        return inputs

    def generate_action(
        self,
        image,
        language_instruction: str,
        temperature: float = 1.0,
        action_chunks: int = 25,
        unnorm_key: Optional[str] = None,
    ) -> np.ndarray:
        """Generate action chunk from image + instruction.

        Args:
            image: PIL Image
            language_instruction: Task description
            temperature: Sampling temperature
            action_chunks: Number of action chunks (default 25 for ALOHA-style)

        Returns:
            numpy array of shape (action_chunks, action_dim)
        """
        self.model.eval()

        pixel_values = self.process_image(image)
        text_inputs = self.tokenize(language_instruction)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            action, _ = self.raw_model.generate_action_verl(
                input_ids=text_inputs["input_ids"].to(self.device),
                attention_mask=text_inputs["attention_mask"].to(self.device),
                pixel_values=pixel_values,
                padding_idx=self.pad_token_id,
                unnorm_key=unnorm_key,
                do_sample=(temperature > 0),
                temperature=temperature,
            )

        return action  # Already numpy from _unnormalize_actions

    def update_weights(self):
        """After LoRA, reload any non-trainable weight modifications."""
        pass

    def get_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def get_total_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def apply_lora(self, r: int = 64, alpha: int = 128, dropout: float = 0.0):
        """Apply LoRA to LLM backbone."""
        from peft import LoraConfig, get_peft_model

        peft_config = LoraConfig(
            r=r, lora_alpha=alpha, lora_dropout=dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj"],
            bias="none", task_type="CAUSAL_LM",
        )

        if hasattr(self.model, "backbone") and hasattr(self.model.backbone, "llm_backbone"):
            self.model.backbone.llm_backbone = get_peft_model(
                self.model.backbone.llm_backbone, peft_config
            )
        elif hasattr(self.model, "language_model"):
            self.model.language_model = get_peft_model(
                self.model.language_model, peft_config
            )
        else:
            raise RuntimeError("Cannot find LLM backbone for LoRA")

        print(f"LoRA: {self.get_trainable_parameters():,} / {self.get_total_parameters():,} params")

    @property
    def device(self):
        return next(self.model.parameters()).device

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.train(mode)

    def eval(self):
        self.train(False)
