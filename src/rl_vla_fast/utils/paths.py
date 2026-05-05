"""
Path configuration for RL-VLA-Fast.

All data-hefty resources (checkpoints, datasets, outputs) live on /data2 or /data3.
"""

import os
import sys

# === Data Storage ===
DATA_ROOT = "/data2/vla-reasoning/proj/vla-infra"
OUTPUT_DIR = os.path.join(DATA_ROOT, "outputs")
CHECKPOINT_DIR = os.path.join(DATA_ROOT, "checkpoints")
LOG_DIR = os.path.join(DATA_ROOT, "logs")

# === Model Checkpoints ===
OPENVLA_BASE_PATH = "/data3/zhixu/P_Bench/checkpoints/openvla_libero_finetuned/openvla-7b-finetuned-libero-10"
OPENVLA_OFT_4IN1_PATH = "/data3/zhixu/P_Bench/checkpoints/openvla_oft/openvla-7b-oft-finetuned-libero-spatial-object-goal-10"

# === Repositories (reference code, not tracked) ===
PRISMATIC_PATH = "/data3/zhixu/P_Bench/VLAs/openvla_oft/prismatic"
LIBERO_PATH = "/data3/zhixu/P_Bench/VLAs/vla0_repo/libs/LIBERO"

# === Datasets ===
LIBERO_DATASET_PATH = "/data2/vla-reasoning/autofocus-3d/reconvla_data"

# === GPU ===
GPU_COUNT = 8
GPU_MEMORY_GB = 48  # RTX 6000 Ada

# === Register paths for import ===
def register_libraries():
    """Add reference libraries to sys.path for importing."""
    if LIBERO_PATH not in sys.path:
        sys.path.insert(0, LIBERO_PATH)
    if PRISMATIC_PATH not in sys.path:
        sys.path.insert(0, os.path.dirname(PRISMATIC_PATH))  # Add parent to import 'prismatic'


def ensure_dirs():
    """Create output directories if they don't exist."""
    for d in [OUTPUT_DIR, CHECKPOINT_DIR, LOG_DIR]:
        os.makedirs(d, exist_ok=True)
