"""全局配置：路径、模型、设备、控制语义。"""
import os
from pathlib import Path

# 项目根目录
ROOT = Path(__file__).resolve().parent

# 模型路径（diffusers 格式）
MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
MODEL_DIR = ROOT / "models" / "Wan2.1-T2V-1.3B-Diffusers"

# 数据 / 输出目录
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
CHECKPOINT_DIR = ROOT / "checkpoints"

# 训练 / 推理默认
DEVICE = "cuda"
DTYPE = "bfloat16"          # RTX 4070 支持 bf16

# Wan2.1 的 flow-matching 时间平移（来自 scheduler_config.json 的 flow_shift=3.0，
# 对应 480p；训练与推理必须一致）
FLOW_SHIFT = 3.0
NUM_TRAIN_TIMESTEPS = 1000

# 控制语义（对应论文 Fig/公式，标量 c ∈ [-1, 1]）
#  shutter: -1 = 高速快门(清晰/定格)，+1 = 慢快门(运动模糊/拖影)
#  aperture: -1 = 小光圈(大景深/全清晰)，+1 = 大光圈(浅景深/背景散景)
CONTROLS = ["shutter", "aperture"]

# 每个控制项独立的 adapter checkpoint 命名
CKPT_SUFFIX = {"shutter": "shutter", "aperture": "aperture"}

for d in (DATA_DIR, OUTPUT_DIR, CHECKPOINT_DIR):
    d.mkdir(parents=True, exist_ok=True)
