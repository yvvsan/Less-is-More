# aperture / epoch_50 — 光圈控制权重目录说明

本目录为「光圈（景深）」控制项第 50 个 epoch 权重的默认产出与存放位置。**二进制权重文件因体积原因未随 Git 仓库直接托管**，运行推理前请先按根目录 README 执行 `make_data.py` 与 `train.py` 生成以下权重文件。

## 训练产出文件

- `adapter_model.safetensors` — 骨干 DiT 的 PEFT LoRA 权重（rank=32，作用在 `blocks.*`）
- `conditioning.pt` — 条件模块（`ConditionMLP` + 第 20–29 层 `ConditionCrossAttn`）的 `state_dict`
- `adapter_config.json` — PEFT 配置（`base_model` 指向 `models/Wan2.1-T2V-1.3B-Diffusers/transformer`）

## 复现训练配置

- 主干：`Wan2.1-T2V-1.3B-Diffusers`（全部主干参数冻结）
- 数据：OpenCV 程序化合成（前景圆 + 点状背景，高斯模糊模拟散景）200 条，25 帧，`256×256`
- 优化：8-bit AdamW（`lr=2e-5`，`wd=0.01`，`betas=[0.9, 0.99]`），`grad_accum=4`，`bf16` + Gradient Checkpointing，50 epoch
- 实测收敛：`train_loss 0.0830 → 0.0506`（`eval_loss 0.0488`）

## 生成与推理用法

```bash
# 1. 若目录尚无权重文件，先生成合成数据并训练 50 epoch
python make_data.py --control aperture --n 200 --T 25 --size 256 --samples 6
python train.py --control aperture --epochs 50 --grad_accum 4

# 2. 权重就绪后执行多档条件推理
python infer.py --control aperture --epoch 50 --condition -1 0 1 --frames 25 --size 256x256
```

条件语义：`c=-1` 小光圈（大景深、背景清晰）→ `c=+1` 大光圈（浅景深、背景散景）。
