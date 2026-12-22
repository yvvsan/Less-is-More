# shutter / epoch_50 — 快门控制权重

本目录是「快门速度」控制项的最终权重（第 50 个 epoch），由 `train.py` 训练得到。

## 文件

- `adapter_model.safetensors` — LoRA（rank=32，作用在 `blocks.*`）+ 条件适配器的可训练参数
- `conditioning.pt` — 条件模块（ConditionMLP + 各层 ConditionCrossAttn）的 state_dict
- `adapter_config.json` — PEFT 配置（base_model 指向 `models/Wan2.1-T2V-1.3B-Diffusers/transformer`）

## 训练配置

- 主干：Wan2.1-T2V-1.3B-Diffusers，全部参数冻结
- 数据：cv2 合成的运动图形 200 条，25 帧，256×256
- 优化：8-bit AdamW（lr 2e-5，wd 0.01，betas [0.9,0.99]），grad_accum=4，bf16 + 梯度检查点，50 epoch
- loss：0.0292 → 0.0064（eval 0.0107）

## 用法

```bash
python infer.py --control shutter --epoch 50 --condition -1 0 1 --frames 25 --size 256x256
```

条件语义：`c=-1` 高速快门（清晰定格）→ `c=+1` 慢快门（运动模糊/拖影）。
