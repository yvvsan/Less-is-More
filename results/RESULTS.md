# 实验结果报告 — Less is More 可控文本生成视频系统

> 复现 CVPR 2026《Less is More: Data-Efficient Adaptation for Controllable Text-to-Video Generation》
> 实验时间：2026-10-19 ~ 2026-10-20

## 1. 任务与目标

复现论文核心思想：在冻结的文本生成视频主干（DiT）上，用**低质合成数据 + 轻量条件适配器**，
实现**相机快门速度**与**光圈**两个连续参数的可控生成。

- 快门 `c ∈ [-1, +1]`：`-1` 高速快门（清晰定格）→ `+1` 慢快门（运动模糊/拖影）
- 光圈 `c ∈ [-1, +1]`：`-1` 小光圈（大景深，背景清晰）→ `+1` 大光圈（浅景深，背景散景）

## 2. 环境与硬件

| 项 | 值 |
|---|---|
| GPU | RTX 4070 12GB（12282 MiB） |
| CPU / 内存 | i5-12600KF / 32GB DDR4 |
| Python | 3.11（conda 环境 `less_is_more`） |
| 框架 | PyTorch 2.6.0+cu124 / diffusers 0.40.0 / peft 0.21.0 / bitsandbytes 0.50.2 |
| 主干模型 | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`（~27GB，含 UMT5-XXL 文本编码器） |

## 3. 方法

1. **主干**：Wan2.1-T2V-1.3B（30 层 DiT，隐维 1536，文本维 4096，patch [1,2,2]）。
2. **条件注入**：标量 `c` → `ConditionMLP`（4×256 token）→ 专用 cross-attention 适配器，
   并行注入 deepest 1/3 层（第 20–29 层），门控固定 `gate=0.5`。
3. **主干 LoRA**：`rank=32`，作用于 `blocks.*` 的注意力/FFN 线性层。
4. **训练数据**：纯 cv2 合成（无需真实视频）——快门=运动圆/方（方向/颜色/速度随机，N 帧时间平均模拟曝光）；
   光圈=前景圆 + 点状背景（高斯模糊模拟散景）。各 200 条，T=25，256×256。
5. **优化**：8-bit AdamW（lr 2e-5, wd 0.01, betas [0.9,0.99]），grad_accum=4，bf16 + 梯度检查点，
   潜空间/文本缓存，50 epoch。训练用 `flow_shift=3.0`（与 UniPC 调度器一致）。
6. **推理**：手动 offload（T5 编码后卸载→transformer 常驻 GPU→VAE 解码时上卡），UniPC 30 步，CFG 5.0。

## 4. 训练结果（50 epoch × 2，每 epoch ≈240s）

| 控制项 | epoch-0 train_loss | epoch-49 train_loss | epoch-49 eval_loss | 收敛情况 |
|---|---|---|---|---|
| 快门 shutter | 0.0292 | **0.0064** | 0.0107 | 优（loss 降 78%） |
| 光圈 aperture | 0.0830 | 0.0506 | 0.0488 | 良（降 39%） |

完整逐 epoch 曲线见 [`results/loss_history.csv`](results/loss_history.csv)。

## 5. 生成视频对比（Laplacian 方差 = 清晰度，越高越清晰）

| 控制项 | c=-1 | c=-0.5 | c=0 | c=+0.5 | c=+1 | 结论 |
|---|---|---|---|---|---|---|
| 快门 | 7.3（清晰） | 3.5 | 2.0 | 1.9 | 1.3（模糊） | ✅ 单调渐变，控制成功 |
| 光圈 | 1204（背景清晰） | 29.6 | 21.4 | 19.2 | 20.7（背景散景） | ⚠️ 方向正确，`c≥0` 区间渐变偏"二元" |

**光圈 `c=0↔+1` 分不开的原因**：实测合成数据基线（`c=-1→1506 / c=0→125 / c=+1→66`）显示，
背景圆点在高斯模糊 `sigma≥3.5` 后清晰度即"饱和"，数据本身在 `c≥0` 区间缺少可区分渐变，
模型输出（1204/21.4/20.7）与数据分布吻合——属数据设计局限，非模型未学好。

## 6. 结论与局限

- ✅ 完整打通「下载模型 → 合成数据 → 微调训练 → 条件推理」全流程，12GB 显存可本地训练+推理。
- ✅ 快门控制效果好，可直接用于演示。
- ⚠️ 光圈控制目前是"清晰 ↔ 散景"两档，连续渐变受限（合成数据设计问题，可通过增大散景光斑、缩小 sigma 范围改进）。
- ⚠️ 模型仅在 256×256 合成数据上微调，直接用于真实视频/更高分辨率存在域偏移。

## 7. 产物清单

| 产物 | 路径 |
|---|---|
| 训练 checkpoint（最终） | `checkpoints/shutter/epoch_50`、`checkpoints/aperture/epoch_50` |
| 演示视频（五档 c=-1/-0.5/0/+0.5/+1） | `output/shutter/epoch_50/`、`output/aperture/epoch_50/`（拼图见 `output/frames/generative_comparison_5x2.png`） |
| loss 历史 | `results/loss_history.csv` |
| 指标 | `results/metrics.json` |
| 核心代码 | `config.py` `utils.py` `conditioning.py` `make_data.py` `train.py` `infer.py` |
