# LisM — Controllable Text-to-Video Generation (Shutter & Aperture)

[![Paper](https://img.shields.io/badge/CVPR%202026-Less%20is%20More-blue.svg)](#reference)
[![Backbone](https://img.shields.io/badge/Backbone-Wan2.1--T2V--1.3B-orange.svg)](#1-method-overview)
[![GPU](https://img.shields.io/badge/Verified%20on-RTX%204070%2012GB-76b900.svg)](#4-12gb-vram-engineering)
[![Python](https://img.shields.io/badge/Python-3.11-3776ab.svg)](#5-quick-start)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

基于 **CVPR 2026** 论文 *Less is More: Data-Efficient Adaptation for Controllable Text-to-Video Generation* 的轻量化完整复现与真实视频扩展实现。

本项目在消费级单卡（**RTX 4070 12GB**）上，基于开源 Flow-Matching 视频 DiT 骨干 `Wan2.1-T2V-1.3B`，使用纯程序化合成的 200 条低质几何样本，实现了对文本生成视频的 **相机快门速度（Shutter）** 与 **光圈景深（Aperture）** 连续标量控制 `c ∈ [-1, +1]`；并进一步将同一套相机参数语义扩展至 **任意真实视频的物理光学后处理管线（Route A）**，结合单目深度估计与光流曝光积分实现连续可控的圆盘散景与运动拖影。

---

## Visual Showcase

### 真实视频 5 档连续控制总览（2×5 对比：`c ∈ {-1, -0.5, 0, +0.5, +1}`）

上行展示 **光圈（Aperture）** 从原始清晰帧（`c = -1.0` 基线，零附加散景）到大光圈浅景深散景的连续变化（前景主体锁定锐利，背景散景半径 `0 → 22 px` 单调递增）；下行展示 **快门（Shutter）** 从原始单帧定格（`c = -1.0` 基线，`N = 1`）到慢快门运动拖影的平滑过渡。

![5-level Aperture and Shutter Control](assets/camera_comparison_5x2.png)

### 深度引导单向圆盘散景细节（`c = +1.0` vs. Depth-Anything-V2 深度图）

| 大光圈浅景深输出 (`aperture c=+1.0`) | Depth-Anything-V2-Small 深度估计图 |
| :---: | :---: |
| ![Aperture Bokeh Demo](assets/aperture_bokeh_demo.png) | ![Depth Map](assets/depth_estimation_map.png) |

---

## 1. Method Overview

原论文采用 14B 规模视频 DiT 并在 2×A100 80GB 上训练。为在单卡 12GB 显存上完成端到端训练与推理，本实现保持核心方法不变，将主干等比替换为同为 Flow-Matching DiT 架构的 `Wan2.1-T2V-1.3B`（30 层，隐空间 16 通道，隐维 1536，文本维 4096）。

```text
Scalar c ∈ [-1, +1]
   └─► ConditionMLP ──► 4 × 256 Condition Tokens
                             │
                             ▼  (Injected into Deepest 1/3 Blocks: Layers 20–29)
Text Prompt ──► UMT5-XXL ──► CrossAttn (y_text)  +  0.5 · ConditionCrossAttn (y_cond)
                             │
                             ▼  + LoRA (rank=32 on DiT linear layers)
                     Wan2.1-T2V-1.3B (Flow Matching, flow_shift=3.0) ──► Video
```

### 控制语义定义（`c ∈ [-1, +1]`）

| 控制项 | `c = -1.0` | `c = +1.0` | 物理/视觉含义 |
| :--- | :--- | :--- | :--- |
| **Shutter（快门）** | 高速快门（清晰定格） | 慢快门（强运动模糊） | 沿运动轨迹的时间曝光积分拖影 |
| **Aperture（光圈）** | 小光圈（大景深全清晰） | 大光圈（浅景深散景） | 前景锁定对焦，背景离焦圆盘散景 |

### 双路线核心设计

1. **生成式条件适配（Generative Adaptation）**
   - **并行条件 Cross-Attention**：标量 `c` 经 `ConditionMLP` 投影为 4 个 256 维条件 token，注入 Transformer 最深 1/3 层（第 20–29 层），与文本 Cross-Attention 并行计算并以固定门控叠加：`y = y_text + 0.5 · y_cond`（见 `conditioning.py`）。
   - **骨干 LoRA 吸收域偏移**：`rank=32` 覆盖全部注意力与 FFN 线性层，与条件适配器联合训练；推理支持默认 `Joint` 模式与 `--decoupled` 省显存消融模式（仅保留最深 1/3 层适配器与 LoRA）。
   - **低质合成数据防遗忘**：纯 OpenCV 程序化渲染 200 条合成视频（中性 caption，模糊与散景完全由 `c` 驱动），验证论文“Less is More”的数据效率与抗灾难性遗忘特性。

2. **真实视频物理光学后处理（Route A：`camera_effects.py` / `process_video.py`）**
   - **光圈散景**：使用 `Depth-Anything-V2-Small` 逐帧估计深度 → 多帧联合 **Otsu 阈值**分离“近处主体 / 远处背景” → **单向离焦 + 主体软掩码**，量化为 12 档执行仅由背景像素参与的**圆盘卷积（Disk Bokeh）**，杜绝前景边缘颜色渗漏。
   - **快门拖影**：使用 **DIS 双向光流**估计帧间运动，在曝光窗口内沿运动矢量执行 `N = 1 + round((c+1)/2 × 8)` 次多时刻插值采样并做时间平均。

---

## 2. Quantitative Results

清晰度指标采用帧均值 **Laplacian 方差**（数值越高代表画面越锐利）。

### 2.1 生成式微调结果（Wan2.1-T2V-1.3B，RTX 4070 12GB，50 epochs）

| 控制项 | Epoch 0 `train_loss` | Epoch 49 `train_loss` | Epoch 49 `eval_loss` | 降幅 |
| :--- | :---: | :---: | :---: | :---: |
| **Shutter** | 0.0292 | **0.0064** | 0.0107 | **-78%** |
| **Aperture** | 0.0830 | **0.0506** | 0.0488 | **-39%** |

同一文本 prompt 与固定随机种子（`seed=42`，`256×256`，25 帧）下五档生成清晰度：

| 控制项 | `c=-1.0` | `c=-0.5` | `c=0.0` | `c=+0.5` | `c=+1.0` | 评估结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Shutter** | 7.3 | 3.5 | 2.0 | 1.9 | 1.3 | 严格单调下降，运动模糊连续可控 |
| **Aperture** | 1204.1 | 29.6 | 21.4 | 19.2 | 20.7 | 方向正确，`c ≥ 0` 呈饱和二元趋势（见下方归因） |

> **误差定位与归因**：对合成训练数据的真值基线做同样测量（`c=-1: 1506.2 / c=0: 125.4 / c=+1: 66.2`）发现，背景圆点在高斯 `σ ≥ 3.5` 后清晰度即已饱和，属于合成渲染器参数区间设计局限而非模型未收敛；后续可通过增大散景圆斑与收窄 `σ` 映射区间改善连续性。

### 2.2 真实视频后处理结果（1280×720，30fps，172 帧实测）

| `c` | 光圈前景清晰度（锁定主体） | 光圈背景清晰度（单调虚化） | 快门整帧清晰度 | 快门中心清晰度 |
| :---: | :---: | :---: | :---: | :---: |
| `-1.0` *(原帧基线)* | 150.7 | **8.7** | **63.6** | **187.6** |
| `-0.5` | 150.9 | **7.0** | **33.3** | **78.8** |
| `0.0` | 151.5 | **5.5** | **24.8** | **54.1** |
| `+0.5` | 152.5 | **4.3** | **20.0** | **40.6** |
| `+1.0` | 153.7 | **3.7** | **17.0** | **32.6** |

> **工程排坑复盘**：初版光圈算法以中心区域中位深度作为焦平面并采用双向 `|d - focus|` 离焦，导致中位值落入主体与背景的双峰谷底，误将前景手办一并虚化。通过引入多帧联合 Otsu 分割阈值（`t=0.459`）、单向离焦及背景掩码归一化卷积后，五档前景清晰度稳定锁定在 `150.7–153.7`，背景清晰度单调下降 `8.7 → 3.7`，快门整帧清晰度平滑下降 **3.7×**。

更详尽的实验记录见 [`results/RESULTS.md`](results/RESULTS.md) 与 [`output_camera/EXTENSION_RESULTS.md`](output_camera/EXTENSION_RESULTS.md)。

---

## 3. Repository Structure

```text
LisM/
├── config.py                     # 全局路径、设备、FLOW_SHIFT=3.0 与控制语义常量
├── utils.py                      # UMT5 编码、VAE 编解码（含 latents_mean/std 归一化）、视频 IO
├── conditioning.py               # 核心模块：ConditionMLP + ConditionCrossAttn + 最深 1/3 层注入
├── make_data.py                  # OpenCV 合成样本生成 + VAE latent / T5 embedding 离线预缓存
├── train.py                      # LoRA + 条件适配器联合 Flow-Matching 训练脚本
├── infer.py                      # 分阶段显存卸载条件推理（支持 Joint / --decoupled）
├── camera_effects.py             # Route A 核心算子：Depth-Anything-V2 Otsu 圆盘散景 + DIS 光流快门
├── process_video.py              # 真实视频批量 5 档处理入口（支持 LISM_VIDEO 环境变量）
├── combine_frames.py             # 后处理 2×5 对比拼图脚本
├── combine_generative.py         # 生成式 2×5 对比拼图脚本
├── compare_videos.py             # 视频批量 Laplacian 清晰度评估
├── extract_frames.py             # 单帧并排对比抽帧脚本
├── save_results.py               # 训练日志解析与指标归档脚本
├── scripts/
│   ├── _check_env.py             # 关键依赖与 CUDA 环境自检
│   ├── _download_model_modelscope.py  # 从 ModelScope 断点续传下载 Wan2.1-T2V-1.3B
│   ├── smoke_test.py             # 零权重快速冒烟测试（验证条件模块前向与合成渲染器）
│   └── verify_model.py           # 逐组件校验 T5 / Transformer / VAE 权重完整性
├── assets/                       # README 展示用实测对比图与深度图
├── results/                      # 生成式实验报告与实测指标 JSON
├── output_camera/                # Route A 后处理实验报告
├── models/                       # 预训练权重占位说明（约 27GB，未随 Git 托管，需自行下载）
├── checkpoints/                  # 微调权重输出目录与说明（二进制权重未随 Git 托管，需按 5.3 节本地训练产出）
├── requirements.txt              # Python 依赖清单
└── LICENSE                       # MIT License
```

---

## 4. 12GB VRAM Engineering

在消费级 12GB 显存（RTX 4070）上跑通 1.3B 视频 DiT 训练与推理的关键工程措施：

- **离线特征预缓存**：`make_data.py` 提前完成 UMT5-XXL（22GB 级文本编码器）与 Wan VAE 的前向编码并做 `contiguous()` 存储，训练阶段彻底免除 T5 与 VAE 的显存占用。
- **训练期极致控显存**：`bfloat16` 混合精度 + Gradient Checkpointing + `micro-batch=1` + 梯度累积（`grad_accum=4`）+ 8-bit AdamW（缺失 `bitsandbytes` 时自动回退原生 AdamW）。
- **推理期分阶段手动 Offload**：T5 编码结束即刻释放回 CPU → Transformer 常驻 GPU 完成 30 步 UniPC 采样 → VAE 解码阶段再上卡，同时支持 `--decoupled` 模式进一步释放浅层 2/3 LoRA 开销。
- **后处理中间量复用**：真实视频的深度图与双向光流各仅计算一次，复用于 5 档光圈/快门参数渲染，显存占用与视频总时长解耦。

---

## 5. Quick Start

### 5.1 安装环境

```bash
conda create -n less_is_more python=3.11 -y
conda activate less_is_more

# 1. 先安装带 CUDA 的 PyTorch（以 CUDA 12.4 为例）
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 2. 安装项目依赖
pip install -r requirements.txt

# 3. 可选：8-bit 优化器以降低训练显存
pip install bitsandbytes

# 4. 环境自检与无权重冒烟测试（约 2 秒）
python scripts/_check_env.py
python scripts/smoke_test.py
```

### 5.2 下载与校验主干模型

```bash
# 从 ModelScope 下载 Wan2.1-T2V-1.3B-Diffusers（约 27GB，支持断点续传）
python scripts/_download_model_modelscope.py

# 逐组件验证 T5 / Transformer / VAE 加载与张量形状
python scripts/verify_model.py
```

### 5.3 生成式全流程（合成数据 → 微调 → 推理 → 评估）

> **权重说明**：本仓库仅托管代码、实验报告与对比展示图，不包含 `models/`（27GB 主干权重）及 `checkpoints/` 下的 `.safetensors` / `conditioning.pt` 微调权重。执行第 3 步条件推理前，请先完成第 1–2 步生成合成数据并微调产出权重；若仅想快速验证代码与真实视频效果，可直接运行 `python scripts/smoke_test.py` 或下方第 5.4 节 Route A 后处理管线。

```bash
# 1. 生成合成训练数据并预缓存 latent 与文本嵌入（各 200 条）
python make_data.py --control shutter  --n 200 --T 25 --size 256 --samples 6
python make_data.py --control aperture --n 200 --T 25 --size 256 --samples 6

# 2. 联合微调 LoRA + 条件适配器（50 epoch，RTX 4070 约 3~4 小时/项）
python train.py --control shutter  --epochs 50 --grad_accum 4
python train.py --control aperture --epochs 50 --grad_accum 4

# 3. 五档条件推理（同 prompt / 同 seed，仅变化标量 c）
python infer.py --control shutter --epoch 50 --condition -1.0 -0.5 0.0 0.5 1.0 \
  --prompt "a red circle moving left to right on a dark background" \
  --frames 25 --size 256x256 --steps 30 --guidance 5.0 --seed 42

python infer.py --control aperture --epoch 50 --condition -1.0 -0.5 0.0 0.5 1.0 \
  --prompt "a red circle hovering in the center above a dotted background" \
  --frames 25 --size 256x256 --steps 30 --guidance 5.0 --seed 42

# 4. 清晰度量化评估与 2×5 拼图
python compare_videos.py
python combine_generative.py
```

### 5.4 真实视频物理后处理（Route A）

无需训练模型与 27GB 主干权重，将待处理视频命名为 `VID1.mp4` 置于项目根目录，或通过环境变量 `LISM_VIDEO` 指定路径即可运行（首次运行自动拉取 ~100MB 的 `Depth-Anything-V2-Small`）：

```bash
# PowerShell 指定自定义视频路径示例
$env:LISM_VIDEO = "/path/to/your_video.mp4"

# 快速验证前 20 帧
python process_video.py 20

# 全量运行光圈 + 快门各 5 档并生成 2×5 总览图
python process_video.py
python combine_frames.py
```

---

## 6. FAQ

| 问题 | 解决方式 |
| :--- | :--- |
| `assert (frames - 1) % 4 == 0` | Wan VAE 时间维下采样 4 倍，帧数须满足 `4k + 1`（如 `17 / 25 / 33 / 49`）。 |
| 生成画面全黑或全灰 | 需保持 `utils.encode_video_latents` 中的 `latents_mean / latents_std` 归一化与 `FLOW_SHIFT=3.0` 一致。 |
| 显存不足（OOM） | 训练时增大 `--grad_accum` 或降低 `--size/--T`；推理时添加 `--decoupled` 丢弃浅层 2/3 LoRA。 |
| 拉取 Depth-Anything 超时 | `camera_effects.py` 已内置 `HF_ENDPOINT=https://hf-mirror.com`，必要时在终端显式导出该环境变量。 |

---

## Reference

- **Paper**: *Less is More: Data-Efficient Adaptation for Controllable Text-to-Video Generation*, CVPR 2026.
- **Backbone**: [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)
- **Depth Estimator**: [Depth-Anything-V2-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
