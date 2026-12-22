"""生成合成训练数据（快门/光圈）并缓存 VAE latent + T5 文本嵌入。

控制语义（标量 c ∈ [-1, 1]）：
  shutter : -1 = 高速快门（清晰/定格）， +1 = 慢快门（运动模糊/拖影）
  aperture: -1 = 小光圈（大景深/全清晰），+1 = 大光圈（浅景深/背景散景）

caption 保持中性（不描述"模糊/清晰"），把模糊量/散景量完全交给条件标量 c 表达。
"""
import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from config import DATA_DIR
import utils

SHAPES = ["circle", "square", "triangle"]
COLORS = {
    "red": (220, 60, 60),
    "blue": (60, 90, 230),
    "green": (60, 200, 90),
    "yellow": (230, 210, 60),
    "cyan": (60, 210, 210),
    "white": (235, 235, 235),
    "orange": (235, 150, 50),
    "pink": (235, 100, 180),
}


def draw_shape(img, shape, color, cx, cy, radius):
    cx, cy, radius = int(cx), int(cy), int(radius)
    if shape == "circle":
        cv2.circle(img, (cx, cy), radius, color, -1, cv2.LINE_AA)
    elif shape == "square":
        s = int(radius * 1.6)
        cv2.rectangle(img, (cx - s // 2, cy - s // 2), (cx + s // 2, cy + s // 2), color, -1, cv2.LINE_AA)
    else:  # triangle
        pts = np.array(
            [[cx, cy - radius], [cx - radius, cy + radius], [cx + radius, cy + radius]], np.int32
        )
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
    return img


def gen_shutter_sample(c, T, H, W, rng):
    """c∈[-1,1]; +1=慢快门(拖影), -1=清晰。返回 (T,H,W,3) uint8 + caption。"""
    shape = rng.choice(SHAPES)
    color_name = rng.choice(list(COLORS))
    color = COLORS[color_name]
    radius = rng.uniform(min(H, W) * 0.05, min(H, W) * 0.12)
    margin = int(radius * 1.5)

    horizontal = rng.random() < 0.5
    if horizontal:
        left_to_right = rng.random() < 0.5
        x0, x1 = (margin, W - margin) if left_to_right else (W - margin, margin)
        direction = "left to right" if left_to_right else "right to left"
        y0 = y1 = rng.uniform(margin, H - margin)
    else:
        top_to_bottom = rng.random() < 0.5
        y0, y1 = (margin, H - margin) if top_to_bottom else (H - margin, margin)
        direction = "top to bottom" if top_to_bottom else "bottom to top"
        x0 = x1 = rng.uniform(margin, W - margin)

    # 慢快门 = 时间积分：N 个子帧跨 N-1 个帧间隔平均；N=1 即清晰。
    N = int(round(1 + (c + 1.0) / 2.0 * 8))
    frames = np.zeros((T, H, W, 3), np.float32)
    for t in range(T):
        acc = np.zeros((H, W, 3), np.float32)
        for k in range(N):
            tt = t + (k - (N - 1) / 2.0)
            tt = min(max(tt, 0.0), T - 1.0)
            cx = x0 + (x1 - x0) * (tt / (T - 1))
            cy = y0 + (y1 - y0) * (tt / (T - 1))
            draw_shape(acc, shape, color, cx, cy, radius)
        frames[t] = acc / N

    caption = f"A {color_name} {shape} moving {direction} on a dark background."
    return np.clip(frames, 0, 255).astype(np.uint8), caption


def make_dot_background(H, W, rng):
    """深色背景 + 随机亮点（散景源）。"""
    bg = np.full((H, W, 3), 15, np.uint8)
    for _ in range(rng.randint(60, 120)):
        x, y = rng.randint(0, W - 1), rng.randint(0, H - 1)
        r = rng.randint(1, 5)
        c = tuple(rng.randint(120, 255) for _ in range(3))
        cv2.circle(bg, (x, y), r, c, -1, cv2.LINE_AA)
    return bg


def gen_aperture_sample(c, T, H, W, rng):
    """c∈[-1,1]; +1=大光圈(浅景深/散景), -1=小光圈(全清晰)。返回 (T,H,W,3) uint8 + caption。"""
    shape = rng.choice(SHAPES)
    color_name = rng.choice(list(COLORS))
    color = COLORS[color_name]
    radius = rng.uniform(min(H, W) * 0.10, min(H, W) * 0.16)

    bg = make_dot_background(H, W, rng)
    sigma = (c + 1.0) / 2.0 * 14.0  # c=-1 -> 0(清晰), c=+1 -> 14(强散景)
    bg_blur = cv2.GaussianBlur(bg, (0, 0), sigma) if sigma > 0.3 else bg

    amp = rng.uniform(0.02, 0.08) * W
    cx0, cy0 = W / 2.0, H / 2.0
    frames = np.zeros((T, H, W, 3), np.uint8)
    for t in range(T):
        phase = 2.0 * math.pi * t / max(T - 1, 1) * 2.0
        cx = cx0 + amp * math.sin(phase)
        cy = cy0 + amp * 0.5 * math.cos(phase)
        frame = bg_blur.copy()
        draw_shape(frame, shape, color, cx, cy, radius)
        frames[t] = frame

    caption = f"A {color_name} {shape} hovering in the center above a dotted background."
    return frames, caption


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True, choices=["shutter", "aperture"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--T", type=int, default=25, help="帧数；(T-1) 需被 4 整除")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--samples", type=int, default=6, help="导出多少条样本 mp4 供目测")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    assert (args.T - 1) % 4 == 0, "帧数 T 需满足 (T-1) % 4 == 0"
    rng = random.Random(args.seed)
    gen = gen_shutter_sample if args.control == "shutter" else gen_aperture_sample

    sample_dir = DATA_DIR / args.control / "samples"
    latent_dir = DATA_DIR / args.control / "latents"
    latent_dir.mkdir(parents=True, exist_ok=True)

    # 1) 生成所有 clip（帧暂存内存），收集 caption 与 c
    print(f"[1/3] 生成 {args.n} 条 {args.control} 合成视频 ...", flush=True)
    clips = []  # (frames_uint8, caption, c)
    for i in range(args.n):
        c = rng.uniform(-1.0, 1.0)
        frames, caption = gen(c, args.T, args.size, args.size, rng)
        clips.append((frames, caption, float(c)))
        if i < args.samples:
            utils.save_video(frames, sample_dir / f"{i:04d}_c{c:+.2f}.mp4")

    # 2) 文本编码（T5 单独占显存，bf16）
    print("[2/3] 编码文本 (T5) ...", flush=True)
    tokenizer, t5 = utils.load_text_encoder()
    t5.to("cuda")
    captions = [cap for _, cap, _ in clips]
    embs = []
    bs = 8
    for b in range(0, len(captions), bs):
        e = utils.encode_text(tokenizer, t5, captions[b : b + bs], device="cuda").cpu()
        embs.append(e)
    text_embs = torch.cat(embs, dim=0)  # (n, 512, 4096)
    del t5, tokenizer
    torch.cuda.empty_cache()

    # 3) VAE 编码 latent 并落盘
    print("[3/3] 编码 latent (VAE) 并保存 ...", flush=True)
    vae = utils.load_vae().to("cuda")
    meta = []
    for i, (frames, caption, c) in enumerate(clips):
        vid = utils.frames_to_video_tensor(frames)
        lat = utils.encode_video_latents(vae, vid).cpu()
        torch.save(
            {
                "latent": lat.contiguous(),
                "text_emb": text_embs[i].contiguous(),  # 必须 contiguous：否则会存整个 (n,512,4096) 存储导致单文件 ~800MB
                "c": c,
                "caption": caption,
            },
            latent_dir / f"{i:05d}.pt",
        )
        meta.append({"idx": i, "c": c, "caption": caption})
        if (i + 1) % 50 == 0:
            print(f"  cached {i + 1}/{args.n}", flush=True)

    (DATA_DIR / args.control / "meta.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in meta), encoding="utf-8"
    )
    print(f"完成。latent 缓存目录: {latent_dir}  (n={args.n})", flush=True)


if __name__ == "__main__":
    main()
