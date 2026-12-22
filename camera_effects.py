# -*- coding: utf-8 -*-
"""可控相机参数后处理：光圈（景深散景）+ 快门（运动模糊）。

条件标量 c ∈ [-1, +1] 与论文一致：
  光圈 aperture:  c=-1 小光圈(全清晰/大景深)  →  c=+1 大光圈(浅景深/背景散景)
  快门 shutter:   c=-1 高速快门(清晰定格)     →  c=+1 慢快门(运动模糊/拖影)
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import cv2
import numpy as np
import torch

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

_depth_processor = None
_depth_model = None


def _get_depth_model():
    global _depth_processor, _depth_model
    if _depth_model is None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        _depth_processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
        _depth_model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID).to("cuda").eval()
    return _depth_processor, _depth_model


@torch.no_grad()
def estimate_depth(rgb):
    """rgb: (H,W,3) uint8 -> d01: (H,W) float32 in [0,1]，值越大越近。"""
    processor, model = _get_depth_model()
    h, w = rgb.shape[:2]
    inputs = processor(images=rgb, return_tensors="pt").to("cuda")
    pred = model(**inputs).predicted_depth  # (1, H/14, W/14)
    depth = torch.nn.functional.interpolate(
        pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
    ).squeeze().cpu().numpy().astype(np.float32)
    lo, hi = np.percentile(depth, 1), np.percentile(depth, 99)
    return np.clip((depth - lo) / (hi - lo + 1e-6), 0.0, 1.0)


# ---------------- 光圈：景深散景 ----------------

def _disk_kernel(radius):
    r = max(1, int(round(radius)))
    size = 2 * r + 1
    y, x = np.ogrid[:size, :size]
    k = ((x - r) ** 2 + (y - r) ** 2 <= r ** 2).astype(np.float32)
    return k / k.sum()


_KERNEL_CACHE = {}


def _get_kernel(radius):
    key = int(round(radius))
    if key not in _KERNEL_CACHE:
        _KERNEL_CACHE[key] = _disk_kernel(key)
    return _KERNEL_CACHE[key]


def estimate_focus_depth(depths, sample=9):
    """估计"主体 / 背景"的深度分界（Otsu），返回阈值 t：d > t 视为主体，d < t 视为背景。

    深度值越大越近，场景是"近处手办 + 远处屏幕/墙"的双峰分布，Otsu 恰好落在两峰之间。
    用多帧联合估计，避免逐帧抖动。
    """
    n = len(depths)
    idx = np.unique(np.linspace(0, n - 1, min(sample, n)).astype(int))
    vals = np.concatenate([np.clip(depths[i] * 255, 0, 255).astype(np.uint8).ravel() for i in idx])
    thr, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.clip(thr / 255.0, 0.10, 0.85))


def subject_mask(d01, focus_depth, close=7, feather=2.0):
    """主体软掩码（1=主体，保持清晰；0=背景，可虚化）。"""
    m = (d01 > focus_depth).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), feather)


def defocus_frame(bgr, d01, focus_depth, aperture, max_radius=22, levels=12,
                  spread=None, subject=None):
    """单向景深散景：只虚化焦平面**之后**的背景，主体保持清晰。

    focus_depth 这里是"主体/背景分界阈值"（越大越近）：
      模糊强度 a = aperture * clip((focus_depth - d01) / spread, 0, 1) * (1 - subject)
    即 d01 比阈值更近（主体侧）时 a=0；越往远处 a 越大，直至饱和。
    背景模糊采用"主体加权"的圆盘卷积，避免主体颜色渗入背景。
    """
    if aperture < 1e-3:
        return bgr.copy()
    if spread is None:
        spread = 0.35
    if subject is None:
        subject = subject_mask(d01, focus_depth)

    imgf = bgr.astype(np.float32)
    behind = np.clip((focus_depth - d01) / spread, 0.0, 1.0)
    amt = aperture * behind * (1.0 - subject)             # (H,W) 0~1
    idx = np.clip(np.round(amt * (levels - 1)), 0, levels - 1).astype(np.int32)

    w = (1.0 - subject).astype(np.float32)                # 只让背景像素参与模糊
    wimg = imgf * w[..., None]
    out = imgf.copy()
    for lvl in range(1, levels):
        sel = (idx == lvl)
        if not sel.any():
            continue
        k = _get_kernel(max_radius * lvl / (levels - 1))
        num = cv2.filter2D(wimg, -1, k, borderType=cv2.BORDER_REFLECT)
        den = cv2.filter2D(w, -1, k, borderType=cv2.BORDER_REFLECT)
        blurred = np.where(den[..., None] > 1e-2, num / np.maximum(den, 1e-2)[..., None], imgf)
        a3 = amt[..., None]
        out = np.where(sel[..., None], (1.0 - a3) * imgf + a3 * blurred, out)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_aperture(frames, c, max_radius=22):
    """frames: BGR uint8 列表；c∈[-1,1]。返回同长度列表。"""
    aperture = float((c + 1.0) / 2.0)  # 0(小光圈) ~ 1(大光圈)
    if aperture < 1e-3:
        return [f.copy() for f in frames]

    print(f"  深度估计 {len(frames)} 帧 ...", flush=True)
    depths = []
    for i, f in enumerate(frames):
        depths.append(estimate_depth(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        if (i + 1) % 30 == 0:
            print(f"    深度 {i + 1}/{len(frames)}", flush=True)

    t = estimate_focus_depth(depths)
    print(f"  主体/背景分界深度 t={t:.3f}，光圈强度={aperture:.2f}", flush=True)

    out = []
    for i, (f, d) in enumerate(zip(frames, depths)):
        out.append(defocus_frame(f, d, t, aperture, max_radius=max_radius))
        if (i + 1) % 30 == 0:
            print(f"  散景 {i + 1}/{len(frames)}", flush=True)
    return out


# ---------------- 快门：运动模糊 ----------------

def _compute_flows(frames):
    """相邻帧双向 DIS 光流。返回 flows_fwd[i](i->i+1), flows_bwd[i](i+1->i)。"""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    n = len(frames)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    fwd, bwd = [], []
    for i in range(n - 1):
        fwd.append(dis.calc(grays[i], grays[i + 1], None))
        bwd.append(dis.calc(grays[i + 1], grays[i], None))
        if (i + 1) % 30 == 0:
            print(f"  光流 {i + 1}/{n - 1}", flush=True)
    return fwd, bwd


def _warp(img, flow, scale):
    """按 flow*scale 位移对 img 做重采样。"""
    h, w = img.shape[:2]
    dx = scale * flow[..., 0]
    dy = scale * flow[..., 1]
    map_x = (np.arange(w, dtype=np.float32)[None, :] + dx)
    map_y = (np.arange(h, dtype=np.float32)[:, None] + dy)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)


def _sample_at(frames, fwd, bwd, p):
    """在时间位置 p（浮点帧号）采样一帧。"""
    n = len(frames)
    p = min(max(p, 0), n - 1.001)
    i = int(np.floor(p))
    alpha = p - i
    if alpha < 1e-3:
        return frames[i].astype(np.float32)
    f0 = frames[i].astype(np.float32)
    f1 = frames[min(i + 1, n - 1)].astype(np.float32)
    w0 = _warp(f0, fwd[i], alpha)
    w1 = _warp(f1, bwd[i], -(1 - alpha))
    return (1 - alpha) * w0 + alpha * w1


def apply_shutter(frames, c, samples_per_frame=2):
    """frames: BGR uint8 列表；c∈[-1,1]。返回同长度列表。

    慢快门 = 曝光窗口内多时刻采样平均。N = 1 + round((c+1)/2*8)，c=-1→1(无模糊)，c=+1→9。
    """
    N = 1 + int(round((c + 1.0) / 2.0 * 8))
    if N <= 1:
        return [f.copy() for f in frames]
    n = len(frames)
    print(f"  曝光窗口 N={N} 帧，计算光流 ...", flush=True)
    fwd, bwd = _compute_flows(frames)

    half = (N - 1) / 2.0
    K = N * samples_per_frame  # 每个输出帧采样 K 个时刻
    out = []
    for t in range(n):
        samples = []
        for k in range(K):
            p = (t - half) + k * (N / K)
            samples.append(_sample_at(frames, fwd, bwd, p))
        out.append(np.mean(samples, axis=0).astype(np.uint8))
        if (t + 1) % 30 == 0:
            print(f"  曝光 {t + 1}/{n}", flush=True)
    return out
