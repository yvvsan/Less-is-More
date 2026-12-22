# -*- coding: utf-8 -*-
"""Route A 后处理：把 VID1.mp4 分别应用光圈(景深散景)与快门(运动模糊)，生成 c=-1/0/+1 对比视频。"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_effects import (estimate_depth, estimate_focus_depth, subject_mask,
                            defocus_frame, _compute_flows, _sample_at)

_ROOT = os.path.dirname(os.path.abspath(__file__))
# 换视频：改下面一行，或在终端里设环境变量 LISM_VIDEO 指向自己的视频
VIDEO_PATH = os.environ.get("LISM_VIDEO", os.path.join(_ROOT, "VID1.mp4"))
OUT_DIR = os.path.join(_ROOT, "output_camera")

C_VALUES = (-1.0, -0.5, 0.0, 0.5, 1.0)


def ctag(c):
    """-1.0 -> 'c-1', -0.5 -> 'c-0.5', 0.0 -> 'c+0', 0.5 -> 'c+0.5', 1.0 -> 'c+1'。"""
    return "c" + f"{c:+.1f}".rstrip("0").rstrip(".")


def load_video(path, max_frames=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    return frames, fps


def write_video(path, frames, fps):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    print(f"  已保存 {path}  ({len(frames)} 帧, {w}x{h})", flush=True)


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def masked_sharpness(gray, mask):
    """mask 内像素的清晰度（均方 Laplacian）。"""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    vals = (lap ** 2)[mask]
    return float(vals.mean()) if vals.size else 0.0


def frame_metrics(bgr):
    """返回 (整帧清晰度, 中心(前景)清晰度, 背景清晰度)。背景取四角。"""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    cy, cx = h // 2, w // 2
    center = g[int(cy - h * 0.18):int(cy + h * 0.18), int(cx - w * 0.18):int(cx + w * 0.18)]
    corners = [g[:h // 6, :w // 6], g[:h // 6, -w // 6:],
               g[-h // 6:, :w // 6], g[-h // 6:, -w // 6:]]
    bg = float(np.mean([sharpness(x) for x in corners]))
    return (sharpness(g), sharpness(center), bg)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="?", type=int, default=None, help="只处理前 N 帧（调试用）")
    ap.add_argument("--only", choices=["aperture", "shutter"], default=None,
                    help="只跑其中一路（另一路的指标从已有 metrics.json 合并）")
    args = ap.parse_args()
    max_frames, only = args.frames, args.only

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"读取视频: {VIDEO_PATH}", flush=True)
    frames, fps = load_video(VIDEO_PATH, max_frames)
    n = len(frames)
    print(f"共 {n} 帧, fps={fps:.2f}", flush=True)
    h, w = frames[0].shape[:2]

    results = {}
    metrics_path = os.path.join(OUT_DIR, "metrics.json")
    if only and os.path.exists(metrics_path):
        import json
        with open(metrics_path, encoding="utf-8") as fp:
            results.update(json.load(fp))
        print(f"已载入旧指标 {len(results)} 项，本次只更新 {only}", flush=True)

    depths = None
    if only != "shutter":
        # ---------- 预计算深度（光圈用） ----------
        print("\n== 预计算深度 ==", flush=True)
        t0 = time.time()
        depths = []
        for i, f in enumerate(frames):
            depths.append(estimate_depth(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            if (i + 1) % 40 == 0:
                print(f"  深度 {i + 1}/{n}", flush=True)
        focus_depth = estimate_focus_depth(depths)
        print(f"  深度完成 {time.time() - t0:.1f}s，主体/背景分界深度 t={focus_depth:.3f}", flush=True)

    if only != "aperture":
        # ---------- 预计算光流（快门用） ----------
        print("\n== 预计算光流 ==", flush=True)
        t0 = time.time()
        fwd, bwd = _compute_flows(frames)
        print(f"  光流完成 {time.time() - t0:.1f}s", flush=True)

    # ---------- 光圈 ----------
    if only != "shutter":
        print("\n== 光圈(景深) ==", flush=True)
        subj_masks = [subject_mask(d, focus_depth) for d in depths]
        for c in C_VALUES:
            aperture = (c + 1.0) / 2.0
            if aperture < 1e-3:
                out_frames = [f.copy() for f in frames]
            else:
                out_frames = []
                for i, (f, d) in enumerate(zip(frames, depths)):
                    out_frames.append(defocus_frame(f, d, focus_depth, aperture,
                                                    subject=subj_masks[i]))
                    if (i + 1) % 40 == 0:
                        print(f"  [aperture {ctag(c)}] {i + 1}/{n}", flush=True)
            path = os.path.join(OUT_DIR, f"aperture_{ctag(c)}.mp4")
            write_video(path, out_frames, fps)
            # 指标：前景=主体掩码内，背景=纯背景区
            mid_idx = range(n // 3, 2 * n // 3)
            fg, bg = [], []
            for i in mid_idx:
                g = cv2.cvtColor(out_frames[i], cv2.COLOR_BGR2GRAY)
                sm = subj_masks[i]
                fg.append(masked_sharpness(g, sm > 0.5))
                bg.append(masked_sharpness(g, sm < 0.05))
            results[f"aperture_{ctag(c)}"] = {
                "foreground": float(np.mean(fg)), "background": float(np.mean(bg)),
            }
            print(f"    {ctag(c)}: 前景(主体)={np.mean(fg):.1f} 背景={np.mean(bg):.1f}", flush=True)

    # ---------- 快门 ----------
    if only != "aperture":
        print("\n== 快门(运动模糊) ==", flush=True)
        for c in C_VALUES:
            N = 1 + int(round((c + 1.0) / 2.0 * 8))
            if N <= 1:
                out_frames = [f.copy() for f in frames]
            else:
                half = (N - 1) / 2.0
                K = N * 2
                out_frames = []
                for t in range(n):
                    samples = []
                    for k in range(K):
                        p = (t - half) + k * (N / K)
                        samples.append(_sample_at(frames, fwd, bwd, p))
                    out_frames.append(np.mean(samples, axis=0).astype(np.uint8))
                    if (t + 1) % 40 == 0:
                        print(f"  [shutter {ctag(c)} N={N}] {t + 1}/{n}", flush=True)
            path = os.path.join(OUT_DIR, f"shutter_{ctag(c)}.mp4")
            write_video(path, out_frames, fps)
            mid = out_frames[n // 3: 2 * n // 3]
            m = np.mean([frame_metrics(f) for f in mid], axis=0)
            results[f"shutter_{ctag(c)}"] = {"whole": m[0], "center": m[1], "background": m[2]}
            print(f"    {ctag(c)}: 整帧={m[0]:.1f} 中心(前景)={m[1]:.1f} 背景={m[2]:.1f}", flush=True)

    # ---------- 汇总 ----------
    import json
    with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2, ensure_ascii=False)
    print("\n===== 汇总 =====", flush=True)
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)
    print(f"\n输出目录: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
