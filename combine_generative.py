# -*- coding: utf-8 -*-
"""把生成式 output/{shutter,aperture}/epoch_50/ 的 5 档（c=-1,-0.5,0,+0.5,+1）拼成 2×5 总览图。"""
import os
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output")
FRAME_IDX = 12          # 25 帧视频的中间帧
C_VALUES = [-1.0, -0.5, 0.0, 0.5, 1.0]
SCALE = 2               # 256x256 放大 2 倍便于观察


def grab(vid, idx):
    cap = cv2.VideoCapture(vid)
    f = None
    for _ in range(idx + 1):
        ok, f = cap.read()
    cap.release()
    return f


def label_frame(img, text):
    h, w = img.shape[:2]
    strip = 42
    canvas = np.full((h + strip, w, 3), 255, np.uint8)
    canvas[strip:] = img
    cv2.putText(canvas, text, (12, strip - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2, cv2.LINE_AA)
    return canvas


def build_row(kind):
    row = []
    for c in C_VALUES:
        p = os.path.join(OUT, kind, "epoch_50", f"c{c:+.2f}_seed42.mp4")
        f = grab(p, FRAME_IDX)
        if f is None:
            print(f"  缺少 {p}，跳过", flush=True)
            continue
        f = cv2.resize(f, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        row.append(label_frame(f, f"{kind}  c={c:+.1f}"))
    return cv2.hconcat(row)


sh = build_row("shutter")
ap = build_row("aperture")
canvas = cv2.vconcat([sh, ap])

out_dir = os.path.join(OUT, "frames")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "generative_comparison_5x2.png")
cv2.imwrite(out_path, canvas)
print(f"已保存 {out_path}  ({canvas.shape[1]}x{canvas.shape[0]})", flush=True)
