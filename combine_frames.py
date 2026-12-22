# -*- coding: utf-8 -*-
"""把光圈/快门各 5 档（c=-1,-0.5,0,+0.5,+1）的同一帧拼成 2×5 总览图。"""
import os
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output_camera")
FRAME_IDX = 90
C_TAGS = ["c-1", "c-0.5", "c+0", "c+0.5", "c+1"]
SCALE = 0.6  # 缩小到 60% 便于观察


def grab(vid, idx):
    cap = cv2.VideoCapture(os.path.join(OUT, vid))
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
    for tag in C_TAGS:
        f = grab(f"{kind}_{tag}.mp4", FRAME_IDX)
        f = cv2.resize(f, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        row.append(label_frame(f, f"{kind}  {tag}"))
    return cv2.hconcat(row)


ap = build_row("aperture")
sh = build_row("shutter")
canvas = cv2.vconcat([ap, sh])

out_dir = os.path.join(OUT, "frames")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "comparison_5x2.png")
cv2.imwrite(out_path, canvas)
print(f"已保存 {out_path}  ({canvas.shape[1]}x{canvas.shape[0]})", flush=True)
