# -*- coding: utf-8 -*-
"""从输出视频各抽 1 帧做并排对比（原图 / 大光圈 / 慢快门），文件名用 ASCII 避免编码问题。"""
import os
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output_camera")
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)

def grab(vid, frame_idx):
    cap = cv2.VideoCapture(os.path.join(OUT, vid))
    for i in range(frame_idx + 1):
        ok, f = cap.read()
    cap.release()
    return f

frame_idx = 90
items = [
    ("original.png", "shutter_c-1.mp4"),
    ("aperture_plus1.png", "aperture_c+1.mp4"),
    ("shutter_plus1.png", "shutter_c+1.mp4"),
]
imgs = []
for name, vid in items:
    f = grab(vid, frame_idx)
    p = os.path.join(OUT, "frames", name)
    ok = cv2.imwrite(p, f)
    print(f"{name} <- {vid}  saved={ok}  size={os.path.getsize(p) if ok else 0}", flush=True)
    imgs.append(f)

canvas = cv2.hconcat(imgs)
canvas = cv2.copyMakeBorder(canvas, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
op = os.path.join(OUT, "frames", "overview.png")
print("overview saved=", cv2.imwrite(op, canvas), " size=", os.path.getsize(op), flush=True)

# 清理之前带中文名/损坏名的帧图（保留拼图，别把 combine_frames.py 的成果删了）
KEEP = ("original.png", "aperture_plus1.png", "shutter_plus1.png",
        "overview.png", "comparison_5x2.png")
for f in os.listdir(os.path.join(OUT, "frames")):
    if f not in KEEP:
        os.remove(os.path.join(OUT, "frames", f))
print("done", flush=True)
