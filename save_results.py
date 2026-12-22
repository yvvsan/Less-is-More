# -*- coding: utf-8 -*-
"""归档本次实验结果：loss 历史 CSV + 清晰度对比 JSON。"""
import os
import re
import csv
import json
import cv2
import random
import numpy as np
from pathlib import Path

import make_data as md

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
LOG = Path(os.environ.get("LISM_TRAIN_LOG", str(ROOT / "logs" / "train.log")))

# ---- 1. 解析训练 loss ----
EP = re.compile(r"\[epoch (\d+)\] train_loss ([\d.]+) eval_loss ([\d.]+)")
lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines() if LOG.exists() else []
shutter_rows, aperture_rows = [], []
cur = None
for ln in lines:
    if "[3/4] 训练 shutter" in ln:
        cur = "shutter"
    elif "[4/4] 训练 aperture" in ln:
        cur = "aperture"
    m = EP.search(ln)
    if m and cur:
        row = {"epoch": int(m.group(1)), "train_loss": float(m.group(2)),
               "eval_loss": float(m.group(3))}
        (shutter_rows if cur == "shutter" else aperture_rows).append(row)

with open(RESULTS / "loss_history.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["control", "epoch", "train_loss", "eval_loss"])
    for r in shutter_rows:
        w.writerow(["shutter", r["epoch"], r["train_loss"], r["eval_loss"]])
    for r in aperture_rows:
        w.writerow(["aperture", r["epoch"], r["train_loss"], r["eval_loss"]])


def sharpness(path):
    cap = cv2.VideoCapture(str(path))
    vals = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        vals.append(cv2.Laplacian(g, cv2.CV_64F).var())
    cap.release()
    return round(float(np.mean(vals)), 2)


OUT = ROOT / "output"
metrics = {
    "sharpness_generated": {},
    "sharpness_ground_truth_aperture": {},
}
for control in ["shutter", "aperture"]:
    for c in [-1.0, 0.0, 1.0]:
        p = OUT / control / "epoch_50" / f"c{c:+.2f}_seed42.mp4"
        metrics["sharpness_generated"][f"{control}_c{c:+.2f}"] = sharpness(p)

# 合成 aperture 数据基线
rng = random.Random(0)
for c in [-1.0, -0.5, 0.0, 0.5, 1.0]:
    frames, _ = md.gen_aperture_sample(c, 25, 256, 256, rng)
    vals = []
    for f in frames[::3]:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        vals.append(cv2.Laplacian(g, cv2.CV_64F).var())
    metrics["sharpness_ground_truth_aperture"][f"c{c:+.2f}"] = round(float(np.mean(vals)), 1)

metrics["final_loss"] = {
    "shutter": {"train": shutter_rows[-1]["train_loss"] if shutter_rows else None,
                "eval": shutter_rows[-1]["eval_loss"] if shutter_rows else None},
    "aperture": {"train": aperture_rows[-1]["train_loss"] if aperture_rows else None,
                 "eval": aperture_rows[-1]["eval_loss"] if aperture_rows else None},
}

with open(RESULTS / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

print(f"shutter 样本数: {len(shutter_rows)}  aperture 样本数: {len(aperture_rows)}")
print("metrics.json =", json.dumps(metrics, ensure_ascii=False, indent=2))
