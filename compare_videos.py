# -*- coding: utf-8 -*-
"""对比生成视频的控制效果：用 Laplacian 方差量化清晰度/模糊。"""
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"


def sharpness(path):
    cap = cv2.VideoCapture(str(path))
    vals = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        vals.append(cv2.Laplacian(gray, cv2.CV_64F).var())
    cap.release()
    return np.mean(vals), np.std(vals), len(vals)


def main():
    print(f"{'video':<42} {'mean_sharpness':>15} {'std':>9} {'frames':>7}")
    print("-" * 76)
    for control in ["shutter", "aperture"]:
        for c in [-1.0, 0.0, 1.0]:
            p = OUT / control / "epoch_50" / f"c{c:+.2f}_seed42.mp4"
            m, s, n = sharpness(p)
            print(f"{str(p.relative_to(ROOT)):<42} {m:>15.2f} {s:>9.2f} {n:>7}")


if __name__ == "__main__":
    main()
