"""Pre-label your own plate photos with the trained model (active learning).

Labelling polygons from scratch is the slowest part of building a dataset.
This script lets the current model draw first; people only fix mistakes.

    python scripts/auto_label.py data/my_photos --out data/my_photos_prelabeled

Output (YOLO segmentation format, ready to upload to Roboflow / CVAT / Label Studio):
    <out>/images/*.jpg
    <out>/labels/*.txt
    <out>/data.yaml
    <out>/preview/*.jpg    # overlay for a quick visual check

After correcting the labels, merge them into data/healthy_plate (put your photos
in val/test too) and retrain with scripts/train.py.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from healthy_plate.groups import GROUPS  # noqa: E402
from healthy_plate.pipeline import render_overlay  # noqa: E402
from healthy_plate.preprocess import load_rgb, rgb_to_bgr  # noqa: E402
from healthy_plate.segment import FoodSegmenter  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def polygons(mask: np.ndarray, min_area: float) -> list[np.ndarray]:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if cv2.contourArea(c) >= min_area:
            a = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True).reshape(-1, 2)
            if len(a) >= 3:
                out.append(a)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default=None)
    ap.add_argument("--weights", default=str(ROOT / "models/healthy_plate_seg.pt"))
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out or f"{src}_prelabeled")
    for d in ("images", "labels", "preview"):
        (out / d).mkdir(parents=True, exist_ok=True)
    seg = FoodSegmenter(args.weights, conf=args.conf, device=args.device)

    n = 0
    for f in sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS):
        rgb = load_rgb(f, max_side=1280)
        h, w = rgb.shape[:2]
        lm, _ = seg.label_map(rgb)
        lines = []
        for g in GROUPS:
            for poly in polygons(lm == g.id, 0.0008 * h * w):
                xy = (poly / np.array([w, h])).clip(0, 1).reshape(-1)
                lines.append(f"{g.id} " + " ".join(f"{v:.5f}" for v in xy))
        cv2.imwrite(str(out / "images" / f"{f.stem}.jpg"), rgb_to_bgr(rgb), [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "labels" / f"{f.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        cv2.imwrite(str(out / "preview" / f"{f.stem}.jpg"), rgb_to_bgr(render_overlay(rgb, lm, None)))
        n += 1
        print(f"{f.name}: {len(lines)} polygons")
    (out / "data.yaml").write_text("path: .\ntrain: images\nval: images\nnames:\n" +
                                   "".join(f"  {g.id}: {g.key}\n" for g in GROUPS))
    shutil.copy2(ROOT / "docs/labeling_guideline.md", out / "LABELING_GUIDELINE.md")
    print(f"pre-labelled {n} photos -> {out}")


if __name__ == "__main__":
    main()
