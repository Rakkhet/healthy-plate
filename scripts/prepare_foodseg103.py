"""Convert FoodSeg103 (Hugging Face parquet) into a Healthy Plate YOLO-seg dataset.

For every image:
  1. map the 103 ingredient ids to 5 food groups (see src/healthy_plate/groups.py)
  2. save a group semantic mask PNG (pixel value = group id, 255 = not food) for
     ground-truth area-share evaluation
  3. convert each connected region of each group into a YOLO polygon line

Splits: FoodSeg103 train -> train; FoodSeg103 validation -> val (first N, seeded
shuffle) + test (rest). Images whose food is mostly desserts/drinks are dropped
because they are not meals.

Usage:
    python scripts/prepare_foodseg103.py --src data/raw/foodseg103/data --out data/healthy_plate
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from healthy_plate.groups import CORE_KEYS, GROUP_BY_KEY, GROUPS, foodseg_lookup_table  # noqa: E402

CORE_IDS = [GROUP_BY_KEY[k].id for k in CORE_KEYS]


def mask_to_polygons(mask: np.ndarray, min_area: float, eps_frac: float) -> list[np.ndarray]:
    """Outer contours of a binary mask as simplified polygons (N,2) in pixels."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        approx = cv2.approxPolyDP(c, eps_frac * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(approx) >= 3:
            polys.append(approx)
    return polys


def resize_pair(img: Image.Image, lbl: Image.Image, max_side: int):
    w, h = img.size
    s = max_side / max(w, h)
    if s >= 1:
        return img, lbl
    size = (round(w * s), round(h * s))
    return img.resize(size, Image.BILINEAR), lbl.resize(size, Image.NEAREST)


def process(row, lut, out: Path, split: str, args, stats: Counter) -> bool:
    img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
    lbl = Image.open(io.BytesIO(row["label"]["bytes"])).convert("L")
    if img.size != lbl.size:
        lbl = lbl.resize(img.size, Image.NEAREST)
    img, lbl = resize_pair(img, lbl, args.max_side)
    group = lut[np.asarray(lbl)]  # (H,W) uint8 group id / 255
    h, w = group.shape
    food = group != 255
    food_px = int(food.sum())
    if food_px < args.min_food_frac * h * w:
        stats["drop_little_food"] += 1
        return False
    core_px = int(np.isin(group, CORE_IDS).sum())
    if core_px < args.min_core_frac * food_px:
        stats["drop_not_a_meal"] += 1
        return False

    lines = []
    min_area = args.min_region_frac * h * w
    for g in GROUPS:
        for poly in mask_to_polygons(group == g.id, min_area, args.eps):
            xy = (poly / np.array([w, h])).clip(0, 1).reshape(-1)
            lines.append(f"{g.id} " + " ".join(f"{v:.5f}" for v in xy))
            stats[f"poly_{g.key}"] += 1
    if not lines:
        stats["drop_no_polygon"] += 1
        return False

    stem = f"fs{int(row['id']):05d}"
    img.save(out / "images" / split / f"{stem}.jpg", quality=92)
    (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    Image.fromarray(group).save(out / "masks" / split / f"{stem}.png")
    stats[f"kept_{split}"] += 1
    return True


def iter_rows(files):
    for f in files:
        pf = pq.ParquetFile(f)
        for i in range(pf.num_row_groups):
            for row in pf.read_row_group(i, columns=["image", "label", "id"]).to_pylist():
                yield row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/foodseg103/data")
    ap.add_argument("--out", default="data/healthy_plate")
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--val-count", type=int, default=500)
    ap.add_argument("--min-food-frac", type=float, default=0.05)
    ap.add_argument("--min-core-frac", type=float, default=0.30)
    ap.add_argument("--min-region-frac", type=float, default=0.0008)
    ap.add_argument("--eps", type=float, default=0.004, help="polygon simplification, fraction of perimeter")
    ap.add_argument("--seed", type=int, default=447)
    args = ap.parse_args()

    out = (ROOT / args.out).resolve()
    for sub in ("images", "labels", "masks"):
        for split in ("train", "val", "test"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)

    src = (ROOT / args.src).resolve()
    train_files = sorted(glob.glob(str(src / "train-*.parquet")))
    val_files = sorted(glob.glob(str(src / "validation-*.parquet")))
    if not train_files or not val_files:
        sys.exit(f"parquet files not found in {src}")

    lut = foodseg_lookup_table()
    stats: Counter = Counter()

    for row in iter_rows(train_files):
        process(row, lut, out, "train", args, stats)

    # deterministic val/test split of the FoodSeg103 validation set
    val_ids = [r["id"] for f in val_files for r in pq.read_table(f, columns=["id"]).to_pylist()]
    rng = random.Random(args.seed)
    rng.shuffle(val_ids)
    val_set = set(val_ids[: args.val_count])
    for row in iter_rows(val_files):
        process(row, lut, out, "val" if row["id"] in val_set else "test", args, stats)

    names = {g.id: g.key for g in GROUPS}
    yaml = (
        f"# Healthy Plate dataset (FoodSeg103 remapped to food groups)\n"
        f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in names.items())
    )
    (out / "data.yaml").write_text(yaml)
    (out / "stats.json").write_text(json.dumps(dict(sorted(stats.items())), indent=2))
    print(json.dumps(dict(sorted(stats.items())), indent=2))


if __name__ == "__main__":
    main()
