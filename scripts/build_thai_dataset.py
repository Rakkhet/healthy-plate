"""Build the YOLO-seg dataset for fine-tuning on Thai food.

    data/healthy_plate_thai/
        images/{train,val}/  labels/{train,val}/  data.yaml
        images/test_thai, images/test_web (+labels) for final scoring
        masks/test_*/        group masks (for scripts/evaluate.py-style shares)

train = reviewed Thai TRAIN labels (x3 copies so they weigh as much as the replay)
        + REPLAY random FoodSeg103 train images (keeps the general skills)
val   = 25 Thai TRAIN groups held out from training (for early stopping only)
        + 150 FoodSeg val images
The Thai test splits are never in train or val.

    python scripts/build_thai_dataset.py
"""
from __future__ import annotations

import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/healthy_plate_thai"
LAB = ROOT / "data/thai_labels"
SPL = ROOT / "data/thai_splits"
FS = ROOT / "data/healthy_plate"
SEED = 447
REPLAY = 900
THAI_REPEAT = 3
THAI_VAL_GROUPS = 25


def labelled(split: str) -> list[tuple[Path, Path]]:
    imgs = {p.stem: p for p in (SPL / split / "images").iterdir()}
    out = []
    for lab in sorted((LAB / split / "final" / "labels").glob("*.txt")):
        out.append((imgs[lab.stem], lab))
    return out


def to_jpg(src: Path, dst: Path):
    if src.suffix.lower() in (".jpg", ".jpeg"):
        shutil.copy2(src, dst)
    else:
        cv2.imwrite(str(dst), cv2.imread(str(src)), [cv2.IMWRITE_JPEG_QUALITY, 95])


def mask_from_label(img: Path, lab: Path) -> np.ndarray:
    h, w = cv2.imread(str(img)).shape[:2]
    m = np.full((h, w), 255, np.uint8)
    lines = [l.split() for l in lab.read_text().splitlines() if l.strip()]
    polys = [(int(v[0]), (np.array(v[1:], float).reshape(-1, 2) * [w, h]).round().astype(np.int32)) for v in lines]
    for g, pts in sorted(polys, key=lambda x: -cv2.contourArea(x[1].astype(np.float32))):
        cv2.fillPoly(m, [pts], g)
    return m


def main():
    rng = random.Random(SEED)
    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("images", "labels", "masks"):
        for s in ("train", "val", "test_thai", "test_web"):
            (OUT / sub / s).mkdir(parents=True, exist_ok=True)

    # group-aware Thai val split (reuse groups from splits.csv)
    groups = {Path(r["image"]).stem: r["group"] for r in csv.DictReader(open(SPL / "splits.csv", encoding="utf-8"))}
    thai = labelled("train")
    by_g = defaultdict(list)
    for img, lab in thai:
        by_g[groups[img.stem]].append((img, lab))
    gs = sorted(g for g, v in by_g.items() if len(v) <= 2)
    rng.shuffle(gs)
    val_g = set(gs[:THAI_VAL_GROUPS])

    n = {"thai_train": 0, "thai_val": 0, "replay": 0, "fs_val": 0}
    for g, items in by_g.items():
        for img, lab in items:
            if g in val_g:
                to_jpg(img, OUT / "images/val" / f"th_{img.stem}.jpg")
                shutil.copy2(lab, OUT / "labels/val" / f"th_{img.stem}.txt")
                n["thai_val"] += 1
            else:
                for k in range(THAI_REPEAT):
                    to_jpg(img, OUT / "images/train" / f"th{k}_{img.stem}.jpg")
                    shutil.copy2(lab, OUT / "labels/train" / f"th{k}_{img.stem}.txt")
                n["thai_train"] += 1

    fs_train = sorted((FS / "images/train").glob("*.jpg"))
    for p in rng.sample(fs_train, REPLAY):
        shutil.copy2(p, OUT / "images/train" / p.name)
        shutil.copy2(FS / "labels/train" / f"{p.stem}.txt", OUT / "labels/train" / f"{p.stem}.txt")
        n["replay"] += 1
    fs_val = sorted((FS / "images/val").glob("*.jpg"))
    for p in rng.sample(fs_val, 150):
        shutil.copy2(p, OUT / "images/val" / p.name)
        shutil.copy2(FS / "labels/val" / f"{p.stem}.txt", OUT / "labels/val" / f"{p.stem}.txt")
        n["fs_val"] += 1

    for split in ("test_thai", "test_web"):
        k = 0
        for img, lab in labelled(split):
            dst = OUT / "images" / split / f"{img.stem}.jpg"
            to_jpg(img, dst)
            shutil.copy2(lab, OUT / "labels" / split / f"{img.stem}.txt")
            cv2.imwrite(str(OUT / "masks" / split / f"{img.stem}.png"), mask_from_label(dst, lab))
            k += 1
        n[split] = k

    names = "".join(f"  {i}: {k}\n" for i, k in enumerate(["vegetable", "carb", "protein", "fruit", "other"]))
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\n"
                                   f"test: images/test_thai\nnames:\n{names}")
    for split in ("test_thai", "test_web"):
        (OUT / f"{split}.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/{split}\nnames:\n{names}")
    print(n)


if __name__ == "__main__":
    main()
