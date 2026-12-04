"""Build the *joint* (multi-cuisine) training set: every domain trained together, not one after another.

Why: fine-tuning the FoodSeg model on Thai photos alone (with a 900-image FoodSeg replay)
helped Thai a little and hurt FoodSeg clearly (Ratio MAE 11.0 -> 14.3%) —
catastrophic forgetting. Users eat food from many cuisines, so the fix is to train on
all domains at once (full FoodSeg train + Thai + any new set, e.g. the team's own photos
or another cuisine) and to choose the model by the *average over domains* on validation.

This script packs only the non-FoodSeg parts (FoodSeg is rebuilt on Colab from Hugging
Face, like notebooks/train_on_colab.ipynb):

    data/healthy_plate_joint/
        <domain>/images/{train,val}  <domain>/labels/{train,val}  <domain>/masks/val
        manifest.json               counts + how many times each domain is repeated in train
    colab_upload/healthy_plate_joint.zip   (the folder above + base_model.pt)

Domains
    thai      reviewed Thai TRAIN labels (data/thai_labels/train/final). A larger group-held-out
              Thai validation set (default 50 images) than the fine-tune had (25).
    --extra NAME=DIR   a Roboflow "YOLOv8" segmentation export (classes matched by name), e.g. the
              team's TRAIN photos. If DIR/photo_log.csv has a `location` column, whole locations
              are held out for validation (never single photos of a place in both).
    The Thai TEST splits and the team's TEST photos must never be passed here.

    python scripts/build_joint_dataset.py
    python scripts/build_joint_dataset.py --extra team=data/team_train --extra japanese=data/jp_train
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_thai_dataset import labelled, mask_from_label, to_jpg  # noqa: E402
from evaluate_wild import _stem, class_remap, read_names  # noqa: E402

OUT = ROOT / "data/healthy_plate_joint"
SPL = ROOT / "data/thai_splits"
ZIP = ROOT / "colab_upload/healthy_plate_joint.zip"
SEED = 447
FOODSEG_TRAIN = 3823  # images in data/healthy_plate/images/train (rebuilt identically on Colab)


def repeat_for(n_domain: int, share: float, cap: int) -> int:
    """Copies of a small domain so it makes up about `share` of the training images."""
    if n_domain == 0:
        return 0
    want = share * FOODSEG_TRAIN / max(1e-9, (1 - share) * n_domain)
    return int(max(1, min(cap, round(want))))


def write_item(img: Path, lab_lines: list[str], dom: Path, split: str, stem: str):
    dst = dom / "images" / split / f"{stem}.jpg"
    to_jpg(img, dst)
    lab = dom / "labels" / split / f"{stem}.txt"
    lab.write_text("".join(l + "\n" for l in lab_lines))
    if split == "val":
        cv2.imwrite(str(dom / "masks/val" / f"{stem}.png"), mask_from_label(dst, lab))


def thai_domain(dom: Path, n_val: int, rng: random.Random) -> dict:
    groups = {Path(r["image"]).stem: r["group"] for r in csv.DictReader(open(SPL / "splits.csv", encoding="utf-8"))}
    by_g = defaultdict(list)
    for img, lab in labelled("train"):
        by_g[groups[img.stem]].append((img, lab))
    small = sorted(g for g, v in by_g.items() if len(v) <= 3)  # big groups stay in train
    rng.shuffle(small)
    val_g, k = set(), 0
    for g in small:
        if k >= n_val:
            break
        val_g.add(g)
        k += len(by_g[g])
    n = {"train": 0, "val": 0}
    for g, items in by_g.items():
        split = "val" if g in val_g else "train"
        for img, lab in items:
            write_item(img, lab.read_text().splitlines(), dom, split, f"th_{img.stem}")
            n[split] += 1
    return n


def extra_domain(name: str, src: Path, dom: Path, val_frac: float, rng: random.Random) -> dict:
    remap = class_remap(read_names(src))
    imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
                  and p.parent.name == "images")
    if not imgs:
        sys.exit(f"{src}: no images/ folders found (expected a Roboflow YOLOv8 export)")
    log = src / "photo_log.csv"
    loc = {}
    if log.exists():
        rows = list(csv.DictReader(open(log, encoding="utf-8")))
        if rows and "location" in rows[0]:
            loc = {Path(r["filename"]).stem: r["location"].strip() for r in rows}
    if loc:
        places = sorted(set(loc.values()))
        rng.shuffle(places)
        val_places = set(places[:max(1, round(val_frac * len(places)))]) if len(places) > 1 else set()
    else:
        print(f"[{name}] no photo_log.csv with a location column: every image goes to TRAIN "
              f"(add a log to hold out whole places for validation)")
        val_places = set()
    n = {"train": 0, "val": 0, "no_label": 0}
    for img in imgs:
        lab = img.parent.parent / "labels" / f"{img.stem}.txt"
        if not lab.exists():
            n["no_label"] += 1
            continue
        lines = []
        for l in lab.read_text().splitlines():
            v = l.split()
            if len(v) >= 7 and int(v[0]) in remap:  # polygons only, known classes
                lines.append(" ".join([str(remap[int(v[0])])] + v[1:]))
        stem = _stem(img)
        split = "val" if loc.get(stem) in val_places else "train"
        write_item(img, lines, dom, split, f"{name}_{stem}")
        n[split] += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--thai-val", type=int, default=50, help="Thai validation images (whole groups)")
    ap.add_argument("--share", type=float, default=0.15,
                    help="target share of training images for each non-FoodSeg domain (via repeats)")
    ap.add_argument("--max-repeat", type=int, default=4, help="never copy a domain more than this")
    ap.add_argument("--extra-val-frac", type=float, default=0.15, help="share of an extra set's locations for val")
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()
    rng = random.Random(SEED)

    if OUT.exists():
        shutil.rmtree(OUT)
    domains = {"thai": None}
    for e in args.extra:
        name, _, d = e.partition("=")
        if not name.isidentifier() or not d:
            sys.exit(f"--extra must look like name=path, got {e!r}")
        domains[name] = Path(d).resolve()
    manifest = {"seed": SEED, "foodseg_train": FOODSEG_TRAIN, "share": args.share, "domains": {}}
    for name, src in domains.items():
        dom = OUT / name
        for sub in ("images/train", "images/val", "labels/train", "labels/val", "masks/val"):
            (dom / sub).mkdir(parents=True, exist_ok=True)
        n = thai_domain(dom, args.thai_val, rng) if src is None else extra_domain(name, src, dom, args.extra_val_frac, rng)
        n["repeat"] = repeat_for(n["train"], args.share, args.max_repeat)
        manifest["domains"][name] = n
        print(f"{name:10s} train {n['train']:4d} x{n['repeat']}  val {n['val']:3d}", flush=True)
    total = FOODSEG_TRAIN + sum(d["train"] * d["repeat"] for d in manifest["domains"].values())
    manifest["train_images_per_epoch"] = total
    manifest["share_per_epoch"] = {"foodseg": round(FOODSEG_TRAIN / total, 3),
                                   **{k: round(d["train"] * d["repeat"] / total, 3)
                                      for k, d in manifest["domains"].items()}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("share of training images per epoch:", manifest["share_per_epoch"])

    if not args.no_zip:
        ZIP.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z:  # JPEGs do not compress
            for p in sorted(OUT.rglob("*")):
                if p.is_file() and "/masks/" not in str(p):
                    z.write(p, Path("healthy_plate_joint") / p.relative_to(OUT))
            z.write(ROOT / "models/healthy_plate_seg.pt", "healthy_plate_joint/base_model.pt")
        print(f"wrote {ZIP} ({ZIP.stat().st_size / 1e6:.0f} MB) — contains course-internal images, keep private")


if __name__ == "__main__":
    main()
