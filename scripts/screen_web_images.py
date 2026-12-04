"""Screen candidate web photos for the Thai web test set.

Checks every candidate and writes a CSV with the measurements and a pass/fail
reason, plus contact sheets of the passing images for a human visual review.

Checks (all automatic, none use our own food model, to avoid selecting images
the model happens to be good at):
  1. licence     — must be an open licence (CC0 / PD / CC BY / CC BY-SA)
  2. size        — shorter side >= 400 px
  3. sharpness   — variance of Laplacian >= 60 (not blurry)
  4. duplicates  — dHash over all 8 flips/rotations; Hamming <= 6 counts as the
                   same photo, within the candidates AND against the FoodSeg103
                   images the model was trained/tested on
  5. plate       — YOLOE-26 open-vocabulary ("plate", "bowl", "food tray",
                   "lunch box"): found with conf >= 0.35, covers >= 15% of the
                   image, not cut off on more than one side
  6. angle       — plate outline min/max axis ratio >= 0.65 (top-down or
                   moderately tilted; a round plate at ~50 degrees gives ~0.65)
  7. food        — YOLOE "food" masks cover >= 15% of the plate (drops empty /
                   leftover plates)

    python scripts/screen_web_images.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "data/raw/web_thai"
OUT = ROOT / "data/web_thai_screen"
OPEN_LICENCES = ("cc0", "public domain", "pd", "cc by", "cc-by", "no restrictions", "attribution")
NON_FREE = ("nc", "nd", "non-commercial", "noncommercial", "fair use", "all rights")


# ---------------------------------------------------------------- candidates
def roboflow_candidates() -> list[dict]:
    out, seen = [], {}
    for d in sorted(WEB.glob("roboflow_*")):
        if not d.is_dir():
            continue
        meta = {"source": f"Roboflow Universe: {d.name}", "license": "CC BY 4.0",
                "author": "thaifood (Roboflow Universe user)",
                "url": "https://universe.roboflow.com/thaifood-iiosc/food-segmentation-8ngoa"}
        # valid/test copies are not augmented; prefer them over train copies
        for split in ("test", "valid", "train"):
            for p in sorted((d / split / "images").glob("*")):
                stem = p.stem.split("_jpg.rf.")[0].split("_jpeg.rf.")[0].split("_png.rf.")[0]
                if stem in seen:
                    continue
                seen[stem] = p
                out.append({"id": f"rf_{stem}", "path": str(p), **meta})
    return out


def commons_candidates() -> list[dict]:
    meta = WEB / "commons_candidates.json"
    if not meta.exists():
        return []
    out = []
    for v in json.loads(meta.read_text()):
        if not v.get("file"):
            continue
        p = WEB / "commons" / v["file"]
        if p.exists():
            artist = cv2_strip_html(v.get("artist", ""))
            out.append({"id": Path(v["file"]).stem, "path": str(p), "source": "Wikimedia Commons",
                        "license": v.get("license", ""), "author": artist, "url": v.get("page", ""),
                        "title": v.get("title", "")})
    return out


def openverse_candidates() -> list[dict]:
    meta = WEB / "openverse_candidates.json"
    if not meta.exists():
        return []
    out = []
    for v in json.loads(meta.read_text()):
        p = WEB / "openverse" / v.get("file", "")
        if v.get("file") and p.exists():
            out.append({"id": Path(v["file"]).stem, "path": str(p), "source": f"Openverse ({v.get('source')})",
                        "license": "CC " + v.get("license", "").upper(), "author": v.get("author") or "",
                        "url": v.get("page") or "", "title": v.get("title") or ""})
    return out


def cv2_strip_html(s: str) -> str:
    import re

    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s)).strip()


# ---------------------------------------------------------------- checks
def licence_ok(lic: str) -> bool:
    l = lic.lower()
    return any(k in l for k in OPEN_LICENCES) and not any(k in l for k in NON_FREE)


def dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def dihedral_hashes(gray: np.ndarray) -> list[int]:
    hs = []
    g = gray
    for _ in range(4):
        hs.append(dhash(g))
        hs.append(dhash(cv2.flip(g, 1)))
        g = cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE)
    return hs


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def thumb(gray: np.ndarray) -> np.ndarray:
    t = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (t - t.mean()) / (t.std() + 1e-6)


def trim_letterbox(gray: np.ndarray, tol: float = 6.0) -> np.ndarray:
    """Cut away flat padding bars (Roboflow 'fit with black/white edges' exports)."""
    # repeat until stable: cutting side bars can make top/bottom rows flat, and vice versa
    for _ in range(4):
        rows = np.flatnonzero(gray.std(axis=1) > tol)
        cols = np.flatnonzero(gray.std(axis=0) > tol)
        if len(rows) < 16 or len(cols) < 16:
            return gray
        trimmed = gray[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        if trimmed.shape == gray.shape:
            break
        gray = trimmed
    return gray


def same_photo(gray_a: np.ndarray, gray_b: np.ndarray, min_corr: float = 0.92) -> bool:
    """Confirm a hash match: pixel correlation of 64x64 thumbnails, best over 8 flips/rotations.
    dHash alone flags different photos of round white plates as duplicates."""
    gray_a, gray_b = trim_letterbox(gray_a), trim_letterbox(gray_b)
    # different shapes cannot be the same photo (a crop changes content too much to matter here);
    # without this, a tall and a square shot of white plates both squash to similar 64x64 thumbnails
    ra = max(gray_a.shape) / min(gray_a.shape)
    rb = max(gray_b.shape) / min(gray_b.shape)
    if abs(ra - rb) / min(ra, rb) > 0.10:
        return False
    a, b = thumb(gray_a), thumb(gray_b)
    best = -1.0
    for k in range(4):
        r = np.rot90(b, k)
        best = max(best, float((a * r).mean()), float((a * np.fliplr(r)).mean()))
    return best >= min_corr


def min_hamming(arr: np.ndarray, h: int) -> int:
    """Smallest Hamming distance between h and an array of uint64 hashes (vectorised)."""
    x = arr ^ np.uint64(h)
    return int(np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(1).min())


def plate_and_food(model, bgr: np.ndarray) -> dict:
    h, w = bgr.shape[:2]
    r = model.predict(bgr, conf=0.2, retina_masks=True, verbose=False, device="cpu")[0]
    res = {"plate_conf": 0.0, "plate_frac": 0.0, "plate_axis_ratio": 0.0, "cut_sides": 4, "food_on_plate": 0.0}
    if r.masks is None or len(r.masks) == 0:
        return res
    masks = r.masks.data.cpu().numpy() > 0.5
    if masks.shape[1:] != (h, w):
        masks = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for m in masks])
    cls = r.boxes.cls.cpu().numpy().astype(int)
    conf = r.boxes.conf.cpu().numpy()
    names = r.names
    plate_idx = [i for i in range(len(cls)) if names[cls[i]] != "food"]
    food = np.zeros((h, w), bool)
    for i in range(len(cls)):
        if names[cls[i]] == "food":
            food |= masks[i]
    if not plate_idx:
        return res
    i = max(plate_idx, key=lambda j: masks[j].sum())
    m = masks[i].astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(cs))
    plate = np.zeros((h, w), np.uint8)
    cv2.fillPoly(plate, [hull], 1)
    (_, _), (rw, rh), _ = cv2.minAreaRect(hull)
    x, y, bw, bh = cv2.boundingRect(hull)
    margin = 0.01 * max(h, w)
    cut = sum([x <= margin, y <= margin, x + bw >= w - margin, y + bh >= h - margin])
    pa = int(plate.sum())
    res.update(plate_conf=round(float(conf[i]), 3), plate_frac=round(pa / (h * w), 3),
               plate_axis_ratio=round(min(rw, rh) / max(rw, rh), 3) if max(rw, rh) else 0.0,
               cut_sides=int(cut), food_on_plate=round(float((food & (plate > 0)).sum()) / max(pa, 1), 3),
               plate_label=names[cls[i]])
    return res


def folder_candidates(folder: Path, source: str, licence: str) -> list[dict]:
    """Every image under a local folder (e.g. a THFOOD-100 sample); the class is the parent folder name."""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return [{"id": f"{p.parent.name}_{p.stem}", "path": str(p), "source": source, "license": licence,
             "author": "", "url": "", "title": p.parent.name}
            for p in sorted(folder.rglob("*")) if p.suffix.lower() in exts]


def main():
    import argparse

    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", help="screen a local image folder instead of the downloaded web sources")
    ap.add_argument("--source", default="local folder")
    ap.add_argument("--license", default="", help="licence that applies to the whole folder")
    ap.add_argument("--allow-noncommercial", action="store_true",
                    help="accept NC licences (course use only, e.g. THFOOD-100)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out:
        OUT = Path(args.out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.folder:
        cands = folder_candidates(Path(args.folder).resolve(), args.source, args.license)
    else:
        cands = commons_candidates() + openverse_candidates() + roboflow_candidates()
    # also compare against the web test set so the two test sets never share a photo
    extra_seen = ([p for d in ("web_thai_test", "thfood_thai_test", "complete_meals_test") for p in sorted((ROOT / "data" / d / "images").glob("*.jpg"))]
                  if args.folder else [])
    print(f"{len(cands)} candidates ({sum(c['source'].startswith('Wiki') for c in cands)} Wikimedia, {sum(c['source'].startswith('Open') for c in cands)} Openverse, "
          f"{sum(c['source'].startswith('Robo') for c in cands)} Roboflow)")

    # hashes of every image the model has seen (train) or been scored on (val/test)
    seen_hashes, seen_paths = [], []
    for p in sorted((ROOT / "data/healthy_plate/images").rglob("*.jpg")) + extra_seen:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is not None:
            seen_hashes.append(dhash(g))
            seen_paths.append(p)
    seen_hashes = np.array(seen_hashes, dtype=np.uint64)
    print(f"hashed {len(seen_hashes)} FoodSeg103 images for the overlap check")

    os.chdir(ROOT / "models")  # YOLOE text encoder lives here
    from ultralytics import YOLO

    model = YOLO("yoloe-26s-seg.pt")
    model.set_classes(["plate", "bowl", "food tray", "lunch box", "food"])

    kept_hashes: list[tuple[str, list[int]]] = []
    rows = []
    for k, c in enumerate(cands, 1):
        row = dict(c)
        bgr = cv2.imread(c["path"])
        reasons = []
        if bgr is None:
            row["reasons"] = "unreadable"
            rows.append(row)
            continue
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        row["w"], row["h"] = w, h
        if not (args.allow_noncommercial or licence_ok(c["license"])):
            reasons.append(f"licence:{c['license']}")
        if min(h, w) < 400:
            reasons.append("small")
        g512 = cv2.resize(gray, (512, round(512 * h / w)))
        row["sharpness"] = round(float(cv2.Laplacian(g512, cv2.CV_64F).var()), 1)
        if row["sharpness"] < 60:
            reasons.append("blurry")
        hs = dihedral_hashes(gray)
        if len(seen_hashes):
            d = min(min_hamming(seen_hashes, hh) for hh in hs)
            row["min_dist_foodseg"] = d
            if d <= 10:  # hash says "maybe": confirm with pixels before calling it the same photo
                dists = np.min([np.unpackbits((seen_hashes ^ np.uint64(hh)).view(np.uint8)).reshape(-1, 64).sum(1)
                                for hh in hs], axis=0)
                for j in np.flatnonzero(dists <= 10):
                    other = cv2.imread(str(seen_paths[j]), cv2.IMREAD_GRAYSCALE)
                    if other is not None and same_photo(gray, other):
                        reasons.append(f"already_used:{seen_paths[j].name}")
                        break
        dup = next((cid for cid, khs, kg in kept_hashes
                    if min(hamming(a, b) for a in hs for b in khs[:1]) <= 10 and same_photo(gray, kg)), None)
        if dup:
            reasons.append(f"duplicate_of:{dup}")
        pf = plate_and_food(model, bgr)
        row.update(pf)
        if pf["plate_conf"] < 0.35 or pf["plate_frac"] < 0.15:
            reasons.append("no_plate")
        elif pf["cut_sides"] > 1:
            reasons.append("plate_cut_off")
        elif pf["plate_axis_ratio"] < 0.65:
            reasons.append("too_tilted")
        elif pf["food_on_plate"] < 0.15:
            reasons.append("little_food")
        row["angle"] = "top" if pf["plate_axis_ratio"] >= 0.85 else "tilted"
        row["reasons"] = ";".join(reasons)
        row["auto_pass"] = not reasons
        if not dup:
            kept_hashes.append((c["id"], hs, gray))
        rows.append(row)
        if k % 100 == 0:
            print(f"{k}/{len(cands)}", flush=True)

    cols = ["id", "auto_pass", "reasons", "source", "license", "author", "url", "title", "path", "w", "h",
            "sharpness", "min_dist_foodseg", "plate_label", "plate_conf", "plate_frac", "plate_axis_ratio",
            "cut_sides", "food_on_plate", "angle"]
    with open(OUT / "screen.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)

    from collections import Counter

    rc = Counter()
    for r in rows:
        for x in (r.get("reasons") or "PASS").split(";"):
            rc[x.split(":")[0]] += 1
    passed = [r for r in rows if r.get("auto_pass")]
    print("reasons:", dict(rc.most_common()))
    print(f"auto-pass {len(passed)} / {len(rows)}  "
          f"(Wikimedia {sum(r['source'].startswith('Wiki') for r in passed)}, "
          f"Roboflow {sum(r['source'].startswith('Robo') for r in passed)})")

    # contact sheets for visual review, 4x4 tiles with the id written on each
    sheets = OUT / "sheets"
    sheets.mkdir(exist_ok=True)
    for old in sheets.glob("*.jpg"):
        old.unlink()
    for s in range(0, len(passed), 16):
        tiles = []
        for r in passed[s:s + 16]:
            im = cv2.imread(r["path"])
            t = cv2.resize(im, (300, 300), interpolation=cv2.INTER_AREA)
            cv2.rectangle(t, (0, 0), (300, 20), (0, 0, 0), -1)
            cv2.putText(t, f"{r['id'][:26]} {r['angle']}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            tiles.append(t)
        while len(tiles) < 16:
            tiles.append(np.zeros((300, 300, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 16, 4)])
        cv2.imwrite(str(sheets / f"sheet_{s // 16 + 1:02d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", OUT / "screen.csv", "and", len(list(sheets.glob('*.jpg'))), "contact sheets")


if __name__ == "__main__":
    main()
