"""Propose food-group polygons with an *independent* open-vocabulary model (YOLOE-26).

Why not our own model: test labels must not come from the model being tested,
and train labels from the same model would only teach it its own mistakes.
YOLOE-26 is prompted with ~100 fine-grained food words (multi-cuisine words added 30 Nov), each mapped to a group.

Output per image: YOLO-seg label .txt (group ids) + instance list JSON, so a
reviewer can relabel or delete individual instances (see apply_label_review.py).

    python scripts/propose_labels.py data/thai_splits/train/images data/thai_labels/train
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from healthy_plate.groups import GROUP_BY_KEY  # noqa: E402

PROMPTS = {
    "vegetable": ["vegetables", "leafy green vegetables", "stir-fried vegetables", "cucumber slices", "broccoli",
                  "lettuce", "salad", "tomato slices", "carrot", "bean sprouts", "long beans", "cabbage",
                  "pickled mustard greens", "morning glory", "chinese kale", "papaya salad", "pumpkin", "mushrooms",
                  "kimchi", "seaweed", "spinach", "green beans", "coleslaw", "pickles", "bell pepper", "onion rings"],
    "carb": ["white rice", "steamed rice", "fried rice", "brown rice", "purple rice", "yellow rice", "sticky rice",
             "noodles", "rice noodles", "rice vermicelli", "bread", "potato", "corn",
             "pasta", "spaghetti", "udon", "ramen noodles", "burger bun", "french fries", "pizza crust",
             "tortilla", "rice cake", "sushi rice", "mashed potatoes", "toast", "pancakes"],
    "protein": ["meat", "pork", "roast pork", "crispy pork", "chicken", "fried chicken", "boiled chicken", "duck",
                "fish", "shrimp", "squid", "fried egg", "boiled egg", "omelette", "tofu", "sausage",
                "minced pork stir-fry", "meatballs",
                "steak", "beef", "bacon", "ham", "salmon", "sashimi", "fried cutlet", "burger patty",
                "chicken wings", "hot dog sausage", "fish fillet", "grilled fish"],
    "fruit": ["fruit", "watermelon", "banana", "mango", "orange", "papaya slices", "apple slices", "pineapple"],
    "other": ["sauce", "curry", "soup", "dipping sauce", "dessert", "fried snack",
              "miso soup", "cheese", "gravy", "drink"],
}
NAMES = [n for g in PROMPTS for n in PROMPTS[g]]
NAME2GROUP = {n: GROUP_BY_KEY[g].id for g, ns in PROMPTS.items() for n in ns}
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def polygons(mask: np.ndarray, min_area: float) -> list[np.ndarray]:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if cv2.contourArea(c) >= min_area:
            a = cv2.approxPolyDP(c, 0.003 * cv2.arcLength(c, True), True).reshape(-1, 2)
            if len(a) >= 3:
                out.append(a)
    return out


def load_model():
    from ultralytics import YOLO

    cwd = os.getcwd()
    os.chdir(ROOT / "models")  # text encoder lives here
    model = YOLO("yoloe-26s-seg.pt")
    model.set_classes(NAMES)
    os.chdir(cwd)
    return model


def propose(model, bgr: np.ndarray, conf: float = 0.15) -> list[dict]:
    """Instances as dicts {group, name, conf, polys:[(N,2) px]}; overlaps resolved by confidence."""
    h, w = bgr.shape[:2]
    r = model.predict(bgr, conf=conf, iou=0.5, retina_masks=True, max_det=60, verbose=False, device="cpu")[0]
    if r.masks is None or len(r.masks) == 0:
        return []
    masks = r.masks.data.cpu().numpy() > 0.5
    cls = r.boxes.cls.cpu().numpy().astype(int)
    cf = r.boxes.conf.cpu().numpy()
    taken = np.zeros((h, w), bool)
    out = []
    for i in np.argsort(-cf):  # most confident first keeps contested pixels
        m = masks[i]
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        m = m & ~taken
        if m.sum() < 0.002 * h * w:
            continue
        ps = polygons(m, 0.001 * h * w)
        if not ps:
            continue
        taken |= m
        name = r.names[int(cls[i])]
        out.append({"group": NAME2GROUP[name], "name": name, "conf": round(float(cf[i]), 3),
                    "polys": [p.tolist() for p in ps]})
    return out


def propose_ours(seg, bgr: np.ndarray) -> list[dict]:
    """Same instance format from our trained food-group model (used for TRAIN pre-labels only)."""
    h, w = bgr.shape[:2]
    r = seg.model.predict(bgr, conf=0.2, imgsz=seg.imgsz, retina_masks=True, verbose=False, device="cpu")[0]
    if r.masks is None or len(r.masks) == 0:
        return []
    masks = r.masks.data.cpu().numpy() > 0.5
    cls = r.boxes.cls.cpu().numpy().astype(int)
    cf = r.boxes.conf.cpu().numpy()
    taken = np.zeros((h, w), bool)
    out = []
    for i in np.argsort(-cf):
        m = masks[i]
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        m = m & ~taken
        if m.sum() < 0.002 * h * w:
            continue
        ps = polygons(m, 0.001 * h * w)
        if ps:
            taken |= m
            out.append({"group": int(cls[i]), "name": r.names[int(cls[i])], "conf": round(float(cf[i]), 3),
                        "polys": [p.tolist() for p in ps]})
    return out


def write_yolo(path: Path, inst: list[dict], w: int, h: int):
    lines = []
    for it in inst:
        for p in it["polys"]:
            xy = (np.array(p, float) / [w, h]).clip(0, 1).reshape(-1)
            lines.append(f"{it['group']} " + " ".join(f"{v:.5f}" for v in xy))
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--labeller", choices=["yoloe", "ours"], default="yoloe",
                    help="yoloe for TEST (independent); ours for TRAIN pre-labels")
    args = ap.parse_args()
    src, out = Path(args.src).resolve(), Path(args.out).resolve()
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "instances").mkdir(parents=True, exist_ok=True)
    if args.labeller == "yoloe":
        model = load_model()
    else:
        from healthy_plate.segment import FoodSegmenter
        seg = FoodSegmenter(ROOT / "models/healthy_plate_seg.pt", device="cpu")
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    for k, p in enumerate(files, 1):
        bgr = cv2.imread(str(p))
        h, w = bgr.shape[:2]
        inst = propose(model, bgr, args.conf) if args.labeller == "yoloe" else propose_ours(seg, bgr)
        write_yolo(out / "labels" / f"{p.stem}.txt", inst, w, h)
        (out / "instances" / f"{p.stem}.json").write_text(json.dumps({"image": str(p), "w": w, "h": h,
                                                                       "labeller": args.labeller, "instances": inst}))
        if k % 50 == 0:
            print(f"{k}/{len(files)}", flush=True)
    print("proposed labels for", len(files), "images ->", out)


if __name__ == "__main__":
    main()
