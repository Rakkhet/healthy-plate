"""Evaluate Healthy Plate on the held-out test split.

Two levels:
* model level  — Ultralytics mask/box mAP on the test split (needs --weights)
* task level   — what users see: error of the predicted area shares and score
                 versus ground truth computed from the pixel masks.
                 Ratio MAE = mean |predicted share - true share| over the 3
                 core groups; Score MAE = mean |predicted score - true score|.

Runs the YOLO model and the HSV/K-means baseline (E0) on the same images.

    python scripts/evaluate.py --weights models/healthy_plate_seg.pt --limit 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from healthy_plate.baseline import baseline_label_map  # noqa: E402
from healthy_plate.groups import CORE_KEYS  # noqa: E402
from healthy_plate.preprocess import load_rgb  # noqa: E402
from healthy_plate.ratio import analyze_label_map, balance_score, grade_for  # noqa: E402


def task_metrics(pairs: list[tuple[dict, dict]]) -> dict:
    """pairs of (truth PlateAnalysis dict, prediction PlateAnalysis dict)."""
    per_group = {k: float(np.mean([abs(p["shares"][k] - t["shares"][k]) for t, p in pairs])) for k in CORE_KEYS}
    score_err = [abs(p["score"] - t["score"]) for t, p in pairs]
    grade_acc = float(np.mean([p["grade"] == t["grade"] for t, p in pairs]))
    # does the advice point at the right problem? (largest-gap group matches)
    def worst(a):
        return max(CORE_KEYS, key=lambda k: abs(a["shares"][k] - a["target"][k]))
    worst_acc = float(np.mean([worst(p) == worst(t) for t, p in pairs]))
    return {
        "images": len(pairs),
        "ratio_mae": round(float(np.mean(list(per_group.values()))), 4),
        "ratio_mae_per_group": {k: round(v, 4) for k, v in per_group.items()},
        "score_mae": round(float(np.mean(score_err)), 2),
        "score_within_10": round(float(np.mean([e <= 10 for e in score_err])), 4),
        "grade_accuracy": round(grade_acc, 4),
        "worst_group_accuracy": round(worst_acc, 4),
        # plates the app would refuse to score (mostly "other" etc.); metrics above still include them
        "unscorable_truth": int(sum(not t.get("scorable", True) for t, _ in pairs)),
        "unscorable_pred": int(sum(not p.get("scorable", True) for _, p in pairs)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models/healthy_plate_seg.pt"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="0 = all images")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--imgsz", type=int, default=None, help="default: the size the model was trained at")
    ap.add_argument("--skip-map", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs/results.json"))
    args = ap.parse_args()

    data = ROOT / "data/healthy_plate"
    imgs = sorted((data / "images" / args.split).glob("*.jpg"))
    if args.limit:
        imgs = imgs[: args.limit]
    results: dict = {"split": args.split, "weights": str(Path(args.weights).relative_to(ROOT))
                     if Path(args.weights).is_relative_to(ROOT) else args.weights}

    from healthy_plate.segment import FoodSegmenter

    seg = FoodSegmenter(args.weights, device=args.device, imgsz=args.imgsz)
    results["imgsz"] = seg.imgsz
    yolo_pairs, base_pairs, per_image = [], [], []
    t_yolo = t_base = 0.0
    for i, p in enumerate(imgs, 1):
        gt = np.asarray(Image.open(data / "masks" / args.split / f"{p.stem}.png"))
        truth = analyze_label_map(gt).to_dict()
        rgb = load_rgb(p)
        t0 = time.perf_counter()
        lm, _ = seg.label_map(rgb)
        t1 = time.perf_counter()
        bl = baseline_label_map(rgb)
        t2 = time.perf_counter()
        t_yolo += t1 - t0
        t_base += t2 - t1
        pred_y, pred_b = analyze_label_map(lm).to_dict(), analyze_label_map(bl).to_dict()
        yolo_pairs.append((truth, pred_y))
        base_pairs.append((truth, pred_b))
        per_image.append({"image": p.stem, "true_score": truth["score"], "yolo_score": pred_y["score"],
                          "baseline_score": pred_b["score"], "true_shares": truth["shares"],
                          "yolo_shares": pred_y["shares"]})
        if i % 200 == 0:
            print(f"{i}/{len(imgs)}", flush=True)

    # floor: always guess the average plate (no image needed). A useful model must beat this.
    mean_shares = {k: float(np.mean([t["shares"][k] for t, _ in yolo_pairs])) for k in CORE_KEYS}
    target = yolo_pairs[0][0]["target"]
    dev, sc = balance_score(mean_shares, target)
    const = {"shares": mean_shares, "score": sc, "grade": grade_for(sc), "target": target}
    const_pairs = [(t, const) for t, _ in yolo_pairs]

    results["task_level"] = {
        "yolo26_seg": {**task_metrics(yolo_pairs), "ms_per_image": round(1000 * t_yolo / len(imgs), 1)},
        "baseline_hsv_kmeans": {**task_metrics(base_pairs), "ms_per_image": round(1000 * t_base / len(imgs), 1)},
        "constant_average_plate": task_metrics(const_pairs),
    }

    if not args.skip_map:
        from ultralytics import YOLO

        m = YOLO(args.weights).val(data=str(data / "data.yaml"), split=args.split, imgsz=seg.imgsz,
                                   device=args.device, batch=8, plots=True, verbose=False,
                                   project=str(ROOT / "runs"), name=f"eval_{args.split}", exist_ok=True)
        names = m.names
        results["model_level"] = {
            "mask_map50": round(float(m.seg.map50), 4),
            "mask_map50_95": round(float(m.seg.map), 4),
            "box_map50": round(float(m.box.map50), 4),
            "box_map50_95": round(float(m.box.map), 4),
            "mask_map50_per_class": {names[int(c)]: round(float(v), 4)
                                      for c, v in zip(m.seg.ap_class_index, m.seg.ap50)},
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    (out.with_name(out.stem + "_per_image.json")).write_text(json.dumps(per_image, indent=1))
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
