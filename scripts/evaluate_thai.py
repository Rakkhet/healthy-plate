"""Score models on the reviewed Thai test splits (run once, after training).

For each model x split: Ratio MAE, Score MAE, grade accuracy, worst-group accuracy
(+ bootstrap 95% CI), mask mAP50, and the colour baseline / constant guess for reference.

    python scripts/evaluate_thai.py --models models/healthy_plate_seg_colab640.pt models/healthy_plate_seg_thai.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import task_metrics  # noqa: E402
from evaluate_wild import bootstrap_ci, ratio_err  # noqa: E402
from healthy_plate.baseline import baseline_label_map  # noqa: E402
from healthy_plate.groups import CORE_KEYS  # noqa: E402
from healthy_plate.preprocess import load_rgb  # noqa: E402
from healthy_plate.ratio import analyze_label_map, balance_score, grade_for  # noqa: E402

D = ROOT / "data/healthy_plate_thai"


def score(pairs):
    m = task_metrics(pairs)
    m["ratio_mae_ci95"] = bootstrap_ci([ratio_err(t, p) for t, p in pairs])
    m["score_mae_ci95"] = bootstrap_ci([abs(p["score"] - t["score"]) for t, p in pairs])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=str(ROOT / "docs/results_thai.json"))
    args = ap.parse_args()
    from ultralytics import YOLO

    from healthy_plate.segment import FoodSegmenter

    res = {}
    for split in ("test_thai", "test_web"):
        imgs = sorted((D / "images" / split).glob("*.jpg"))
        truths, rgbs = [], []
        for p in imgs:
            gt = np.asarray(Image.open(D / "masks" / split / f"{p.stem}.png"))
            truths.append(analyze_label_map(gt).to_dict())
            rgbs.append(load_rgb(p, max_side=10_000))
        keep = [i for i, t in enumerate(truths) if sum(t["areas_px"][k] for k in CORE_KEYS) > 0]
        truths = [truths[i] for i in keep]
        rgbs = [rgbs[i] for i in keep]
        out = {"images": len(truths)}
        out["baseline_hsv_kmeans"] = score([(t, analyze_label_map(baseline_label_map(r)).to_dict())
                                            for t, r in zip(truths, rgbs)])
        mean = {k: float(np.mean([t["shares"][k] for t in truths])) for k in CORE_KEYS}
        _, sc = balance_score(mean, truths[0]["target"])
        const = {"shares": mean, "score": sc, "grade": grade_for(sc), "target": truths[0]["target"]}
        out["constant_average_plate"] = score([(t, const) for t in truths])
        for w in args.models:
            seg = FoodSegmenter(w, device=args.device)
            preds = [analyze_label_map(seg.label_map(r)[0]).to_dict() for r in rgbs]
            m = score(list(zip(truths, preds)))
            v = YOLO(w).val(data=str(D / f"{split}.yaml"), imgsz=seg.imgsz, device=args.device, batch=4,
                            plots=False, verbose=False, project=str(ROOT / "runs"), name=f"val_{split}", exist_ok=True)
            m["mask_map50"] = round(float(v.seg.map50), 4)
            m["mask_map50_95"] = round(float(v.seg.map), 4)
            out[Path(w).stem] = m
            print(f"{split:9s} {Path(w).stem:28s} RatioMAE {m['ratio_mae']:.3f} {m['ratio_mae_ci95']}  "
                  f"ScoreMAE {m['score_mae']:.1f}  grade {m['grade_accuracy']:.2f}  mAP50 {m['mask_map50']:.3f}", flush=True)
        b = out["baseline_hsv_kmeans"]
        print(f"{split:9s} {'colour baseline':28s} RatioMAE {b['ratio_mae']:.3f}  ScoreMAE {b['score_mae']:.1f}  grade {b['grade_accuracy']:.2f}")
        res[split] = out
    Path(args.out).write_text(json.dumps(res, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
