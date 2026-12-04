"""Score the same saved models against the old (v1) and corrected (v2) TEST labels.

Each model predicts every photo once; the prediction is compared with both label versions, on the same photos
(those with core food in v1), so the difference between the two columns comes from the labels only.

    python scripts/score_label_versions.py      -> docs/results/results_labels_v2.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_wild import ratio_err, summarise  # noqa: E402
from healthy_plate.baseline import baseline_label_map  # noqa: E402
from healthy_plate.groups import CORE_KEYS  # noqa: E402
from healthy_plate.preprocess import load_rgb  # noqa: E402
from healthy_plate.ratio import analyze_label_map  # noqa: E402
from healthy_plate.segment import FoodSegmenter  # noqa: E402
from relabel_test import paint, read_polys  # noqa: E402

MODELS = {"old_colab640": "healthy_plate_seg_colab640.pt", "app_joint": "healthy_plate_seg.pt"}
SETS = {
    "test_thai": (ROOT / "data/healthy_plate_thai/images/test_thai", ROOT / "data/thai_labels/test_thai"),
    "test_web": (ROOT / "data/healthy_plate_thai/images/test_web", ROOT / "data/thai_labels/test_web"),
    "web_multi": (ROOT / "data/web_multi_splits/test/images", ROOT / "data/web_multi_labels/test"),
}


def block(pairs):
    return summarise(pairs, [ratio_err(t, p) for t, p in pairs], [abs(p["score"] - t["score"]) for t, p in pairs])


def main():
    segs = {k: FoodSegmenter(str(ROOT / "models" / f), device="mps") for k, f in MODELS.items()}
    logf = ROOT / "data/web_multi_splits/test/photo_log.csv"
    separable = {Path(r["filename"]).stem: r["separable"] == "yes" for r in csv.DictReader(open(logf, encoding="utf-8"))}
    res, per_image = {"models": MODELS, "review_md5": {}}, []
    for name, (img_dir, lab) in SETS.items():
        res["review_md5"][name] = hashlib.md5((lab / "review_v2.txt").read_bytes()).hexdigest()
        rows = []
        for p in sorted(img_dir.glob("*")):
            f1 = lab / "final/labels" / f"{p.stem}.txt"
            if not f1.exists():
                continue
            rgb = load_rgb(p, max_side=10_000)
            h, w = rgb.shape[:2]
            m2 = cv2.imread(str(lab / "final_v2/masks" / f"{p.stem}.png"), 0)
            assert m2 is not None and m2.shape == (h, w), p
            t1 = analyze_label_map(paint(read_polys(f1, w, h), w, h)).to_dict()
            t2 = analyze_label_map(m2).to_dict()
            if min(sum(t["areas_px"][k] for k in CORE_KEYS) for t in (t1, t2)) == 0:
                continue
            pred = {k: analyze_label_map(s.label_map(rgb)[0]).to_dict() for k, s in segs.items()}
            pred["colour_baseline"] = analyze_label_map(baseline_label_map(rgb)).to_dict()
            rows.append((p.stem, t1, t2, pred))
            per_image.append({"set": name, "image": p.stem, "v1": t1["shares"], "v2": t2["shares"],
                              "label_change": round(ratio_err(t1, t2), 4),
                              **{k: v["shares"] for k, v in pred.items()}})
        subsets = {name: rows}
        if name == "web_multi":
            subsets["web_multi_separable"] = [r for r in rows if separable[r[0]]]
        for sn, rs in subsets.items():
            out = {"images": len(rs), "ratio_change_between_label_versions": round(sum(ratio_err(a, b) for _, a, b, _ in rs) / len(rs), 4)}
            for mk in list(segs) + ["colour_baseline"]:
                out[mk] = {"v1": block([(r[1], r[3][mk]) for r in rs]), "v2": block([(r[2], r[3][mk]) for r in rs])}
            res[sn] = out
            print(f"\n{sn}  n={len(rs)}  labels moved by {out['ratio_change_between_label_versions']:.1%} on average")
            for mk in list(segs) + ["colour_baseline"]:
                for v in ("v1", "v2"):
                    m = out[mk][v]
                    print(f"  {mk:16s} {v}  Ratio MAE {m['ratio_mae']:.1%} {m['ratio_mae_ci95']}  Score MAE {m['score_mae']:.1f}"
                          f"  grade {m['grade_accuracy']:.0%}  worst group {m['worst_group_accuracy']:.0%}", flush=True)
    (ROOT / "docs/results/results_labels_v2.json").write_text(json.dumps(res, indent=2))
    (ROOT / "docs/results/results_labels_v2_per_image.json").write_text(json.dumps(per_image, indent=1))


if __name__ == "__main__":
    main()
