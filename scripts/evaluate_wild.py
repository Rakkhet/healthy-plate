"""Evaluate Healthy Plate on your own labelled photos ("test-in-the-wild", e.g. Thai food).

Input: a YOLO *segmentation* export from Roboflow / CVAT / Label Studio:
    <root>/data.yaml                    names: [...] (any order — remapped by name)
    <root>/**/images/*.jpg|png
    <root>/**/labels/*.txt              class x1 y1 x2 y2 ... (normalised)
Optional photo log (CSV) with at least a `filename` column, plus any grouping
columns such as `dish_type`, `location`, `separable` (see docs/photo_log_template.csv).

    python scripts/evaluate_wild.py data/thai_test --log data/thai_test/photo_log.csv

Reports the same task metrics as scripts/evaluate.py (Ratio MAE, Score MAE, grade
accuracy, worst-group accuracy) for the YOLO model and the colour baseline, with a
bootstrap 95% confidence interval, broken down by every column in the photo log.
Optionally compares two annotators (--second-labels) to measure label noise.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import task_metrics  # noqa: E402
from healthy_plate.baseline import baseline_label_map  # noqa: E402
from healthy_plate.groups import CORE_KEYS, GROUP_BY_KEY  # noqa: E402
from healthy_plate.preprocess import load_rgb  # noqa: E402
from healthy_plate.ratio import BACKGROUND, analyze_label_map  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALIASES = {"vegetables": "vegetable", "veg": "vegetable", "rice": "carb", "starch": "carb",
           "carbs": "carb", "meat": "protein", "fruits": "fruit", "others": "other"}


def read_names(root: Path) -> list[str]:
    """Class names from data.yaml (list or {id: name} mapping), without needing PyYAML."""
    yml = next(iter(sorted(root.rglob("data.yaml"))), None)
    if yml is None:
        sys.exit(f"data.yaml not found under {root}")
    text = yml.read_text()
    try:
        import yaml  # Ultralytics depends on PyYAML

        names = yaml.safe_load(text)["names"]
    except Exception as e:  # pragma: no cover
        sys.exit(f"could not read names from {yml}: {e}")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return [str(n).strip().lower() for n in names]


def class_remap(names: list[str]) -> dict[int, int]:
    """Export class id -> Healthy Plate group id, matched by name (Roboflow sorts names alphabetically)."""
    remap = {}
    for i, n in enumerate(names):
        n = str(n).strip().lower()
        key = ALIASES.get(n, n)
        if key in GROUP_BY_KEY:
            remap[i] = GROUP_BY_KEY[key].id
        elif key not in ("plate", "tray", "bowl", "background"):
            print(f"warning: class '{n}' is not a food group and will be ignored", file=sys.stderr)
    missing = [k for k in CORE_KEYS if GROUP_BY_KEY[k].id not in remap.values()]
    if missing:
        sys.exit(f"export has no class for {missing}; names in data.yaml: {names}")
    return remap


def rasterize(label_file: Path, shape: tuple[int, int], remap: dict[int, int]) -> np.ndarray:
    """Polygons -> (H,W) group label map. Smaller polygons are drawn last so a
    vegetable lying on rice keeps its own label."""
    h, w = shape
    lm = np.full((h, w), BACKGROUND, np.uint8)
    polys = []
    if label_file.exists():
        for line in label_file.read_text().splitlines():
            v = line.split()
            if len(v) < 7 or int(v[0]) not in remap:
                continue
            pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).round().astype(np.int32)
            polys.append((cv2.contourArea(pts), remap[int(v[0])], pts))
    for _, gid, pts in sorted(polys, key=lambda p: -p[0]):
        cv2.fillPoly(lm, [pts], int(gid))
    return lm


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def bootstrap_ci(values: list[float], n: int = 4000, seed: int = 447) -> tuple[float, float]:
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    a = np.asarray(values)
    means = a[rng.integers(0, len(a), (n, len(a)))].mean(1)
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


def summarise(pairs, per_ratio, per_score) -> dict:
    m = task_metrics(pairs)
    m["ratio_mae_ci95"] = bootstrap_ci(per_ratio)
    m["score_mae_ci95"] = bootstrap_ci(per_score)
    return m


def ratio_err(t, p):
    return float(np.mean([abs(p["shares"][k] - t["shares"][k]) for k in CORE_KEYS]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder of a YOLO segmentation export")
    ap.add_argument("--log", default=None, help="photo log CSV (filename + grouping columns)")
    ap.add_argument("--second-labels", default=None,
                    help="a second annotator's export of the same photos, to measure label noise")
    ap.add_argument("--weights", default=str(ROOT / "models/healthy_plate_seg.pt"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    remap = class_remap(read_names(root))
    imgs = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTS and "images" in p.parts)
    if not imgs:
        sys.exit(f"no images found under {root}/**/images/")

    log: dict[str, dict] = {}
    if args.log:
        with open(args.log, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                log[Path(row["filename"]).stem] = row

    second = None
    if args.second_labels:
        sroot = Path(args.second_labels)
        # index by original filename: each Roboflow export gives files a different hash suffix
        index = {_stem(t): t for t in sroot.rglob("*.txt") if "labels" in t.parts}
        second = (index, class_remap(read_names(sroot)))

    from healthy_plate.segment import FoodSegmenter

    seg = FoodSegmenter(args.weights, device=args.device)
    rows, skipped = [], []
    for p in imgs:
        rgb = load_rgb(p, max_side=10_000)  # keep original size so normalised labels line up
        gt = rasterize(label_path(p), rgb.shape[:2], remap)
        truth = analyze_label_map(gt).to_dict()
        if sum(truth["areas_px"][k] for k in CORE_KEYS) == 0:
            skipped.append(p.name)
            continue
        lm, _ = seg.label_map(rgb)
        yolo = analyze_label_map(lm).to_dict()
        base = analyze_label_map(baseline_label_map(rgb)).to_dict()
        row = {"image": p.name, "truth": truth, "yolo": yolo, "baseline": base,
               "meta": log.get(_stem(p), {})}
        if second:
            sp = second[0].get(_stem(p))
            if sp is not None:
                row["second"] = analyze_label_map(rasterize(sp, rgb.shape[:2], second[1])).to_dict()
        rows.append(row)

    def block(rs):
        out = {}
        for key in ("yolo", "baseline"):
            pairs = [(r["truth"], r[key]) for r in rs]
            out[key] = summarise(pairs, [ratio_err(t, q) for t, q in pairs],
                                 [abs(q["score"] - t["score"]) for t, q in pairs])
        return out

    report = {"images": len(rows), "skipped_no_core_food": skipped, "imgsz": seg.imgsz,
              "overall": block(rows)}
    cols = sorted({c for r in rows for c in r["meta"] if c != "filename"})
    for c in cols:
        groups = defaultdict(list)
        for r in rows:
            groups[r["meta"].get(c, "") or "(blank)"].append(r)
        report[f"by_{c}"] = {g: {"n": len(rs), **block(rs)} for g, rs in sorted(groups.items())}
    # the subset the pass/fail criteria are judged on (docs/RESULTS.md)
    crit = [r for r in rows if r["meta"].get("separable", "yes").strip().lower() != "no"
            and r["meta"].get("angle", "top").strip().lower() != "tilted"]
    if crit and len(crit) != len(rows):
        report["criteria_set"] = {"n": len(crit), **block(crit)}
    cs = report.get("criteria_set", report["overall"])
    y, b = cs["yolo"], cs["baseline"]
    report["pass"] = {
        "ratio_mae_le_15pct": y["ratio_mae"] <= 0.15,
        "grade_accuracy_ge_65pct": y["grade_accuracy"] >= 0.65,
        "ci_not_overlapping_baseline": y["ratio_mae_ci95"][1] < b["ratio_mae_ci95"][0],
    }
    both = [r for r in rows if "second" in r]
    if both:
        pairs = [(r["truth"], r["second"]) for r in both]
        report["annotator_agreement"] = {
            "images": len(both),
            "ratio_mae_between_annotators": round(float(np.mean([ratio_err(t, q) for t, q in pairs])), 4),
            "score_mae_between_annotators": round(float(np.mean([abs(q["score"] - t["score"]) for t, q in pairs])), 2),
            "note": "label noise floor: the model cannot be judged more precisely than this",
        }

    out = Path(args.out or (root / "wild_results.json"))
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    per_image = [{"image": r["image"], "true_score": r["truth"]["score"], "yolo_score": r["yolo"]["score"],
                  "baseline_score": r["baseline"]["score"], "true_shares": r["truth"]["shares"],
                  "yolo_shares": r["yolo"]["shares"], **{k: v for k, v in r["meta"].items() if k != "filename"}}
                 for r in rows]
    out.with_name(out.stem + "_per_image.json").write_text(json.dumps(per_image, indent=1, ensure_ascii=False))

    o = report["overall"]
    print(f"{len(rows)} photos ({len(skipped)} skipped: no vegetable/carb/protein labelled)")
    for key, name in (("yolo", "YOLO26n-seg"), ("baseline", "Colour baseline")):
        m = o[key]
        print(f"  {name:16s} Ratio MAE {m['ratio_mae']:.1%} (95% CI {m['ratio_mae_ci95'][0]:.1%}–{m['ratio_mae_ci95'][1]:.1%})"
              f"  Score MAE {m['score_mae']:.1f}  grade acc {m['grade_accuracy']:.0%}")
    for c in cols:
        print(f"  by {c}:")
        for g, b in report[f"by_{c}"].items():
            print(f"    {g:24s} n={b['n']:3d}  YOLO Ratio MAE {b['yolo']['ratio_mae']:.1%}  Score MAE {b['yolo']['score_mae']:.1f}")
    if "criteria_set" in report:
        m = report["criteria_set"]["yolo"]
        print(f"  criteria set (separable, top-down) n={report['criteria_set']['n']}: "
              f"Ratio MAE {m['ratio_mae']:.1%}  grade acc {m['grade_accuracy']:.0%}")
    print("  pass:", ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in report["pass"].items()))
    if both:
        a = report["annotator_agreement"]
        print(f"  annotator agreement (n={a['images']}): Ratio MAE {a['ratio_mae_between_annotators']:.1%}")
    print("saved", out)


def _stem(p: Path) -> str:
    """Roboflow renames files to <name>_jpg.rf.<hash>.jpg; map back to the original stem."""
    s = p.stem
    return s.split("_jpg.rf.")[0].split("_jpeg.rf.")[0].split("_png.rf.")[0]


if __name__ == "__main__":
    main()
