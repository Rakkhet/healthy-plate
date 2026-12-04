"""Choose the app model on VALIDATION data only, averaged over cuisines/domains (rule fixed in advance).

Domains: FoodSeg val (390 images, Western/Chinese) + every domain in data/healthy_plate_joint/
(Thai val = 50 group-held-out images, plus e.g. the team's photos). Test sets are never read here.

Rule (written before any joint model was trained, 30 Nov 2026):
  1. Main metric = macro Ratio MAE = the mean of each domain's Ratio MAE (every cuisine counts
     the same, however many images it has).
  2. A candidate may replace the reference (first --models entry, the current app model) only if
     it is better on the macro average AND no single domain gets worse by more than 1.0 point.
  3. Otherwise keep the reference. After choosing, score the test sets ONCE more
     (scripts/evaluate_thai.py, team photos with evaluate_wild.py) and report both runs.

Models trained on a domain's val images (e.g. models/healthy_plate_seg_thai.pt saw part of the new
Thai val) are not fair candidates; the script cannot detect this, so do not pass them.

    python scripts/select_model.py --models models/healthy_plate_seg.pt models/healthy_plate_seg_joint_coco.pt \
        models/healthy_plate_seg_joint_base.pt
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
from healthy_plate.groups import CORE_KEYS  # noqa: E402
from healthy_plate.preprocess import load_rgb  # noqa: E402
from healthy_plate.ratio import analyze_label_map  # noqa: E402

MAX_DOMAIN_LOSS = 0.010  # Ratio MAE, i.e. 1.0 percentage point


def domains() -> dict[str, tuple[Path, Path]]:
    out = {"foodseg": (ROOT / "data/healthy_plate/images/val", ROOT / "data/healthy_plate/masks/val")}
    joint = ROOT / "data/healthy_plate_joint"
    for d in sorted(p for p in joint.iterdir() if p.is_dir()) if joint.exists() else []:
        if any((d / "images/val").glob("*.jpg")):
            out[d.name] = (d / "images/val", d / "masks/val")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="first = reference (current app model)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=str(ROOT / "docs/results_selection.json"))
    args = ap.parse_args()
    from healthy_plate.segment import FoodSegmenter

    data = {}
    for name, (imgs, masks) in domains().items():
        items = []
        for p in sorted(imgs.glob("*.jpg")):
            t = analyze_label_map(np.asarray(Image.open(masks / f"{p.stem}.png"))).to_dict()
            if sum(t["areas_px"][k] for k in CORE_KEYS) > 0:
                items.append((t, load_rgb(p, max_side=10_000)))
        data[name] = items
        print(f"domain {name:10s} {len(items)} val images", flush=True)

    res = {"rule": __doc__.split("Rule")[1].split("Models trained")[0].strip(), "models": {}}
    for w in args.models:
        seg = FoodSegmenter(w, device=args.device)
        per = {}
        for name, items in data.items():
            pairs = [(t, analyze_label_map(seg.label_map(rgb)[0]).to_dict()) for t, rgb in items]
            m = task_metrics(pairs)
            m["ratio_mae_ci95"] = bootstrap_ci([ratio_err(t, p) for t, p in pairs])
            per[name] = m
        macro = float(np.mean([m["ratio_mae"] for m in per.values()]))
        res["models"][Path(w).stem] = {"macro_ratio_mae": round(macro, 4), "domains": per}
        print(f"{Path(w).stem:32s} macro {macro:.3f}  " +
              "  ".join(f"{d} {m['ratio_mae']:.3f}" for d, m in per.items()), flush=True)

    ref_name = Path(args.models[0]).stem
    ref = res["models"][ref_name]
    best, why = ref_name, "reference kept (no candidate passed the rule)"
    for name, m in res["models"].items():
        if name == ref_name:
            continue
        worse = {d: round(m["domains"][d]["ratio_mae"] - ref["domains"][d]["ratio_mae"], 4) for d in m["domains"]}
        ok = m["macro_ratio_mae"] < res["models"][best]["macro_ratio_mae"] and max(worse.values()) <= MAX_DOMAIN_LOSS
        m["change_vs_reference"] = worse
        m["passes_rule"] = bool(ok)
        if ok:
            best, why = name, f"lower macro Ratio MAE and no domain worse than {MAX_DOMAIN_LOSS:.3f}"
    res["selected"], res["reason"] = best, why
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"selected: {best} — {why}\nsaved {args.out}")


if __name__ == "__main__":
    main()
