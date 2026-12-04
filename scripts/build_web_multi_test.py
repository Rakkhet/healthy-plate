"""Pack the reviewed web_multi TEST labels into a YOLO-seg folder that scripts/evaluate_wild.py reads.

    data/web_multi_labels/test/final/labels/*.txt  (from apply_label_review.py; dropped images have no file)
 -> data/web_multi_splits/test/{images,labels}/, data.yaml, photo_log.csv (cuisine, category, dish, separable, source)

    .venv/bin/python scripts/build_web_multi_test.py
    .venv/bin/python scripts/evaluate_wild.py data/web_multi_splits/test --log data/web_multi_splits/test/photo_log.csv
Score it ONCE, after the model is chosen on validation.
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/web_multi"
LAB = ROOT / "data/web_multi_labels/test/final/labels"
OUT = ROOT / "data/web_multi_splits/test"

# E1-E9 separable plates, E10-E12 mixed dishes. Cuisine per category, refined per dish below.
CUISINE = {"E01": "thai", "E02": "thai", "E03": "thai", "E04": "thai", "E05": "thai", "E06": "japanese",
           "E07": "korean", "E08": "western", "E09": "chinese", "E10": "thai", "E11": "other", "E12": "fastfood"}
DISH_CUISINE = {"japanese-curry-rice": "japanese", "pasta-mixed": "western", "bibimbap-mixed": "korean",
                "chinese-or-indonesian-fried-rice": "chinese", "thali-or-nasi-lemak": "other"}


def main():
    rows = {r["file"].split("/", 1)[1]: r for r in csv.DictReader(open(SRC / "manifest.csv", encoding="utf-8"))
            if r["set"] == "test"}
    for sub in ("images", "labels"):
        if (OUT / sub).exists():
            shutil.rmtree(OUT / sub)
        (OUT / sub).mkdir(parents=True)
    log = []
    for name, r in sorted(rows.items()):
        stem = Path(name).stem
        lab = LAB / f"{stem}.txt"
        if not lab.exists():          # dropped in review (two plates / shared table)
            continue
        shutil.copy2(SRC / "test" / name, OUT / "images" / name)
        shutil.copy2(lab, OUT / "labels" / lab.name)
        dish = r["dish"].split("_", 1)[-1]
        log.append({"filename": name, "cuisine": DISH_CUISINE.get(dish, CUISINE[r["category"]]),
                    "category": r["category"], "dish": dish,
                    "separable": "no" if r["category"] in ("E10", "E11", "E12") else "yes",
                    "source": r["source"], "licence_status": r["licence_status"]})
    (OUT / "data.yaml").write_text("names: [vegetable, carb, protein, fruit, other]\nnc: 5\n")
    with open(OUT / "photo_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    from collections import Counter
    print(len(log), "test images ->", OUT, dict(Counter(x["cuisine"] for x in log)))


if __name__ == "__main__":
    main()
