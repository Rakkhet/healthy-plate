"""Pack the reviewed web_multi TRAIN labels into per-cuisine extra domains for scripts/build_joint_dataset.py.

Inputs : data/web_multi/manifest.csv, data/web_multi_labels/<set>/final/labels/*.txt (dropped images have no file)
Output : data/web_multi_splits/<domain>/{images,labels}/, data.yaml, photo_log.csv (location = source group, so
         build_joint_dataset.py holds out whole pages/schools/dataset images for validation)

Domains (by cuisine, from the TRAIN category T01-T16 or the extra folder):
    thai_web  = TRAIN T01-T10, T16 + Food-THAI-400      japanese = T11 + Food-JAPANESE-400
    korean    = T12 + Food-KOREAN-400                    western  = T13, T15 + Food-FAST-FOOD-400
    chinese   = T14 (15 photos: too few for a val split -> no location column, all TRAIN)

    .venv/bin/python scripts/build_web_multi_train.py
    .venv/bin/python scripts/build_joint_dataset.py --extra thai_web=data/web_multi_splits/thai_web \
        --extra japanese=data/web_multi_splits/japanese --extra korean=data/web_multi_splits/korean \
        --extra western=data/web_multi_splits/western --extra chinese=data/web_multi_splits/chinese
"""
from __future__ import annotations

import csv
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/web_multi"
LABELS = ROOT / "data/web_multi_labels"
OUT = ROOT / "data/web_multi_splits"
SET_DOMAIN = {"thai": "thai_web", "japanese": "japanese", "korean": "korean", "fastfood": "western"}
CAT_DOMAIN = {**{f"T{i:02d}": "thai_web" for i in range(1, 11)}, "T16": "thai_web", "T11": "japanese",
              "T12": "korean", "T13": "western", "T15": "western", "T14": "chinese"}
NO_VAL = {"chinese"}


def main():
    rows = [r for r in csv.DictReader(open(SRC / "manifest.csv", encoding="utf-8")) if r["set"] != "test"]
    logs: dict[str, list[dict]] = {}
    for d in set(SET_DOMAIN.values()) | set(CAT_DOMAIN.values()):
        for sub in ("images", "labels"):
            if (OUT / d / sub).exists():
                shutil.rmtree(OUT / d / sub)
            (OUT / d / sub).mkdir(parents=True)
    for r in rows:
        img = SRC / r["file"]
        if not img.exists():                       # moved to _leaks/
            continue
        lab = LABELS / r["set"] / "final/labels" / f"{img.stem}.txt"
        if not lab.exists():                       # dropped in review
            continue
        dom = CAT_DOMAIN[r["category"]] if r["set"] == "train" else SET_DOMAIN[r["set"]]
        shutil.copy2(img, OUT / dom / "images" / img.name)
        shutil.copy2(lab, OUT / dom / "labels" / lab.name)
        logs.setdefault(dom, []).append({"filename": img.name, "location": r["group"], "set": r["set"],
                                         "category": r["category"], "dish": r["dish"], "source": r["source"]})
    for dom, log in sorted(logs.items()):
        (OUT / dom / "data.yaml").write_text("names: [vegetable, carb, protein, fruit, other]\nnc: 5\n")
        cols = [c for c in log[0] if not (dom in NO_VAL and c == "location")]
        with open(OUT / dom / "photo_log.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(log)
        bg = sum(1 for x in log if not (OUT / dom / "labels" / (Path(x["filename"]).stem + ".txt")).read_text().strip())
        print(f"{dom:9s} {len(log):4d} images ({bg} background)  sources {dict(Counter(x['source'] for x in log))}")


if __name__ == "__main__":
    main()
