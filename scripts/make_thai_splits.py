"""Split the screened Thai photos into TRAIN / TEST without source leakage.

Inputs: the four photo logs in data/{web_thai_test, thfood_thai_test,
complete_meals_test, topview_thai}. Output: data/thai_splits/
    splits.csv                 one row per image: split, set, group, meal_type, ...
    train/images/              copies, ready to upload to the Roboflow TRAIN project
    test_web/images/           web set (review-style angles)
    test_thai/images/          Thai held-out set (mostly top-down)

Rules
* A *group* is everything that may share a source: one shop website, one
  photographer, one review page. A group is never split across TRAIN and TEST.
  THFOOD and Roboflow images come from many different users with no source
  info, so each image is its own group.
* test_web  = the whole web set (planned as a test set from the start), plus
  nothing else; any group that also has photos elsewhere goes to test as well.
* test_thai = groups drawn at random (seeded) per meal type until the target is
  reached; groups larger than MAX_TEST_GROUP are kept for TRAIN.
* Canteen trays all come from one website, so they cannot be tested without
  leakage: all go to TRAIN; tray testing uses the team's own photos.
* Background (empty plate) images go to TRAIN.

    python scripts/make_thai_splits.py
"""
from __future__ import annotations

import csv
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "thai_splits"
SEED = 447
MAX_TEST_GROUP = 6
# test_thai targets: (meal_type, separable) -> number of images
TARGETS = {("plate_meal", "yes"): 36, ("lunch_box", "yes"): 5, ("clean_salad", "yes"): 6,
           ("set_meal", "yes"): 3, ("mixed", "no"): 10}
AGGREGATORS = {"www.wongnai.com", "wongnai.com", "tabelog.com", "www.lemon8-app.com", "pantip.com",
               "th.alongwalker.co", "hilight.kapook.com", "www.tabelog.com"}


def read(set_name: str) -> list[dict]:
    return list(csv.DictReader(open(DATA / set_name / "photo_log.csv", encoding="utf-8")))


def wiki_author(s: str) -> str:
    m = re.search(r"—\s*(.+?)\s*—", s)  # '"title" — Author — licence'
    return (m.group(1) if m else s).strip()


def records() -> list[dict]:
    recs = []
    for r in read("web_thai_test"):
        src = r["source"]
        group = f"img:web:{r['filename']}" if src.startswith("Roboflow") else f"author:{r['author'].strip()}"
        recs.append(dict(set="web", file=DATA / "web_thai_test/images" / r["filename"], group=group,
                         meal_type="plate_meal" if r["separable"] == "yes" else "mixed",
                         separable=r["separable"], dish=r["dish_type"], source=src, permission="licence"))
    for r in read("thfood_thai_test"):
        mt = r["meal_type"] if r["separable"] == "yes" else "mixed"
        recs.append(dict(set="thfood", file=DATA / "thfood_thai_test/images" / r["filename"],
                         group=f"img:thfood:{r['filename']}", meal_type=mt, separable=r["separable"],
                         dish=r["dish_type"], source="THFOOD-100", permission="licence"))
    for r in read("complete_meals_test"):
        group = (f"author:{wiki_author(r['author'])}" if r["source"] == "Wikimedia Commons"
                 else f"img:cm:{r['source_file']}")
        mt = r["meal_type"] if r["separable"] == "yes" else "mixed"
        recs.append(dict(set="complete_meals", file=DATA / "complete_meals_test/images" / r["filename"], group=group,
                         meal_type=mt, separable=r["separable"], dish=r["dish_type"], source=r["source"],
                         permission="licence"))
    for r in read("topview_thai"):
        sub = "images" if r["licence_tier"] == "licensed" else "no_licence_images"
        host = urlparse(r["source_page"]).netloc
        if "github.com" in host or not host:
            group = f"img:tv:{r['source_id'] or r['filename']}"
        elif host in AGGREGATORS:
            group = f"page:{r['source_page']}"
        else:
            group = f"site:{host.removeprefix('www.')}"
        mt = r["meal_type"]
        if r["separable"] == "no" and mt not in ("background",):
            mt = "mixed"
        recs.append(dict(set="topview", file=DATA / "topview_thai" / sub / r["filename"], group=group,
                         meal_type=mt, separable=r["separable"] or "", dish=r["dish_type"], source=r["source"],
                         permission="licence" if r["licence_tier"] == "licensed" else "instructor (internal only)"))
    return recs


def main():
    recs = records()
    by_group = defaultdict(list)
    for r in recs:
        by_group[r["group"]].append(r)

    split = {}
    # 1. web set -> test_web; any group touching it goes to test (no TRAIN contact)
    web_groups = {r["group"] for r in recs if r["set"] == "web"}
    for g in web_groups:
        for r in by_group[g]:
            split[r["file"]] = "test_web" if r["set"] == "web" else "test_thai"

    # 2. trays and background always TRAIN
    for r in recs:
        if r["file"] not in split and r["meal_type"] in ("tray", "background"):
            split[r["file"]] = "train"

    # 3. stratified random group selection for test_thai
    rng = random.Random(SEED)
    have = Counter((r["meal_type"], r["separable"]) for r in recs if split.get(r["file"]) == "test_thai")
    groups = [g for g in by_group if all(r["file"] not in split for r in by_group[g])]
    rng.shuffle(groups)
    for g in groups:
        members = by_group[g]
        if len(members) > MAX_TEST_GROUP:
            continue
        keys = Counter((r["meal_type"], r["separable"]) for r in members)
        if all(k in TARGETS and have[k] + n <= TARGETS[k] for k, n in keys.items()):
            for r in members:
                split[r["file"]] = "test_thai"
            have.update(keys)
    for r in recs:
        split.setdefault(r["file"], "train")

    # 4. leakage check: no group in more than one of {train, test}
    for g, members in by_group.items():
        sides = {"train" if split[r["file"]] == "train" else "test" for r in members}
        assert len(sides) == 1, f"group {g} split across train/test"

    # 5. write
    if OUT.exists():
        shutil.rmtree(OUT)
    rows = []
    for r in recs:
        s = split[r["file"]]
        d = OUT / s / "images"
        d.mkdir(parents=True, exist_ok=True)
        name = f"{r['set']}__{r['file'].name}"
        shutil.copy2(r["file"], d / name)
        rows.append({"split": s, "image": f"{s}/images/{name}", "set": r["set"], "group": r["group"],
                     "meal_type": r["meal_type"], "separable": r["separable"], "dish": r["dish"],
                     "source": r["source"], "permission": r["permission"]})
    rows.sort(key=lambda x: (x["split"], x["image"]))
    with open(OUT / "splits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("images per split:", dict(Counter(r["split"] for r in rows)))
    for s in ("train", "test_web", "test_thai"):
        sub = [r for r in rows if r["split"] == s]
        print(f"\n{s}: {len(sub)} images, {len({r['group'] for r in sub})} groups")
        print("  meal_type:", dict(Counter(r["meal_type"] for r in sub)))
        print("  set:", dict(Counter(r["set"] for r in sub)))
        print("  permission:", dict(Counter(r["permission"] for r in sub)))
    print("\ntest_thai vs targets:", {f"{k[0]}/{k[1]}": f"{have[k]}/{v}" for k, v in TARGETS.items()})


if __name__ == "__main__":
    main()
