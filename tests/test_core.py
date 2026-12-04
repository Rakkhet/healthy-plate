import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from healthy_plate.advice import advice_items, make_advice  # noqa: E402
from healthy_plate.baseline import baseline_label_map  # noqa: E402
from healthy_plate.groups import FOODSEG103_NAMES, FOODSEG103_TO_GROUP, GROUP_BY_KEY, foodseg_lookup_table  # noqa: E402
from healthy_plate.plate import detect_plate_ellipse  # noqa: E402
from healthy_plate.ratio import BACKGROUND, analyze_label_map, balance_score, grade_for  # noqa: E402
from healthy_plate.storage import MealStore  # noqa: E402

VEG, CARB, PROT, FRUIT, OTHER = (GROUP_BY_KEY[k].id for k in ("vegetable", "carb", "protein", "fruit", "other"))


def plate_map(veg: int, carb: int, prot: int, fruit: int = 0, other: int = 0, h: int = 100) -> np.ndarray:
    """Columns of each group, widths in pixels, height h."""
    parts = [(VEG, veg), (CARB, carb), (PROT, prot), (FRUIT, fruit), (OTHER, other)]
    width = sum(w for _, w in parts) + 20
    lm = np.full((h, width), BACKGROUND, np.uint8)
    x = 10
    for gid, w in parts:
        lm[:, x:x + w] = gid
        x += w
    return lm


# ---------- mapping ----------
def test_every_foodseg_class_is_mapped_once():
    assert len(FOODSEG103_NAMES) == 104
    assert sorted(FOODSEG103_TO_GROUP) == list(range(1, 104))
    lut = foodseg_lookup_table()
    assert lut[0] == 255  # background is not food
    assert lut[FOODSEG103_NAMES.index("rice")] == CARB
    assert lut[FOODSEG103_NAMES.index("potato")] == CARB      # Harvard: potato is not a vegetable
    assert lut[FOODSEG103_NAMES.index("broccoli")] == VEG
    assert lut[FOODSEG103_NAMES.index("tofu")] == PROT
    assert lut[FOODSEG103_NAMES.index("french fries")] == OTHER


# ---------- score ----------
def test_perfect_211_plate_scores_100():
    a = analyze_label_map(plate_map(200, 100, 100))
    assert a.shares == {"vegetable": 0.5, "carb": 0.25, "protein": 0.25}
    assert a.score == 100 and a.grade == "A"


def test_rice_heavy_plate_scores_low():
    a = analyze_label_map(plate_map(0, 300, 100))
    # shares 0/0.75/0.25 vs 0.5/0.25/0.25 -> TVD 0.5 -> score 100*(1-0.5/0.75) = 33
    assert a.deviation == pytest.approx(0.5)
    assert a.score == 33 and a.grade == "D"


def test_only_rice_scores_zero_and_only_veg_is_not_zero():
    assert analyze_label_map(plate_map(0, 300, 0)).score == 0      # worst possible plate
    assert analyze_label_map(plate_map(300, 0, 0)).score == 33     # TVD 0.5: bad, but better than only rice


def test_fruit_and_other_do_not_change_thai_shares():
    a = analyze_label_map(plate_map(200, 100, 100, fruit=80, other=50))
    assert a.score == 100
    assert a.food_shares["fruit"] > 0 and a.food_shares["other"] > 0


def test_harvard_counts_fruit_as_vegetable():
    a = analyze_label_map(plate_map(100, 100, 100, fruit=100), standard="harvard")
    assert a.shares["vegetable"] == pytest.approx(0.5)
    assert a.score == 100


def test_empty_plate():
    a = analyze_label_map(np.full((50, 50), BACKGROUND, np.uint8))
    assert a.score == 0 and a.food_px == 0
    assert "ไม่พบ" in make_advice(a)[0]


def test_unknown_standard_rejected():
    with pytest.raises(ValueError):
        analyze_label_map(plate_map(1, 1, 1), standard="keto")


def test_plate_fill_counts_only_food_on_plate():
    lm = plate_map(200, 100, 100)
    plate = np.zeros_like(lm, bool)
    plate[:, :] = True
    a = analyze_label_map(lm, plate)
    assert a.plate_fill == pytest.approx(400 / lm.shape[1], abs=1e-3)


def test_balance_score_and_grades():
    t = {"vegetable": 0.5, "carb": 0.25, "protein": 0.25}
    assert balance_score(t, t) == (0.0, 100)
    assert [grade_for(s) for s in (90, 75, 60, 40)] == ["A", "B", "C", "D"]


def test_shares_invariant_to_affine_warp():
    """Why no rectification is needed: an affine warp scales all areas equally."""
    lm = plate_map(200, 100, 100, h=120)
    M = np.array([[1.0, 0.3, 5], [0.0, 0.6, 3]], np.float32)  # shear + squash (tilted camera)
    warped = cv2.warpAffine(lm, M, (lm.shape[1] + 60, lm.shape[0]), flags=cv2.INTER_NEAREST,
                            borderValue=BACKGROUND)
    a, b = analyze_label_map(lm), analyze_label_map(warped)
    for k in a.shares:
        assert b.shares[k] == pytest.approx(a.shares[k], abs=0.01)


# ---------- advice ----------
def test_advice_says_add_vegetables_when_missing():
    tips = make_advice(analyze_label_map(plate_map(50, 200, 150)))
    assert tips[0].startswith("เพิ่มผัก")


def test_advice_items_carry_the_numbers_and_start_with_an_action():
    items = advice_items(analyze_label_map(plate_map(50, 200, 150)))
    assert items[0] | {"detail": ""} == {"kind": "add", "group": "vegetable", "title": "เพิ่มผัก", "detail": "",
                                         "have": 12, "want": 50}
    # far too many vegetables: the first tip is still something to do, "ผักพอแล้ว" comes later
    items = advice_items(analyze_label_map(plate_map(360, 20, 20)))
    assert [t["kind"] for t in items] == ["add", "add", "ok"]


def test_advice_praises_balanced_plate():
    assert "สัดส่วนดีแล้ว" in make_advice(analyze_label_map(plate_map(200, 100, 100)))[0]


# ---------- plate ----------
def test_ellipse_plate_detection_on_synthetic_photo():
    img = np.full((480, 640, 3), (90, 60, 40), np.uint8)          # brown table
    cv2.ellipse(img, ((320, 240), (460, 330), 10), (245, 245, 245), -1)  # tilted white plate
    cv2.circle(img, (280, 230), 60, (60, 160, 60), -1)                     # some food
    r = detect_plate_ellipse(img)
    assert r.found and r.method == "ellipse"
    (cx, cy), (w, h), _ = r.ellipse
    assert abs(cx - 320) < 15 and abs(cy - 240) < 15
    assert abs(max(w, h) - 460) < 30 and abs(min(w, h) - 330) < 30


def test_no_plate_on_noise():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (300, 300, 3), np.uint8)
    assert not detect_plate_ellipse(img).found


# ---------- baseline ----------
def test_baseline_separates_green_white_brown():
    img = np.full((200, 300, 3), 250, np.uint8)                   # white plate
    img[:, :100] = (60, 170, 60)                                   # green -> vegetable
    img[:, 100:200] = (235, 225, 200)                              # cream -> rice? (low sat, bright)
    img[:, 200:] = (120, 50, 30)                                   # brown/red -> protein
    lm = baseline_label_map(img, k=4)
    assert np.median(lm[:, 10:90]) == VEG
    assert np.median(lm[:, 210:290]) == PROT


# ---------- storage ----------
def test_meal_store_roundtrip(tmp_path):
    store = MealStore(tmp_path / "h.sqlite")
    res = {"standard": "thai", "score": 80, "grade": "B",
           "shares": {"vegetable": 0.4, "carb": 0.3, "protein": 0.3},
           "food_shares": {"vegetable": 0.4}, "advice": ["ผักยังขาด"]}
    now = datetime(2026, 11, 29, 12, 0)
    store.add(res, when=now - timedelta(days=1))
    mid = store.add({**res, "score": 60, "grade": "C"}, when=now)
    assert [m["score"] for m in store.list()] == [60, 80]
    s = store.weekly_summary(now=now)
    assert s["meals"] == 2 and s["avg_score"] == 70.0 and len(s["by_day"]) == 2
    assert store.delete(mid) and not store.delete(mid)


# --- unscorable plates (score would be misleading) ---------------------------------------

def test_mostly_other_plate_is_unscorable():
    # burger/pizza plate: 90% "other", a little lettuce, bread and meat
    a = analyze_label_map(plate_map(20, 10, 10, other=360))
    assert not a.scorable and a.unscorable_reason == "mostly_other"
    tips = make_advice(a)
    assert "ให้คะแนนไม่ได้" in tips[0] and not any(t.startswith(("เพิ่ม", "ลด")) for t in tips)


def test_normal_plates_stay_scorable():
    assert analyze_label_map(plate_map(200, 100, 100)).scorable
    # other below the limit -> still scored, with a warning in the advice
    a = analyze_label_map(plate_map(200, 100, 100, other=300))
    assert a.scorable and any("ไม่คิดคะแนน" in t for t in make_advice(a))


def test_no_core_food_and_specks_are_unscorable():
    assert analyze_label_map(plate_map(0, 0, 0, fruit=200)).unscorable_reason == "no_core_food"
    assert analyze_label_map(np.full((50, 50), BACKGROUND, np.uint8)).unscorable_reason == "no_food"
    lm = np.full((1000, 1000), BACKGROUND, np.uint8)
    lm[:20, :50] = VEG  # 0.1% of the image
    assert analyze_label_map(lm).unscorable_reason == "too_little_food"


def test_weekly_summary_skips_unscorable_meals(tmp_path):
    store = MealStore(tmp_path / "h.sqlite")
    res = {"standard": "thai", "score": 80, "grade": "B",
           "shares": {"vegetable": 0.4, "carb": 0.3, "protein": 0.3},
           "food_shares": {"vegetable": 0.4}, "advice": ["x"]}
    now = datetime(2026, 11, 30, 12, 0)
    store.add(res, when=now)
    store.add({**res, "score": 90, "scorable": False}, when=now)
    s = store.weekly_summary(now=now)
    assert s["meals"] == 1 and s["unscorable"] == 1 and s["avg_score"] == 80.0
    assert [m["scorable"] for m in store.list()] == [False, True]


def test_old_history_database_is_migrated(tmp_path):
    import sqlite3

    db = tmp_path / "old.sqlite"
    with sqlite3.connect(db) as c:  # schema before the scorable column existed
        c.execute("CREATE TABLE meals (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,"
                  " standard TEXT NOT NULL, score INTEGER NOT NULL, grade TEXT NOT NULL, shares TEXT NOT NULL,"
                  " food_shares TEXT NOT NULL, advice TEXT NOT NULL, thumb TEXT)")
        c.execute("INSERT INTO meals VALUES (1,'2026-11-30T12:00:00','thai',70,'B','{\"vegetable\":0.4,"
                  "\"carb\":0.3,\"protein\":0.3}','{}','[]',NULL)")
    store = MealStore(db)
    assert store.list()[0]["scorable"] is True
