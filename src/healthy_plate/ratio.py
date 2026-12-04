"""Area shares and the Plate Balance Score.

The 2:1:1 plate is defined by *area on the plate*, so pixel areas of a top-down
photo are the right quantity to compare (no volume estimation needed).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .groups import CORE_KEYS, GROUPS, STANDARDS

BACKGROUND = 255  # label-map value for "not food"

# When is a 2:1:1 score meaningful? The score only looks at vegetable/carb/protein, so a
# plate that is mostly "other" (pizza, burger, fries, dessert, thick curry) would be
# scored from a few leftover pixels and could look "balanced" by accident. Such plates
# are marked unscorable instead of getting a misleading number.
# Threshold picked on the label distributions of FoodSeg val (5% of plates have
# other >= 50%) and Thai TRAIN (2%), never on test data.
OTHER_MAX_SHARE = 0.50       # other / all food above this -> unscorable
MIN_CORE_FRACTION = 0.005    # core food must cover >= 0.5% of the image (not just specks)
UNSCORABLE_REASONS = ("no_food", "no_core_food", "mostly_other", "too_little_food")


@dataclass
class PlateAnalysis:
    standard: str
    areas_px: dict[str, int]          # every group
    shares: dict[str, float]          # core groups, share of the core food area
    food_shares: dict[str, float]     # every group, share of all food
    target: dict[str, float]
    deviation: float                  # total variation distance, 0..1
    score: int                        # 0..100
    grade: str
    plate_fill: float | None          # food area / plate area
    food_px: int
    scorable: bool = True             # False -> score/grade are not meaningful for this plate
    unscorable_reason: str | None = None  # one of UNSCORABLE_REASONS

    def to_dict(self) -> dict:
        return asdict(self)


def group_areas(label_map: np.ndarray, region: np.ndarray | None = None) -> dict[str, int]:
    """Count pixels per group in an (H,W) label map (group id, 255 = background)."""
    lm = label_map if region is None else np.where(region, label_map, BACKGROUND)
    counts = np.bincount(lm.ravel(), minlength=256)
    return {g.key: int(counts[g.id]) for g in GROUPS}


def core_shares(areas: dict[str, int], fruit_counts_as_vegetable: bool = False) -> dict[str, float]:
    a = dict(areas)
    if fruit_counts_as_vegetable:
        a["vegetable"] = a.get("vegetable", 0) + a.get("fruit", 0)
    total = sum(a[k] for k in CORE_KEYS)
    if total == 0:
        return {k: 0.0 for k in CORE_KEYS}
    return {k: a[k] / total for k in CORE_KEYS}


def max_deviation(target: dict[str, float]) -> float:
    """Largest possible TVD from target: a plate that is 100% of the smallest-target group."""
    return 1.0 - min(target[k] for k in CORE_KEYS)


def balance_score(shares: dict[str, float], target: dict[str, float]) -> tuple[float, int]:
    """Total variation distance (TVD) between shares and target -> (deviation, score 0..100).

    The score is rescaled so 100 = exactly on target and 0 = the worst possible
    plate (e.g. only rice), which for 2:1:1 is TVD 0.75.
    """
    deviation = 0.5 * sum(abs(shares[k] - target[k]) for k in CORE_KEYS)
    return deviation, int(round(100 * max(0.0, 1 - deviation / max_deviation(target))))


def grade_for(score: int) -> str:
    if score >= 85:
        return "A"
    if score >= 70:
        return "B"
    if score >= 55:
        return "C"
    return "D"


def analyze_label_map(label_map: np.ndarray, plate_mask: np.ndarray | None = None,
                      standard: str = "thai") -> PlateAnalysis:
    if standard not in STANDARDS:
        raise ValueError(f"unknown standard {standard!r}; choose from {list(STANDARDS)}")
    std = STANDARDS[standard]
    # Shares use all detected food: a slightly wrong plate outline must not cut food out.
    # Note: shares are ratios of areas, so they are invariant to any affine warp of the
    # image (e.g. a tilted camera far from the plate) — no rectification is needed.
    areas = group_areas(label_map)
    food_px = sum(areas.values())
    shares = core_shares(areas, std["fruit_counts_as_vegetable"])
    if sum(areas[k] for k in CORE_KEYS) == 0:
        deviation, score = 1.0, 0
    else:
        deviation, score = balance_score(shares, std["target"])
    plate_fill = None
    if plate_mask is not None and plate_mask.any():
        food_on_plate = sum(group_areas(label_map, plate_mask).values())
        plate_fill = round(min(1.0, food_on_plate / int(plate_mask.sum())), 4)
    food_shares = {k: (v / food_px if food_px else 0.0) for k, v in areas.items()}
    reason = scorability(areas, int(label_map.size))
    return PlateAnalysis(
        standard=standard,
        areas_px=areas,
        shares={k: round(v, 4) for k, v in shares.items()},
        food_shares={k: round(v, 4) for k, v in food_shares.items()},
        target=dict(std["target"]),
        deviation=round(deviation, 4),
        score=score,
        grade=grade_for(score),
        plate_fill=plate_fill,
        food_px=food_px,
        scorable=reason is None,
        unscorable_reason=reason,
    )


def scorability(areas: dict[str, int], image_px: int) -> str | None:
    """None if the 2:1:1 score is meaningful for these group areas, else the reason."""
    food = sum(areas.values())
    core = sum(areas[k] for k in CORE_KEYS)
    if food == 0:
        return "no_food"
    if core == 0:
        return "no_core_food"
    if areas.get("other", 0) / food > OTHER_MAX_SHARE:
        return "mostly_other"
    if image_px and core / image_px < MIN_CORE_FRACTION:
        return "too_little_food"
    return None
