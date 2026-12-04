"""Food groups used by Healthy Plate and the FoodSeg103 -> food-group mapping.

The model predicts *food groups*, not dish names, so it generalises to dishes it
has never seen. Group ids are the YOLO class ids.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Group:
    id: int
    key: str
    name_th: str
    name_en: str
    color_rgb: tuple[int, int, int]


GROUPS: tuple[Group, ...] = (
    Group(0, "vegetable", "ผัก", "Vegetables", (76, 154, 42)),
    Group(1, "carb", "ข้าว-แป้ง", "Rice & starch", (224, 169, 42)),
    Group(2, "protein", "โปรตีน", "Protein", (42, 120, 214)),
    Group(3, "fruit", "ผลไม้", "Fruit", (208, 80, 138)),
    Group(4, "other", "อื่น ๆ", "Other", (120, 120, 132)),
)
GROUP_BY_KEY = {g.key: g for g in GROUPS}
GROUP_KEYS = [g.key for g in GROUPS]
CORE_KEYS = ("vegetable", "carb", "protein")  # the three parts of the 2:1:1 plate

# Target shares of the food area. Thai 2:1:1 (Department of Health / ThaiHealth):
# vegetables 2 parts, rice/starch 1 part, protein 1 part. Harvard Healthy Eating
# Plate: vegetables+fruit 1/2, whole grains 1/4, protein 1/4.
STANDARDS: dict[str, dict] = {
    "thai": {
        "label": "จานสุขภาพ 2:1:1",
        "target": {"vegetable": 0.50, "carb": 0.25, "protein": 0.25},
        "fruit_counts_as_vegetable": False,
    },
    "harvard": {
        "label": "Harvard Healthy Eating Plate",
        "target": {"vegetable": 0.50, "carb": 0.25, "protein": 0.25},
        "fruit_counts_as_vegetable": True,
    },
}

# FoodSeg103 ingredient id -> group key. id 0 (background) is not food.
# Decisions worth defending:
#   * potato, corn -> carb (starchy; Harvard explicitly does not count potato as a vegetable)
#   * french fries, pizza, burger, pie, desserts, drinks, sauce, soup -> other
#   * nuts, beans, soy, tofu, egg -> protein
#   * pumpkin, mushrooms, seaweed -> vegetable; olives, avocado -> fruit
FOODSEG103_NAMES = [
    "background", "candy", "egg tart", "french fries", "chocolate", "biscuit", "popcorn",
    "pudding", "ice cream", "cheese butter", "cake", "wine", "milkshake", "coffee", "juice",
    "milk", "tea", "almond", "red beans", "cashew", "dried cranberries", "soy", "walnut",
    "peanut", "egg", "apple", "date", "apricot", "avocado", "banana", "strawberry", "cherry",
    "blueberry", "raspberry", "mango", "olives", "peach", "lemon", "pear", "fig", "pineapple",
    "grape", "kiwi", "melon", "orange", "watermelon", "steak", "pork", "chicken duck",
    "sausage", "fried meat", "lamb", "sauce", "crab", "fish", "shellfish", "shrimp", "soup",
    "bread", "corn", "hamburg", "pizza", "hanamaki baozi", "wonton dumplings", "pasta",
    "noodles", "rice", "pie", "tofu", "eggplant", "potato", "garlic", "cauliflower", "tomato",
    "kelp", "seaweed", "spring onion", "rape", "ginger", "okra", "lettuce", "pumpkin",
    "cucumber", "white radish", "carrot", "asparagus", "bamboo shoots", "broccoli",
    "celery stick", "cilantro mint", "snow peas", "cabbage", "bean sprouts", "onion", "pepper",
    "green beans", "French beans", "king oyster mushroom", "shiitake", "enoki mushroom",
    "oyster mushroom", "white button mushroom", "salad", "other ingredients",
]

_OTHER = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 52, 57, 60, 61, 67, 103]
_PROTEIN = [17, 18, 19, 21, 22, 23, 24, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56, 68]
_FRUIT = [20, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45]
_CARB = [58, 59, 62, 63, 64, 65, 66, 70]
_VEGETABLE = list(range(69, 70)) + list(range(71, 103))

FOODSEG103_TO_GROUP: dict[int, str] = {}
for _ids, _key in ((_OTHER, "other"), (_PROTEIN, "protein"), (_FRUIT, "fruit"),
                   (_CARB, "carb"), (_VEGETABLE, "vegetable")):
    for _i in _ids:
        if _i in FOODSEG103_TO_GROUP:
            raise ValueError(f"FoodSeg103 id {_i} mapped twice")
        FOODSEG103_TO_GROUP[_i] = _key


def foodseg_lookup_table():
    """Return a 256-entry uint8 LUT: FoodSeg103 id -> group id, 255 = not food."""
    import numpy as np

    lut = np.full(256, 255, dtype=np.uint8)
    for fid, key in FOODSEG103_TO_GROUP.items():
        lut[fid] = GROUP_BY_KEY[key].id
    return lut
