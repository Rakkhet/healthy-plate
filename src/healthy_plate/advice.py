"""Turn a PlateAnalysis into short Thai advice: what to do first, then the numbers.

Each tip is a dict so the web page does not have to guess anything from the text:
    kind    add / cut (change something), ok (leave it), note (good to know)
    group   food group key used for the colour, or "other"
    title   the action, e.g. "เพิ่มผัก"
    detail  one short line of help
    have, want   percent now / percent aimed for (add, cut and ok tips only)
"""
from __future__ import annotations

from .ratio import PlateAnalysis

TOLERANCE = 0.07  # differences smaller than this are "fine"

_ADD = {
    "vegetable": ("เพิ่มผัก", "เช่น ผักสด ผักลวก หรือผัดผัก"),
    "carb": ("เพิ่มข้าวหรือแป้ง", "ถ้าเป็นข้าวกล้องยิ่งดี"),
    "protein": ("เพิ่มโปรตีน", "เช่น ไข่ต้ม ปลา อกไก่ หรือเต้าหู้"),
}
_CUT = {
    "vegetable": ("ผักพอแล้ว", "ไม่ต้องเพิ่ม"),
    "carb": ("ลดข้าวหรือแป้ง", "มื้อหน้าตักน้อยลงหน่อย"),
    "protein": ("ลดโปรตีน", "มื้อหน้าตักเนื้อสัตว์หรือไข่น้อยลงหน่อย"),
}
_UNSCORABLE = {
    "no_food": ("ไม่พบอาหารในรูป", "ลองถ่ายจากด้านบนให้เห็นทั้งจาน"),
    "no_core_food": ("ไม่พบผัก ข้าว หรือโปรตีน", "ลองถ่ายจากด้านบนให้เห็นทั้งจาน"),
    "mostly_other": ("จานนี้ให้คะแนนไม่ได้", "เพราะแยกผัก ข้าว และเนื้อออกจากกันไม่ได้ เช่น พิซซ่า เบอร์เกอร์ หรือแกง"),
    "too_little_food": ("เห็นอาหารเล็กเกินไป", "ลองถ่ายใกล้ขึ้นอีกนิด"),
}


def _tip(kind: str, group: str, title: str, detail: str, **numbers) -> dict:
    return {"kind": kind, "group": group, "title": title, "detail": detail, **numbers}


def advice_items(a: PlateAnalysis) -> list[dict]:
    if not a.scorable:
        tips = [_tip("note", "other", *_UNSCORABLE.get(a.unscorable_reason or "", _UNSCORABLE["no_core_food"]))]
        if a.unscorable_reason == "mostly_other":
            tips.append(_tip("note", "vegetable", "ลองจานที่แยกเป็นส่วน ๆ", "เห็นผัก ข้าว และกับข้าวชัดเจน"))
        return tips

    tips: list[dict] = []
    diffs = {k: a.shares[k] - a.target[k] for k in a.shares}
    for key in sorted(diffs, key=lambda k: -abs(diffs[k])):      # biggest problem first
        if abs(diffs[key]) < TOLERANCE:
            continue
        low = diffs[key] < 0
        kind = "add" if low else ("ok" if key == "vegetable" else "cut")
        tips.append(_tip(kind, key, *(_ADD if low else _CUT)[key],
                         have=round(a.shares[key] * 100), want=round(a.target[key] * 100)))
    tips.sort(key=lambda t: t["kind"] == "ok")                   # "nothing to do" never comes first
    if not tips:
        tips.append(_tip("ok", "vegetable", "จานนี้สัดส่วนดีแล้ว", "มื้อหน้าจัดแบบนี้ได้เลย"))

    if a.food_shares.get("other", 0.0) >= 0.25:
        tips.append(_tip("note", "other", "ของทอด ซอส หรือน้ำแกงเยอะ", "ส่วนนี้ไม่คิดคะแนน คะแนนจึงอาจไม่ตรงนัก"))
    if a.standard == "thai" and a.food_shares.get("fruit", 0.0) > 0:
        tips.append(_tip("note", "fruit", "ผลไม้ไม่นับเป็นผัก", "แต่กินหลังอาหารได้"))
    if a.plate_fill is not None and a.plate_fill > 0.95:
        tips.append(_tip("note", "other", "อาหารเต็มจาน", "มื้อหน้าตักให้พอดีจาน"))
    return tips


def make_advice(a: PlateAnalysis) -> list[str]:
    """The same tips as plain text (saved with each meal)."""
    return [f"{t['title']} {t['detail']}" for t in advice_items(a)]
