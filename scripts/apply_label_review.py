"""Review label proposals: render numbered overlays, then apply corrections.

1) Render review sheets (3x3 tiles, each region numbered, coloured by group):
       python scripts/apply_label_review.py render data/thai_labels/train
2) Write corrections in <dir>/review.txt, one line per image that needs a fix:
       <n>: 3=carb 5=x          region 3 -> carb, delete region 5
       <n>: drop                labels unusable (drop image from the split)
       <n>: all=protein         every region -> protein
       <n>: +c@230,185          add a missing region: SAM segments the food at tile
                                pixel (x,y) on the review sheet and labels it carb
       <n>: +c@180,150,300,260  same with a box (x1,y1,x2,y2) - more reliable; clipped to the box
       <n>: +c~@180,150,300,260 add only where nothing is labelled yet (e.g. rice around meat)
   <n> is the tile number printed on the sheet. Images without a line are accepted.
   Groups: v=vegetable c=carb p=protein f=fruit o=other x=delete
3) Apply -> <dir>/final/labels/*.txt (YOLO-seg) + <dir>/final/review_log.csv
       python scripts/apply_label_review.py apply data/thai_labels/train
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from healthy_plate.groups import GROUP_BY_KEY, GROUPS  # noqa: E402

ALIAS = {"v": "vegetable", "c": "carb", "p": "protein", "f": "fruit", "o": "other"}


def items(d: Path) -> list[tuple[int, dict]]:
    files = sorted((d / "instances").glob("*.json"))
    return [(i + 1, json.loads(f.read_text()) | {"stem": f.stem}) for i, f in enumerate(files)]


def render(d: Path, tile: int = 420):
    out = d / "sheets"
    out.mkdir(exist_ok=True)
    for f in out.glob("*.jpg"):
        f.unlink()
    tiles = []
    for n, it in items(d):
        img = cv2.imread(it["image"])
        h, w = img.shape[:2]
        s = tile / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        ov = img.copy()
        for k, inst in enumerate(it["instances"], 1):
            col = GROUPS[inst["group"]].color_rgb[::-1]
            for p in inst["polys"]:
                pts = (np.array(p, float) * s).astype(np.int32)
                cv2.fillPoly(ov, [pts], col)
        img = cv2.addWeighted(ov, 0.38, img, 0.62, 0)
        for k, inst in enumerate(it["instances"], 1):
            col = GROUPS[inst["group"]].color_rgb[::-1]
            for p in inst["polys"]:
                cv2.polylines(img, [(np.array(p, float) * s).astype(np.int32)], True, col, 2)
            big = max(inst["polys"], key=lambda p: cv2.contourArea(np.array(p, np.float32)))
            m = cv2.moments((np.array(big, float) * s).astype(np.float32))
            cx, cy = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])) if m["m00"] else tuple(
                (np.array(big[0]) * s).astype(int))
            tag = f"{k}{GROUPS[inst['group']].key[0]}"
            cv2.putText(img, tag, (cx - 12, cy + 6), 0, 0.6, (0, 0, 0), 4)
            cv2.putText(img, tag, (cx - 12, cy + 6), 0, 0.6, (255, 255, 255), 2)
        t = np.full((tile, tile, 3), 30, np.uint8)
        t[:img.shape[0], :img.shape[1]] = img
        cv2.rectangle(t, (0, 0), (tile, 22), (0, 0, 0), -1)
        cv2.putText(t, f"#{n} {it['stem'][:30]}", (4, 16), 0, 0.5, (0, 255, 255), 1)
        tiles.append(t)
    for s0 in range(0, len(tiles), 9):
        ch = tiles[s0:s0 + 9] + [np.zeros((tile, tile, 3), np.uint8)] * (9 - len(tiles[s0:s0 + 9]))
        grid = np.vstack([np.hstack(ch[i:i + 3]) for i in range(0, 9, 3)])
        cv2.imwrite(str(out / f"s_{s0 // 9 + 1:02d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 82])
    print(len(tiles), "images ->", len(list(out.glob('*.jpg'))), "sheets in", out)


_SAM = None


def sam_mask(it: dict, *xy: int, tile: int = 420):
    """SAM mask (H,W bool) for a click at tile coords (tx,ty) on the review sheet."""
    global _SAM
    if _SAM is None:
        from ultralytics import SAM

        _SAM = SAM(str(ROOT / "models" / "mobile_sam.pt"))
    img = cv2.imread(it["image"])
    h, w = img.shape[:2]
    s = tile / max(h, w)
    v = [int(c / s) for c in xy]
    if len(v) == 4:  # box prompt is far more reliable than a single click
        v = [max(0, min(v[0], w - 1)), max(0, min(v[1], h - 1)), max(0, min(v[2], w - 1)), max(0, min(v[3], h - 1))]
        r = _SAM.predict(img, bboxes=[v], verbose=False)[0]
        if r.masks is None:
            return None
        m = r.masks.data[0].cpu().numpy() > 0.5
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        box = np.zeros((h, w), bool)
        box[v[1]:v[3] + 1, v[0]:v[2] + 1] = True
        return m & box                                            # never leak outside the box
    else:
        x, y = v
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError(f"{it['stem']}: point {xy} is outside the image")
        r = _SAM.predict(img, points=[[x, y]], labels=[1], verbose=False)[0]
    if r.masks is None:
        return None
    m = r.masks.data[0].cpu().numpy() > 0.5
    if m.shape != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return m


def parse_review(path: Path) -> dict[int, str]:
    rules = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.split("  #", 1)[0].strip()
            if line.startswith("#"):
                continue
            if not line:
                continue
            n, rule = line.split(":", 1)
            rules[int(n)] = rule.strip()
    return rules


def apply(d: Path):
    rules = parse_review(d / "review.txt")
    allit = items(d)
    known = {n for n, _ in allit}
    bad = set(rules) - known
    assert not bad, f"review.txt refers to unknown tiles {sorted(bad)}"
    out = d / "final" / "labels"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.txt"):
        f.unlink()
    log = []
    for n, it in allit:
        rule = rules.get(n, "")
        inst = [dict(x) for x in it["instances"]]
        status = "accepted" if not rule else "corrected"
        if rule == "drop":
            log.append({"tile": n, "image": it["stem"], "status": "dropped", "rule": rule})
            continue
        adds = []
        for tok in rule.split():
            if tok.startswith("+"):
                g, xy = tok[1:].split("@")
                gaps_only = g.endswith("~")
                g = g.rstrip("~")
                adds.append((ALIAS.get(g, g), tuple(int(v) for v in xy.split(",")), gaps_only))
                continue
            k, v = tok.split("=")
            v = ALIAS.get(v, v)
            if k == "all":
                for x in inst:
                    x["group"] = None if v == "x" else GROUP_BY_KEY[v].id
                continue
            k = int(k)
            assert 1 <= k <= len(inst), f"tile {n}: region {k} does not exist ({len(inst)} regions)"
            inst[k - 1]["group"] = None if v == "x" else GROUP_BY_KEY[v].id
        inst = [x for x in inst if x["group"] is not None]
        w, h = it["w"], it["h"]
        lm = np.full((h, w), 255, np.uint8)
        for x in sorted(inst, key=lambda x: x["conf"]):          # most confident painted last
            for p in x["polys"]:
                cv2.fillPoly(lm, [np.array(p, np.int32)], int(x["group"]))
        for gkey, xy, gaps_only in adds:                          # SAM-added regions on top
            m = sam_mask(it, *xy)
            if m is not None:
                if gaps_only:                                     # "+c~@..." only fills unlabelled pixels
                    m &= lm == 255
                lm[m] = GROUP_BY_KEY[gkey].id
        lines = []
        for g in GROUPS:
            cs, _ = cv2.findContours((lm == g.id).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in cs:
                if cv2.contourArea(c) < 0.001 * h * w:
                    continue
                a = cv2.approxPolyDP(c, 0.003 * cv2.arcLength(c, True), True).reshape(-1, 2)
                if len(a) >= 3:
                    xy = (a / np.array([w, h])).clip(0, 1).reshape(-1)
                    lines.append(f"{g.id} " + " ".join(f"{v:.5f}" for v in xy))
        (out / f"{it['stem']}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        log.append({"tile": n, "image": it["stem"], "status": status if lines else "background (no food)", "rule": rule})
    with open(d / "final" / "review_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tile", "image", "status", "rule"])
        w.writeheader()
        w.writerows(log)
    from collections import Counter

    print(d.name, dict(Counter(r["status"] for r in log)))


def check(d: Path, tiles: list[int] | None = None, tile: int = 420):
    """Render final labels (after corrections) for the given tile numbers."""
    allit = dict(items(d))
    tiles = tiles or sorted(allit)
    ims = []
    for n in tiles:
        it = allit[n]
        lab = d / "final" / "labels" / f"{it['stem']}.txt"
        img = cv2.imread(it["image"])
        h, w = img.shape[:2]
        s = tile / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)))
        ov = img.copy()
        if lab.exists():
            for line in lab.read_text().splitlines():
                v = line.split()
                pts = (np.array(v[1:], float).reshape(-1, 2) * [img.shape[1], img.shape[0]]).astype(np.int32)
                cv2.fillPoly(ov, [pts], GROUPS[int(v[0])].color_rgb[::-1])
            img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
            for line in lab.read_text().splitlines():
                v = line.split()
                pts = (np.array(v[1:], float).reshape(-1, 2) * [img.shape[1], img.shape[0]]).astype(np.int32)
                col = GROUPS[int(v[0])].color_rgb[::-1]
                cv2.polylines(img, [pts], True, (255, 255, 255), 3)
                cv2.polylines(img, [pts], True, col, 2)
                c = pts.mean(0).astype(int)
                cv2.putText(img, GROUPS[int(v[0])].key[0], tuple(c), 0, 0.7, (0, 0, 0), 4)
                cv2.putText(img, GROUPS[int(v[0])].key[0], tuple(c), 0, 0.7, (255, 255, 255), 2)
        t = np.full((tile, tile, 3), 30, np.uint8)
        t[:img.shape[0], :img.shape[1]] = img
        cv2.putText(t, f"#{n}" + ("" if lab.exists() else " DROPPED"), (4, 18), 0, 0.6, (0, 255, 255), 2)
        ims.append(t)
    while len(ims) % 4:
        ims.append(np.zeros((tile, tile, 3), np.uint8))
    out = d / "final" / "check.jpg"
    cv2.imwrite(str(out), np.vstack([np.hstack(ims[i:i + 4]) for i in range(0, len(ims), 4)]))
    print("wrote", out)


if __name__ == "__main__":
    cmd, d = sys.argv[1], Path(sys.argv[2])
    if cmd == "render":
        render(d)
    elif cmd == "apply":
        apply(d)
    else:
        check(d, [int(x) for x in sys.argv[3:]] or None)
