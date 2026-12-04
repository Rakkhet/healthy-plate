"""Second review pass for TEST labels (4 Dec 2026): photo | current label side by side, then corrections.

The first pass (apply_label_review.py -> final/labels) left many errors. This pass starts from those labels and
writes a separate version, so both can be scored:  <dir>/final/labels (v1)  ->  <dir>/final_v2/{labels,masks}.
No model prediction is shown or used.

    python scripts/relabel_test.py render data/thai_labels/test_thai [v1|v2] [tiles...]   -> <dir>/sheets_<v>/*.jpg
    python scripts/relabel_test.py apply  data/thai_labels/test_thai                      uses <dir>/review_v2.txt

review_v2.txt, one line per photo, every photo must have a line:
    12: ok                                       label is right
    12: 3=c 5=x                                  region 3 -> carb, delete region 5 (numbers from the v1 sheet)
    12: all=x                                    start from scratch
    12: +c:10,20 200,30 180,150                  polygon painted on top
    12: ~c:10,20 200,30 180,150                  polygon painted only where nothing is labelled yet
    12: +p(120,90,30,25)  ~c(...)                ellipse: centre x,y and radii x,y
Rules run left to right. Coordinates are pixels of the 400-px photo tile (grid every 50).
Text after " #" is a comment. Groups: v c p f o, x = delete / erase.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from apply_label_review import ALIAS, items  # noqa: E402
from healthy_plate.groups import GROUP_BY_KEY, GROUPS  # noqa: E402

T = 400
TOKEN = re.compile(r"([+~])([vcpfox])(?:\(([\d,.\s-]+)\)|:((?:\s*-?\d+,-?\d+)+))|(all|\d+)=([vcpfox])")


def gid(k: str) -> int:
    return 255 if k == "x" else GROUP_BY_KEY[ALIAS[k]].id


def read_polys(lab: Path, w: int, h: int):
    out = []
    for line in lab.read_text().splitlines():
        v = line.split()
        if len(v) >= 7:
            out.append((int(v[0]), (np.array(v[1:], float).reshape(-1, 2) * [w, h]).round().astype(np.int32)))
    return out


def paint(polys, w, h):
    m = np.full((h, w), 255, np.uint8)
    for g, p in sorted(polys, key=lambda x: -cv2.contourArea(x[1].astype(np.float32))):
        cv2.fillPoly(m, [p], g)
    return m


def render(d: Path, ver: str, tiles: list[int]):
    out = d / f"sheets_{ver}"
    out.mkdir(exist_ok=True)
    for f in out.glob("*.jpg"):
        f.unlink()
    lab_dir = d / ("final" if ver == "v1" else "final_v2") / "labels"
    cells = []
    for n, it in items(d):
        lab = lab_dir / f"{it['stem']}.txt"
        if not lab.exists() or (tiles and n not in tiles):
            continue
        img = cv2.imread(it["image"])
        s = T / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        polys = read_polys(lab, w, h)
        m = paint(polys, w, h)
        col = img.copy()
        for g in GROUPS:
            col[m == g.id] = g.color_rgb[::-1]
        ov = cv2.addWeighted(col, 0.5, img, 0.5, 0)
        for k, (g, p) in enumerate(polys, 1):
            cv2.polylines(ov, [p], True, (255, 255, 255), 1)
            x = np.zeros((h + 2, w + 2), np.uint8)
            cv2.fillPoly(x, [p + 1], 1)
            cy, cx = np.unravel_index(cv2.distanceTransform(x, cv2.DIST_L2, 3).argmax(), x.shape)
            for c, t in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(ov, f"{k}{GROUPS[g].key[0]}", (int(cx) - 9, int(cy) + 5), 0, 0.5, c, t, cv2.LINE_AA)
        grid = img.copy()
        for v in range(50, T, 50):
            cv2.line(grid, (v, 0), (v, h), (255, 255, 0), 1)
            cv2.line(grid, (0, v), (w, v), (255, 255, 0), 1)
        img = cv2.addWeighted(grid, 0.35, img, 0.65, 0)
        for v in range(100, T, 100):
            for c, t in (((0, 0, 0), 2), ((0, 255, 255), 1)):
                if v < w:
                    cv2.putText(img, str(v), (v + 1, 10), 0, 0.35, c, t, cv2.LINE_AA)
                if v < h:
                    cv2.putText(img, str(v), (1, v - 2), 0, 0.35, c, t, cv2.LINE_AA)
        cell = np.full((h + 18, 2 * T, 3), 25, np.uint8)
        cell[18:, :w] = img
        cell[18:, T:T + w] = ov
        cv2.putText(cell, f"#{n} {it['stem'][:40]}", (4, 13), 0, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cells.append(cell)
    per = 8
    for i in range(0, len(cells), per):
        ch = cells[i:i + per]
        cols = [np.vstack(ch[k::2]) if ch[k::2] else np.zeros((1, 2 * T, 3), np.uint8) for k in (0, 1)]
        H = max(c.shape[0] for c in cols)
        cols = [np.vstack([c, np.zeros((H - c.shape[0], 2 * T, 3), np.uint8)]) for c in cols]
        cv2.imwrite(str(out / f"s_{i // per + 1:02d}.jpg"), np.hstack(cols), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(len(cells), "photos ->", len(list(out.glob("*.jpg"))), "sheets in", out)


def apply(d: Path):
    rules = {}
    for line in (d / "review_v2.txt").read_text().splitlines():
        line = line.split(" #", 1)[0].strip()
        if line and not line.startswith("#"):
            n, r = line.split(":", 1)
            assert int(n) not in rules, f"tile {n} appears twice"
            rules[int(n)] = r.strip()
    todo = {n: it for n, it in items(d) if (d / "final/labels" / f"{it['stem']}.txt").exists()}
    assert set(rules) <= set(todo), f"unknown tiles {sorted(set(rules) - set(todo))}"
    missing = sorted(set(todo) - set(rules))
    for sub in ("labels", "masks"):
        (d / "final_v2" / sub).mkdir(parents=True, exist_ok=True)
    changed = 0
    for n, it in todo.items():
        h, w = cv2.imread(it["image"]).shape[:2]
        s = max(h, w) / T
        polys = read_polys(d / "final/labels" / f"{it['stem']}.txt", w, h)
        before = paint(polys, w, h)
        rule = rules.get(n, "ok")
        toks = [] if rule == "ok" else list(TOKEN.finditer(rule))
        rest = TOKEN.sub("", rule).strip()
        assert rule == "ok" or not rest, f"tile {n}: cannot read '{rest}'"
        for t in toks:                                        # region edits first, they refer to v1 numbers
            if t[5]:
                idx = range(len(polys)) if t[5] == "all" else [int(t[5]) - 1]
                for k in idx:
                    assert 0 <= k < len(polys), f"tile {n}: no region {k + 1}"
                    polys[k] = (gid(t[6]), polys[k][1])
        m = paint([p for p in polys], w, h) if polys else np.full((h, w), 255, np.uint8)
        for t in toks:
            if t[5]:
                continue
            x = np.zeros((h, w), np.uint8)
            if t[3]:
                cx, cy, rx, ry = (float(v) * s for v in t[3].split(","))
                cv2.ellipse(x, (round(cx), round(cy)), (round(rx), round(ry)), 0, 0, 360, 1, -1)
            else:
                pts = np.array([[float(c) * s for c in p.split(",")] for p in t[4].split()]).round().astype(np.int32)
                cv2.fillPoly(x, [pts], 1)
            sel = x == 1
            if t[1] == "~":
                sel &= m == 255
            m[sel] = gid(t[2])
        lines = []
        for g in GROUPS:
            cs, _ = cv2.findContours((m == g.id).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in cs:
                if cv2.contourArea(c) < 0.001 * h * w:
                    continue
                a = cv2.approxPolyDP(c, 0.003 * cv2.arcLength(c, True), True).reshape(-1, 2)
                if len(a) >= 3:
                    lines.append(f"{g.id} " + " ".join(f"{v:.5f}" for v in (a / np.array([w, h])).clip(0, 1).reshape(-1)))
        if rule == "ok":                                      # keep the v1 file byte for byte
            lines = (d / "final/labels" / f"{it['stem']}.txt").read_text().splitlines()
        (d / "final_v2/labels" / f"{it['stem']}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        cv2.imwrite(str(d / "final_v2/masks" / f"{it['stem']}.png"), m if rule != "ok" else before)
        changed += rule != "ok"
    print(d.name, len(todo), "photos,", changed, "changed, no line yet:", missing or "none")


if __name__ == "__main__":
    cmd, d = sys.argv[1], Path(sys.argv[2])
    if cmd == "render":
        rest = sys.argv[3:]
        ver = rest.pop(0) if rest and rest[0] in ("v1", "v2") else "v1"
        render(d, ver, [int(x) for x in rest])
    else:
        apply(d)
