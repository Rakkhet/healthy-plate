"""Analyse plate photos from the command line (handy for slides and quick checks).

    python scripts/predict.py photo1.jpg photo2.jpg --out runs/predict
    python scripts/predict.py photos/ --engine baseline

Writes <name>_overlay.png and <name>.json per image and prints a summary.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from healthy_plate.pipeline import HealthyPlate  # noqa: E402
from healthy_plate.preprocess import load_rgb  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--weights", default=str(ROOT / "models/healthy_plate_seg.pt"))
    ap.add_argument("--engine", default="yolo", choices=["yolo", "baseline"])
    ap.add_argument("--plate", default="yoloe", choices=["yoloe", "ellipse", "none"])
    ap.add_argument("--standard", default="thai", choices=["thai", "harvard"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "runs/predict"))
    args = ap.parse_args()

    files: list[Path] = []
    for s in args.inputs:
        p = Path(s)
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS) if p.is_dir() else [p]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    hp = HealthyPlate(args.weights, engine=args.engine, plate_method=args.plate, device=args.device)
    for f in files:
        r = hp.analyze(load_rgb(f), standard=args.standard)
        png = base64.b64decode(r.pop("overlay_png").split(",", 1)[1])
        (out / f"{f.stem}_overlay.png").write_bytes(png)
        (out / f"{f.stem}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False))
        s = r["shares"]
        print(f"{f.name}: score {r['score']} ({r['grade']})  veg {s['vegetable']:.0%}  carb {s['carb']:.0%}  "
              f"protein {s['protein']:.0%}  plate={r['plate']['method'] if r['plate']['found'] else 'not found'}")
        for tip in r["advice"]:
            print("   -", tip)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
