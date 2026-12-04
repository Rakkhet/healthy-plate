"""Train the Healthy Plate food-group segmentation model (YOLO26-seg).

Defaults are sized for an Apple M1 with 8 GB RAM. On a CUDA GPU (e.g. Colab),
use --device 0 --batch 16 --imgsz 640.

Examples:
    python scripts/train.py                                  # full run
    python scripts/train.py --epochs 1 --fraction 0.05 --name smoke
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback for ops MPS lacks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n-seg.pt")
    ap.add_argument("--data", default=str(ROOT / "data/healthy_plate/data.yaml"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--name", default="foodgroups_n512")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        fraction=args.fraction,
        patience=args.patience,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        resume=args.resume,
        cos_lr=True,
        # colour jitter matters: restaurant lighting varies a lot
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        degrees=10.0, flipud=0.5, fliplr=0.5,  # plates have no "up" when seen from above
        plots=True,
        seed=447,
        deterministic=False,
    )
    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    if best.exists():
        (ROOT / "models").mkdir(exist_ok=True)
        shutil.copy2(best, ROOT / "models" / "healthy_plate_seg.pt")
        print(f"copied {best} -> models/healthy_plate_seg.pt")


if __name__ == "__main__":
    main()
