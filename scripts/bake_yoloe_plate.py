"""Create models/yoloe-26s-plate.pt: YOLOE-26 with the plate prompts baked in.

Run once (downloads yoloe-26s-seg.pt and the ~242 MB MobileCLIP text encoder).
After baking, the app needs neither the text encoder nor internet access.

    python scripts/bake_yoloe_plate.py
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ["plate", "bowl", "food tray", "lunch box"]

if __name__ == "__main__":
    os.chdir(ROOT / "models")  # keep downloaded files inside models/
    from ultralytics import YOLO

    model = YOLO("yoloe-26s-seg.pt")
    model.set_classes(PROMPTS)
    model.save("yoloe-26s-plate.pt")
    print("saved", ROOT / "models" / "yoloe-26s-plate.pt", YOLO("yoloe-26s-plate.pt").names)
