"""Food-group segmentation with an Ultralytics YOLO26-seg model."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .groups import GROUPS
from .ratio import BACKGROUND


@dataclass
class Instance:
    group: str
    confidence: float
    area_px: int


def trained_imgsz(model, default: int = 640) -> int:
    """Image size stored in an Ultralytics checkpoint's training arguments."""
    ckpt = getattr(model, "ckpt", None) or {}
    args = ckpt.get("train_args") or {}
    size = args.get("imgsz") or getattr(model, "overrides", {}).get("imgsz")
    if isinstance(size, (list, tuple)):
        size = max(size)
    return int(size) if size else default


class FoodSegmenter:
    def __init__(self, weights: str | Path, conf: float = 0.25, imgsz: int | None = None, device: str | None = None):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.conf = conf
        # Predict at the size the model was trained at (448 on the Mac run, 640 on Colab).
        self.imgsz = imgsz or trained_imgsz(self.model)
        self.device = device
        names = getattr(self.model, "names", None) or {}
        expected = {g.id: g.key for g in GROUPS}
        if names and {int(k): v for k, v in names.items()} != expected:
            raise ValueError(f"model classes {names} do not match food groups {expected}")

    def label_map(self, rgb: np.ndarray) -> tuple[np.ndarray, list[Instance]]:
        """Return an (H,W) uint8 map of group ids (255 = not food) and the instances.

        Where instance masks overlap, the more confident instance wins.
        Ultralytics treats numpy input as BGR, so convert first.
        """
        h, w = rgb.shape[:2]
        res = self.model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), conf=self.conf, imgsz=self.imgsz,
                                 retina_masks=True, device=self.device, verbose=False)[0]
        lm = np.full((h, w), BACKGROUND, np.uint8)
        instances: list[Instance] = []
        if res.masks is None or len(res.masks) == 0:
            return lm, instances
        masks = res.masks.data.cpu().numpy() > 0.5
        cls = res.boxes.cls.cpu().numpy().astype(int)
        conf = res.boxes.conf.cpu().numpy()
        for i in np.argsort(conf):  # ascending: the most confident is written last
            m = masks[i]
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            lm[m] = cls[i]
            instances.append(Instance(GROUPS[cls[i]].key, round(float(conf[i]), 3), int(m.sum())))
        instances.sort(key=lambda x: -x.confidence)
        return lm, instances
