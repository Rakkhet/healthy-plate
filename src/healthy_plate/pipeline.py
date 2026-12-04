"""End-to-end analysis: image -> plate -> food groups -> shares -> score -> advice."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .advice import advice_items, make_advice
from .baseline import baseline_label_map
from .groups import GROUPS, STANDARDS
from .plate import DEFAULT_PLATE_WEIGHTS, PlateResult, YoloePlateDetector, detect_plate
from .preprocess import encode_png_b64
from .ratio import BACKGROUND, analyze_label_map


def render_overlay(rgb: np.ndarray, label_map: np.ndarray, plate: PlateResult | None, alpha: float = 0.5) -> np.ndarray:
    out = rgb.copy()
    color = np.zeros_like(rgb)
    for g in GROUPS:
        color[label_map == g.id] = g.color_rgb
    food = label_map != BACKGROUND
    out[food] = (out[food] * (1 - alpha) + color[food] * alpha).astype(np.uint8)
    for g in GROUPS:
        m = (label_map == g.id).astype(np.uint8)
        if m.any():
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, (255, 255, 255), max(1, rgb.shape[1] // 400))
    if plate is not None and plate.ellipse is not None:
        cv2.ellipse(out, plate.ellipse, (255, 255, 255), max(2, rgb.shape[1] // 250), cv2.LINE_AA)
    elif plate is not None and plate.found:
        contours, _ = cv2.findContours(plate.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 255), max(2, rgb.shape[1] // 250), cv2.LINE_AA)
    return out


class HealthyPlate:
    """Load once, call ``analyze`` per image.

    engine="yolo" uses the trained food-group model; engine="baseline" uses the
    HSV + K-means baseline (E0) so the app still runs without trained weights.
    """

    def __init__(self, weights: str | Path | None = None, engine: str = "yolo", plate_method: str = "yoloe",
                 conf: float = 0.25, device: str | None = None, plate_weights: str | Path | None = None):
        self.engine = engine
        self.plate_method = plate_method
        self.warnings: list[str] = []
        self.segmenter = None
        self.yoloe = None
        if engine == "yolo":
            if weights is None or not Path(weights).exists():
                raise FileNotFoundError(f"model weights not found: {weights}")
            from .segment import FoodSegmenter

            self.segmenter = FoodSegmenter(weights, conf=conf, device=device)
        elif engine != "baseline":
            raise ValueError("engine must be 'yolo' or 'baseline'")
        if plate_method == "yoloe":
            pw = Path(plate_weights) if plate_weights else DEFAULT_PLATE_WEIGHTS
            if pw.exists():
                self.yoloe = YoloePlateDetector(pw)
            else:  # keep the app usable without the extra model
                self.plate_method = "ellipse"
                self.warnings.append(f"{pw.name} not found; using the ellipse plate detector")

    def analyze(self, rgb: np.ndarray, standard: str = "thai") -> dict:
        if standard not in STANDARDS:
            raise ValueError(f"unknown standard {standard!r}")
        t0 = time.perf_counter()
        plate = detect_plate(rgb, self.plate_method, self.yoloe)
        t1 = time.perf_counter()
        instances = []
        if self.segmenter is not None:
            label_map, instances = self.segmenter.label_map(rgb)
        else:
            label_map = baseline_label_map(rgb, plate.mask if plate.found else None)
        t2 = time.perf_counter()
        analysis = analyze_label_map(label_map, plate.mask if plate.found else None, standard)
        advice = make_advice(analysis)
        overlay = render_overlay(rgb, label_map, plate)
        t3 = time.perf_counter()
        return {
            "engine": self.engine,
            "standard": standard,
            "standard_label": STANDARDS[standard]["label"],
            **analysis.to_dict(),
            "advice": advice,
            "advice_items": advice_items(analysis),
            "plate": {"found": plate.found, "method": plate.method, "confidence": plate.confidence},
            "instances": [i.__dict__ for i in instances],
            "groups": [{"key": g.key, "name_th": g.name_th, "name_en": g.name_en,
                        "color": "#%02x%02x%02x" % g.color_rgb} for g in GROUPS],
            "overlay_png": encode_png_b64(overlay),
            "image_size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "timing_ms": {"plate": round((t1 - t0) * 1000), "segment": round((t2 - t1) * 1000),
                          "score_render": round((t3 - t2) * 1000)},
        }
