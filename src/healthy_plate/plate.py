"""Find the plate in a photo.

Two methods:
* ``yoloe`` (default): open-vocabulary YOLOE-26 segmentation prompted with
  "plate", "bowl", "food tray", "lunch box". Found the plate in 8/8 sample
  photos, including plates cut off by the frame.
* ``ellipse`` (fallback, no model): classic CV from the course — Canny edges ->
  contours -> cv2.fitEllipse, scored by size and fit quality. A round plate seen
  from any angle projects to an ellipse. Found 3/8 in the same sample (2 wrong),
  so it is kept as a fallback and a teaching baseline.

The plate is used for the plate-fill figure and the overlay; area *shares* are
computed from the food masks alone (see ratio.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLATE_WEIGHTS = PROJECT_ROOT / "models" / "yoloe-26s-plate.pt"


@dataclass
class PlateResult:
    mask: np.ndarray | None          # (H,W) bool
    method: str                      # "ellipse" | "yoloe" | "none"
    ellipse: tuple | None = None     # cv2.fitEllipse output, for drawing
    confidence: float = 0.0

    @property
    def found(self) -> bool:
        return self.mask is not None and bool(self.mask.any())


def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    v = float(np.median(gray))
    lo, hi = int(max(0, (1 - sigma) * v)), int(min(255, (1 + sigma) * v))
    return cv2.Canny(gray, lo, hi)


def _ellipse_fit_error(contour: np.ndarray, ellipse) -> float:
    """Mean normalised distance of contour points from the fitted ellipse boundary."""
    (cx, cy), (w, h), angle = ellipse
    a, b = w / 2, h / 2
    if a < 1 or b < 1:
        return 1e9
    t = np.deg2rad(angle)
    pts = contour.reshape(-1, 2).astype(np.float64) - (cx, cy)
    x = pts[:, 0] * np.cos(t) + pts[:, 1] * np.sin(t)
    y = -pts[:, 0] * np.sin(t) + pts[:, 1] * np.cos(t)
    r = np.sqrt((x / a) ** 2 + (y / b) ** 2)
    return float(np.mean(np.abs(r - 1)))


def detect_plate_ellipse(rgb: np.ndarray, min_area_frac: float = 0.12,
                         max_area_frac: float = 0.98) -> PlateResult:
    h, w = rgb.shape[:2]
    scale = 640 / max(h, w)
    small = cv2.resize(rgb, (round(w * scale), round(h * scale))) if scale < 1 else rgb
    sh, sw = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    edges = cv2.dilate(_auto_canny(gray), np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    best, best_score = None, 0.0
    img_area = sh * sw
    for c in contours:
        if len(c) < 60:
            continue
        ell = cv2.fitEllipse(c)
        (cx, cy), (ew, eh), _ = ell
        area = np.pi * ew * eh / 4
        frac = area / img_area
        if not (min_area_frac <= frac <= max_area_frac):
            continue
        if min(ew, eh) / max(ew, eh) < 0.45:      # steeper than ~63 degrees: unusable
            continue
        if not (0 <= cx <= sw and 0 <= cy <= sh):
            continue
        err = _ellipse_fit_error(c, ell)
        if err > 0.08:
            continue
        # contour must actually trace a good part of the rim
        coverage = min(1.0, cv2.arcLength(c, True) / (np.pi * (ew + eh) / 2) / 2)
        s = frac * (1 - err / 0.08) * (0.5 + 0.5 * coverage)
        if s > best_score:
            best, best_score = ell, s

    if best is None:
        return PlateResult(None, "none")
    (cx, cy), (ew, eh), ang = best
    inv = 1 / scale if scale < 1 else 1.0
    ell_full = ((cx * inv, cy * inv), (ew * inv, eh * inv), ang)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, ell_full, 255, -1)
    return PlateResult(mask.astype(bool), "ellipse", ell_full, round(min(1.0, best_score * 1.5), 3))


class YoloePlateDetector:
    """Open-vocabulary plate detector (YOLOE-26).

    ``models/yoloe-26s-plate.pt`` has the text prompts baked in (see
    scripts/bake_yoloe_plate.py), so no text encoder is needed at runtime.
    YOLOE masks only the *visible* plate; the convex hull restores the part
    covered by food (plates, bowls and trays are convex).
    """

    PROMPTS = ["plate", "bowl", "food tray", "lunch box"]

    def __init__(self, weights: str | Path = DEFAULT_PLATE_WEIGHTS, conf: float = 0.25, device: str | None = "cpu"):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        names = list(getattr(self.model, "names", {}).values())
        if names != self.PROMPTS:  # un-baked checkpoint: set prompts now (downloads the text encoder once)
            self.model.set_classes(self.PROMPTS)
        self.conf = conf
        self.device = device

    def __call__(self, rgb: np.ndarray) -> PlateResult:
        h, w = rgb.shape[:2]
        res = self.model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), conf=self.conf,
                                 retina_masks=True, device=self.device, verbose=False)[0]
        if res.masks is None or len(res.masks) == 0:
            return PlateResult(None, "none")
        masks = res.masks.data.cpu().numpy() > 0.5
        areas = masks.reshape(len(masks), -1).sum(1)
        i = int(np.argmax(areas))
        m = masks[i].astype(np.uint8)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return PlateResult(None, "none")
        hull = cv2.convexHull(np.vstack(contours))
        full = np.zeros((h, w), np.uint8)
        cv2.fillPoly(full, [hull], 1)
        return PlateResult(full.astype(bool), "yoloe", None, round(float(res.boxes.conf[i]), 3))


def detect_plate(rgb: np.ndarray, method: str = "ellipse", yoloe: YoloePlateDetector | None = None) -> PlateResult:
    if method == "none":
        return PlateResult(None, "none")
    if method == "yoloe":
        if yoloe is None:
            raise ValueError("method='yoloe' needs a YoloePlateDetector")
        r = yoloe(rgb)
        return r if r.found else detect_plate_ellipse(rgb)
    return detect_plate_ellipse(rgb)
