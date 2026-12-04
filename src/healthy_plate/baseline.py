"""Experiment E0: a classic colour baseline (no training).

Uses only course techniques (HSV colour space + K-means, decks 4-5):
1. foreground = pixels that are not the plate/table (plate = bright, low saturation)
2. K-means on the foreground colours
3. each cluster gets a food group from simple hue/saturation/value rules

It is meant to show *why* deep learning is needed: colour alone confuses
green curry with vegetables, rice with a white plate, fried egg with noodles.
"""
from __future__ import annotations

import cv2
import numpy as np

from .groups import GROUP_BY_KEY
from .ratio import BACKGROUND

V, C, P, O = (GROUP_BY_KEY[k].id for k in ("vegetable", "carb", "protein", "other"))


def _cluster_group(h: float, s: float, v: float) -> int:
    """OpenCV HSV: H 0-179, S 0-255, V 0-255."""
    if 33 <= h <= 90 and s >= 60 and v >= 40:
        return V                        # green
    if s < 45 and v >= 150:
        return C                        # white / cream: rice, noodles, bread
    if 18 <= h < 33 and s >= 45 and v >= 150:
        return C                        # pale yellow: noodles, corn, bread crust
    if (h < 18 or h >= 160) and s >= 60:
        return P                        # red / brown: meat, sauce
    if v < 90:
        return P                        # dark brown: grilled / stewed meat
    return O


def baseline_label_map(rgb: np.ndarray, region: np.ndarray | None = None, k: int = 6,
                       seed: int = 0) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = 256 / max(h, w)
    small = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    fg = ~((hsv[..., 1] < 30) & (hsv[..., 2] > 200))          # drop white plate
    fg &= hsv[..., 2] > 25                                       # drop deep shadow / table
    if region is not None:
        reg = cv2.resize(region.astype(np.uint8), (small.shape[1], small.shape[0]),
                         interpolation=cv2.INTER_NEAREST) > 0
        fg &= reg
    lm_small = np.full(small.shape[:2], BACKGROUND, np.uint8)
    pts = hsv[fg].astype(np.float32)
    if len(pts) >= k:
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[fg].astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        cv2.setRNGSeed(seed)
        _, labels, _ = cv2.kmeans(lab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        labels = labels.ravel()
        groups = np.empty(k, np.uint8)
        for j in range(k):
            sel = pts[labels == j]
            if len(sel) == 0:
                groups[j] = O
                continue
            # circular mean is overkill here; median hue is robust enough for a baseline
            hh, ss, vv = np.median(sel, axis=0)
            groups[j] = _cluster_group(hh, ss, vv)
        lm_small[fg] = groups[labels]
    return cv2.resize(lm_small, (w, h), interpolation=cv2.INTER_NEAREST)
