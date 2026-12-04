import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from screen_web_images import same_photo, trim_letterbox  # noqa: E402


def photo(seed: int, h: int = 300, w: int = 240) -> np.ndarray:
    """A textured synthetic 'plate photo' (white plate with random food blobs)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 90, np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (w // 2 - 10, h // 2 - 10), 0, 0, 360, 235, -1)
    for _ in range(12):
        c = (int(rng.integers(40, w - 40)), int(rng.integers(40, h - 40)))
        cv2.circle(img, c, int(rng.integers(8, 30)), int(rng.integers(20, 200)), -1)
    return cv2.GaussianBlur(img, (5, 5), 0)


def test_copies_are_detected():
    a = photo(1)
    h, w = a.shape
    assert same_photo(a, cv2.flip(a, 1))
    assert same_photo(a, cv2.rotate(a, cv2.ROTATE_90_CLOCKWISE))
    assert same_photo(a, cv2.resize(a, (w // 2, h // 2)))
    jpg = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 30])[1], 0)
    assert same_photo(a, jpg)


def test_letterboxed_copy_is_detected_and_bars_do_not_create_matches():
    a, b = photo(1), photo(2)
    pad = lambda x, v: cv2.copyMakeBorder(x, 0, 0, 200, 200, cv2.BORDER_CONSTANT, value=v)
    assert same_photo(a, pad(a, 0))                       # same photo with black bars
    assert not same_photo(pad(a, 255), pad(b, 255))       # different photos, identical white bars
    assert trim_letterbox(pad(a, 0)).shape == trim_letterbox(a).shape


def test_different_photos_and_shapes_do_not_match():
    assert not same_photo(photo(1), photo(2))
    assert not same_photo(photo(1, 300, 240), photo(1, 240, 400))
