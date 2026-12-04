import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "api"))

from app import create_app  # noqa: E402
from healthy_plate.pipeline import HealthyPlate  # noqa: E402


def jpeg_bytes() -> bytes:
    img = np.full((240, 320, 3), (90, 60, 40), np.uint8)
    cv2.ellipse(img, ((160, 120), (260, 200), 0), (245, 245, 245), -1)
    cv2.rectangle(img, (90, 70), (160, 170), (60, 170, 60), -1)    # BGR green
    cv2.rectangle(img, (160, 70), (200, 170), (200, 225, 235), -1)  # cream
    cv2.rectangle(img, (200, 70), (235, 170), (30, 50, 120), -1)    # brown
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


@pytest.fixture()
def client(tmp_path):
    app = create_app(HealthyPlate(engine="baseline", plate_method="ellipse"), db_path=tmp_path / "t.sqlite")
    app.testing = True
    return app.test_client()


def test_health(client):
    r = client.get("/api/health").get_json()
    assert r["ok"] and r["engine"] == "baseline"


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Healthy Plate" in r.data


def test_analyze_and_history(client):
    r = client.post("/api/analyze", data={"image": (io.BytesIO(jpeg_bytes()), "plate.jpg", "image/jpeg"),
                                          "standard": "thai"}, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    d = r.get_json()
    assert 0 <= d["score"] <= 100 and d["grade"] in "ABCD"
    assert set(d["shares"]) == {"vegetable", "carb", "protein"}
    assert d["overlay_png"].startswith("data:image/png;base64,")
    assert isinstance(d["advice"], list) and d["advice"]
    assert isinstance(d["scorable"], bool) and "unscorable_reason" in d
    assert "meal_id" in d
    h = client.get("/api/history").get_json()["meals"]
    assert len(h) == 1 and h[0]["thumb"].startswith("data:image/jpeg")
    s = client.get("/api/summary").get_json()
    assert s["meals"] == 1
    assert client.delete(f"/api/history/{d['meal_id']}").status_code == 200
    assert client.delete(f"/api/history/{d['meal_id']}").status_code == 404


def test_save_zero_does_not_store(client):
    client.post("/api/analyze", data={"image": (io.BytesIO(jpeg_bytes()), "p.jpg", "image/jpeg"), "save": "0"},
                content_type="multipart/form-data")
    assert client.get("/api/history").get_json()["meals"] == []


def test_errors(client):
    assert client.post("/api/analyze", data={}, content_type="multipart/form-data").status_code == 400
    bad = client.post("/api/analyze", data={"image": (io.BytesIO(b"not an image"), "x.jpg", "image/jpeg")},
                      content_type="multipart/form-data")
    assert bad.status_code == 422 and "error" in bad.get_json()
    std = client.post("/api/analyze", data={"image": (io.BytesIO(jpeg_bytes()), "p.jpg", "image/jpeg"),
                                            "standard": "keto"}, content_type="multipart/form-data")
    assert std.status_code == 400
    pdf = client.post("/api/analyze", data={"image": (io.BytesIO(b"%PDF"), "x.pdf", "application/pdf")},
                      content_type="multipart/form-data")
    assert pdf.status_code == 415


def test_undecodable_heic_gets_a_clear_message(client):
    import app as app_module

    r = client.post("/api/analyze", data={"image": (io.BytesIO(b"not really heic"), "IMG_0001.HEIC", "image/heic")},
                    content_type="multipart/form-data")
    if app_module.HEIC_SUPPORTED:
        assert r.status_code == 422
    else:
        assert r.status_code == 415 and "JPG" in r.get_json()["error"]
