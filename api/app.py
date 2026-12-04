"""Healthy Plate web API + static web UI (Flask).

    python api/app.py                      # http://127.0.0.1:5001
    HP_ENGINE=baseline python api/app.py   # run without trained weights

Endpoints
    GET    /api/health
    POST   /api/analyze        multipart: image=<file>, standard=thai|harvard, save=1|0
    GET    /api/history?limit=30
    DELETE /api/history/<id>
    GET    /api/summary?days=7
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from healthy_plate.groups import STANDARDS  # noqa: E402
from healthy_plate.pipeline import HealthyPlate  # noqa: E402
from healthy_plate.preprocess import HEIC_SUPPORTED, encode_jpeg_b64, load_rgb  # noqa: E402
from healthy_plate.storage import MealStore  # noqa: E402

ALLOWED = {"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"}
MAX_MB = 15


def create_app(pipeline: HealthyPlate | None = None, db_path: str | Path | None = None) -> Flask:
    app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

    if pipeline is None:
        engine = os.environ.get("HP_ENGINE", "yolo")
        weights = os.environ.get("HP_WEIGHTS", str(ROOT / "models/healthy_plate_seg.pt"))
        plate = os.environ.get("HP_PLATE", "yoloe")
        device = os.environ.get("HP_DEVICE", "cpu")
        if engine == "yolo" and not Path(weights).exists():
            print(f"[healthy-plate] {weights} not found -> falling back to the colour baseline", flush=True)
            engine = "baseline"
        pipeline = HealthyPlate(weights, engine=engine, plate_method=plate, device=device)
    store = MealStore(db_path or os.environ.get("HP_DB", ROOT / "data/history.sqlite"))
    lock = threading.Lock()  # one inference at a time; models are not thread-safe

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/api/health")
    def health():
        return jsonify(ok=True, engine=pipeline.engine, plate_method=pipeline.plate_method,
                       warnings=pipeline.warnings, standards={k: v["label"] for k, v in STANDARDS.items()})

    @app.post("/api/analyze")
    def analyze():
        f = request.files.get("image")
        if f is None or not f.filename:
            return jsonify(error="ไม่พบรูปภาพ ส่งไฟล์ในช่อง image"), 400
        if f.mimetype and f.mimetype not in ALLOWED:
            return jsonify(error=f"ไฟล์ชนิด {f.mimetype} ใช้ไม่ได้ ใช้ JPG, PNG หรือ WEBP"), 415
        standard = request.form.get("standard", "thai")
        if standard not in STANDARDS:
            return jsonify(error=f"ไม่รู้จักมาตรฐาน {standard}"), 400
        is_heic = (f.mimetype or "").startswith("image/hei") or f.filename.lower().endswith((".heic", ".heif"))
        try:
            rgb = load_rgb(f.read())
        except Exception:
            if is_heic and not HEIC_SUPPORTED:
                return jsonify(error="เครื่องนี้ยังเปิดไฟล์ HEIC ไม่ได้ ส่งเป็น JPG แทน (iPhone: ตั้งค่า > กล้อง > รูปแบบ >"
                                     " ความเข้ากันได้มากที่สุด) หรือติดตั้ง pillow-heif"), 415
            return jsonify(error="เปิดรูปนี้ไม่ได้ ลองถ่ายใหม่หรือเลือกไฟล์ JPG/PNG"), 422
        with lock:
            result = pipeline.analyze(rgb, standard=standard)
        if request.form.get("save", "1") == "1":
            result["meal_id"] = store.add(result, thumb=encode_jpeg_b64(rgb))
        return jsonify(result)

    @app.get("/api/history")
    def history():
        limit = min(int(request.args.get("limit", 30)), 200)
        return jsonify(meals=store.list(limit))

    @app.delete("/api/history/<int:meal_id>")
    def delete_meal(meal_id: int):
        if not store.delete(meal_id):
            return jsonify(error="ไม่พบมื้อนี้"), 404
        return jsonify(ok=True)

    @app.get("/api/summary")
    def summary():
        days = min(int(request.args.get("days", 7)), 90)
        return jsonify(store.weekly_summary(days))

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error=f"รูปใหญ่เกิน {MAX_MB} MB ลองลดขนาดรูป"), 413

    return app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app = create_app()
    print(f"[healthy-plate] http://127.0.0.1:{port}", flush=True)
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False, threaded=True)
