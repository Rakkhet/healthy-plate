"""Generate colab_upload/finetune_thai_on_colab.ipynb (fine-tune on Thai data, Colab T4).

Upload the notebook + colab_upload/healthy_plate_thai.zip (train/val + base model; no test images).

    python scripts/make_colab_finetune_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.strip("\n").splitlines(True)}


cells = [
    md("""
# Healthy Plate — fine-tune on Thai food (Colab T4)

1. **Runtime → Change runtime type → T4 GPU**
2. **Runtime → Run all**
3. When asked, choose **`healthy_plate_thai.zip`** (~310 MB) — or drag it into the Files panel first; the cell skips the dialog if the file is already there.
4. At the end the browser downloads **`healthy_plate_seg_thai.pt`** and **`thai_ft_run.zip`**. Nothing else is needed.

Training data contains course-internal images: do not share this notebook's files or outputs publicly.
"""),
    code("!nvidia-smi -L\n# same Ultralytics version as the laptop so the weights load there\n!pip -q install ultralytics==8.4.220"),
    code("""
import os, zipfile
from google.colab import files
if not os.path.exists('/content/healthy_plate_thai.zip'):
    up = files.upload()  # pick healthy_plate_thai.zip
    name = next(iter(up))
    if name != 'healthy_plate_thai.zip':
        os.rename(name, '/content/healthy_plate_thai.zip')
with zipfile.ZipFile('/content/healthy_plate_thai.zip') as z:
    z.extractall('/content')
for s in ('train', 'val'):
    print(s, len(os.listdir(f'/content/healthy_plate_thai/images/{s}')), 'images')
"""),
    code("""
from ultralytics import YOLO
model = YOLO('/content/healthy_plate_thai/base_model.pt')   # Colab FoodSeg model (imgsz 640)
model.train(data='/content/healthy_plate_thai/data.yaml', epochs=30, imgsz=640, batch=16, device=0,
            patience=10, cos_lr=True, lr0=0.002, warmup_epochs=1,
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, degrees=10.0, flipud=0.5, fliplr=0.5,
            project='/content/runs', name='thai_ft640', exist_ok=True, seed=447)
"""),
    code("""
import shutil
from google.colab import files
shutil.copy('/content/runs/thai_ft640/weights/best.pt', '/content/healthy_plate_seg_thai.pt')
shutil.make_archive('/content/thai_ft_run', 'zip', '/content/runs/thai_ft640')
files.download('/content/healthy_plate_seg_thai.pt')
files.download('/content/thai_ft_run.zip')
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "colab_upload/finetune_thai_on_colab.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
