"""Generate notebooks/train_on_colab.ipynb — a self-contained GPU training notebook.

The notebook embeds the current groups.py and prepare_foodseg103.py, so it stays
in sync with the repo. Re-run this script after changing either file.

    python scripts/make_colab_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def writefile(path, content):
    return code(f"%%writefile {path}\n{content}")


groups = (ROOT / "src/healthy_plate/groups.py").read_text()
prepare = (ROOT / "scripts/prepare_foodseg103.py").read_text()

cells = [
    md("""
# Healthy Plate — train the food-group segmentation model on a GPU

1. **Runtime → Change runtime type → T4 GPU**
2. **Runtime → Run all** (about 45–70 min on a free T4)
3. The last cell downloads `healthy_plate_seg_colab640.pt` (and a zip of the run). Put the .pt in `healthy-plate/models/`.
"""),
    code("!nvidia-smi -L\n# same Ultralytics version as the laptop so the weights load there\n!pip -q install ultralytics==8.4.220 huggingface_hub pyarrow"),
    code("%mkdir -p /content/hp/src/healthy_plate /content/hp/scripts /content/hp/data\n"
         "!touch /content/hp/src/healthy_plate/__init__.py"),
    writefile("/content/hp/src/healthy_plate/groups.py", groups),
    writefile("/content/hp/scripts/prepare_foodseg103.py", prepare),
    md("## Download FoodSeg103 (≈1.2 GB) and convert it to 5 food groups"),
    code("""
from huggingface_hub import snapshot_download
snapshot_download('EduardoPacheco/FoodSeg103', repo_type='dataset', local_dir='/content/hp/data/raw/foodseg103',
                  allow_patterns=['data/*.parquet'])
"""),
    code("%cd /content/hp\n!python scripts/prepare_foodseg103.py"),
    md("## Train YOLO26n-seg"),
    code("""
from ultralytics import YOLO
model = YOLO('yolo26n-seg.pt')
model.train(data='/content/hp/data/healthy_plate/data.yaml', epochs=40, imgsz=640, batch=16, device=0,
            patience=12, cos_lr=True, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, degrees=10.0, flipud=0.5, fliplr=0.5,
            project='/content/hp/runs', name='foodgroups_n640', exist_ok=True, seed=447)
"""),
    code("""
m = YOLO('/content/hp/runs/foodgroups_n640/weights/best.pt').val(
    data='/content/hp/data/healthy_plate/data.yaml', split='test', imgsz=640, device=0)
print('mask mAP50', m.seg.map50, 'mask mAP50-95', m.seg.map)
"""),
    code("""
import shutil
from google.colab import files
shutil.copy('/content/hp/runs/foodgroups_n640/weights/best.pt', '/content/healthy_plate_seg_colab640.pt')
shutil.make_archive('/content/foodgroups_n640_run', 'zip', '/content/hp/runs/foodgroups_n640')
files.download('/content/healthy_plate_seg_colab640.pt')
files.download('/content/foodgroups_n640_run.zip')
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "notebooks/train_on_colab.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
