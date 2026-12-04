"""Generate colab_upload/train_joint_on_colab.ipynb — joint multi-cuisine training on a Colab T4.

Upload the notebook + colab_upload/healthy_plate_joint.zip (made by scripts/build_joint_dataset.py).
FoodSeg103 is downloaded and converted on Colab exactly like notebooks/train_on_colab.ipynb.

Runs (both trained on FoodSeg train + every packed domain, repeated per manifest.json):
  A  joint_coco640   from yolo26n-seg.pt (COCO) with the *same* settings as the base model
                     -> a clean comparison: only the training data changes
  B  joint_base640   continue from the base model, 20 epochs, AdamW lr0=0.001
                     (explicit optimizer: with optimizer=auto Ultralytics ignores lr0)
Pick between base / A / B on the VALIDATION sets with scripts/select_model.py (rule fixed in advance).

    python scripts/make_colab_joint_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.strip("\n").splitlines(True)}


groups = (ROOT / "src/healthy_plate/groups.py").read_text()
prepare = (ROOT / "scripts/prepare_foodseg103.py").read_text()

cells = [
    md("""
# Healthy Plate — joint multi-cuisine training (Colab T4)

1. **Runtime → Change runtime type → T4 GPU**
2. **Runtime → Run all** — run A takes about 75 min, run B about 40 min (set `RUN_B = False` to skip it)
3. When asked, choose **`healthy_plate_joint.zip`** (or drag it into the Files panel first)
4. At the end the browser downloads `healthy_plate_seg_joint_coco.pt`, `healthy_plate_seg_joint_base.pt` and the run zips.
   Put the `.pt` files in `healthy-plate/models/` and run `scripts/select_model.py` on the laptop.

The zip contains course-internal images: do not share this notebook's files or outputs publicly.
"""),
    code("RUN_B = True  # also continue training from the base model\n!nvidia-smi -L\n"
         "# same Ultralytics version as the laptop so the weights load there\n"
         "!pip -q install ultralytics==8.4.220 huggingface_hub pyarrow"),
    code("%mkdir -p /content/hp/src/healthy_plate /content/hp/scripts /content/hp/data\n"
         "!touch /content/hp/src/healthy_plate/__init__.py"),
    code(f"%%writefile /content/hp/src/healthy_plate/groups.py\n{groups}"),
    code(f"%%writefile /content/hp/scripts/prepare_foodseg103.py\n{prepare}"),
    md("## FoodSeg103 → 5 food groups (same conversion as the base model)"),
    code("""
from huggingface_hub import snapshot_download
snapshot_download('EduardoPacheco/FoodSeg103', repo_type='dataset', local_dir='/content/hp/data/raw/foodseg103',
                  allow_patterns=['data/*.parquet'])
"""),
    code("%cd /content/hp\n!python scripts/prepare_foodseg103.py"),
    md("## Other domains (Thai, team photos, …) from the zip"),
    code("""
import os, zipfile
from google.colab import files
if not os.path.exists('/content/healthy_plate_joint.zip'):
    up = files.upload()
    name = next(iter(up))
    if name != 'healthy_plate_joint.zip':
        os.rename(name, '/content/healthy_plate_joint.zip')
with zipfile.ZipFile('/content/healthy_plate_joint.zip') as z:
    z.extractall('/content')
"""),
    code("""
# Merge: FoodSeg train (all) + each domain repeated `repeat` times; val = 150 FoodSeg val + every domain val.
import json, random, shutil
from pathlib import Path
FS, J, OUT = Path('/content/hp/data/healthy_plate'), Path('/content/healthy_plate_joint'), Path('/content/joint')
man = json.loads((J / 'manifest.json').read_text())
shutil.rmtree(OUT, ignore_errors=True)
for s in ('train', 'val'):
    (OUT / 'images' / s).mkdir(parents=True); (OUT / 'labels' / s).mkdir(parents=True)
def put(img, lab, split, name):
    os.link(img, OUT / 'images' / split / f'{name}.jpg'); shutil.copy(lab, OUT / 'labels' / split / f'{name}.txt')
fs_train = sorted((FS / 'images/train').glob('*.jpg'))
assert len(fs_train) == man['foodseg_train'], (len(fs_train), man['foodseg_train'])
for p in fs_train:
    put(p, FS / 'labels/train' / f'{p.stem}.txt', 'train', p.stem)
for p in random.Random(447).sample(sorted((FS / 'images/val').glob('*.jpg')), 150):
    put(p, FS / 'labels/val' / f'{p.stem}.txt', 'val', p.stem)
names = ''.join(f'  {i}: {k}\\n' for i, k in enumerate(['vegetable', 'carb', 'protein', 'fruit', 'other']))
for dom, info in man['domains'].items():
    for p in sorted((J / dom / 'images/train').glob('*.jpg')):
        for k in range(info['repeat']):
            put(p, J / dom / 'labels/train' / f'{p.stem}.txt', 'train', f'r{k}_{p.stem}')
    for p in sorted((J / dom / 'images/val').glob('*.jpg')):
        put(p, J / dom / 'labels/val' / f'{p.stem}.txt', 'val', p.stem)
    if info['val'] > 0:  # a domain without val images (e.g. chinese, 11 photos) is train-only
      (OUT / f'val_{dom}.yaml').write_text(f'path: {J / dom}\\ntrain: images/train\\nval: images/val\\nnames:\\n{names}')
(OUT / 'data.yaml').write_text(f'path: {OUT}\\ntrain: images/train\\nval: images/val\\nnames:\\n{names}')
(OUT / 'val_foodseg.yaml').write_text(f'path: {FS}\\ntrain: images/train\\nval: images/val\\nnames:\\n{names}')
print({s: len(os.listdir(OUT / 'images' / s)) for s in ('train', 'val')}, man['share_per_epoch'])
"""),
    md("## Run A — from COCO weights, same settings as the base model (only the data changes)"),
    code("""
from ultralytics import YOLO
AUG = dict(hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, degrees=10.0, flipud=0.5, fliplr=0.5)
YOLO('yolo26n-seg.pt').train(data='/content/joint/data.yaml', epochs=40, imgsz=640, batch=16, device=0,
    patience=12, cos_lr=True, project='/content/runs', name='joint_coco640', exist_ok=True, seed=447, **AUG)
"""),
    md("## Run B — continue from the base model (lower learning rate, explicit optimizer)"),
    code("""
if RUN_B:
    YOLO('/content/healthy_plate_joint/base_model.pt').train(data='/content/joint/data.yaml', epochs=20, imgsz=640,
        batch=16, device=0, patience=8, cos_lr=True, optimizer='AdamW', lr0=0.001, warmup_epochs=1,
        project='/content/runs', name='joint_base640', exist_ok=True, seed=447, **AUG)
"""),
    md("## Mask mAP per domain (validation only — the test sets are scored later, once, on the laptop)"),
    code("""
import glob
runs = ['joint_coco640'] + (['joint_base640'] if RUN_B else [])
for r in runs:
    m = YOLO(f'/content/runs/{r}/weights/best.pt')
    for y in sorted(glob.glob('/content/joint/val_*.yaml')):
        v = m.val(data=y, imgsz=640, device=0, plots=False, verbose=False)
        print(f'{r:15s} {Path(y).stem:14s} mask mAP50 {v.seg.map50:.3f}  mAP50-95 {v.seg.map:.3f}')
"""),
    code("""
out = {'joint_coco640': 'healthy_plate_seg_joint_coco.pt', 'joint_base640': 'healthy_plate_seg_joint_base.pt'}
for r in runs:
    shutil.copy(f'/content/runs/{r}/weights/best.pt', f'/content/{out[r]}')
    shutil.make_archive(f'/content/{r}_run', 'zip', f'/content/runs/{r}')
    files.download(f'/content/{out[r]}')
    files.download(f'/content/{r}_run.zip')
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "colab_upload/train_joint_on_colab.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
