"""Figures for the report / slides (PNG, 2x resolution) from training + evaluation output.

    python scripts/make_figures.py --run runs/foodgroups_n448

Produces in docs/figures/:
    training_curves.png     mask mAP50 (val) per epoch + training seg loss
    task_comparison.png     Ratio MAE and Score MAE: YOLO vs colour baseline vs constant guess
    score_scatter.png       true score vs predicted score (YOLO | baseline)
    examples.png            photo | ground truth | YOLO | baseline on test images
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from healthy_plate.baseline import baseline_label_map  # noqa: E402
from healthy_plate.groups import GROUPS  # noqa: E402
from healthy_plate.pipeline import render_overlay  # noqa: E402
from healthy_plate.preprocess import load_rgb  # noqa: E402

INK, INK2, GRID, SURFACE = "#1E3530", "#536963", "#D9E2DD", "#FCFCFB"
C_YOLO, C_BASE, C_CONST = "#2a78d6", "#eb6834", "#9A9A93"   # validated: blue/orange pass CVD checks
FIG = ROOT / "docs/figures"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def training_curves(run: Path):
    df = pd.read_csv(run / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.plot(df["epoch"], df["metrics/mAP50(M)"], color=C_YOLO, lw=2, label="mask mAP50")
    ax.plot(df["epoch"], df["metrics/mAP50-95(M)"], color=C_BASE, lw=2, label="mask mAP50-95")
    best = df["metrics/mAP50(M)"].idxmax()
    ax.scatter([df["epoch"][best]], [df["metrics/mAP50(M)"][best]], s=40, color=C_YOLO, zorder=3,
               edgecolor=SURFACE, linewidth=2)
    ax.annotate(f"best {df['metrics/mAP50(M)'][best]:.3f}", (df["epoch"][best], df["metrics/mAP50(M)"][best]),
                xytext=(0, 14), textcoords="offset points", ha="center", color=INK)
    ax.set_title("Validation mask mAP per epoch")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, df["metrics/mAP50(M)"].max() * 1.18)
    ax.legend(loc="lower right")
    ax = axes[1]
    ax.plot(df["epoch"], df["train/seg_loss"], color=C_YOLO, lw=2, label="train")
    if "val/seg_loss" in df:
        ax.plot(df["epoch"], df["val/seg_loss"], color=C_BASE, lw=2, label="validation")
    ax.set_title("Segmentation loss")
    ax.set_xlabel("epoch")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=200)
    plt.close(fig)


def task_comparison(res: dict):
    t = res["task_level"]
    methods = [("YOLO26n-seg", "yolo26_seg", C_YOLO), ("Colour baseline\n(HSV + K-means)", "baseline_hsv_kmeans", C_BASE),
               ("Constant guess\n(average plate)", "constant_average_plate", C_CONST)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    fig.suptitle("Lower is better", x=0.01, ha="left", color=INK2, fontsize=11)
    for ax, key, title, fmt in ((axes[0], "ratio_mae", "Area-share error (Ratio MAE)", "{:.1%}"),
                                (axes[1], "score_mae", "Score error (points of 100)", "{:.1f}")):
        vals = [t[m][key] for _, m, _ in methods]
        y = np.arange(len(methods))[::-1]
        ax.barh(y, vals, color=[c for *_, c in methods], height=0.55)
        for yi, v in zip(y, vals):
            ax.text(v, yi, "  " + fmt.format(v), va="center", color=INK)
        ax.set_yticks(y, [n for n, *_ in methods])
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.25)
        if key == "ratio_mae":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.tight_layout()
    fig.savefig(FIG / "task_comparison.png", dpi=200)
    plt.close(fig)


def score_scatter(per_image: list[dict]):
    true = np.array([p["true_score"] for p in per_image])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    for ax, key, name, color in ((axes[0], "yolo_score", "YOLO26n-seg", C_YOLO),
                                 (axes[1], "baseline_score", "Colour baseline", C_BASE)):
        pred = np.array([p[key] for p in per_image])
        ax.plot([0, 100], [0, 100], color=INK2, lw=1, ls="--")
        ax.scatter(true, pred, s=10, alpha=0.35, color=color, edgecolor="none")
        r = np.corrcoef(true, pred)[0, 1]
        ax.set_title(f"{name}  (r = {r:.2f}, MAE = {np.mean(np.abs(pred - true)):.1f})")
        ax.set_xlabel("true score (from pixel labels)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_aspect("equal")
    axes[0].set_ylabel("predicted score")
    fig.tight_layout()
    fig.savefig(FIG / "score_scatter.png", dpi=200)
    plt.close(fig)


def examples(weights: Path, stems: list[str]):
    from healthy_plate.segment import FoodSegmenter

    seg = FoodSegmenter(weights, device="cpu")
    data = ROOT / "data/healthy_plate"
    fig, axes = plt.subplots(len(stems), 4, figsize=(12, 3.0 * len(stems)))
    for r, stem in enumerate(stems):
        rgb = load_rgb(data / "images/test" / f"{stem}.jpg")
        gt = np.asarray(Image.open(data / "masks/test" / f"{stem}.png"))
        lm, _ = seg.label_map(rgb)
        bl = baseline_label_map(rgb)
        panels = [rgb, render_overlay(rgb, gt, None), render_overlay(rgb, lm, None), render_overlay(rgb, bl, None)]
        for c, (img, title) in enumerate(zip(panels, ["Photo", "Ground truth", "YOLO26n-seg", "Colour baseline"])):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(title)
    handles = [matplotlib.patches.Patch(color=np.array(g.color_rgb) / 255, label=g.name_en) for g in GROUPS]
    fig.legend(handles=handles, loc="lower center", ncol=len(GROUPS), bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "examples.png", dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs/foodgroups_n448"))
    ap.add_argument("--results", default=str(ROOT / "docs/results.json"))
    ap.add_argument("--weights", default=str(ROOT / "models/healthy_plate_seg.pt"))
    ap.add_argument("--examples", nargs="*", default=["fs01218", "fs00095", "fs01568", "fs00162"])
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    run = Path(args.run)
    if (run / "results.csv").exists():
        training_curves(run)
    res_path = Path(args.results)
    if res_path.exists():
        res = json.loads(res_path.read_text())
        task_comparison(res)
        per = res_path.with_name(res_path.stem + "_per_image.json")
        if per.exists():
            score_scatter(json.loads(per.read_text()))
    if Path(args.weights).exists():
        examples(Path(args.weights), args.examples)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
