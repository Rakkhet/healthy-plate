import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_wild import _stem, class_remap, label_path, rasterize  # noqa: E402
from healthy_plate.groups import GROUP_BY_KEY  # noqa: E402
from healthy_plate.ratio import BACKGROUND  # noqa: E402

VEG, CARB = GROUP_BY_KEY["vegetable"].id, GROUP_BY_KEY["carb"].id


def test_roboflow_alphabetical_classes_are_remapped_by_name():
    remap = class_remap(["carb", "fruit", "other", "protein", "vegetable"])
    assert remap == {0: CARB, 1: GROUP_BY_KEY["fruit"].id, 2: GROUP_BY_KEY["other"].id,
                     3: GROUP_BY_KEY["protein"].id, 4: VEG}


def test_aliases_and_plate_class_are_accepted():
    remap = class_remap(["plate", "Rice", "Vegetables", "meat"])
    assert remap == {1: CARB, 2: VEG, 3: GROUP_BY_KEY["protein"].id}


def test_missing_core_group_stops():
    with pytest.raises(SystemExit):
        class_remap(["vegetable", "carb"])


def test_small_polygon_on_top_of_large_keeps_its_label(tmp_path):
    lbl = tmp_path / "x.txt"
    # export ids: 0 = carb (big square), 1 = vegetable (small square inside), small one listed first
    lbl.write_text("1 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6\n0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")
    lm = rasterize(lbl, (100, 100), {0: CARB, 1: VEG})
    assert lm[50, 50] == VEG and lm[20, 20] == CARB and lm[2, 2] == BACKGROUND


def test_roboflow_filename_helpers():
    assert _stem(Path("IMG_0042_jpg.rf.3f9a2b.jpg")) == "IMG_0042"
    assert label_path(Path("exp/test/images/a.jpg")) == Path("exp/test/labels/a.txt")
