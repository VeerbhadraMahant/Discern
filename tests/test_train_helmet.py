import importlib.util
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from discern.eval.types import GroundTruthBox
from discern.vision.boxes import Box

_spec = importlib.util.spec_from_file_location(
    "train_helmet", Path(__file__).resolve().parents[1] / "scripts/train_helmet.py"
)
assert _spec and _spec.loader
train_helmet = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_helmet)


def test_split_uses_every_split_and_keeps_near_duplicates_together() -> None:
    hashes = np.random.default_rng(0).random((400, 256)) < 0.5
    hashes[200:] = hashes[:200]
    hashes[200:, :10] ^= True  # ten bits differ: the same picture re-encoded
    names = train_helmet.split_pictures(hashes)
    assert names[:200] == names[200:]
    counts = Counter(names)
    assert counts["test"] / 400 == pytest.approx(0.25, abs=0.08)
    assert counts["val"] / 400 == pytest.approx(0.15, abs=0.08)


def test_rider_crop_and_shrink_keep_boxes_on_the_head() -> None:
    picture = Image.new("RGB", (400, 300))
    picture.paste((255, 0, 0), (100, 40, 120, 60))
    head = GroundTruthBox(box=Box(100, 40, 120, 60), label="no_helmet")
    far = GroundTruthBox(box=Box(350, 40, 370, 60), label="helmet")
    crop = train_helmet.rider_crops(picture, [head, far])[0]
    small, heads, height = train_helmet.shrink(crop, 50)
    assert height == pytest.approx(50)
    assert [h.label for h in heads] == ["no_helmet"]
    box = heads[0].box
    centre = (round((box.x1 + box.x2) / 2), round((box.y1 + box.y2) / 2))
    assert small.getpixel(centre)[0] > 200
    assert box.height == pytest.approx(10)
