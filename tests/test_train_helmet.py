import importlib.util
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


def test_pictures_that_look_like_one_in_a_later_split_are_dropped() -> None:
    rng = np.random.default_rng(0)
    train, val, test = (rng.random((n, 256)) < 0.5 for n in (6, 4, 3))
    train[0], train[1], val[2] = test[0], val[0], test[1]
    train[0, :10] ^= True  # ten bits differ: the same picture re-encoded
    keep = train_helmet.drop_leaks({"train": train, "val": val, "test": test})
    assert keep["train"].tolist() == [False, False, True, True, True, True]
    assert keep["val"].tolist() == [True, True, False, True]
    assert keep["test"].all()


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
    assert box.height == pytest.approx(50 / train_helmet.RIDER_HEADS)
