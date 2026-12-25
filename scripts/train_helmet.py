"""Train the helmet classifier: a head detector (helmet / no_helmet) for two-wheeler crops.

Data: data/road/helmet_labelled/helmet_voc of cute-face/bike-helmet-dataset (CC BY 4.0, 764 pictures). The
COCO folders of that dataset are augmented copies of the same pictures (BikesHelmets12_png_jpg.rf.*
is a copy of BikesHelmets12.png), so using both would leak training pictures into the test split.
Near-duplicate pictures always go to the same split.

Each labelled head gives one crop shaped like the crops judge_helmets sees. Training adds a small,
blurry, dark copy of each. Prints precision and recall for bare heads by rider size; writes
data/road/weights/helmet.pt.
"""

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from PIL import ImageFilter

from discern.config.settings import load_settings
from discern.eval.datasets import DATA_DIR
from discern.eval.degrade import low_light
from discern.eval.metrics import Counts, match_image
from discern.eval.types import GroundTruthBox
from discern.models.roles import Detection
from discern.road.riders import CROP_PAD, HEAD_LABELS
from discern.vision.boxes import Box, clip, expand, iou, scale

LABELS = {"With Helmet": "helmet", "Without Helmet": "no_helmet"}
SPLITS = (("test", 0.25), ("val", 0.40), ("train", 1.0))  # cumulative share of the pictures
SAME_PICTURE_BITS = 20  # of 256 dHash bits
RIDER_HEADS = 5.0  # a seated rider's box is about five head boxes tall and three wide
TRAIN_HEIGHTS = (35, 120)  # rider height in px of the degraded training copies
TEST_HEIGHTS = (None, 100, 60, 40)  # None: as photographed
SCORES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
IMAGE_SIZE = 320

Crop = tuple[PILImage.Image, list[GroundTruthBox], float]  # picture, heads, rider height in px


def read_heads(xml: Path) -> list[GroundTruthBox]:
    heads = []
    for obj in ET.parse(xml).getroot().iter("object"):
        x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{k}", "")) for k in
                          ("xmin", "ymin", "xmax", "ymax"))
        label = LABELS[obj.findtext("name", "")]
        heads.append(GroundTruthBox(box=Box(x1, y1, x2, y2), label=label))
    return heads


def dhash(picture: PILImage.Image) -> np.ndarray:
    grey = np.asarray(picture.convert("L").resize((17, 16)), dtype=int)
    return (grey[:, 1:] > grey[:, :-1]).ravel()


def split_pictures(hashes: np.ndarray, seed: int = 0) -> list[str]:
    """One split name per picture; pictures that look the same share the split of the first."""
    rng = random.Random(seed)
    names: list[str] = []
    for i, h in enumerate(hashes):
        same = np.flatnonzero((hashes[:i] != h).sum(axis=1) <= SAME_PICTURE_BITS)
        draw = rng.random()
        fresh = next(name for name, upto in SPLITS if draw < upto)
        names.append(names[same[0]] if len(same) else fresh)
    return names


def rider_crops(picture: PILImage.Image, heads: list[GroundTruthBox]) -> list[Crop]:
    crops = []
    for head in heads:
        w, h = head.box.width, head.box.height
        rider = Box(head.box.x1 - w, head.box.y1, head.box.x2 + w, head.box.y1 + RIDER_HEADS * h)
        view = clip(expand(rider, CROP_PAD), *picture.size)
        view = Box(*(float(round(v)) for v in view))
        inside = []
        for other in heads:
            b = other.box
            if view.x1 <= (b.x1 + b.x2) / 2 <= view.x2 and view.y1 <= (b.y1 + b.y2) / 2 <= view.y2:
                moved = Box(b.x1 - view.x1, b.y1 - view.y1, b.x2 - view.x1, b.y2 - view.y1)
                box = clip(moved, view.width, view.height)
                inside.append(GroundTruthBox(box=box, label=other.label))
        crops.append((picture.crop(tuple(view)), inside, RIDER_HEADS * h))
    return crops


def shrink(crop: Crop, rider_height: float) -> Crop:
    picture, heads, height = crop
    factor = min(1.0, rider_height / height)
    size = (max(1, round(picture.width * factor)), max(1, round(picture.height * factor)))
    small = [GroundTruthBox(box=scale(h.box, factor), label=h.label) for h in heads]
    return picture.resize(size, PILImage.Resampling.BILINEAR), small, height * factor


def road_camera_copy(crop: Crop, rng: random.Random) -> Crop:
    picture, heads, height = shrink(crop, rng.uniform(*TRAIN_HEIGHTS))
    picture = picture.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 1.0)))
    dark = low_light(
        np.asarray(picture),
        rng.uniform(0.0, 0.7),
        load_settings("local_lite").thresholds.degrade,
        np.random.default_rng(rng.randrange(1 << 30)),
    )
    return PILImage.fromarray(dark), heads, height


def write_yolo(crops: list[Crop], out: Path, split: str) -> None:
    for kind in ("images", "labels"):
        (out / kind / split).mkdir(parents=True)
    for n, (picture, heads, _) in enumerate(crops):
        picture.save(out / "images" / split / f"{n:05d}.png")
        w, h = picture.size
        (out / "labels" / split / f"{n:05d}.txt").write_text("\n".join(
            f"{HEAD_LABELS.index(g.label)} {(g.box.x1 + g.box.x2) / 2 / w:.6f} "
            f"{(g.box.y1 + g.box.y2) / 2 / h:.6f} {g.box.width / w:.6f} {g.box.height / h:.6f}"
            for g in heads
        ))


def bare_head_counts(model: object, crops: list[Crop], height: float | None) -> list[Counts]:
    """Matches of `no_helmet` at each of SCORES, with riders shrunk to `height` px."""
    totals = [Counts() for _ in SCORES]
    for crop in crops:
        picture, heads, _ = crop if height is None else shrink(crop, height)
        result = model.predict(  # type: ignore[attr-defined]
            np.asarray(picture)[:, :, ::-1], conf=min(SCORES), imgsz=IMAGE_SIZE, verbose=False
        )[0]
        found: list[Detection] = []
        for xyxy, score, cls in sorted(
            zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(),
                strict=True),
            key=lambda b: -b[1],
        ):
            if all(iou(Box(*xyxy), d.box) < 0.5 for d in found):  # strongest label per head
                found.append(Detection(box=Box(*xyxy), label=HEAD_LABELS[int(cls)], score=score,
                                       detector="helmet"))
        bare = [g for g in heads if g.label == "no_helmet"]
        for i, least in enumerate(SCORES):
            kept = [d for d in found if d.label == "no_helmet" and d.score >= least]
            totals[i] += match_image(kept, bare)
    return totals


def main() -> None:
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--road-dir", type=Path, default=DATA_DIR / "road")
    ap.add_argument("--base", type=Path, required=True, help="yolov8n.pt or yolo26m.pt")
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()

    voc = args.road_dir / "helmet_labelled" / "helmet_voc"
    files = sorted((voc / "images").glob("*.png"))
    if not files:
        raise SystemExit(f"no annotated pictures in {voc}")
    pictures = [PILImage.open(f).convert("RGB") for f in files]
    names = split_pictures(np.array([dhash(p) for p in pictures]))
    crops: dict[str, list[Crop]] = {name: [] for name, _ in SPLITS}
    for file, picture, name in zip(files, pictures, names, strict=True):
        crops[name] += rider_crops(picture, read_heads(voc / "annotations" / f"{file.stem}.xml"))
    print({name: f"{names.count(name)} pictures, {len(c)} heads" for name, c in crops.items()})

    out = args.road_dir / "training" / f"helmet_{args.base.stem}"
    shutil.rmtree(out, ignore_errors=True)
    rng = random.Random(0)
    for name in ("train", "val"):
        write_yolo([c for crop in crops[name] for c in (crop, road_camera_copy(crop, rng))], out,
                   name)
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        f"names: [{', '.join(HEAD_LABELS)}]\n"
    )
    # amp and plots stay off: both make Ultralytics download files.
    YOLO(args.base).train(
        data=out / "data.yaml", epochs=args.epochs, imgsz=IMAGE_SIZE, batch=16, workers=2, seed=0,
        amp=False, plots=False, project=out.resolve(), name="run", verbose=False,
    )
    best = out / "run" / "weights" / "best.pt"
    model = YOLO(best)
    # Choose road.helmet_score on val; test only reports it.
    print("split | rider height px | " + " | ".join(f"P/R at {s}" for s in SCORES))
    for split in ("val", "test"):
        for height in TEST_HEIGHTS:
            cells = [f"{c.precision:.2f}/{c.recall:.2f}"
                     for c in bare_head_counts(model, crops[split], height)]
            print(f"{split} | {height or 'original'} | " + " | ".join(cells))
    shutil.copy(best, args.road_dir / "weights" / "helmet.pt")


if __name__ == "__main__":
    main()
