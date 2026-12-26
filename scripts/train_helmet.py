"""Train the helmet classifier: a head detector (helmet / no_helmet) for two-wheeler crops.

Data: data/road/helmet_labelled, the labelled parts of cute-face/bike-helmet-dataset (CC BY 4.0).
Its train, valid and test folders are augmented copies of the pictures in helmet_voc
(BikesHelmets12_png_jpg.rf.* is a copy of BikesHelmets12.png), so mixing the two would leak test
pictures into training. Only the helmet_voc originals are used, split by the folder their copy is
in; the originals without a copy join the test split. Pictures that look like one in a later split
are dropped from the earlier one.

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

from discern.eval.datasets import DATA_DIR
from discern.eval.metrics import Counts, match_image
from discern.eval.types import GroundTruthBox
from discern.models.roles import Detection
from discern.road.riders import CROP_PAD, HEAD_LABELS
from discern.vision.boxes import Box, clip, expand, iou, scale

LABELS = {"With Helmet": "helmet", "Without Helmet": "no_helmet"}
FOLDERS = {"train": "train", "valid": "val", "test": "test"}
SAME_PICTURE_BITS = 20  # of 256 dHash bits
RIDER_HEADS = 4.5  # rider box over head box height, median 4.4 on 427 riders found by yolo26m
TRAIN_HEIGHTS = (35, 120)  # rider height in px of the degraded training copies
TEST_HEIGHTS = (None, 100, 60, 40)  # None: as photographed
SCORES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
IMAGE_SIZE = 320

Crop = tuple[PILImage.Image, list[GroundTruthBox], float]  # picture, heads, rider height in px


def read_heads(xml: Path, size: tuple[int, int]) -> list[GroundTruthBox]:
    """The labelled heads; none for the few files whose boxes lie outside the picture."""
    heads = []
    for obj in ET.parse(xml).getroot().iter("object"):
        x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{k}", "")) for k in
                          ("xmin", "ymin", "xmax", "ymax"))
        if x2 > size[0] + 1 or y2 > size[1] + 1:
            return []
        label = LABELS[obj.findtext("name", "")]
        heads.append(GroundTruthBox(box=Box(x1, y1, x2, y2), label=label))
    return heads


def dhash(picture: PILImage.Image) -> np.ndarray:
    grey = np.asarray(picture.convert("L").resize((17, 16)), dtype=int)
    return (grey[:, 1:] > grey[:, :-1]).ravel()


def drop_leaks(hashes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Which pictures of each split to keep: none that looks like a picture of a later split."""
    keep = {}
    for i, (name, own) in enumerate(hashes.items()):
        later = np.concatenate([np.empty((0, own.shape[1]), bool), *list(hashes.values())[i + 1:]])
        distance = (own[:, None] != later[None]).sum(axis=2)
        keep[name] = (distance > SAME_PICTURE_BITS).all(axis=1)
    return keep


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
    """A small, slightly blurred copy, darkened with the shot noise that comes with little light."""
    picture, heads, height = shrink(crop, rng.uniform(*TRAIN_HEIGHTS))
    picture = picture.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 1.0)))
    dark = rng.uniform(0.0, 1.0)
    light = (1 - 0.5 * dark) * (np.asarray(picture) / 255.0) ** (1 + dark)
    photons = 255 - 160 * dark
    noisy = np.random.default_rng(rng.randrange(1 << 30)).poisson(light * photons) / photons
    pixels = np.clip(noisy * 255, 0, 255).astype(np.uint8)
    return PILImage.fromarray(pixels), heads, height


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

    data = args.road_dir / "helmet_labelled"
    copy_in = {
        f.name.split("_png_jpg.rf.")[0]: split
        for folder, split in FOLDERS.items() for f in (data / folder).glob("*.jpg")
    }
    pictures: dict[str, list[tuple[Path, PILImage.Image]]] = {s: [] for s in FOLDERS.values()}
    for file in sorted((data / "helmet_voc" / "images").glob("*.png")):
        pictures[copy_in.get(file.stem, "test")].append((file, PILImage.open(file).convert("RGB")))
    keep = drop_leaks({s: np.array([dhash(p) for _, p in found]) for s, found in pictures.items()})
    crops: dict[str, list[Crop]] = {}
    for split, found in pictures.items():
        kept = [pair for pair, ok in zip(found, keep[split], strict=True) if ok]
        crops[split] = [
            crop
            for file, picture in kept
            for crop in rider_crops(picture, read_heads(
                data / "helmet_voc" / "annotations" / f"{file.stem}.xml", picture.size))
        ]
        print(f"{split}: {len(kept)} of {len(found)} pictures kept, {len(crops[split])} heads")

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
    # amp stays off because its check downloads a model. Ultralytics still fetches Arial.ttf, once,
    # if the machine's user settings folder lacks it.
    YOLO(args.base).train(
        data=out / "data.yaml", epochs=args.epochs, imgsz=IMAGE_SIZE, batch=8, workers=1, seed=0,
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
