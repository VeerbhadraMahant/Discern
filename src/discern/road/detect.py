"""Road users: the closed-vocabulary detector mapped to road classes, and the auto-rickshaw
relabel that COCO classes cannot provide."""

from collections.abc import Sequence

import numpy as np

from discern.models.roles import Detection, Detector, Embedder, Image
from discern.road.schemas import MOTOR_VEHICLES, RoadClass
from discern.video.tracks import track_embeddings
from discern.video.types import Track
from discern.vision.boxes import iou

ROAD_CLASSES: dict[str, RoadClass] = {  # COCO name -> road class
    "person": "person",
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "cat": "animal",
    "dog": "animal",
    "horse": "animal",
    "sheep": "animal",
    "cow": "animal",
    "elephant": "animal",
}
VEHICLES = MOTOR_VEHICLES | {"bicycle"}
DUPLICATE_IOU = 0.5
OWN_WIDTH = 0.5  # of the frame width, see `without_own_vehicle`
AT_BOTTOM = 0.985  # of the frame height
RICKSHAW_PROMPT = "a street photo of a three-wheeled auto rickshaw"
OTHER_PROMPTS = [
    f"a street photo of a {name}" for name in ("car", "truck", "bus", "motorcycle", "jeep")
]
# Cosine lead over the best other prompt. Chosen on 79 labelled tracks of an Indian junction; on
# 79 others: precision 0.88, recall 0.83 (18 auto-rickshaws).
RICKSHAW_MARGIN = 0.005


def _duplicates(a: Detection, b: Detection) -> bool:
    """Same object seen twice: one label, or two vehicle classes, on nearly the same box."""
    alike = a.label == b.label or {a.label, b.label} <= VEHICLES
    return alike and iou(a.box, b.box) > DUPLICATE_IOU


def detect_road_users(detector: Detector, image: Image, score: float) -> list[Detection]:
    """Road users scoring at least `score`, labelled with road classes, best score first."""
    found = [d for d in detector.detect(image, list(ROAD_CLASSES)) if d.score >= score]
    kept: list[Detection] = []
    for det in sorted(found, key=lambda d: -d.score):
        det = det.model_copy(update={"label": ROAD_CLASSES[det.label]})
        if not any(_duplicates(det, other) for other in kept):
            kept.append(det)
    return kept


def without_own_vehicle(found: Sequence[Detection], image: Image) -> list[Detection]:
    """Drop the bonnet or dashboard of the camera vehicle, which the detector calls a car: it
    reaches the bottom edge and spans most of the frame."""
    height, width = image.shape[:2]
    return [
        d for d in found
        if d.label not in VEHICLES
        or d.box.y2 < AT_BOTTOM * height
        or d.box.width < OWN_WIDTH * width
    ]


def relabel_auto_rickshaws(tracks: Sequence[Track], embedder: Embedder) -> list[Track]:
    """COCO has no auto-rickshaw, so the detector calls them cars, trucks, buses or motorcycles.
    Relabel the motor vehicles whose best crops match the auto-rickshaw prompt better."""
    vehicles = [t for t in tracks if t.label in MOTOR_VEHICLES and t.best_crops]
    if not vehicles:
        return list(tracks)
    looks = np.stack(track_embeddings(vehicles, embedder))
    prompts = embedder.embed_text([RICKSHAW_PROMPT, *OTHER_PROMPTS])
    similarity = looks @ prompts.T
    lead = similarity[:, 0] - similarity[:, 1:].max(axis=1)
    found = {t.id for t, x in zip(vehicles, lead, strict=True) if x >= RICKSHAW_MARGIN}
    return [
        t.model_copy(update={"label": "auto_rickshaw"}) if t.id in found else t for t in tracks
    ]
