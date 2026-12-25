"""Road users: the closed-vocabulary detector mapped to road classes, and the auto-rickshaw
relabel that COCO classes cannot provide."""

from collections.abc import Sequence

from discern.models.roles import Detection, Detector, Image
from discern.road.schemas import MOTOR_VEHICLES, RoadClass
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
