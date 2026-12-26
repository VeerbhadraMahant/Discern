import numpy as np

from discern.models.fakes import FakeDetector
from discern.models.roles import Detection
from discern.road.detect import detect_road_users
from discern.vision.boxes import Box

IMAGE = np.zeros((100, 200, 3), np.uint8)
HERE = Box(10, 10, 60, 50)


def det(label: str, score: float, box: Box = HERE) -> Detection:
    return Detection(box=box, label=label, score=score, detector="fake")


def labels(*found: Detection, score: float = 0.2) -> list[str]:
    return [d.label for d in detect_road_users(FakeDetector("fake", found), IMAGE, score)]


def test_coco_names_become_road_classes_and_weak_boxes_are_dropped() -> None:
    far = Box(100, 10, 150, 50)
    assert labels(det("cow", 0.8), det("person", 0.6, far), det("car", 0.1)) == ["animal", "person"]


def test_one_vehicle_seen_as_two_classes_keeps_the_best_score() -> None:
    assert labels(det("car", 0.5), det("truck", 0.7, Box(11, 10, 61, 50))) == ["truck"]


def test_a_rider_on_a_motorcycle_is_not_a_duplicate() -> None:
    assert labels(det("person", 0.9), det("motorcycle", 0.8)) == ["person", "motorcycle"]


def test_neighbouring_vehicles_are_both_kept() -> None:
    assert labels(det("car", 0.9), det("car", 0.8, Box(45, 10, 95, 50))) == ["car", "car"]
