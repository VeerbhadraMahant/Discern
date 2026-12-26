from collections.abc import Sequence

import numpy as np

from discern.models.fakes import FakeDetector
from discern.models.roles import Detection, Embeddings, Image
from discern.road.detect import (
    RICKSHAW_PROMPT,
    detect_road_users,
    relabel_auto_rickshaws,
    without_own_vehicle,
)
from discern.video.types import Track, TrackCrop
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


def test_the_bonnet_of_the_camera_vehicle_is_not_a_road_user() -> None:
    bonnet, passing = det("car", 0.6, Box(5, 60, 120, 100)), det("bus", 0.9, Box(0, 5, 80, 100))
    ahead = det("truck", 0.9, Box(20, 5, 180, 90))
    assert without_own_vehicle([bonnet, passing, ahead], IMAGE) == [passing, ahead]


class YellowIsARickshaw:
    """Embeds yellow crops and the auto-rickshaw prompt alike, everything else apart from them."""

    def embed_images(self, images: Sequence[Image]) -> Embeddings:
        return np.array([[1, 0] if i[0, 0, 0] else [0, 1] for i in images], np.float32)

    def embed_text(self, texts: Sequence[str]) -> Embeddings:
        return np.array([[1, 0] if t == RICKSHAW_PROMPT else [0, 1] for t in texts], np.float32)


def track(track_id: int, label: str, red: int) -> Track:
    crop = TrackCrop(
        frame_index=0, time=0.0, box=HERE, rank=1.0, image=np.full((8, 8, 3), red, np.uint8)
    )
    return Track(
        id=track_id, frames={0: HERE}, timestamps={0: 0.0}, scores={0: 0.9}, label=label,
        best_crops=[crop],
    )


def test_only_motor_vehicles_that_look_like_auto_rickshaws_are_relabelled() -> None:
    tracks = [track(1, "car", 255), track(2, "car", 0), track(3, "person", 255)]
    relabelled = relabel_auto_rickshaws(tracks, YellowIsARickshaw())
    assert [t.label for t in relabelled] == ["auto_rickshaw", "car", "person"]


def test_relabelling_without_vehicles_changes_nothing() -> None:
    tracks = [track(1, "person", 255)]
    assert relabel_auto_rickshaws(tracks, YellowIsARickshaw()) == tracks
