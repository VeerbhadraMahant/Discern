"""The whole analysis on synthetic clips: a red motorcycle with a blue rider, and fake models."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from discern.models.fakes import FakeVLM
from discern.models.roles import Detection, Image
from discern.road.analyse import NEEDS_VIDEO, NO_HELMET_MODEL, TOO_SHORT, analyse
from discern.road.events import NO_RIDER_MATCHED
from discern.road.schemas import SafetyReport
from discern.trace import TraceCollector
from discern.video.pipeline import VideoIngest, ingest_video
from discern.vision.boxes import Box
from tests.synth_video import (
    BLUE,
    RED,
    ColourEmbedder,
    background,
    find_box,
    settings_for,
    write_clip,
)
from tests.test_video_pipeline import profile_json

SIZE = (320, 192)
KINDS = [
    "possible_collision", "near_miss", "no_helmet", "overloaded_two_wheeler",
    "person_on_road", "wrong_way", "stopped_vehicle",
]


def scene(x: int) -> Image:
    """A red motorcycle at `x` and its blue rider."""
    img = background(3, 90, SIZE).copy()
    img[110:160, x : x + 60] = RED
    img[60:130, x + 15 : x + 45] = BLUE
    return img


class RoadDetector:
    """Finds the coloured boxes and names them as COCO does."""

    name = "road"

    def detect(self, image: Image, targets: Sequence[str]) -> list[Detection]:
        boxes = {"motorcycle": find_box(image, 0), "person": find_box(image, 2)}
        return [
            Detection(box=box, label=label, score=0.9, detector=self.name)
            for label, box in boxes.items()
            if box is not None and label in targets
        ]


class BareHeads:
    """Sees one bare head at the top of the rider; remembers the crops it was given."""

    name = "helmet"

    def __init__(self) -> None:
        self.crops: list[tuple[int, int]] = []

    def detect(self, image: Image, targets: Sequence[str]) -> list[Detection]:
        self.crops.append((image.shape[1], image.shape[0]))
        rider = find_box(image, 2)
        assert rider is not None
        head = Box(rider.x1 + 2, rider.y1, rider.x2 - 2, rider.y1 + rider.height / 4)
        return [Detection(box=head, label="no_helmet", score=0.9, detector=self.name)]


def ingest(path: Path, max_long_side: int = 1280) -> VideoIngest:
    settings = settings_for(sample_fps=10.0, max_long_side=max_long_side)
    return ingest_video(path, FakeVLM([profile_json("normal")]), TraceCollector(), {}, settings)


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("analyse") / "ride.mp4"
    return write_clip(path, [scene(20 + 5 * i) for i in range(30)], fps=10)


def run(
    source: VideoIngest, helmets: BareHeads | None, said: list[tuple[float, str]] | None = None
) -> SafetyReport:
    progress = None if said is None else lambda f, m: said.append((f, m))
    return analyse(source, RoadDetector(), helmets, ColourEmbedder(), TraceCollector(), progress)


def test_a_clip_gives_counts_riders_events_and_every_check(clip: Path) -> None:
    said: list[tuple[float, str]] = []
    report = run(ingest(clip), BareHeads(), said)
    assert report.counts == {"motorcycle": 1}  # the rider is not a pedestrian
    assert sorted(t.label for t in report.tracks) == ["motorcycle", "person"]
    (rider,) = report.riders
    assert (rider.riders, rider.bare_heads) == (1, 1)
    assert [c.kind for c in report.checks] == KINDS
    assert [e.kind for e in report.events] == ["no_helmet"]
    fractions = [f for f, _ in said]
    assert fractions == sorted(fractions) and len(fractions) > 30 and fractions[-1] < 1.0


def test_helmet_crops_come_from_full_resolution_frames(clip: Path) -> None:
    helmets = BareHeads()
    report = run(ingest(clip, max_long_side=280), helmets)
    assert report.width == SIZE[0]
    assert 3 <= len(helmets.crops) <= 10
    assert all(height > 125 for _, height in helmets.crops)  # 115 px if downscaled


def test_the_rider_height_floor_counts_pixels_of_the_working_frame(clip: Path) -> None:
    helmets = BareHeads()
    report = run(ingest(clip, max_long_side=160), helmets)  # 70 px tall, 35 in this frame
    assert helmets.crops == []
    check = next(c for c in report.checks if c.kind == "no_helmet")
    assert not check.ran and "large and clear enough" in check.reason


def test_without_the_helmet_model_the_check_is_not_run_and_says_why(clip: Path) -> None:
    report = run(ingest(clip), None)
    check = next(c for c in report.checks if c.kind == "no_helmet")
    assert (check.ran, check.reason) == (False, NO_HELMET_MODEL)
    assert report.riders[0].riders == 1  # counting riders does not need the model


def test_an_image_is_counted_and_checked_for_helmets_but_not_for_motion(tmp_path: Path) -> None:
    path = tmp_path / "photo.png"
    PILImage.fromarray(scene(100)).save(path)
    report = run(ingest(path), BareHeads())
    assert report.counts == {"motorcycle": 1}
    assert (report.duration, report.fps, report.analysed_fps) == (0.0, 0.0, 0.0)
    assert all(len(t.frames) == 1 and t.t_end == 0.0 for t in report.tracks)
    ran = {c.kind: c.ran for c in report.checks}
    assert list(ran) == KINDS
    assert [k for k, v in ran.items() if v] == ["no_helmet", "overloaded_two_wheeler"]
    assert all(c.reason == NEEDS_VIDEO for c in report.checks if not c.ran)
    (event,) = report.events
    assert (event.kind, event.certainty, event.t_peak) == ("no_helmet", "review", 0.0)
    assert (report.riders[0].bare_heads, report.riders[0].frames_seen) == (1, 1)


def test_a_clip_too_short_to_follow_anyone_is_not_reported_as_checked(tmp_path: Path) -> None:
    path = write_clip(tmp_path / "blink.mp4", [scene(20 + 5 * i) for i in range(3)], fps=10)
    report = run(ingest(path), BareHeads())
    assert {(c.ran, c.reason) for c in report.checks} == {(False, TOO_SHORT)}


def test_somebody_is_followed_while_the_camera_swings(tmp_path: Path) -> None:
    rough = np.random.default_rng(0).integers(60, 140, (24, 150, 1), np.uint8)
    world = rough.repeat(8, axis=0).repeat(8, axis=1).repeat(3, axis=2)
    world[60:130, 480:500] = BLUE  # a pole-thin person; the view moves on by more than that
    views = [world[:, 24 * i : 24 * i + SIZE[0]] for i in range(8, 20)]
    report = run(ingest(write_clip(tmp_path / "swing.mp4", views, fps=10)), None)
    (track,) = report.tracks
    assert (track.label, len(track.frames) >= 10) == ("person", True)


def test_an_empty_scene_is_a_report_with_no_events(tmp_path: Path) -> None:
    path = tmp_path / "empty.png"
    PILImage.fromarray(np.asarray(background(3, 90, SIZE))).save(path)
    report = run(ingest(path), BareHeads())
    assert (report.counts, report.events, report.tracks) == ({}, [], [])
    assert len(report.checks) == len(KINDS)


def test_two_wheelers_nobody_could_be_matched_to_are_not_reported_as_checked(
    tmp_path: Path,
) -> None:
    parked = background(3, 90, SIZE).copy()
    parked[110:160, 100:160] = RED
    path = tmp_path / "parked.png"
    PILImage.fromarray(parked).save(path)
    report = run(ingest(path), BareHeads())
    assert report.counts == {"motorcycle": 1}
    reasons = {c.kind: c.reason for c in report.checks if not c.ran}
    assert reasons["no_helmet"] == reasons["overloaded_two_wheeler"] == NO_RIDER_MATCHED
