"""The place question of the vision model: whom it is asked about, and what follows."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from discern.agent.llm_io import load_prompt
from discern.models.fakes import FakeVLM
from discern.models.roles import Image
from discern.road.on_foot import MAX_QUESTIONS, PeopleWatch, watch_people, with_people
from discern.road.schemas import CameraMotion, Check, Rider, SafetyEvent
from discern.trace import TraceCollector
from discern.video.pipeline import VideoIngest
from discern.video.types import Track
from discern.vision.boxes import Box
from tests.synth_video import background, write_clip
from tests.test_road_analyse import SIZE, ingest

FIXED = CameraMotion(kind="fixed", to_reference={}, median_shift=0.0)


def says(place: str, on_a_vehicle: bool = False) -> str:
    return json.dumps(
        {"what_is_seen": "somebody", "on_a_vehicle": on_a_vehicle, "place": place}
    )


ROAD, OFF = says("road"), says("off_road")


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> VideoIngest:
    path = tmp_path_factory.mktemp("on_foot") / "street.mp4"
    return ingest(write_clip(path, [background(3, 90, SIZE)] * 121, fps=10))


def somebody(start: float, end: float, id: int = 1, height: int = 60, label: str = "person"
             ) -> Track:
    frames = range(round(start * 10), round(end * 10) + 1)
    return Track(
        id=id, label=label, best_crops=[],
        frames={i: Box(100, 50, 100 + height / 2, 50 + height) for i in frames},
        timestamps={i: i / 10 for i in frames}, scores=dict.fromkeys(frames, 0.9),
    )


def flag(start: float, end: float) -> SafetyEvent:
    return SafetyEvent(
        id=1, kind="person_on_road", certainty="likely", t_start=start, t_end=end, t_peak=start,
        track_ids=[1], reason="Measured.",
    )


def watch(
    source: VideoIngest, tracks: Sequence[Track], vlm: FakeVLM,
    events: Sequence[SafetyEvent] = (), riders: Sequence[Rider] = (),
) -> PeopleWatch:
    return watch_people(source, tracks, riders, FIXED, events, vlm, TraceCollector())


def test_prompt_matches_golden_snapshot() -> None:
    golden = Path(__file__).parent / "snapshots" / "place_check.v1.txt"
    assert load_prompt("place_check", 1).render() == golden.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("answers", "stay"),  # the middle of the stretch is asked about first
    [
        ([ROAD, ROAD, ROAD], (1.0, 4.0)),
        ([ROAD, ROAD, OFF], (1.0, 3.0)),
        ([ROAD, OFF, ROAD], (2.0, 4.0)),
        ([ROAD, OFF, OFF], None),  # one picture alone is not enough
        ([OFF], None),
        (["no idea", "no idea"], None),
        ([says("road", on_a_vehicle=True)], None),
    ],
)
def test_two_neighbouring_pictures_on_the_road_make_a_stay(
    clip: VideoIngest, answers: list[str], stay: tuple[float, float] | None
) -> None:
    vlm = FakeVLM(answers)
    seen = watch(clip, [somebody(1, 4)], vlm)
    assert len(vlm.prompts) == len(answers)
    assert [s[:2] for s in seen.stays] == ([] if stay is None else [pytest.approx(stay, abs=0.05)])
    assert (seen.stretches, seen.judged) == (1, 0 if "no idea" in answers else 1)


def test_one_picture_never_counts_twice(clip: VideoIngest) -> None:
    whole = somebody(1, 2.5)
    seen = [*range(10, 13), *range(22, 26)]  # both later parts are nearest to frame 22
    gappy = whole.model_copy(update={
        "frames": {i: whole.frames[i] for i in seen},
        "timestamps": {i: i / 10 for i in seen},
    })
    watched = watch(clip, [gappy], FakeVLM([ROAD, OFF]))
    assert (watched.stays, watched.judged) == ([], 0)


def test_a_moment_that_hangs_on_an_unusable_answer_is_not_judged(clip: VideoIngest) -> None:
    assert watch(clip, [somebody(1, 4)], FakeVLM([ROAD, OFF, "?", "?"])).judged == 0
    assert watch(clip, [somebody(1, 4)], FakeVLM([ROAD, ROAD, "?", "?"])).judged == 1


def test_two_thirds_of_a_short_stay_are_too_short_to_flag(clip: VideoIngest) -> None:
    assert watch(clip, [somebody(1, 2.2)], FakeVLM([ROAD, ROAD, OFF])).stays == []


def test_a_long_stay_is_asked_about_in_parts_and_becomes_one_event(clip: VideoIngest) -> None:
    seen = watch(clip, [somebody(0, 12)], FakeVLM([ROAD] * 6))
    assert seen.stretches == 2
    (event,), _ = with_people([], [], seen)
    assert (event.t_start, event.t_end, event.certainty) == (0.0, 12.0, "review")
    assert event.reason.startswith("Person 1 was on the road for 12.0 s. Only the vision model")


def test_only_the_time_without_a_flag_is_asked_about(clip: VideoIngest) -> None:
    seen = watch(clip, [somebody(0, 6)], FakeVLM([ROAD] * 3), [flag(0, 3), flag(3.5, 3.6)])
    assert seen.stays[0][:2] == pytest.approx((3.1, 6.0), abs=0.05)
    assert watch(clip, [somebody(0, 6)], FakeVLM([]), [flag(0, 5.5)]).stretches == 0


def test_riders_vehicles_and_short_glimpses_are_not_asked_about(clip: VideoIngest) -> None:
    rider = Rider(vehicle_track=9, person_tracks=[1], riders=1, frames_seen=30, t_best=1.0)
    tracks = [somebody(1, 4), somebody(1, 1.8, id=2), somebody(5, 8, id=3, label="car")]
    assert watch(clip, tracks, FakeVLM([]), riders=[rider]).stretches == 0


def test_the_nearest_people_come_first_and_the_rest_is_told(clip: VideoIngest) -> None:
    crowd = [somebody(1, 4, id=i, height=30 + i) for i in range(1, MAX_QUESTIONS + 1)]
    seen = watch(clip, crowd, FakeVLM([ROAD] * 3 + [OFF] * (MAX_QUESTIONS - 3)))
    assert [s[2] for s in seen.stays] == [MAX_QUESTIONS]  # two extra questions were spent on them
    _, (check,) = with_people([], [Check(kind="person_on_road", ran=True, reason="Note.")], seen)
    assert check.reason == (
        f"Note. The vision model did not judge 2 of {MAX_QUESTIONS} further moments with "
        "people on foot."
    )


def test_the_picture_shows_the_person_in_a_red_box(clip: VideoIngest) -> None:
    shown: list[Image] = []

    class Watcher(FakeVLM):
        def generate(self, prompt: str, images: Sequence[Image] = ()) -> str:
            shown.extend(images)
            return super().generate(prompt, images)

    watch(clip, [somebody(1, 4, height=20)], Watcher([OFF]))
    (picture,) = shown
    ys, xs = np.nonzero((picture[..., 0] > 200) & (picture[..., 1] < 90))
    assert max(picture.shape) == 640
    # 60 px of street to each side of a person 10 px wide and 20 px tall, and the line around them
    zoom = 640 / 120
    assert (np.ptp(xs), np.ptp(ys)) == pytest.approx((14 * zoom, 24 * zoom), abs=1.5 * zoom)


def test_a_check_that_knew_no_road_ran_once_the_model_looked() -> None:
    skipped = Check(kind="person_on_road", ran=False, reason="No road.")
    other = Check(kind="wrong_way", ran=False, reason="No road.")
    for watched, ran in ((PeopleWatch([], 1, 1), True), (PeopleWatch(), False)):
        events, (check, same) = with_people([flag(0, 1)], [skipped, other], watched)
        assert (check.ran, same, len(events)) == (ran, other, 1)
        assert check.reason.startswith("No road.")
