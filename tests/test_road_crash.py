"""The crash question of the vision model: which frames it is asked about, and what follows."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from discern.agent.llm_io import load_prompt
from discern.models.fakes import FakeVLM
from discern.models.roles import Image
from discern.road.crash import CrashWatch, watch_for_crashes, with_crashes
from discern.road.schemas import Check, SafetyEvent
from discern.trace import TraceCollector
from discern.video.pipeline import VideoIngest, ingest_video
from tests.synth_video import moving_box_frames, settings_for, write_clip
from tests.test_video_pipeline import profile_json

SNAPSHOTS = Path(__file__).parent / "snapshots"


def says(hit_frame: int | None = None) -> str:
    return json.dumps(
        {"what_happens": "two cars", "hit": hit_frame is not None, "hit_frame": hit_frame}
    )


def before(crashed: bool) -> str:
    return json.dumps({"what_is_seen": "a car on its side", "crashed": crashed})


CLEAN, WRECK = before(False), before(True)


def ingest(path: Path) -> VideoIngest:
    vlm = FakeVLM([profile_json("normal")])
    return ingest_video(path, vlm, TraceCollector(), {}, settings_for(sample_fps=10.0))


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> VideoIngest:
    """4.4 s: 11 frames are looked at, in windows that start at 0, 0.8, 1.6 and 2 s."""
    path = tmp_path_factory.mktemp("crash") / "clip.mp4"
    return ingest(write_clip(path, moving_box_frames(44, step=2), fps=10))


def watch(source: VideoIngest, *replies: str) -> CrashWatch:
    return watch_for_crashes(source, FakeVLM(replies), TraceCollector())


@pytest.mark.parametrize("name", ["crash_check", "crash_confirm", "crash_before"])
def test_prompt_matches_golden_snapshot(name: str) -> None:
    text = load_prompt(name, 1).render(n=6, seconds="2.0", claim="a car hits a bus")
    assert text == (SNAPSHOTS / f"{name}.v1.txt").read_text(encoding="utf-8")


def test_every_moment_is_asked_about_and_the_frame_gives_the_time(clip: VideoIngest) -> None:
    done: list[float] = []
    vlm = FakeVLM([says(), says(), says(), says(4), says(3), CLEAN])
    seen = watch_for_crashes(clip, vlm, TraceCollector(), done.append)
    assert (seen.asked, seen.unanswered, done) == (4, 0, [0.25, 0.5, 0.75, 1.0])
    ((start, end, at),) = seen.hits
    assert (start, end, at) == pytest.approx((2.0, 4.0, 3.2), abs=0.05)
    assert "6 numbered frames show 2.0 seconds" in vlm.prompts[0]
    assert 'reported: "two cars"' in vlm.prompts[-2]


@pytest.mark.parametrize("second", [says(), says(1)])
def test_a_hit_the_second_look_does_not_see_is_dropped(clip: VideoIngest, second: str) -> None:
    seen = watch(clip, says(3), second, says(), says(), says())
    assert (seen.hits, seen.asked, seen.unanswered) == ([], 4, 0)


def test_neighbouring_hits_are_one_situation_dated_by_the_first(clip: VideoIngest) -> None:
    replies = [says(5), says(4), CLEAN, says(), says(2), says(3), CLEAN, says()]
    ((start, end, at),) = watch(clip, *replies).hits
    assert (start, end, at) == pytest.approx((0.0, 3.6, 1.6), abs=0.05)


def test_a_wreck_that_is_there_from_the_first_frame_is_not_a_new_crash(clip: VideoIngest) -> None:
    assert watch(clip, says(1), says(1), says(1), says(1)).hits == []


def test_a_crash_that_happened_before_the_window_is_not_a_new_one(clip: VideoIngest) -> None:
    """The model can date an old wreck to a later frame, so the first picture is judged alone."""
    seen = watch(clip, says(4), says(3), WRECK, says(), says(), says())
    assert (seen.hits, seen.asked, seen.unanswered) == ([], 4, 0)


def test_the_picture_judged_alone_is_the_first_one_without_a_number(clip: VideoIngest) -> None:
    shown: list[Sequence[Image]] = []

    class Watcher(FakeVLM):
        def generate(self, prompt: str, images: Sequence[Image] = ()) -> str:
            shown.append(images)
            return super().generate(prompt, images)

    replies = [says(4), says(3), CLEAN, says(), says(), says()]
    watch_for_crashes(clip, Watcher(replies), TraceCollector())
    window, (alone,) = shown[0], shown[2]
    changed = [int(np.any(alone != picture, axis=-1).sum()) for picture in window]
    ys, xs = np.nonzero(np.any(alone != window[0], axis=-1))
    assert 0 < changed[0] < min(changed[1:])  # only the number, which is in the top left corner
    assert ys.max() < 40 and xs.max() < 40


def test_a_hit_stays_when_the_first_picture_could_not_be_judged(clip: VideoIngest) -> None:
    seen = watch(clip, says(4), says(3), "no idea", "no idea", says(), says(), says())
    assert (len(seen.hits), seen.unanswered) == (1, 0)


def test_a_frame_number_the_model_made_up_stays_inside_the_window(clip: VideoIngest) -> None:
    ((_, end, at),) = watch(clip, says(99), says(3), CLEAN, says(), says(), says()).hits
    assert at == end


@pytest.mark.parametrize(
    "incomplete", ['{"hit": true}', '{"what_happens": "a car hits a van", "hit": true}']
)
def test_a_hit_without_frame_or_description_still_counts(
    clip: VideoIngest, incomplete: str
) -> None:
    first = watch(clip, incomplete, says(3), CLEAN, says(), says(), says())
    second = watch(clip, says(3), incomplete, CLEAN, says(), says(), says())
    assert [(len(seen.hits), seen.unanswered) for seen in (first, second)] == [(1, 0), (1, 0)]


def test_a_collision_check_that_could_not_measure_ran_once_the_model_looked() -> None:
    unmeasured = [Check(kind="possible_collision", ran=False, reason="Too small.")]
    _, (looked,) = with_crashes([], unmeasured, CrashWatch(asked=4))
    assert looked.ran and looked.reason.startswith("Too small. Only the vision model")
    _, (blind,) = with_crashes([], unmeasured, CrashWatch(asked=4, unanswered=4))
    assert not blind.ran


def test_an_image_is_not_asked_about(tmp_path: Path) -> None:
    path = tmp_path / "photo.png"
    PILImage.fromarray(moving_box_frames(1)[0]).save(path)
    assert watch(ingest(path)) == CrashWatch()


def test_moments_without_a_usable_answer_are_reported(clip: VideoIngest) -> None:
    seen = watch(clip, "?", "?", says(), says(), says())
    assert (seen.asked, seen.unanswered, seen.hits) == (4, 1, [])
    checks = [Check(kind="possible_collision", ran=True), Check(kind="near_miss", ran=True)]
    _, (collision, near_miss) = with_crashes([], checks, seen)
    assert "1 of 4 moments" in collision.reason and near_miss.reason == ""


def test_a_measured_collision_is_not_repeated_and_the_rest_is_added_for_review() -> None:
    def event(kind: str, start: float) -> SafetyEvent:
        return SafetyEvent.model_validate(
            {"id": 9, "kind": kind, "certainty": "likely", "t_start": start, "t_end": start + 1,
             "t_peak": start, "track_ids": [1, 2], "reason": "measured"}
        )

    seen = CrashWatch([(1.0, 3.0, 2.0), (9.0, 11.0, 10.0)], asked=9)
    events, _ = with_crashes([event("possible_collision", 3.5), event("near_miss", 9)], [], seen)
    assert [(e.id, e.kind, e.certainty, e.t_peak) for e in events] == [
        (1, "possible_collision", "likely", 3.5),
        (2, "near_miss", "likely", 9.0),
        (3, "possible_collision", "review", 10.0),
    ]
    assert events[2].track_ids == []
