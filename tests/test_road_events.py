"""Safety checks on synthetic tracks: jittered boxes sampled at 10 fps, no video and no models."""

from collections.abc import Callable

import numpy as np

from discern.config import load_settings
from discern.road.events import run_checks
from discern.road.schemas import CameraMotion, Check, EventKind, Rider, SafetyEvent
from discern.video.types import Track
from discern.vision.boxes import Box

T = load_settings("local_lite").thresholds.road
W, H = 1280, 720
FPS = 10.0
FIXED = CameraMotion(kind="fixed")
MOVING = CameraMotion(kind="moving", median_shift=0.2)
KINDS = [
    "possible_collision",
    "near_miss",
    "no_helmet",
    "overloaded_two_wheeler",
    "person_on_road",
    "wrong_way",
    "stopped_vehicle",
]
SIZES = {"car": (110.0, 60.0), "motorcycle": (55.0, 45.0), "person": (26.0, 68.0)}
Place = Callable[[float], tuple[float, float]]  # seconds -> bottom centre


def track(
    id: int,
    label: str,
    place: Place,
    t0: float = 0.0,
    t1: float = 6.0,
    size: tuple[float, float] | Callable[[float], tuple[float, float]] | None = None,
    jitter: float = 0.03,
) -> Track:
    """A road user whose box edges are off by up to `jitter` of the box in every frame."""
    rng = np.random.default_rng(id)
    frames, times = {}, {}
    for i in range(round(t0 * FPS), round(t1 * FPS) + 1):
        t = i / FPS
        x, y = place(t)
        w, h = size(t) if callable(size) else size or SIZES[label]
        n = rng.uniform(-jitter, jitter, 4) * (w, h, w, h)
        box = Box(x - w / 2 + n[0], y - h + n[1], x + w / 2 + n[2], y + n[3])
        visible = Box(max(box.x1, 0), max(box.y1, 0), min(box.x2, W), min(box.y2, H))
        if visible.x2 > visible.x1 and visible.y2 > visible.y1:
            frames[3 * i], times[3 * i] = visible, t  # sampled from 30 fps video
    return Track(id=id, frames=frames, timestamps=times, scores=dict.fromkeys(frames, 0.8),
                 label=label)


def line(x: float, y: float, vx: float = 0.0, vy: float = 0.0, t0: float = 0.0) -> Place:
    return lambda t: (x + vx * (t - t0), y + vy * (t - t0))


def run(
    tracks: list[Track],
    riders: list[Rider] | None = None,
    camera: CameraMotion = FIXED,
    duration: float | None = None,
) -> tuple[list[SafetyEvent], dict[EventKind, Check]]:
    end = max((t.t_end for t in tracks), default=0.0)
    events, checks = run_checks(
        tracks, riders or [], camera, (W, H), end if duration is None else duration, T
    )
    assert [c.kind for c in checks] == KINDS
    assert [e.id for e in events] == list(range(1, len(events) + 1))
    assert [e.t_start for e in events] == sorted(e.t_start for e in events)
    assert all(e.t_start <= e.t_peak <= e.t_end for e in events)
    return events, {c.kind: c for c in checks}


def kinds(events: list[SafetyEvent]) -> list[str]:
    return [e.kind for e in events]


# riders


def bike(id: int = 7) -> Track:
    return track(id, "motorcycle", line(200, 400, 100))


def test_no_tracks_still_lists_every_check() -> None:
    events, checks = run([])
    assert events == []
    assert "no two-wheeler" in checks["no_helmet"].reason.lower()
    assert checks["no_helmet"].ran and checks["overloaded_two_wheeler"].ran


def test_bare_head_is_flagged_and_a_weak_verdict_is_review() -> None:
    clear = Rider(vehicle_track=7, riders=2, frames_seen=20, bare_heads=1, helmeted_heads=1,
                  helmet_score=0.9, t_best=2.0)
    events, _ = run([bike()], [clear])
    assert kinds(events) == ["no_helmet"]
    assert events[0].certainty == "likely" and events[0].t_peak == 2.0
    assert events[0].track_ids == [7]
    weak = clear.model_copy(update={"helmet_score": 0.55})
    assert run([bike()], [weak])[0][0].certainty == "review"
    brief = clear.model_copy(update={"frames_seen": 2})
    assert run([bike()], [brief])[0][0].certainty == "review"


def test_helmeted_riders_are_not_flagged() -> None:
    worn = Rider(vehicle_track=7, riders=1, frames_seen=20, helmeted_heads=1, helmet_score=0.9)
    assert run([bike()], [worn])[0] == []


def test_helmet_check_did_not_run_when_no_head_was_judged() -> None:
    unseen = Rider(vehicle_track=7, riders=1, frames_seen=20)
    events, checks = run([bike()], [unseen])
    assert events == []
    assert not checks["no_helmet"].ran and checks["no_helmet"].reason


def test_three_people_on_a_two_wheeler_is_overloaded_and_two_is_not() -> None:
    def ridden(n: int, seen: int = 20) -> Rider:
        return Rider(vehicle_track=7, person_tracks=[], riders=n, frames_seen=seen, t_best=1.0)

    events, _ = run([bike()], [ridden(3)])
    assert kinds(events) == ["overloaded_two_wheeler"]
    assert events[0].certainty == "likely" and events[0].measurements["people"] == 3
    assert "3 people" in events[0].reason
    assert run([bike()], [ridden(3, seen=2)])[0][0].certainty == "review"
    assert run([bike()], [ridden(2)])[0] == []


def test_a_flicker_track_never_raises_an_event() -> None:
    short = track(7, "motorcycle", line(200, 400, 100), t1=0.3)
    rider = Rider(vehicle_track=7, riders=4, frames_seen=4, t_best=0.1)
    assert run([short], [rider], duration=6.0)[0] == []
