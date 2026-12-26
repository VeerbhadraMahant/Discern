"""Safety checks on synthetic tracks: jittered boxes sampled at 10 fps, no video and no models."""

from collections.abc import Callable

import numpy as np
import pytest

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
    cuts: tuple[float, ...] = (),
) -> tuple[list[SafetyEvent], dict[EventKind, Check]]:
    end = max((t.t_end for t in tracks), default=0.0)
    events, checks = run_checks(
        tracks, riders or [], camera, (W, H), end if duration is None else duration, T, cuts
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


def test_bare_head_is_flagged_for_review_however_clear_it_looks() -> None:
    clear = Rider(vehicle_track=7, riders=2, frames_seen=20, bare_heads=1, helmeted_heads=1,
                  helmet_score=0.9, t_best=2.0)
    events, _ = run([bike()], [clear])
    assert kinds(events) == ["no_helmet"]
    assert events[0].certainty == "review" and events[0].t_peak == 2.0
    assert events[0].track_ids == [7]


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


# person on the road


def traffic(
    y: float = 420, vx: float = 300, n: int = 5, first_id: int = 20, t0: float = 0.0
) -> list[Track]:
    """Cars driving one after another along the same lane, spaced two seconds apart."""
    start = -60 if vx > 0 else W + 60
    return [
        track(first_id + k, "car", line(start, y, vx, t0=t), t0=t, t1=t + 4.6)
        for k in range(n)
        for t in [t0 + 2.0 * k]
    ]


def crossing(id: int, x: float = 640, t0: float = 0.0, y0: float = 330) -> Track:
    return track(id, "person", line(x, y0, 0, 30, t0=t0), t0=t0, t1=t0 + 7)


def on_road(events: list[SafetyEvent]) -> list[SafetyEvent]:
    return [e for e in events if e.kind == "person_on_road"]


def test_person_standing_in_the_lane_is_one_event() -> None:
    walker = track(1, "person", line(700, 415), t0=3, t1=7)
    # detection drops out for half a second and comes back
    for i in [i for i, t in walker.timestamps.items() if 4.5 < t < 5.0]:
        del walker.frames[i], walker.timestamps[i], walker.scores[i]
    lanes = [*traffic(400), *traffic(415, first_id=40, t0=0.7), *traffic(430, first_id=60, t0=1.3)]
    events, checks = run([*lanes, walker])
    [event] = on_road(events)
    assert event.track_ids == [1] and event.certainty == "likely"
    assert 3.5 < event.measurements["seconds"] < 4.5
    assert event.reason.startswith("Person 1 was on the road for")
    assert "allowed" in checks["person_on_road"].reason


def test_person_on_the_pavement_is_not_flagged() -> None:
    events, checks = run([*traffic(), track(1, "person", line(300, 330, 40), t1=10)])
    assert on_road(events) == []
    assert checks["person_on_road"].ran


def test_riders_and_passengers_are_not_pedestrians() -> None:
    def ride(id: int, label: str, dy: float) -> Track:
        return track(id, label, line(100, 420 + dy, 150), t1=7)

    pillion = Rider(vehicle_track=2, person_tracks=[1], riders=1, frames_seen=60,
                    helmeted_heads=1, helmet_score=0.9)
    assert on_road(run([*traffic(), ride(1, "person", -40), ride(2, "motorcycle", 0)],
                       [pillion])[0]) == []
    # the rider association missed this one, but the box still sits on the two-wheeler
    assert on_road(run([*traffic(), ride(1, "person", -12), ride(2, "motorcycle", 0)])[0]) == []
    # a rider whose two-wheeler was never detected moves faster than anyone runs
    assert on_road(run([*traffic(), ride(1, "person", -12)])[0]) == []


def test_people_on_the_road_together_are_one_event() -> None:
    crowd = [track(i, "person", line(400 + 60 * i, 415), t0=i, t1=i + 3) for i in range(1, 6)]
    [event] = on_road(run([*traffic(), *crowd])[0])
    assert event.track_ids == [1, 2, 3, 4, 5]
    assert event.measurements["people"] == 5
    assert event.measurements["most_at_once"] in (3, 4)
    late = track(9, "person", line(700, 415), t0=10, t1=12)
    assert len(on_road(run([*traffic(), *crowd, late])[0])) == 2


def test_road_surface_unknown_without_moving_vehicles() -> None:
    _, checks = run([track(1, "person", line(700, 415)), track(2, "car", line(300, 420))])
    assert not checks["person_on_road"].ran and checks["person_on_road"].reason


def test_dashcam_person_in_the_path_is_flagged_and_on_the_side_is_not() -> None:
    ahead = track(1, "person", line(640, 520), t1=3, size=(50, 150))
    beside = track(2, "person", line(1050, 520), t1=3, size=(50, 150))
    [event] = on_road(run([ahead, beside], camera=MOVING)[0])
    assert event.track_ids == [1]


def test_checks_that_could_not_measure_motion_say_so() -> None:
    sparse = traffic()
    for car in sparse:  # two frames per second: too few to follow any movement
        for i in [i for i in car.frames if i % 15]:
            del car.frames[i], car.timestamps[i], car.scores[i]
    for camera in (FIXED, MOVING):
        _, checks = run(sparse, camera=camera)
        for kind in ("possible_collision", "near_miss", "person_on_road", "wrong_way"):
            assert not checks[kind].ran and checks[kind].reason, kind


# wrong way


def wrong_way(events: list[SafetyEvent]) -> list[SafetyEvent]:
    return [e for e in events if e.kind == "wrong_way"]


def test_vehicle_against_the_flow_is_flagged() -> None:
    against = track(1, "motorcycle", line(1200, 420, -150, t0=14), t0=14, t1=21)
    events, checks = run([*traffic(n=9), against])
    [event] = wrong_way(events)
    assert event.track_ids == [1] and event.certainty == "likely"
    assert event.measurements["seconds"] > 5 and event.measurements["others"] >= 4
    assert "motorcycle 1" in event.reason.lower()
    assert checks["wrong_way"].ran


def test_the_traffic_of_another_view_says_nothing_about_this_one() -> None:
    other_view = track(1, "motorcycle", line(1200, 420, -150, t0=14), t0=14, t1=21)
    before = [t for t in traffic(n=9) if t.t_end < 13]
    assert wrong_way(run([*before, other_view])[0])  # one view: against the flow
    events, checks = run([*before, other_view], cuts=(13.5,))
    assert wrong_way(events) == []
    assert checks["wrong_way"].ran and "1 of 2 views" in checks["wrong_way"].reason


def test_a_view_in_which_nothing_could_be_measured_is_reported() -> None:
    tiny = track(90, "car", line(300, 420, 5, t0=30), t0=30, t1=36, size=(4, 3))
    _, checks = run([*traffic(), tiny], cuts=(28.0,))
    for kind in ("possible_collision", "near_miss", "person_on_road", "stopped_vehicle"):
        assert checks[kind].ran and "1 of 2 views" in checks[kind].reason, kind


def test_a_check_that_ran_in_no_view_gives_the_reason_of_a_measured_view() -> None:
    tiny = track(90, "car", line(300, 420, 5), t1=6, size=(4, 3))
    car = track(91, "car", line(300, 420, 50, t0=10), t0=10, t1=16)
    _, checks = run([tiny, car], camera=MOVING, cuts=(8.0,))
    for kind in ("wrong_way", "stopped_vehicle"):
        assert not checks[kind].ran and "The camera moves" in checks[kind].reason


def test_opposite_lanes_are_not_wrong_way() -> None:
    assert wrong_way(run([*traffic(390), *traffic(450, vx=-300, first_id=40)])[0]) == []


def test_mixed_flow_decides_nothing() -> None:
    both = [*traffic(430, n=5), *traffic(430, vx=-300, n=5, first_id=40)]
    events, checks = run(both)
    assert wrong_way(events) == []
    assert not checks["wrong_way"].ran and checks["wrong_way"].reason


def test_wheels_hidden_by_a_nearer_lane_do_not_read_as_the_wrong_way() -> None:
    """Behind a slow bus only the top of the car shows, and its box ends in the far lane."""
    bus = track(1, "bus", line(1050, 470, -100, t0=12), t0=12, t1=18, size=(380, 82))
    car = track(2, "car", line(1000, 392, -100, t0=12), t0=12, t1=18, size=(110, 32))
    assert wrong_way(run([*traffic(390, n=6), bus, car])[0]) == []


def test_wrong_way_needs_enough_other_vehicles() -> None:
    against = track(1, "car", line(1200, 420, -150, t0=5), t0=5, t1=11)
    events, checks = run([*traffic(n=3), against])
    assert wrong_way(events) == []
    assert not checks["wrong_way"].ran


def test_brief_move_against_the_flow_is_ignored() -> None:
    backing = track(1, "car", line(700, 420, -120, t0=14), t0=14, t1=14.7)
    assert wrong_way(run([*traffic(), backing])[0]) == []


def test_a_camera_that_could_not_be_measured_skips_them_and_says_why() -> None:
    ahead = track(1, "person", line(640, 520), t1=3, size=(50, 150))
    events, checks = run([*traffic(), ahead], camera=CameraMotion(kind="unknown"))
    assert on_road(events) == []  # neither the traffic nor the picture says where the road is
    for kind in ("person_on_road", "wrong_way", "stopped_vehicle"):
        assert not checks[kind].ran and "too little to tell" in checks[kind].reason
    assert checks["near_miss"].ran and "too little to tell" in checks["near_miss"].reason


def test_moving_camera_skips_the_fixed_camera_checks() -> None:
    _, checks = run(traffic(), camera=MOVING)
    for kind in ("wrong_way", "stopped_vehicle"):
        assert not checks[kind].ran and "fixed camera" in checks[kind].reason


# stopped vehicle


def stopped(events: list[SafetyEvent]) -> list[SafetyEvent]:
    return [e for e in events if e.kind == "stopped_vehicle"]


def pulls_up(x: float, y: float, at: float, stay: float, v: float = 200) -> Place:
    """Drives in from the left, stands at `x` from `at` for `stay` seconds, then drives on."""
    return lambda t: (x + v * (min(t - at, 0) + max(t - at - stay, 0)), y)


def test_vehicle_standing_in_a_moving_lane_is_flagged() -> None:
    broken = track(1, "car", pulls_up(640, 420, 14, 14), t0=12, t1=30)
    events, checks = run([*traffic(), broken])
    [event] = stopped(events)
    assert event.track_ids == [1] and event.certainty == "likely"
    assert 13 < event.measurements["seconds"] < 15
    assert checks["stopped_vehicle"].ran
    brief = track(1, "car", pulls_up(640, 420, 14, 5), t0=12, t1=22)
    assert stopped(run([*traffic(), brief])[0]) == []


def test_queue_is_not_a_stopped_vehicle() -> None:
    queue = [
        track(i, "car", pulls_up(800 - 140 * i, 420, 13 + i, 14), t0=11 + i, t1=31)
        for i in range(1, 4)
    ]
    assert stopped(run([*traffic(), *queue])[0]) == []


def test_place_where_others_also_waited_is_not_flagged() -> None:
    first = track(1, "car", pulls_up(640, 420, 14, 10), t0=12, t1=27)
    second = track(2, "car", pulls_up(640, 420, 32, 10), t0=30, t1=45)
    assert stopped(run([*traffic(), first, second])[0]) == []


def test_parked_car_outside_the_flow_is_not_flagged() -> None:
    parked = track(1, "car", line(640, 350), t1=20)
    events, checks = run([*traffic(), parked])
    assert stopped(events) == [] and checks["stopped_vehicle"].ran


def test_kerb_parked_row_that_overlaps_the_lane_in_the_image_is_not_flagged() -> None:
    row = [track(i, "car", line(200 + 150 * i, 417), t1=20) for i in range(1, 5)]
    assert stopped(run([*traffic(), row[0]])[0]) == []
    assert stopped(run([*traffic(), *row])[0]) == []


def test_short_clip_skips_the_stopped_check() -> None:
    _, checks = run(traffic(n=1), duration=5.0)
    assert not checks["stopped_vehicle"].ran and "8 s" in checks["stopped_vehicle"].reason


def test_swaying_camera_does_not_move_a_stationary_vehicle() -> None:
    def sway(t: float) -> float:
        return 60 * np.sin(t)

    def seen(tr: Track) -> Track:
        moved = {i: Box(b.x1 + sway(tr.timestamps[i]), b.y1, b.x2 + sway(tr.timestamps[i]), b.y2)
                 for i, b in tr.frames.items()}
        return tr.model_copy(update={"frames": moved})

    camera = CameraMotion(
        kind="fixed",
        to_reference={3 * i: (1, 0, -sway(i / FPS), 0, 1, 0) for i in range(400)},
    )
    parked = seen(track(2, "car", line(640, 350), t1=20))
    alone, checks = run([parked, seen(track(3, "car", line(300, 600), t1=20))], camera=camera)
    assert alone == [] and not checks["person_on_road"].ran  # nothing moved, so no road was learned
    broken = seen(track(1, "car", pulls_up(640, 420, 14, 14), t0=12, t1=30))
    assert len(stopped(run([*map(seen, traffic()), broken, parked], camera=camera)[0])) == 1


# near miss and possible collision between two road users


def contacts(events: list[SafetyEvent]) -> list[SafetyEvent]:
    return [e for e in events if e.kind in ("near_miss", "possible_collision")]


def brakes(x: float, y: float, v: float, at: float, stop: float) -> Place:
    """Drives at `v` px/s from `x`, then brakes evenly from `at` to a halt in `stop` seconds."""

    def place(t: float) -> tuple[float, float]:
        braking = min(max(t - at, 0), stop)
        return x + v * min(t, at) + v * braking - v * braking**2 / (2 * stop), y

    return place


def test_emergency_stop_short_of_a_crossing_motorcycle_is_a_near_miss() -> None:
    # at 24 px per metre: 45 km/h, braking at 8 m/s2, one metre left at the end
    car = track(4, "car", brakes(100, 420, 300, at=1.2, stop=1.5), t1=4)
    bike = track(9, "motorcycle", line(792, 420), t1=4)
    events = contacts(run([car, bike])[0])
    assert kinds(events) == ["near_miss"]
    [event] = events
    assert event.track_ids == [4, 9] and 1.2 < event.t_peak < 2.7
    assert event.measurements["seconds_to_contact"] <= 0.8
    assert event.reason == (
        f"Car 4 and motorcycle 9 closed to {event.measurements['seconds_to_contact']:.1f} s "
        "from contact but did not touch."
    )


def test_normal_following_and_stopping_behind_a_car_is_not_flagged() -> None:
    lead, follow = brakes(300, 420, 200, 2, 3), brakes(130, 420, 200, 2.4, 3)
    assert contacts(run([track(1, "car", lead), track(2, "car", follow)])[0]) == []


def test_opposite_lanes_passing_is_not_flagged() -> None:
    for gap in (40, 30, 22):
        near = track(1, "car", line(100, 420 + gap, 350), t1=3)
        far = track(2, "car", line(1150, 420, -350), t1=3)
        assert contacts(run([near, far])[0]) == [], gap


def test_car_passing_behind_another_is_not_flagged() -> None:
    front = track(1, "car", line(640, 460), t1=5, size=(220, 120))
    behind = track(2, "car", line(100, 420, 250), t1=5)
    assert contacts(run([front, behind])[0]) == []


def test_car_vanishing_behind_a_bus_is_not_a_collision() -> None:
    """The visible part shrinks against the bus while the car drives on at the same speed."""
    bus = track(1, "bus", line(800, 440), t1=5, size=(360, 150))

    def visible_width(t: float) -> float:
        return float(np.clip(620 - (45 + 260 * t), 12, 110))

    car = track(2, "car", lambda t: (45 + 260 * t + visible_width(t) / 2, 425), t1=2.1,
                size=lambda t: (visible_width(t), 60))
    assert contacts(run([bus, car])[0]) == []


def test_abrupt_stop_at_contact_is_a_possible_collision_and_not_a_near_miss() -> None:
    car = track(4, "car", lambda t: (100 + 300 * min(t, 1.55), 420), t1=5)
    bike = track(9, "motorcycle", line(645, 420), t1=5)
    [event] = contacts(run([car, bike])[0])
    assert event.kind == "possible_collision" and event.track_ids == [4, 9]
    assert event.certainty == "likely" and event.measurements["speed_change"] < -1.5
    assert abs(event.t_peak - 1.5) < 0.4 and "may be a collision" in event.reason


def test_people_are_not_near_missed_by_their_own_vehicle_or_each_other() -> None:
    a = track(1, "person", line(400, 420, 60), t1=5)
    b = track(2, "person", line(700, 420, -60), t1=5)
    assert contacts(run([a, b])[0]) == []


def test_pair_on_a_moving_camera_is_never_more_than_review() -> None:
    car = track(4, "car", lambda t: (100 + 300 * min(t, 1.55), 420), t1=5)
    bike = track(9, "motorcycle", line(645, 420), t1=5)
    assert {e.certainty for e in contacts(run([car, bike], camera=MOVING)[0])} == {"review"}


# seen from the camera vehicle: a pinhole camera 1.3 m above the road, horizon at mid-height

FOCAL = 650.0
METRES = {"car": (1.8, 1.5), "person": (0.6, 1.7), "motorcycle": (0.8, 1.6)}


def ahead(
    id: int, label: str, across: Callable[[float], float], away: Callable[[float], float],
    t0: float = 0.0, t1: float = 5.0,
) -> Track:
    """A road user `across` metres right of the camera and `away` metres in front of it."""
    w, h = METRES[label]
    return track(
        id, label,
        lambda t: (W / 2 + FOCAL * across(t) / away(t), H / 2 + FOCAL * 1.3 / away(t)),
        t0, t1, size=lambda t: (FOCAL * w / away(t), FOCAL * h / away(t)),
    )


def braking(v: float, start: float, at: float, stop: float) -> Callable[[float], float]:
    """Distance to something standing `start` metres ahead when braking at `at` for `stop` s."""
    drive = brakes(0, 0, v, at, stop)
    return lambda t: start - drive(t)[0]


def test_dashcam_person_stepping_out_ahead_is_a_near_miss_with_the_camera_vehicle() -> None:
    # 12 m/s, braking at 8 m/s2, one and a half metres short of the person
    away = braking(12, 22.5, at=1.0, stop=1.5)
    everything, _ = run([ahead(3, "person", lambda t: 0.2, away)], camera=MOVING)
    events = contacts(everything)
    assert kinds(events) == ["near_miss"] and len(on_road(everything)) == 1
    assert events[0].track_ids == [3]
    assert "camera vehicle" in events[0].reason and "person 3" in events[0].reason


def test_dashcam_normal_stop_behind_a_car_is_not_flagged() -> None:
    # 12 m/s, braking at 3 m/s2, three metres left
    away = braking(12, 51, at=2.0, stop=4.0)
    assert contacts(run([ahead(3, "car", lambda t: 0, away, t1=8)], camera=MOVING)[0]) == []


def test_dashcam_oncoming_car_in_the_other_lane_is_not_flagged() -> None:
    oncoming = ahead(3, "car", lambda t: -3.5, lambda t: 90 - 28 * t, t1=3.1)
    assert contacts(run([oncoming], camera=MOVING)[0]) == []


def test_dashcam_person_lost_at_close_range_is_a_possible_collision() -> None:
    struck = ahead(3, "person", lambda t: 0.1, lambda t: 24 - 8 * t, t1=2.6)
    events = contacts(run([struck], camera=MOVING, duration=8.0)[0])
    assert kinds(events) == ["possible_collision"]
    assert events[0].track_ids == [3] and "may be a collision" in events[0].reason
    # the clip simply ended there: nothing was seen to happen
    assert kinds(contacts(run([struck], camera=MOVING)[0])) == ["near_miss"]


def test_dashcam_person_lost_at_a_cut_is_not_a_collision() -> None:
    struck = ahead(3, "person", lambda t: 0.1, lambda t: 24 - 8 * t, t1=2.6)
    next_scene = track(4, "car", line(300, 500), t0=2.7, t1=8)
    closer = {3 * i: (1 - i / 60, 0, 0, 0, 1 - i / 60, 0) for i in range(27)}
    camera = CameraMotion(kind="moving", to_reference=closer | {81: (1, 0, 0, 0, 1, 0)})
    assert kinds(contacts(run([struck, next_scene], camera=camera)[0])) == ["near_miss"]


def test_dashcam_abrupt_stop_at_close_range_is_a_possible_collision() -> None:
    def zoom(t: float) -> float:  # the background grows until the camera vehicle stops at 2.6 s
        return float(np.exp(-0.5 * min(t, 2.6)))

    camera = CameraMotion(
        kind="moving",
        to_reference={
            3 * i: (zoom(i / FPS), 0, W / 2 * (1 - zoom(i / FPS)), 0, zoom(i / FPS),
                    H / 2 * (1 - zoom(i / FPS)))
            for i in range(80)
        },
    )
    hit = ahead(3, "car", lambda t: 0.1, lambda t: 24 - 8 * min(t, 2.6), t1=6)
    events = contacts(run([hit], camera=camera)[0])
    assert kinds(events) == ["possible_collision"]


def test_stationary_objects_seen_from_a_panning_camera_are_not_flagged() -> None:
    def pan(x: float, y: float) -> Place:
        return lambda t: (x + 250 * np.sin(t), y)

    parked = [track(1, "car", pan(500, 520), size=(180, 110)),
              track(2, "car", pan(760, 525), size=(180, 110)),
              track(3, "person", pan(640, 500), size=(40, 110))]
    assert contacts(run(parked, camera=MOVING)[0]) == []


# dense traffic that never interacts, seen by a roadside camera 6 m up

SHAPES = {"car": (4.4, 1.8, 1.5), "motorcycle": (2.0, 0.8, 1.6), "bus": (11.0, 2.5, 3.1),
          "person": (0.6, 0.6, 1.7)}  # length, width, height in metres


def hide(box: Box, nearer: list[Box]) -> Box | None:
    """What a detector sees of a box once closer road users cover part of it."""
    for n in nearer:
        x1, y1, x2, y2 = box
        if n.x1 <= x1 and n.x2 >= x2 and n.y1 < y2 <= n.y2:
            y2 = max(n.y1, y1)
        elif n.y1 <= y1 + 0.3 * (y2 - y1) and n.y2 >= y2:
            if n.x1 <= x1 < n.x2:
                x1 = min(n.x2, x2)
            elif n.x1 < x2 <= n.x2:
                x2 = max(n.x1, x1)
        if (x2 - x1) * (y2 - y1) < 0.3 * box.area:
            return None
        box = Box(x1, y1, x2, y2)
    return box


def street(seed: int, along: bool, seconds: float = 12.0) -> list[Track]:
    """Six lanes, both directions, constant speed per lane and pavements with people. `along`:
    the camera looks down the road instead of across it."""
    rng = np.random.default_rng(seed)
    movers: list[tuple[str, float, float, float]] = []  # label, lane, start, speed
    for n in range(6):
        speed = rng.uniform(5, 14) * (1 if n < 3 else -1)
        place = -90.0
        while place < 90:
            label = str(rng.choice(["car", "car", "motorcycle", "bus"]))
            place += SHAPES[label][0] / 2
            movers.append((label, 3.5 * n, place - speed * seconds / 2, speed))
            place += SHAPES[label][0] / 2 + rng.uniform(1.5, 12)
    movers += [("person", rng.choice([-3.5, 21.0]) + rng.uniform(-0.8, 0.8), rng.uniform(-40, 40),
                rng.uniform(-1.5, 1.5)) for _ in range(12)]
    seen: list[dict[int, Box]] = [{} for _ in movers]
    for i in range(round(seconds * FPS)):
        views = []
        for k, (label, lane, start, speed) in enumerate(movers):
            length, width, height = SHAPES[label]
            on_lane = start + speed * i / FPS
            if along:
                x, near, wide, deep = lane - 9, on_lane + 75 - length / 2, width, length
            else:
                x, near, wide, deep = on_lane, lane + 20 - width / 2, length, width
            if not 8 < near < 90:
                continue
            f, far = 1100.0, near + deep
            views.append((near, k, Box(
                W / 2 + min(f * (x - wide / 2) / z for z in (near, far)),
                150 + min(f * (6 - height) / z for z in (near, far)),
                W / 2 + max(f * (x + wide / 2) / z for z in (near, far)),
                150 + f * 6 / near,
            )))
        views.sort()
        for rank, (_, k, box) in enumerate(views):
            left = hide(box, [v[2] for v in views[:rank]])
            if left is None or rng.random() < 0.03:  # hidden, or missed by the detector
                continue
            jitter = rng.uniform(-0.02, 0.02, 4) * ([left.width, left.height] * 2)
            x1, y1, x2, y2 = np.clip(np.array(left) + jitter, 0, [W, H, W, H])
            if x2 > x1 and y2 > y1:
                seen[k][3 * i] = Box(x1, y1, x2, y2)
    return [
        Track(id=k + 1, frames=boxes, timestamps={i: i / 3 / FPS for i in boxes},
              scores=dict.fromkeys(boxes, 0.8), label=movers[k][0])
        for k, boxes in enumerate(seen) if boxes
    ]


@pytest.mark.parametrize("along", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_dense_traffic_that_never_interacts_raises_nothing(seed: int, along: bool) -> None:
    events, checks = run(street(seed, along))
    assert [e for e in events if e.kind != "person_on_road"] == []
    assert checks["wrong_way"].ran
