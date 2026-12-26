import numpy as np
import pytest

from discern.config.settings import load_settings
from discern.models.roles import Detection, Image
from discern.road.riders import View, find_riders, judge_helmets, rider_view
from discern.road.schemas import Rider
from discern.video.types import SampledFrame, Track
from discern.vision.boxes import Box
from tests.query_fakes import Rect, make_track

THRESHOLDS = load_settings("local_lite").thresholds.road
N = 10

BIKE: Rect = (100, 100, 200, 180)
DRIVER: Rect = (125, 50, 170, 165)
PILLION: Rect = (150, 45, 195, 160)


def shift(rect: Rect, dx: float) -> Rect:
    return (rect[0] + dx, rect[1], rect[2] + dx, rect[3])


def moving(rect: Rect, n: int = N, speed: float = 20) -> list[Rect]:
    return [shift(rect, speed * i) for i in range(n)]


def riders_of(*tracks: Track) -> list[tuple[int, list[int], int]]:
    return [(r.vehicle_track, r.person_tracks, r.riders) for r in find_riders(tracks)]


def test_driver_and_pillion_moving_with_the_motorcycle() -> None:
    bike = make_track(1, "motorcycle", moving(BIKE))
    driver = make_track(2, "person", moving(DRIVER))
    pillion = make_track(3, "person", moving(PILLION))
    (rider,) = find_riders([bike, driver, pillion])
    assert (rider.vehicle_track, rider.person_tracks, rider.riders) == (1, [2, 3], 2)
    assert rider.frames_seen == N


def test_a_vehicle_without_people_and_a_car_driver_give_no_rider() -> None:
    assert riders_of(make_track(1, "motorcycle", moving(BIKE))) == []
    assert riders_of(
        make_track(1, "car", moving(BIKE)), make_track(2, "person", moving(DRIVER))
    ) == []


def test_pedestrian_walking_behind_a_parked_motorcycle_is_not_a_rider() -> None:
    parked = make_track(1, "motorcycle", [BIKE] * 30)
    passer_by = make_track(2, "person", [shift(DRIVER, 10 * (i - 15)) for i in range(30)])
    assert riders_of(parked, passer_by) == []
    # Seen only while overlapping the motorcycle (hidden before and after): still no rider.
    glimpse = make_track(3, "person", [shift(DRIVER, 15 * (i - 3)) for i in range(7)], t0=5.0)
    assert riders_of(parked, glimpse) == []


def test_pedestrian_pausing_at_a_parked_motorcycle_is_not_a_rider() -> None:
    parked = make_track(1, "motorcycle", [BIKE] * 30)
    steps = [*range(-13, 0), *[0] * 4, *range(1, 14)]
    assert riders_of(parked, make_track(2, "person", [shift(DRIVER, 30 * s) for s in steps])) == []


def test_person_beyond_or_in_front_of_the_motorcycle_is_not_a_rider() -> None:
    bike = make_track(1, "motorcycle", moving(BIKE))
    beyond = make_track(2, "person", moving((130, 40, 160, 115)))  # feet above the seat
    in_front = make_track(3, "person", moving((130, 90, 180, 240)))  # feet well below the wheels
    assert riders_of(bike, beyond, in_front) == []


def test_sequential_fragments_are_one_person() -> None:
    bike = make_track(1, "motorcycle", moving(BIKE))
    first = make_track(2, "person", moving(DRIVER)[:5])
    second = make_track(3, "person", moving(DRIVER)[5:], t0=2.5)
    assert riders_of(bike, first, second) == [(1, [2, 3], 1)]


def test_a_brief_extra_person_does_not_raise_the_count() -> None:
    bike = make_track(1, "motorcycle", moving(BIKE, 20))
    driver = make_track(2, "person", moving(DRIVER, 20))
    flicker = make_track(3, "person", moving(PILLION, 20)[:3])
    assert riders_of(bike, driver, flicker)[0][2] == 1


def test_a_rider_beside_another_motorcycle_counts_once() -> None:
    left, right = make_track(1, "motorcycle", moving(BIKE)), make_track(
        2, "motorcycle", moving(shift(BIKE, 60))
    )
    a, b = make_track(3, "person", moving(DRIVER)), make_track(
        4, "person", moving(shift(DRIVER, 60))
    )
    assert riders_of(left, right, a, b) == [(1, [3], 1), (2, [4], 1)]


# judge_helmets: a scripted classifier, one entry per view


class ScriptedHeads:
    name = "heads"

    def __init__(self, views: list[list[Detection]]) -> None:
        self.views = views
        self.calls = 0

    def detect(self, image: Image, targets: object) -> list[Detection]:
        self.calls += 1
        return self.views[self.calls - 1]


def head(label: str, x: float = 45, y: float = 30, score: float = 0.9) -> Detection:
    return Detection(box=Box(x, y, x + 20, y + 22), label=label, score=score, detector="heads")


BIKE_TRACK = make_track(1, "motorcycle", [BIKE] * N)
DRIVER_TRACK = make_track(2, "person", [DRIVER] * N)
FRAME = np.zeros((300, 400, 3), np.uint8)


def views(n: int, tracks: list[Track], rider: Rider) -> list[View]:
    frames = [SampledFrame(index=i, time=i * 0.5, image=FRAME, original_size=(400, 300))
              for i in range(n)]
    found = [rider_view(rider, tracks, f) for f in frames]
    return [v for v in found if v is not None]


def judge(per_view: list[list[Detection]], pillion: bool = False) -> Rider:
    tracks = [BIKE_TRACK, DRIVER_TRACK]
    if pillion:
        tracks.append(make_track(3, "person", [PILLION] * N))
    (rider,) = find_riders(tracks)
    crops = {1: views(len(per_view), tracks, rider)}
    (judged,) = judge_helmets([rider], tracks, crops, ScriptedHeads(per_view), THRESHOLDS)
    return judged


def test_rider_view_is_the_padded_union_with_the_rider_height_in_crop_pixels() -> None:
    (rider,) = find_riders([BIKE_TRACK, DRIVER_TRACK])
    half = SampledFrame(index=0, time=0.0, image=FRAME, original_size=(800, 600))
    time, crop, height = rider_view(rider, [BIKE_TRACK, DRIVER_TRACK], half) or pytest.fail()
    assert time == 0.0
    assert height == pytest.approx(115 / 2)
    assert 60 < crop.shape[1] < 80  # union is 100 px wide, half that in the working frame


def test_agreeing_views_give_a_verdict() -> None:
    judged = judge([[head("no_helmet")]] * 4)
    assert (judged.bare_heads, judged.helmeted_heads) == (1, 0)
    assert judged.helmet_score == pytest.approx(0.9)
    judged = judge([[head("helmet"), head("no_helmet", x=80)]] * 4, pillion=True)
    assert (judged.bare_heads, judged.helmeted_heads) == (1, 1)


def test_disagreeing_views_give_no_verdict() -> None:
    judged = judge([[head("no_helmet")], [head("helmet")]] * 2)
    assert (judged.bare_heads, judged.helmeted_heads, judged.helmet_score) == (0, 0, 0.0)


def test_too_few_views_or_weak_scores_give_no_verdict() -> None:
    assert judge([[head("no_helmet")]] * 2).bare_heads == 0
    weak = THRESHOLDS.helmet_score - 0.05
    assert judge([[head("no_helmet", score=weak)]] * 4).bare_heads == 0


def test_one_head_with_two_labels_keeps_the_stronger() -> None:
    both = [head("helmet", score=0.95), head("no_helmet", x=47)]
    judged = judge([both] * 4)
    assert (judged.bare_heads, judged.helmeted_heads) == (0, 1)


def test_a_head_outside_the_riders_boxes_is_ignored() -> None:
    # A pedestrian's head at the edge of the crop, and a "head" down at the wheel.
    judged = judge([[head("no_helmet", x=0), head("no_helmet", y=120)]] * 4)
    assert judged.bare_heads == 0


def test_small_riders_are_never_shown_to_the_classifier() -> None:
    small = [make_track(1, "motorcycle", [(50, 50, 70, 66)] * N),
             make_track(2, "person", [(55, 40, 64, 63)] * N)]
    (rider,) = find_riders(small)
    crops = {1: views(4, small, rider)}
    classifier = ScriptedHeads([])
    (judged,) = judge_helmets([rider], small, crops, classifier, THRESHOLDS)
    assert classifier.calls == 0
    assert judged == rider
