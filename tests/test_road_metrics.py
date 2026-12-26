from pathlib import Path
from typing import Any

import pytest

from discern.eval.road_metrics import (
    Report,
    RoadLabel,
    camera_accuracy,
    count_scores,
    event_scores,
    rider_scores,
    summarise,
)

LABELS = Path(__file__).parent / "fixtures" / "road_labels"


def _label(**fields: Any) -> RoadLabel:
    base: dict[str, Any] = {
        "name": "a", "clip": "a", "t0": 0.0, "t1": 60.0, "width": 100, "height": 100,
        "camera": "fixed", "counts": {},
        "complete_kinds": ["near_miss", "possible_collision"], "events": [], "no_event": [],
        "riders": [],
    }  # fmt: skip
    return RoadLabel.model_validate(base | fields)


def _report(**fields: Any) -> Report:
    base: dict[str, Any] = {
        "width": 100, "height": 100, "camera": {"kind": "fixed", "median_shift": 0.0},
        "counts": {}, "events": [], "tracks": [], "stage": "done",
    }  # fmt: skip
    return Report.model_validate(base | fields)


def _event(kind: str, start: float, end: float, **extra: Any) -> dict[str, Any]:
    return {"kind": kind, "t_start": start, "t_end": end, "t_peak": (start + end) / 2} | extra


def _clear(kind: str, start: float, end: float) -> dict[str, Any]:
    return _event(kind, start, end, strength="clear")


def _arguable(kind: str, start: float, end: float) -> dict[str, Any]:
    return _event(kind, start, end, strength="arguable")


def test_count_scores_exact_error_and_range() -> None:
    label = _label(counts={
        "car": {"count": 10, "min": 8, "max": 12},
        "bus": {"count": 1, "min": 1, "max": 1},
        "person": {"count": None, "min": 50, "max": 90},
    })  # fmt: skip
    other = _label(counts={"car": {"count": 3, "min": 3, "max": 3}})
    scores = count_scores([
        (label, _report(counts={"car": 12, "person": 40})),
        (other, _report(counts={"car": 3})),
    ])  # fmt: skip
    assert scores["car"] == {"windows": 2, "exact": 0.5, "mae": 1.0, "in_range": 1.0}
    # a class the report does not list was counted as zero
    assert scores["bus"] == {"windows": 1, "exact": 0.0, "mae": 1.0, "in_range": 0.0}
    # a crowd has a range but no exact count
    assert scores["person"] == {"windows": 1, "exact": None, "mae": None, "in_range": 0.0}


def test_event_matches_by_overlap_or_close_peaks() -> None:
    label = _label(events=[_clear("near_miss", 10.0, 11.0), _clear("near_miss", 30.0, 31.0)])
    report = _report(events=[
        _event("near_miss", 10.9, 14.0),  # overlaps the first
        _event("near_miss", 31.5, 32.2),  # peak 31.85, 1.35 s after the second label's middle
        _event("near_miss", 50.0, 51.0),  # nothing there
        _event("possible_collision", 10.0, 11.0),  # another kind
    ])  # fmt: skip
    scores = event_scores([(label, report)], {"near_miss"})
    assert (scores["labelled"], scores["found"], scores["predicted"]) == (2, 2, 3)
    assert scores["recall"] == 1.0
    assert scores["precision"] == pytest.approx(2 / 3)
    both = event_scores([(label, report)], {"near_miss", "possible_collision"})
    assert both["precision"] == pytest.approx(3 / 4)


def test_arguable_events_are_neither_misses_nor_false_alarms() -> None:
    label = _label(events=[_arguable("near_miss", 5.0, 6.0)], no_event=[(0.0, 60.0)])
    report = _report(events=[_event("near_miss", 5.0, 6.0)])
    flagged = event_scores([(label, report)], {"near_miss"})
    assert flagged["precision"] is None and flagged["recall"] is None
    assert flagged["false_alarms_per_minute"] == 0.0
    assert event_scores([(label, _report())], {"near_miss"})["recall"] is None


def test_false_alarms_per_minute_uses_only_quiet_spans_and_complete_kinds() -> None:
    label = _label(no_event=[(0.0, 20.0), (40.0, 50.0)])
    report = _report(events=[
        _event("near_miss", 1.0, 2.0),
        _event("near_miss", 45.0, 46.0),
        _event("near_miss", 30.0, 31.0),  # wrong, but outside the quiet spans
        _event("no_helmet", 1.0, 2.0),  # this clip is not fully labelled for helmets
    ])  # fmt: skip
    scores = event_scores([(label, report)], {"near_miss"})
    assert scores["false_alarms_per_minute"] == pytest.approx(2 / 0.5)
    assert scores["precision"] == 0.0
    helmet = event_scores([(label, report)], {"no_helmet"})
    assert helmet["precision"] is None and helmet["false_alarms_per_minute"] is None


def test_precision_ignores_kinds_the_clip_is_not_completely_labelled_for() -> None:
    label = _label(events=[_clear("no_helmet", 1, 2)])
    report = _report(events=[_event("no_helmet", 1, 2), _event("no_helmet", 8, 9)])
    scores = event_scores([(label, report)], {"no_helmet"})
    assert (scores["recall"], scores["precision"]) == (1.0, None)


def test_camera_accuracy() -> None:
    assert camera_accuracy([(_label(), _report()), (_label(camera="moving"), _report())]) == 0.5
    assert camera_accuracy([]) is None


def _track(box: list[float], riders: int | None, bare: int | None) -> dict[str, Any]:
    # moves 10 px to the right in a second
    moved = [box[0] + 10, box[1], box[2] + 10, box[3]]
    return {"times": [1.0, 2.0], "boxes": [box, moved], "riders": riders, "bare_heads": bare}


def _rider(t: float, box: list[float], people: int | None, *helmets: str) -> dict[str, Any]:
    return {"t": t, "box": box, "people": people, "helmets": list(helmets)}


def test_rider_scores_match_by_box_and_time() -> None:
    label = _label(riders=[
        _rider(1.5, [15, 0, 35, 40], 2, "no", "unknown"),  # found, right count, flagged
        _rider(1.0, [60, 0, 80, 40], 1, "yes"),  # found, wrong count, wrongly flagged
        _rider(9.0, [10, 0, 30, 40], 1, "no"),  # nobody tracked at this time
        _rider(1.0, [60, 0, 80, 40], None, "unknown"),  # found, nothing to judge
    ])  # fmt: skip
    report = _report(tracks=[
        _track([10, 0, 30, 40], riders=2, bare=1),
        _track([60, 0, 80, 40], riders=2, bare=1),
        _track([15, 0, 35, 40], riders=None, bare=None),  # a car, not a two-wheeler
    ])  # fmt: skip
    scores = rider_scores([(label, report)])
    assert (scores["labelled"], scores["found"]) == (4, 3)
    assert scores["people_accuracy"] == 0.5
    assert scores["bare_precision"] == 0.5 and scores["bare_recall"] == 0.5


def test_rider_boxes_are_compared_in_the_size_of_the_report() -> None:
    label = _label(width=200, height=200, riders=[_rider(1.0, [20, 0, 60, 80], 1, "yes")])
    report = _report(tracks=[_track([10, 0, 30, 40], riders=1, bare=0)])
    assert rider_scores([(label, report)])["found"] == 1


def test_summary_scores_events_once_when_a_clip_and_its_window_are_both_there() -> None:
    clip = _label(events=[_clear("near_miss", 1.0, 2.0)])
    window = _label(name="a_0_6", events=[_clear("near_miss", 1.0, 2.0)],
                    counts={"car": {"count": 1, "min": 1, "max": 1}})  # fmt: skip
    summary = summarise([(clip, _report()), (window, _report())])
    assert summary["events"]["near_miss"]["labelled"] == 1
    assert summary["events"]["collision_or_near_miss"]["labelled"] == 1
    assert summary["counts"]["car"]["windows"] == 1


@pytest.mark.parametrize("path", sorted(LABELS.glob("*.json")), ids=lambda p: p.stem)
def test_stored_labels_are_consistent(path: Path) -> None:
    label = RoadLabel.model_validate_json(path.read_text(encoding="utf-8"))
    length = label.t1 - label.t0
    assert label.name == path.stem
    for c in label.counts.values():
        assert c.min <= (c.min if c.count is None else c.count) <= c.max
    for span in [(e.t_start, e.t_end) for e in label.events] + label.no_event:
        assert 0 <= span[0] < span[1] <= length + 0.01
    for r in label.riders:
        assert 0 <= r.t <= length and 0 <= r.box.x1 < r.box.x2 <= label.width
        assert 0 <= r.box.y1 < r.box.y2 <= label.height
        assert r.people is None or len(r.helmets) == r.people
