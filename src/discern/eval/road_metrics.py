"""Road safety metrics: reports (frontend/API.md) against hand labels (tests/fixtures/road_labels).

Pure functions over (label, report) pairs, one pair per clip or window. A metric with nothing to
measure is None, never 0 or 1.
"""

from collections.abc import Collection, Sequence
from typing import Any, Literal, get_args

import numpy as np
from pydantic import BaseModel

from discern.road.schemas import CameraKind, EventKind, RoadClass
from discern.vision.boxes import Box, iou, scale

PEAK_TOLERANCE = 1.5  # seconds between two peaks that still name the same moment
# Low on purpose: a rider label covers vehicle and people, a detector box often only the vehicle.
RIDER_IOU = 0.3
RIDER_TIME_TOLERANCE = 0.2  # seconds a label may lie outside a sampled track


class CountLabel(BaseModel):
    count: int | None  # None: a crowd, only the range is known
    min: int
    max: int


class EventLabel(BaseModel):
    kind: EventKind
    t_start: float
    t_end: float
    strength: Literal["clear", "arguable"]


class RiderLabel(BaseModel):
    t: float
    box: Box
    people: int | None
    helmets: list[Literal["yes", "no", "unknown"]]


class RoadLabel(BaseModel):
    name: str
    clip: str  # equals `name` for a whole clip; a window names the clip it was cut from
    t0: float
    t1: float
    width: int
    height: int
    camera: CameraKind
    counts: dict[RoadClass, CountLabel]
    complete_kinds: list[EventKind]  # an unlabelled event of any other kind is not an error
    events: list[EventLabel]
    no_event: list[tuple[float, float]]
    riders: list[RiderLabel]


class ReportCamera(BaseModel):
    kind: CameraKind


class ReportEvent(BaseModel):
    kind: EventKind
    t_start: float
    t_end: float
    t_peak: float


class ReportTrack(BaseModel):
    times: list[float]
    boxes: list[Box]
    riders: int | None  # None: not a two-wheeler
    bare_heads: int | None


class Report(BaseModel):
    """The part of an API report that is scored."""

    width: int
    height: int
    camera: ReportCamera
    counts: dict[str, int]
    events: list[ReportEvent]
    tracks: list[ReportTrack]


Pairs = Sequence[tuple[RoadLabel, Report]]


def _ratio(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def count_scores(pairs: Pairs) -> dict[str, dict[str, float | None]]:
    """Per class over the windows that label it. A class the report leaves out counts as 0."""
    scores: dict[str, dict[str, float | None]] = {}
    for cls in get_args(RoadClass):
        rows = [(r.counts.get(cls, 0), lb.counts[cls]) for lb, r in pairs if cls in lb.counts]
        if not rows:
            continue
        exact = [(p, c.count) for p, c in rows if c.count is not None]
        predicted, expected = [p for p, _ in exact], [c for _, c in exact]
        scores[cls] = {
            "windows": len(rows),
            "exact": float(np.mean(np.equal(predicted, expected))) if exact else None,
            "mae": float(np.mean(np.abs(np.subtract(predicted, expected)))) if exact else None,
            "in_range": sum(c.min <= p <= c.max for p, c in rows) / len(rows),
        }
    return scores


def _matches(label: EventLabel, event: ReportEvent) -> bool:
    if event.t_start <= label.t_end and label.t_start <= event.t_end:
        return True
    return abs(event.t_peak - (label.t_start + label.t_end) / 2) <= PEAK_TOLERANCE


def event_scores(pairs: Pairs, kinds: Collection[str]) -> dict[str, float | None]:
    """Precision, recall and false alarms, with `kinds` treated as one kind.

    Several flags on one labelled moment are all correct, and one flag is enough to find it.
    A flag that only matches an arguable label is left out. Precision looks only at kinds the clip
    is completely labelled for: elsewhere a wrong flag cannot be told from an unlabelled moment.
    """
    labelled = found = right = wrong = false_alarms = 0
    quiet_seconds = 0.0
    for label, report in pairs:
        labels = [e for e in label.events if e.kind in kinds]
        clear = [e for e in labels if e.strength == "clear"]
        events = [e for e in report.events if e.kind in kinds]
        labelled += len(clear)
        found += sum(any(_matches(c, e) for e in events) for c in clear)
        right += sum(
            e.kind in label.complete_kinds and any(_matches(c, e) for c in clear) for e in events
        )
        unmatched = [
            e
            for e in events
            if e.kind in label.complete_kinds and not any(_matches(lb, e) for lb in labels)
        ]
        wrong += len(unmatched)
        if any(k in label.complete_kinds for k in kinds):
            quiet_seconds += sum(end - start for start, end in label.no_event)
            false_alarms += sum(
                any(start <= e.t_peak <= end for start, end in label.no_event) for e in unmatched
            )
    return {
        "labelled": labelled,
        "found": found,
        "predicted": right + wrong,
        "recall": _ratio(found, labelled),
        "precision": _ratio(right, right + wrong),
        "false_alarms": false_alarms,
        "false_alarms_per_minute": _ratio(false_alarms, quiet_seconds / 60),
    }


def camera_accuracy(pairs: Pairs) -> float | None:
    return _ratio(sum(lb.camera == r.camera.kind for lb, r in pairs), len(pairs))


def _box_at(track: ReportTrack, t: float) -> Box | None:
    """The track's box at `t`, linearly interpolated as the UI draws it."""
    if not track.times or not (
        track.times[0] - RIDER_TIME_TOLERANCE <= t <= track.times[-1] + RIDER_TIME_TOLERANCE
    ):
        return None
    return Box(*(float(np.interp(t, track.times, side)) for side in zip(*track.boxes, strict=True)))


def rider_scores(pairs: Pairs) -> dict[str, float | None]:
    """People per two-wheeler over the labelled ones that were found, and the bare-head verdict.

    A labelled bare head that was not found or not judged is a miss. Only riders who all clearly
    wear helmets can be flagged wrongly; an unknown head without a bare one decides nothing.
    """
    labelled = found = people = people_right = flagged_right = flagged_wrong = bare = 0
    for label, report in pairs:
        sx, sy = report.width / label.width, report.height / label.height
        for rider in label.riders:
            labelled += 1
            target = scale(rider.box, sx, sy)
            candidates = [
                (iou(target, box), track)
                for track in report.tracks
                if track.riders is not None and (box := _box_at(track, rider.t)) is not None
            ]
            overlap, best = max(candidates, key=lambda c: c[0], default=(0.0, None))
            match = best if overlap >= RIDER_IOU else None
            flagged = match is not None and bool(match.bare_heads)
            if match is not None:
                found += 1
                people += rider.people is not None
                people_right += match.riders == rider.people
            if "no" in rider.helmets:
                bare += 1
                flagged_right += flagged
            elif "unknown" not in rider.helmets:
                flagged_wrong += flagged
    return {
        "labelled": labelled,
        "found": found,
        "people_accuracy": _ratio(people_right, people),
        "bare_labelled": bare,
        "bare_precision": _ratio(flagged_right, flagged_right + flagged_wrong),
        "bare_recall": _ratio(flagged_right, bare),
    }


def summarise(pairs: Pairs) -> dict[str, Any]:
    """All metrics. A window is left out of everything but the counts when its whole clip is
    there too, so that no moment is scored twice."""
    names = {label.name for label, _ in pairs}
    once = [(lb, r) for lb, r in pairs if lb.name == lb.clip or lb.clip not in names]
    groups = {kind: {kind} for kind in get_args(EventKind)}
    # Whether a dangerous moment was flagged at all, even under the neighbouring name.
    groups["collision_or_near_miss"] = {"possible_collision", "near_miss"}
    return {
        "evaluated": sorted(names),
        "counts": count_scores(pairs),
        "events": {name: event_scores(once, kinds) for name, kinds in groups.items()},
        "camera_accuracy": camera_accuracy(once),
        "riders": rider_scores(once),
    }
