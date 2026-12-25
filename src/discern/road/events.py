"""Safety checks over the tracks of one clip (docs/road-safety.md section 4). Pure code: every flag
follows from measurements, and each reason is a sentence built from those measurements."""

from collections.abc import Sequence

import numpy as np

from discern.config.settings import RoadThresholds
from discern.road.kinematics import (
    ROAD_MIN_VEHICLES,
    Bools,
    Floats,
    Path,
    RoadMap,
    build_paths,
    by_frame,
    runs,
)
from discern.road.schemas import CameraMotion, Certainty, Check, Rider, SafetyEvent
from discern.video.types import Track

LIKELY_SAMPLES = 5  # half a second of evidence at 10 fps: less is too thin to be more than "review"
SAME_SITUATION = 2.0  # seconds: a repeat of the same thing within this time is the same event
TWO_WHEELERS = ("motorcycle", "bicycle")
RUNNING_SPEED = 3.0  # own lengths per second; a faster "person" rides something undetected
MOSTLY = 0.7  # share of samples that must agree before a stretch of time counts

# The road ahead of a camera vehicle: a forward-facing camera has the horizon near mid-height, and
# a path 2.4 m wide seen from 1.3 m up spreads 0.9 px to each side per px below the horizon.
HORIZON = 0.5
PATH_SPREAD = 0.9

Found = tuple[list[SafetyEvent], Check]


def run_checks(
    tracks: Sequence[Track],
    riders: Sequence[Rider],
    camera: CameraMotion,
    frame_size: tuple[int, int],
    duration: float,
    thresholds: RoadThresholds,
) -> tuple[list[SafetyEvent], list[Check]]:
    """All events of a clip in time order, and one row per check in EventKind order."""
    usable = {
        t.id: t
        for t in tracks
        if t.status == "accepted" and t.t_end - t.t_start >= thresholds.min_track_seconds
    }
    ridden = [(r, usable[r.vehicle_track]) for r in riders if r.vehicle_track in usable]
    paths = build_paths(list(usable.values()), camera, frame_size)
    aboard = _aboard(paths)
    rider_ids = {i for r in riders for i in r.person_tracks}
    walkers = [
        (p, on)
        for p, on in zip(paths, aboard, strict=True)
        if p.label == "person"
        and p.id not in rider_ids
        and on.mean() < 0.5
        and np.median(p.speed) <= RUNNING_SPEED
    ]
    road = RoadMap(paths, frame_size, thresholds.moving_speed) if camera.kind == "fixed" else None
    found: list[Found] = [
        ([], Check(kind="possible_collision", ran=True)),
        ([], Check(kind="near_miss", ran=True)),
        _no_helmet(ridden, thresholds),
        _overloaded(ridden, thresholds),
        _person_on_road(walkers, road, frame_size, thresholds),
        ([], Check(kind="wrong_way", ran=True)),
        ([], Check(kind="stopped_vehicle", ran=True)),
    ]
    events = sorted((e for new, _ in found for e in new), key=lambda e: e.t_start)
    numbered = [e.model_copy(update={"id": i}) for i, e in enumerate(events, start=1)]
    return numbered, [check for _, check in found]


def _certainty(clear: bool, samples: int) -> Certainty:
    return "likely" if clear and samples >= LIKELY_SAMPLES else "review"


def _name(track_id: int, label: str) -> str:
    return f"{label.replace('auto_rickshaw', 'auto-rickshaw')} {track_id}"


def _sentence(text: str) -> str:
    return text[0].upper() + text[1:]


def _no_helmet(ridden: Sequence[tuple[Rider, Track]], t: RoadThresholds) -> Found:
    if not ridden:
        return [], Check(kind="no_helmet", ran=True, reason="No two-wheeler was seen.")
    judged = [(r, v) for r, v in ridden if r.bare_heads + r.helmeted_heads > 0]
    if not judged:
        why = "No rider's head was large and clear enough to judge."
        return [], Check(kind="no_helmet", ran=False, reason=why)
    events = [
        SafetyEvent(
            id=0,
            kind="no_helmet",
            certainty=_certainty(
                r.helmet_score >= t.helmet_score * (1 + t.review_margin), r.frames_seen
            ),
            t_start=v.t_start,
            t_end=v.t_end,
            t_peak=min(max(r.t_best, v.t_start), v.t_end),
            track_ids=[v.id],
            measurements={"bare_heads": r.bare_heads, "people": r.riders, "score": r.helmet_score},
            reason=f"{r.bare_heads} of {r.riders} {'people' if r.riders > 1 else 'person'} on "
            f"{_name(v.id, v.label)} appeared to wear no helmet.",
        )
        for r, v in judged
        if r.bare_heads > 0
    ]
    skipped = len(ridden) - len(judged)
    note = f"Heads could not be judged on {skipped} of {len(ridden)} two-wheelers."
    return events, Check(kind="no_helmet", ran=True, reason=note if skipped else "")


def _overloaded(ridden: Sequence[tuple[Rider, Track]], t: RoadThresholds) -> Found:
    events = [
        SafetyEvent(
            id=0,
            kind="overloaded_two_wheeler",
            certainty=_certainty(r.riders >= t.max_riders * (1 + t.review_margin), r.frames_seen),
            t_start=v.t_start,
            t_end=v.t_end,
            t_peak=min(max(r.t_best, v.t_start), v.t_end),
            track_ids=[v.id, *r.person_tracks],
            measurements={"people": r.riders, "frames_seen": r.frames_seen},
            reason=f"{r.riders} people were on {_name(v.id, v.label)}.",
        )
        for r, v in ridden
        if r.riders > t.max_riders
    ]
    why = "" if ridden else "No two-wheeler was seen."
    return events, Check(kind="overloaded_two_wheeler", ran=True, reason=why)


def _aboard(paths: Sequence[Path]) -> list[Bools]:
    """Per path, the samples in which a person sits on a two-wheeler or inside a vehicle's box."""
    flag = np.zeros(sum(len(p.t) for p in paths), dtype=bool)
    if not paths:
        return []
    seen = np.concatenate([p.seen for p in paths])
    label = np.concatenate([np.full(len(p.t), p.label) for p in paths])
    for at in by_frame(paths):
        people = at[label[at] == "person"]
        vehicles = at[(label[at] != "person") & (label[at] != "animal")]
        if not len(people) or not len(vehicles):
            continue
        p, v = seen[people][:, None], seen[vehicles][None]
        x = (p[..., 0] + p[..., 2]) / 2
        astride = (v[..., 0] <= x) & (x <= v[..., 2])
        astride &= (v[..., 1] <= p[..., 3]) & (p[..., 3] <= v[..., 3])
        shared = np.minimum(p[..., 2:], v[..., 2:]) - np.maximum(p[..., :2], v[..., :2])
        whole = (p[..., 2:] - p[..., :2]).prod(axis=-1)
        inside = shared.clip(min=0).prod(axis=-1) >= MOSTLY * whole
        two_wheeler = np.isin(label[vehicles], TWO_WHEELERS)
        flag[people] = np.where(two_wheeler, astride, inside).any(axis=1)
    return np.split(flag, np.cumsum([len(p.t) for p in paths])[:-1])


def _in_path(seen: Floats, frame_size: tuple[int, int], part: float = 1.0) -> Bools:
    """Whether each box stands in the road strip the camera vehicle is about to drive over."""
    below = seen[:, 3] - HORIZON * frame_size[1]
    offset = np.abs((seen[:, 0] + seen[:, 2]) / 2 - frame_size[0] / 2)
    return np.asarray(offset <= part * PATH_SPREAD * below)


def _person_on_road(
    walkers: Sequence[tuple[Path, Bools]],
    road: RoadMap | None,
    frame_size: tuple[int, int],
    t: RoadThresholds,
) -> Found:
    if road is not None:
        surface = road.vehicles >= ROAD_MIN_VEHICLES
        if not surface.any():
            why = "Too few moving vehicles were seen to learn where the road is."
            return [], Check(kind="person_on_road", ran=False, reason=why)
        padded = np.pad(surface, 1, mode="edge")
        around = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
        well_inside = np.asarray(around.all(axis=(2, 3)))
    stays: list[tuple[float, float, int, bool]] = []
    for p, aboard in walkers:
        if road is not None:
            at = road.cells(p.foot)
            on, clear = surface[at], well_inside[at]
        else:
            on = _in_path(p.seen, frame_size)
            clear = _in_path(p.seen, frame_size, 1 - t.review_margin)
        on = on & ~aboard
        for a, b in runs(on, p.t, max_gap=1.0):
            seconds = p.t[b] - p.t[a]
            if seconds >= t.person_on_road_seconds and on[a : b + 1].mean() >= MOSTLY:
                sure = seconds * (on & clear)[a : b + 1].mean()
                likely = sure >= t.person_on_road_seconds * (1 + t.review_margin)
                stays.append((float(p.t[a]), float(p.t[b]), p.id, bool(likely)))
    groups: list[list[tuple[float, float, int, bool]]] = []
    for stay in sorted(stays):
        if groups and stay[0] <= max(s[1] for s in groups[-1]):
            groups[-1].append(stay)
        else:
            groups.append([stay])
    caveat = "Discern cannot tell whether crossing there is allowed."
    return [_stay_event(g) for g in groups], Check(kind="person_on_road", ran=True, reason=caveat)


def _stay_event(stays: Sequence[tuple[float, float, int, bool]]) -> SafetyEvent:
    """One event for everyone who was on the road at overlapping times."""
    start, end = stays[0][0], max(s[1] for s in stays)
    ids = sorted({s[2] for s in stays})
    at_once = [len({i for a, b, i, _ in stays if a <= s[0] <= b}) for s in stays]
    most = max(at_once)
    seconds = round(end - start, 1)
    if len(ids) == 1:
        reason = f"Person {ids[0]} was on the road for {seconds} s."
    else:
        reason = f"{len(ids)} people were on the road within {seconds} s, up to {most} at once."
    return SafetyEvent(
        id=0,
        kind="person_on_road",
        certainty="likely" if any(s[3] for s in stays) else "review",
        t_start=start,
        t_end=end,
        t_peak=(start + end) / 2 if len(ids) == 1 else stays[at_once.index(most)][0],
        track_ids=ids,
        measurements={"seconds": seconds, "people": len(ids), "most_at_once": most},
        reason=reason,
    )
