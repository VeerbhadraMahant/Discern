"""Safety checks over the tracks of one clip (docs/road-safety.md section 4). Pure code: every flag
follows from measurements, and each reason is a sentence built from those measurements."""

from collections.abc import Sequence

import numpy as np

from discern.config.settings import RoadThresholds
from discern.road.contact import (
    LIKELY_SAMPLES,
    SAME_SITUATION,
    camera_events,
    capital,
    certainty,
    in_path,
    name,
    one_per_situation,
    pair_events,
)
from discern.road.kinematics import (
    CORE,
    FLOW_AGREEMENT,
    ROAD_MIN_VEHICLES,
    Bools,
    Path,
    RoadMap,
    build_paths,
    by_frame,
    runs,
)
from discern.road.riders import TWO_WHEELERS
from discern.road.schemas import (
    MOTOR_VEHICLES,
    CameraMotion,
    Check,
    EventKind,
    Rider,
    SafetyEvent,
)
from discern.video.types import Track

CONTACT_KINDS: tuple[EventKind, EventKind] = ("possible_collision", "near_miss")
RIDER_KINDS: tuple[EventKind, EventKind] = ("no_helmet", "overloaded_two_wheeler")
ROAD_KINDS: tuple[EventKind, ...] = ("person_on_road", "wrong_way", "stopped_vehicle")
RUNNING_SPEED = 3.0  # own lengths per second; a faster "person" rides something undetected
FOOT_MARGIN = 0.1  # of the own height: boxes of a hider and the hidden rarely meet exactly
MOSTLY = 0.7  # share of samples that must agree before a stretch of time counts

AGAINST = -0.7  # cosine: more than about 135 degrees away from the flow
FLOW_SHARE = 0.1  # of the well-used cells must be one-way, or the clip shows only mixed traffic
MIN_CELLS = 3  # cells crossed against the flow: one or two can be a lane edge
STILL = 0.4  # own lengths of drift allowed while standing: jitter and passing occluders
WAIT_SECONDS = 2.0  # a stop this long by another vehicle nearby means a queue or a waiting place
QUEUE_REACH = 3.0  # mean lengths between the feet of neighbours in a queue
NO_TWO_WHEELER = "No two-wheeler was seen."
NO_RIDER_MATCHED = "Two-wheelers were seen, but nobody could be made out riding them."
NO_ROAD = "Too few moving vehicles were seen to learn where the road is."
NO_MOTION = "Every road user was too small, cut off or sampled too rarely to measure its motion."
NEEDS_FIXED = "The camera moves, and this check needs a fixed camera."
CAMERA_UNKNOWN = "The background shows too little to tell whether the camera moves"
NEEDS_KNOWN = f"{CAMERA_UNKNOWN}, and this check needs a fixed camera."
ROAD_UNKNOWN = f"{CAMERA_UNKNOWN}, so it is not known where the road is."
MOVING_CAVEAT = "Between other road users this is less certain from a moving camera."
UNKNOWN_CAVEAT = f"{CAMERA_UNKNOWN}, so the danger to a camera vehicle itself was not checked."
NEVER_MOVES = "A vehicle that stands still for the whole view counts as parked and is not flagged."

Found = tuple[list[SafetyEvent], Check]


def run_checks(
    tracks: Sequence[Track],
    riders: Sequence[Rider],
    camera: CameraMotion,
    frame_size: tuple[int, int],
    duration: float,
    thresholds: RoadThresholds,
    cuts: Sequence[float] = (),
) -> tuple[list[SafetyEvent], list[Check]]:
    """All events of a clip in time order, and one row per check in EventKind order. The road and
    its traffic are learned anew after each of the `cuts` (seconds): it is another view."""
    usable = {
        t.id: t
        for t in tracks
        if t.status == "accepted" and t.t_end - t.t_start >= thresholds.min_track_seconds
    }
    ridden = [(r, usable[r.vehicle_track]) for r in riders if r.vehicle_track in usable]
    paths = build_paths(list(usable.values()), camera, frame_size)
    fixed = camera.kind == "fixed"
    aboard, hidden = _covered(paths)
    everyone = _outside(paths, riders, aboard)
    walkers = [(p, ~aboard[p.id] & ~hidden[p.id]) for p in _afoot(everyone, fixed)]
    contacts = pair_events(everyone, not fixed, thresholds)
    if camera.kind == "moving":
        contacts += camera_events(everyone, tracks, camera, frame_size, duration, thresholds)
    contacts = one_per_situation(contacts)
    caveat = {"fixed": "", "moving": MOVING_CAVEAT, "unknown": UNKNOWN_CAVEAT}[camera.kind]
    per_view: list[list[Found]] = []
    for view, seconds in _views(paths, list(usable.values()), cuts, duration):
        if usable and not view:
            kinds = (*CONTACT_KINDS, *ROAD_KINDS)
            per_view.append([([], Check(kind=k, ran=False, reason=NO_MOTION)) for k in kinds])
            continue
        ids = {p.id for p in view}
        road = RoadMap(view, hidden, frame_size, thresholds.moving_speed) if fixed else None
        on_foot = [(p, afoot) for p, afoot in walkers if p.id in ids]
        per_view.append([
            *(([], Check(kind=kind, ran=True, reason=caveat)) for kind in CONTACT_KINDS),
            _person_on_road(on_foot, road, frame_size, thresholds)
            if camera.kind != "unknown"
            else ([], Check(kind="person_on_road", ran=False, reason=ROAD_UNKNOWN)),
            _wrong_way(view, hidden, road, thresholds),
            _stopped(view, road, seconds, thresholds),
        ])
    by_view = [_over_views(results) for results in zip(*per_view, strict=True)]
    found: list[Found] = [
        *by_view[: len(CONTACT_KINDS)],
        _no_helmet(ridden),
        _overloaded(ridden, thresholds),
        *by_view[len(CONTACT_KINDS) :],
    ]
    events = sorted([*contacts, *(e for new, _ in found for e in new)], key=lambda e: e.t_start)
    numbered = [e.model_copy(update={"id": i}) for i, e in enumerate(events, start=1)]
    checks = [check for _, check in found]
    if not ridden:
        parked = any(t.label in TWO_WHEELERS for t in usable.values())
        why = NO_RIDER_MATCHED if parked else NO_TWO_WHEELER
        checks = [
            Check(kind=c.kind, ran=not parked, reason=why) if c.kind in RIDER_KINDS else c
            for c in checks
        ]
    if camera.kind == "unknown":
        checks = [
            c.model_copy(update={"reason": NEEDS_KNOWN}) if c.reason == NEEDS_FIXED else c
            for c in checks
        ]
    return numbered, checks


def _outside(
    paths: Sequence[Path], riders: Sequence[Rider], aboard: dict[int, Bools]
) -> list[Path]:
    """All but the people on a vehicle: they move with it, so the vehicle stands for them."""
    rider_ids = {i for r in riders for i in r.person_tracks}
    return [p for p in paths if p.id not in rider_ids and aboard[p.id].mean() < 0.5]


def _afoot(everyone: Sequence[Path], fixed: bool) -> list[Path]:
    # from a moving camera even a standing person seems to move
    return [
        p
        for p in everyone
        if p.label == "person" and not (fixed and np.median(p.speed) >= RUNNING_SPEED)
    ]


def people_on_foot(
    paths: Sequence[Path], riders: Sequence[Rider], camera: CameraMotion
) -> list[Path]:
    return _afoot(_outside(paths, riders, _covered(paths)[0]), camera.kind == "fixed")


def _views(
    paths: Sequence[Path], tracks: Sequence[Track], cuts: Sequence[float], duration: float
) -> list[tuple[list[Path], float]]:
    """(the road users that could be measured, the seconds it lasts) of every view between two
    cuts that shows any road user."""
    view_of = np.searchsorted(cuts, [p.t[0] for p in paths], side="right")
    shown = set(np.searchsorted(cuts, [t.t_start for t in tracks], side="right"))
    views = [
        ([p for p, view in zip(paths, view_of, strict=True) if view == i], float(seconds))
        for i, seconds in enumerate(np.diff([0.0, *cuts, duration]))
        if i in shown
    ]
    return views or [([], duration)]


def _over_views(results: Sequence[Found]) -> Found:
    """The results of one check in every view of a clip, as one."""
    events = [e for found, _ in results for e in found]
    ran = [check for _, check in results if check.ran]
    skipped = [check for _, check in results if not check.ran]
    if not ran or not skipped:
        # that nothing could be measured in one view is not the reason for the others
        told = next((check for _, check in results if check.reason != NO_MOTION), results[0][1])
        return events, told
    note = f"Not checked in {len(skipped)} of {len(results)} views: {skipped[0].reason}"
    return events, ran[0].model_copy(update={"reason": f"{ran[0].reason} {note}".strip()})


def _no_helmet(ridden: Sequence[tuple[Rider, Track]]) -> Found:
    judged = [(r, v) for r, v in ridden if r.bare_heads + r.helmeted_heads > 0]
    if not judged:
        why = "No rider's head was large and clear enough to judge."
        return [], Check(kind="no_helmet", ran=False, reason=why)
    events = [
        SafetyEvent(
            id=0,
            kind="no_helmet",
            certainty="review",  # on real clips a dark helmet seen from behind was called bare
            t_start=v.t_start,
            t_end=v.t_end,
            t_peak=min(max(r.t_best, v.t_start), v.t_end),
            track_ids=[v.id, *r.person_tracks],
            measurements={"bare_heads": r.bare_heads, "people": r.riders, "score": r.helmet_score},
            reason=f"{r.bare_heads} of {r.riders} {'people' if r.riders > 1 else 'person'} on "
            f"{name(v.id, v.label)} appeared to wear no helmet.",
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
            certainty=certainty(r.riders >= t.max_riders * (1 + t.review_margin), r.frames_seen),
            t_start=v.t_start,
            t_end=v.t_end,
            t_peak=min(max(r.t_best, v.t_start), v.t_end),
            track_ids=[v.id, *r.person_tracks],
            measurements={"people": r.riders, "frames_seen": r.frames_seen},
            reason=f"{r.riders} people were on {name(v.id, v.label)}.",
        )
        for r, v in ridden
        if r.riders > t.max_riders
    ]
    return events, Check(kind="overloaded_two_wheeler", ran=True)


def _covered(paths: Sequence[Path]) -> tuple[dict[int, Bools], dict[int, Bools]]:
    """Per track id, the samples in which a person sits on a two-wheeler or inside a vehicle's
    box, and those in which a nearer road user hides the place where the feet or wheels are."""
    if not paths:
        return {}, {}
    seen = np.concatenate([p.seen for p in paths])
    label = np.concatenate([np.full(len(p.t), p.label) for p in paths])
    person, two_wheeler = label == "person", np.isin(label, TWO_WHEELERS)
    vehicle = ~person & (label != "animal")
    aboard, hidden = np.zeros((2, len(seen)), dtype=bool)
    for at in by_frame(paths):
        p, v = seen[at][:, None], seen[at][None]
        x, lift = (p[..., 0] + p[..., 2]) / 2, FOOT_MARGIN * (p[..., 3] - p[..., 1])
        below = (v[..., 0] <= x) & (x <= v[..., 2])
        nearer = v[..., 3] > p[..., 3] + lift
        hidden[at] = (below & nearer & (v[..., 1] <= p[..., 3] + lift)).any(axis=1)
        astride = below & (v[..., 1] <= p[..., 3]) & (p[..., 3] <= v[..., 3])
        shared = np.minimum(p[..., 2:], v[..., 2:]) - np.maximum(p[..., :2], v[..., :2])
        whole = (p[..., 2:] - p[..., :2]).prod(axis=-1)
        inside = shared.clip(min=0).prod(axis=-1) >= MOSTLY * whole
        carried = np.where(two_wheeler[at], astride, inside) & vehicle[at]
        aboard[at] = person[at] & carried.any(axis=1)
    ends = np.cumsum([len(p.t) for p in paths])[:-1]
    ids = [p.id for p in paths]
    return (
        dict(zip(ids, np.split(aboard, ends), strict=True)),
        dict(zip(ids, np.split(hidden, ends), strict=True)),
    )


def _person_on_road(
    walkers: Sequence[tuple[Path, Bools]],
    road: RoadMap | None,
    frame_size: tuple[int, int],
    t: RoadThresholds,
) -> Found:
    if road is not None:
        surface = road.vehicles >= ROAD_MIN_VEHICLES
        if not surface.any():
            return [], Check(kind="person_on_road", ran=False, reason=NO_ROAD)
        padded = np.pad(surface, 1, mode="edge")
        around = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
        well_inside = np.asarray(around.all(axis=(2, 3)))
    stays: list[tuple[float, float, int, bool]] = []
    for p, afoot in walkers:
        if road is not None:
            at = road.cells(p.foot)
            on, clear = surface[at], well_inside[at]
        else:
            on = in_path(p.seen, frame_size)
            clear = in_path(p.seen, frame_size, 1 - t.review_margin)
        on = on & afoot
        for a, b in runs(on, p.t, max_gap=1.0):
            seconds = p.t[b] - p.t[a]
            # passing traffic hides people: what counts is the samples in which the feet show
            stood, shown = on[a : b + 1].sum(), max(1, afoot[a : b + 1].sum())
            if (
                seconds >= t.person_on_road_seconds
                and stood >= LIKELY_SAMPLES
                and stood >= MOSTLY * shown
            ):
                sure = seconds * (on & clear)[a : b + 1].sum() / shown
                likely = sure >= t.person_on_road_seconds * (1 + t.review_margin)
                stays.append((float(p.t[a]), float(p.t[b]), p.id, bool(likely)))
    caveat = "Discern cannot tell whether crossing there is allowed."
    return stay_events(stays), Check(kind="person_on_road", ran=True, reason=caveat)


def stay_events(stays: Sequence[tuple[float, float, int, bool]]) -> list[SafetyEvent]:
    """One event per time with people on the road, from (start, end, track id, likely) of each."""
    groups: list[list[tuple[float, float, int, bool]]] = []
    for stay in sorted(stays):
        if groups and stay[0] <= max(s[1] for s in groups[-1]):
            groups[-1].append(stay)
        else:
            groups.append([stay])
    return [_stay_event(g) for g in groups]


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


def _wrong_way(
    paths: Sequence[Path], hidden: dict[int, Bools], road: RoadMap | None, t: RoadThresholds
) -> Found:
    if road is None:
        return [], Check(kind="wrong_way", ran=False, reason=NEEDS_FIXED)
    known = road.vehicles >= t.wrong_way_min_flow_tracks
    one_way = np.hypot(road.flow[..., 0], road.flow[..., 1]) >= FLOW_AGREEMENT * road.vehicles
    learned = known.any() and (known & one_way).sum() >= FLOW_SHARE * known.sum()
    events = []
    for p in paths:
        if p.label not in MOTOR_VEHICLES:
            continue
        count, flow = road.others(p.id)
        strength = np.hypot(flow[..., 0], flow[..., 1])
        decided = (count >= t.wrong_way_min_flow_tracks) & (strength >= FLOW_AGREEMENT * count)
        at = road.cells(p.foot)
        speed = np.hypot(p.vel[:, 0], p.vel[:, 1])
        cosine = (p.vel * flow[at]).sum(axis=1) / np.maximum(speed * strength[at], 1e-9)
        # where a neighbour hides the wheels, the box ends in the lane beyond
        going = decided[at] & (p.speed >= t.moving_speed) & ~hidden[p.id]
        against = going & (cosine <= AGAINST)
        if against.sum() < MOSTLY * going.sum():
            continue
        for a, b in runs(against, p.t, max_gap=SAME_SITUATION):
            seconds = float(p.t[b] - p.t[a])
            crossed = len(set(zip(at[0][a : b + 1], at[1][a : b + 1], strict=True)))
            steady = against[a : b + 1].mean() >= MOSTLY
            if seconds < t.wrong_way_seconds or crossed < MIN_CELLS or not steady:
                continue
            others = int(np.median(count[at][a : b + 1]))
            margin = 1 + t.review_margin
            clear = seconds >= t.wrong_way_seconds * margin
            clear &= others >= t.wrong_way_min_flow_tracks * margin
            events.append(
                SafetyEvent(
                    id=0,
                    kind="wrong_way",
                    certainty=certainty(clear, b - a + 1),
                    t_start=p.t[a],
                    t_end=p.t[b],
                    t_peak=(p.t[a] + p.t[b]) / 2,
                    track_ids=[p.id],
                    measurements={"seconds": round(seconds, 1), "others": others},
                    reason=f"{capital(name(p.id, p.label))} moved against the direction of "
                    f"{others} other vehicles for {seconds:.1f} s.",
                )
            )
    if events or learned:
        return events, Check(kind="wrong_way", ran=True)
    why = "Too few vehicles went the same way to learn the direction of traffic."
    return [], Check(kind="wrong_way", ran=False, reason=why)


def _stops(p: Path) -> list[tuple[int, int]]:
    """(first, last) samples of each time the vehicle stood still for `WAIT_SECONDS`."""
    out = []
    i = 0
    while i < len(p.t):
        near = np.hypot(*(p.foot[i:] - p.foot[i]).T) <= STILL * p.size[i]
        last = i + runs(near, p.t[i:], max_gap=WAIT_SECONDS)[0][1]
        if p.t[last] - p.t[i] >= WAIT_SECONDS:
            out.append((i, last))
        i = last + 1
    return out


def _stopped(
    paths: Sequence[Path], road: RoadMap | None, duration: float, t: RoadThresholds
) -> Found:
    if road is None:
        return [], Check(kind="stopped_vehicle", ran=False, reason=NEEDS_FIXED)
    if duration < t.stopped_seconds:
        why = f"The view lasts less than the {t.stopped_seconds:g} s a vehicle has to stand still."
        return [], Check(kind="stopped_vehicle", ran=False, reason=why)
    if not (road.vehicles >= ROAD_MIN_VEHICLES).any():
        return [], Check(kind="stopped_vehicle", ran=False, reason=NO_ROAD)
    vehicles = [p for p in paths if p.label in MOTOR_VEHICLES]
    drives = [(q.id, q.t[on], q.foot[on]) for q in vehicles for on in [q.speed >= t.moving_speed]]
    stops = []
    for p in vehicles:
        for a, b in _stops(p):
            foot = np.median(p.foot[a : b + 1], axis=0)
            x1, y1, x2, y2 = np.median(p.box[a : b + 1], axis=0)
            reach = np.array([CORE * (x2 - x1) / 2, (y2 - y1) / 4])
            # Nobody can drive through a vehicle, so only traffic from before or after the stop
            # shows that this is a lane. A parked car that never moves is not judged at all.
            others = 0
            for i, when, feet in drives:
                free = feet[(when < p.t[a]) | (when > p.t[b])]
                over = (np.abs(free - foot) <= reach).all(axis=1)
                others += i != p.id and bool(over.any())
            if others >= ROAD_MIN_VEHICLES:
                stops.append((p, float(p.t[a]), float(p.t[b]), foot, p.size[a], others, b - a))
    events = []
    for p, start, end, foot, size, others, samples in stops:
        seconds = end - start
        if seconds < t.stopped_seconds:
            continue
        waiting = False
        for q, q_start, q_end, q_foot, q_size, *_ in stops:
            lengths = np.hypot(*(foot - q_foot)) / ((size + q_size) / 2)
            together = min(end, q_end) - max(start, q_start) >= seconds / 2
            waiting |= q.id != p.id and bool(lengths <= (QUEUE_REACH if together else 1.0))
        if waiting:
            continue
        clear = seconds >= t.stopped_seconds * (1 + t.review_margin)
        events.append(
            SafetyEvent(
                id=0,
                kind="stopped_vehicle",
                certainty=certainty(clear and others >= 2 * ROAD_MIN_VEHICLES, samples),
                t_start=start,
                t_end=end,
                t_peak=start,
                track_ids=[p.id],
                measurements={"seconds": round(seconds, 1), "others": others},
                reason=f"{capital(name(p.id, p.label))} stood still for {seconds:.1f} s where "
                f"{others} other vehicles drove through.",
            )
        )
    return events, Check(kind="stopped_vehicle", ran=True, reason=NEVER_MOVES)
