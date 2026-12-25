"""Near misses and possible collisions: between two road users, and between the camera vehicle and
a road user in its path. Contact is judged on footprints at a consistent depth, because boxes that
overlap in the image usually belong to road users one behind the other."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from discern.config.settings import RoadThresholds
from discern.road.kinematics import CORE, Bools, Floats, Path, by_frame, runs
from discern.road.schemas import MOTOR_VEHICLES, Certainty, EventKind, SafetyEvent

LIKELY_SAMPLES = 5  # half a second of evidence at 10 fps: less is too thin to be more than "review"
SAME_SITUATION = 2.0  # seconds: a repeat of the same thing within this time is the same event
MIN_SAMPLES = 3  # consecutive samples that must agree before contact counts as imminent
DROPOUT = 0.25  # seconds a road user may be missing without ending such a stretch
LEVEL = 0.3  # of the smaller height: bottom edges further apart are at different depths
SCALE_RATIO = 2.0  # pixels per metre may differ this much between road users at one depth
HEIGHT_M = {"person": 1.7, "bicycle": 1.1, "motorcycle": 1.2, "car": 1.5, "auto_rickshaw": 1.8,
            "bus": 3.0, "truck": 3.0, "animal": 1.2}  # typical, only for the ratio above
STEADY_BOX = 1.3  # a box that changes more than this is being hidden, and so is its motion
EVASION = 0.25  # of the closing speed: without a change this large nobody braked or swerved
IMPACT = 0.5  # seconds around contact in which a speed change belongs to it


@dataclass(frozen=True, eq=False)
class Approach:
    """How two road users close on each other, per common sample (or per pair in one frame)."""

    gap: Floats  # pixels between the footprints
    seconds: Floats  # until the footprints touch at the present velocities, inf if they will not
    closing: Floats  # pixels per second along the line between them
    level: Bools  # at the same depth now


def certainty(clear: bool, samples: int) -> Certainty:
    return "likely" if clear and samples >= LIKELY_SAMPLES else "review"


def name(track_id: int, label: str) -> str:
    return f"{label.replace('auto_rickshaw', 'auto-rickshaw')} {track_id}"


def capital(text: str) -> str:
    return text[0].upper() + text[1:]


def _approach(
    a: Floats, a_vel: Floats, a_metre: Floats, b: Floats, b_vel: Floats, b_metre: Floats
) -> Approach:
    """Boxes (..., 4), velocities (..., 2) and pixels per metre (...) of two road users."""
    height_a, height_b = a[..., 3] - a[..., 1], b[..., 3] - b[..., 1]
    # footprints: the bottom quarter of each box
    centre = np.stack([(b[..., 0] + b[..., 2] - a[..., 0] - a[..., 2]) / 2,
                       b[..., 3] - a[..., 3] - (height_b - height_a) / 8], axis=-1)
    reach = np.stack([(b[..., 2] - b[..., 0] + a[..., 2] - a[..., 0]) / 2,
                      (height_a + height_b) / 8], axis=-1)
    vel = b_vel - a_vel
    vel = np.where(np.abs(vel) < 1e-6, 1e-6, vel)

    def overlap(extent: Floats) -> tuple[Floats, Floats]:
        """When the footprints start and stop overlapping on both axes at once."""
        one, two = (-extent - centre) / vel, (extent - centre) / vel
        return np.minimum(one, two).max(axis=-1), np.maximum(one, two).min(axis=-1)

    enter, _ = overlap(reach)
    core_enter, core_leave = overlap(CORE * reach)
    enter = np.maximum(enter, 0.0)
    ratio = a_metre / b_metre
    lower = np.minimum(height_a, height_b)
    drop = b[..., 3] - a[..., 3]
    alike = (ratio <= SCALE_RATIO) & (ratio >= 1 / SCALE_RATIO)
    meet = (core_enter < core_leave) & (core_leave > 0) & alike
    meet &= np.abs(drop + vel[..., 1] * enter) <= LEVEL * lower
    distance = np.maximum(np.hypot(centre[..., 0], centre[..., 1]), 1e-6)
    return Approach(
        gap=np.linalg.norm(np.maximum(np.abs(centre) - reach, 0.0), axis=-1),
        seconds=np.where(meet, enter, np.inf),
        closing=-(centre * vel).sum(axis=-1) / distance,
        level=alike & (np.abs(drop) <= LEVEL * lower),
    )


def _imminent(near: Approach, size: Floats, smaller: Floats, t: RoadThresholds) -> Bools:
    return np.asarray(
        (near.seconds <= t.near_miss_ttc_seconds)
        & (near.closing >= t.near_miss_closing_speed * size)
        & (near.gap > t.contact_gap * smaller)
    )


def pair_events(
    paths: Sequence[Path], camera_moves: bool, t: RoadThresholds
) -> list[SafetyEvent]:
    """Near misses and possible collisions between two road users."""
    events = []
    for i, j in _closing_pairs(paths, t):
        events += _judge_pair(paths[i], paths[j], t)
    if camera_moves:  # the camera's own motion leaks into every speed measured from it
        events = [e.model_copy(update={"certainty": "review"}) for e in events]
    return events


def _closing_pairs(paths: Sequence[Path], t: RoadThresholds) -> list[tuple[int, int]]:
    """Pairs that were about to touch in enough frames to be worth a closer look."""
    if not paths:
        return []
    owner = np.repeat(np.arange(len(paths)), [len(p.t) for p in paths])
    box, vel = np.concatenate([p.box for p in paths]), np.concatenate([p.vel for p in paths])
    size = np.concatenate([p.size for p in paths])
    metre = np.concatenate([_metre(p) for p in paths])
    driving = np.concatenate([_driving(p, t) for p in paths])
    counts: dict[tuple[int, int], int] = {}
    for at in by_frame(paths):
        a, b = at[:, None], at[None]
        near = _approach(box[a], vel[a], metre[a], box[b], vel[b], metre[b])
        hit = _imminent(near, (size[a] + size[b]) / 2, np.minimum(size[a], size[b]), t)
        hit &= driving[a] | driving[b]
        for r, c in np.argwhere(np.triu(hit, 1)):
            i, j = sorted((int(owner[at[r]]), int(owner[at[c]])))
            counts[i, j] = counts.get((i, j), 0) + 1
    return sorted(pair for pair, n in counts.items() if n >= MIN_SAMPLES)


def _metre(p: Path) -> Floats:
    return np.asarray((p.box[:, 3] - p.box[:, 1]) / HEIGHT_M.get(p.label, 1.5))


def _driving(p: Path, t: RoadThresholds) -> Bools:
    return np.asarray((p.speed >= t.moving_speed) & (p.label in MOTOR_VEHICLES))


def _judge_pair(a: Path, b: Path, t: RoadThresholds) -> list[SafetyEvent]:
    _, i, j = np.intersect1d(a.frame, b.frame, assume_unique=True, return_indices=True)
    when, size = a.t[i], (a.size[i] + b.size[j]) / 2
    smaller = np.minimum(a.size[i], b.size[j])
    near = _approach(a.box[i], a.vel[i], _metre(a)[i], b.box[j], b.vel[j], _metre(b)[j])
    hit = _imminent(near, size, smaller, t) & (_driving(a, t)[i] | _driving(b, t)[j])
    touching = near.gap <= t.contact_gap * smaller
    apart, relative = b.foot[j] - a.foot[i], b.vel[j] - a.vel[i]
    who = f"{capital(name(a.id, a.label))} and {name(b.id, b.label)}"
    more, less = 1 + t.review_margin, 1 - t.review_margin
    events = []
    for first, last in runs(hit, when, max_gap=DROPOUT):
        samples = int(hit[first : last + 1].sum())
        if samples < MIN_SAMPLES:
            continue
        peak = first + int(np.argmin(np.where(hit, near.seconds, np.inf)[first : last + 1]))
        due = float(near.seconds[peak])
        closing = float(near.closing[peak] / size[peak])
        contact = np.flatnonzero(touching & (when > when[first]) & (when <= when[last] + 1.0))
        if len(contact):
            c = int(contact[0])
            soon = (when >= when[c]) & (when <= when[c] + 2 * IMPACT)
            # road users that come out on the other side of each other were never at one depth
            passed = float(apart[first] @ apart[soon][-1]) < 0
            change, changed = max(((_jolt(p, float(when[c])), p) for p in (a, b)),
                                  key=lambda x: abs(x[0]))
            if passed or not near.level[c] or abs(change) < t.collision_speed_change:
                continue
            overlaps = int((near.gap[soon] <= 0).sum())
            events.append(
                SafetyEvent(
                    id=0,
                    kind="possible_collision",
                    certainty=certainty(
                        abs(change) >= t.collision_speed_change * more, min(samples, overlaps)
                    ),
                    t_start=when[first],
                    t_peak=when[c],
                    t_end=when[soon][-1],
                    track_ids=[a.id, b.id],
                    measurements={
                        "closing_speed": round(closing, 1),
                        "speed_change": round(change, 1),
                    },
                    reason=f"{who} appeared to touch, and {name(changed.id, changed.label)} "
                    f"abruptly {'lost' if change < 0 else 'gained'} speed at that moment. "
                    "This may be a collision.",
                )
            )
            continue
        # Contact was due and did not happen. That is a near miss only if both were still in view
        # by then and one of them changed course; otherwise the prediction was simply wrong.
        after = (when > when[peak]) & (when <= when[peak] + due + DROPOUT)
        change_of_course = np.linalg.norm(relative[after] - relative[peak], axis=1).max(initial=0.0)
        if (
            when[-1] < when[peak] + due
            or change_of_course < EVASION * near.closing[peak]
            or not all(_steady(p, when[first], when[peak] + due) for p in (a, b))
        ):
            continue
        clear = due <= t.near_miss_ttc_seconds * less
        clear &= closing >= t.near_miss_closing_speed * more
        events.append(
            SafetyEvent(
                id=0,
                kind="near_miss",
                certainty=certainty(clear, samples),
                t_start=when[first],
                t_peak=when[peak],
                t_end=when[last],
                track_ids=[a.id, b.id],
                measurements={
                    "seconds_to_contact": round(due, 1),
                    "closing_speed": round(closing, 1),
                },
                reason=f"{who} closed to {due:.1f} s from contact but did not touch.",
            )
        )
    return events


def _steady(p: Path, start: float, end: float) -> bool:
    """Whether the box kept its shape, so that its motion is the road user's own."""
    box = p.box[(p.t >= start - 1e-6) & (p.t <= end + 1e-6)]
    sides = [box[:, 3] - box[:, 1]]
    if p.label != "person":  # a walking person's width swings with every step
        sides.append(box[:, 2] - box[:, 0])
    return all(len(s) > 0 and s.max() <= STEADY_BOX * s.min() for s in sides)


def _jolt(p: Path, at: float) -> float:
    """Largest speed gained or lost within `IMPACT` seconds around contact, in own lengths per
    second. 0 when too little of it was seen to tell."""
    near = np.abs(p.t - at) <= IMPACT + 1e-6
    t = p.t[near]
    if (t < at).sum() < 2 or (t > at).sum() < 2 or not _steady(p, at - IMPACT, at + IMPACT):
        return 0.0
    speed = np.hypot(p.vel[near, 0], p.vel[near, 1]) / p.size[near].max()
    lag = t[None] - t[:, None]
    change = np.where((lag > 0) & (lag <= IMPACT + 1e-6), speed[None] - speed[:, None], 0.0)
    return float(change.flat[np.abs(change).argmax()])


def one_per_situation(events: Sequence[SafetyEvent]) -> list[SafetyEvent]:
    """Keep the strongest event among those that share a road user at about the same time. A
    possible collision outranks the near miss it began as."""
    strength: dict[EventKind, int] = {"possible_collision": 0, "near_miss": 1}
    kept: list[SafetyEvent] = []
    for e in sorted(events, key=lambda e: (strength[e.kind], e.certainty,
                                           e.measurements.get("seconds_to_contact", 0.0))):
        if not any(
            set(e.track_ids) & set(k.track_ids)
            and e.t_start <= k.t_end + SAME_SITUATION
            and k.t_start <= e.t_end + SAME_SITUATION
            for k in kept
        ):
            kept.append(e)
    return kept
