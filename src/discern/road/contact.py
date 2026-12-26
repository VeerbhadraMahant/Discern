"""Near misses and possible collisions: between two road users, and between the camera vehicle and
a road user in its path. Contact is judged on footprints at a consistent depth, because boxes that
overlap in the image usually belong to road users one behind the other."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from discern.config.settings import RoadThresholds
from discern.road.kinematics import CORE, Bools, Floats, Path, agreed, by_frame, runs
from discern.road.schemas import (
    IDENTITY,
    MOTOR_VEHICLES,
    CameraMotion,
    Certainty,
    EventKind,
    SafetyEvent,
)
from discern.video.types import Track
from discern.vision.boxes import Box, iou

LIKELY_SAMPLES = 5  # half a second of evidence at 10 fps: less is too thin to be more than "review"
SAME_SITUATION = 2.0  # seconds: a repeat of the same thing within this time is the same event
MIN_SAMPLES = 3  # consecutive samples that must agree before contact counts as imminent
DROPOUT = 0.25  # seconds a road user may be missing without ending such a stretch
LEVEL = 0.3  # of the smaller height: bottom edges further apart are at different depths
SCALE_RATIO = 2.0  # pixels per metre may differ this much between road users at one depth
HEIGHT_M = {"person": 1.7, "bicycle": 1.1, "motorcycle": 1.2, "car": 1.5, "auto_rickshaw": 1.8,
            "bus": 3.0, "truck": 3.0, "animal": 1.2}  # typical, only for the ratio above
EVASION = 0.25  # of the closing speed: without a change this large nobody braked or swerved
IMPACT = 0.5  # seconds around contact in which a speed change belongs to it
CLOSE_HEIGHT = 0.25  # of the frame height: a person or car this tall is within about 6 m
CLOSE_BOTTOM = 0.65  # of the frame height: at that range the feet are this low, near the bonnet

# The road ahead of a camera vehicle: a forward-facing camera has the horizon near mid-height, and
# a path 2.4 m wide seen from 1.3 m up spreads 0.9 px to each side per px below the horizon.
HORIZON = 0.5
PATH_SPREAD = 0.9


@dataclass(frozen=True, eq=False)
class Approach:
    """How two road users close on each other, per common sample (or per pair in one frame)."""

    gap: Floats  # pixels between the footprints
    seconds: Floats  # until the footprints touch at the present velocities, inf if they will not
    vel: Floats  # of b as seen from a, pixels per second
    closing: Floats  # pixels per second along the line between them
    level: Bools  # at the same depth now


def certainty(clear: bool, samples: int) -> Certainty:
    return "likely" if clear and samples >= LIKELY_SAMPLES else "review"


def name(track_id: int, label: str) -> str:
    return f"{label.replace('auto_rickshaw', 'auto-rickshaw')} {track_id}"


def capital(text: str) -> str:
    return text[0].upper() + text[1:]


def _approach(
    a: Floats, a_vel: Floats, a_metre: Floats,
    b: Floats, b_vel: Floats, b_metre: Floats,
    growth: Floats,
) -> Approach:
    """Boxes (..., 4), velocities (..., 2) and pixels per metre (...) of two road users, and the
    growth per second of the scale that they share."""
    height_a, height_b = a[..., 3] - a[..., 1], b[..., 3] - b[..., 1]
    # footprints: the bottom quarter of each box
    centre = np.stack([(b[..., 0] + b[..., 2] - a[..., 0] - a[..., 2]) / 2,
                       b[..., 3] - a[..., 3] - (height_b - height_a) / 8], axis=-1)
    reach = np.stack([(b[..., 2] - b[..., 0] + a[..., 2] - a[..., 0]) / 2,
                      (height_a + height_b) / 8], axis=-1)
    # Parallel lanes converge in the image as they recede. Taking out the change of scale leaves
    # only the motion that would close the gap on the ground.
    vel = b_vel - a_vel - growth[..., None] * centre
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
        vel=vel,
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
    growth = np.concatenate([p.growth for p in paths])
    driving = np.concatenate([_driving(p, t) for p in paths])
    intact = np.concatenate([p.intact for p in paths])
    counts: dict[tuple[int, int], int] = {}
    for at in by_frame(paths):
        a, b = at[:, None], at[None]
        scale = agreed(growth[a], growth[b])
        near = _approach(box[a], vel[a], metre[a], box[b], vel[b], metre[b], scale)
        hit = _imminent(near, (size[a] + size[b]) / 2, np.minimum(size[a], size[b]), t)
        hit &= (driving[a] | driving[b]) & intact[a] & intact[b]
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
    near = _approach(
        a.box[i], a.vel[i], _metre(a)[i], b.box[j], b.vel[j], _metre(b)[j],
        agreed(a.growth[i], b.growth[j]),
    )
    intact = a.intact[i] & b.intact[j]
    hit = _imminent(near, size, smaller, t) & (_driving(a, t)[i] | _driving(b, t)[j]) & intact
    touching = near.gap <= t.contact_gap * smaller
    apart = b.foot[j] - a.foot[i]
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
        after = intact & (when > when[peak]) & (when <= when[peak] + due + DROPOUT)
        swerve = np.linalg.norm(near.vel[after] - near.vel[peak], axis=1).max(initial=0.0)
        if when[-1] < when[peak] + due or swerve < EVASION * near.closing[peak]:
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


def _jolt(p: Path, at: float) -> float:
    """Largest speed gained or lost within `IMPACT` seconds around contact, in own lengths per
    second. 0 when too little of it was seen to tell."""
    near = p.intact & (np.abs(p.t - at) <= IMPACT + 1e-6)
    t = p.t[near]
    if (t < at).sum() < 2 or (t > at).sum() < 2:
        return 0.0
    speed = np.hypot(p.vel[near, 0], p.vel[near, 1]) / p.size[near].max()
    lag = t[None] - t[:, None]
    change = np.where((lag > 0) & (lag <= IMPACT + 1e-6), speed[None] - speed[:, None], 0.0)
    return float(change.flat[np.abs(change).argmax()])


def in_path(seen: Floats, frame_size: tuple[int, int], part: float = 1.0) -> Bools:
    """Whether each box stands in the road strip the camera vehicle is about to drive over."""
    below = seen[:, 3] - HORIZON * frame_size[1]
    offset = np.abs((seen[:, 0] + seen[:, 2]) / 2 - frame_size[0] / 2)
    return np.asarray(offset <= part * PATH_SPREAD * below)


def camera_events(
    paths: Sequence[Path],
    tracks: Sequence[Track],
    camera: CameraMotion,
    frame_size: tuple[int, int],
    duration: float,
    t: RoadThresholds,
) -> list[SafetyEvent]:
    """Near misses and possible collisions of the camera vehicle itself. A road user in its path
    grows at the inverse of the time left to reach it, whatever its size or distance."""
    clock = {i: s for track in tracks for i, s in track.timestamps.items()}
    last_seen = {track.id: track.t_end for track in tracks}
    shift_t, shift = _camera_shift(camera, clock, frame_size)
    # the first frame of a shot is its own reference
    cuts = np.array([s for i, s in clock.items() if camera.to_reference.get(i) == IDENTITY])
    events = []
    for p in paths:
        ahead = in_path(p.seen, frame_size)
        left = np.where(p.looming > 0, 1 / np.maximum(p.looming, 1e-9), np.inf)
        hit = ahead & (left <= t.near_miss_ttc_seconds)
        for first, last in runs(hit, p.t, max_gap=DROPOUT):
            samples = int(hit[first : last + 1].sum())
            if samples < MIN_SAMPLES:
                continue
            peak = first + int(np.argmin(np.where(hit, left, np.inf)[first : last + 1]))
            due, end = float(left[peak]), float(p.t[last])
            who = name(p.id, p.label)
            top, bottom = p.seen[last, 1], p.seen[last, 3]
            close = bottom - top >= CLOSE_HEIGHT * frame_size[1]
            close &= bottom >= CLOSE_BOTTOM * frame_size[1]
            gone = last_seen[p.id]
            vanished = bool(ahead[-1]) and gone - end <= 1.0 and duration - gone >= IMPACT
            vanished = vanished and not _seen_again(p, gone, paths)
            before = shift[(shift_t > end - 1.0) & (shift_t <= end)]
            after = shift[(shift_t > end + IMPACT / 2) & (shift_t <= end + 1.0 + IMPACT / 2)]
            halted = (
                len(before) >= MIN_SAMPLES
                and len(after) >= MIN_SAMPLES
                and bool(np.median(before) >= 2 * t.moving_camera_shift)
                and bool(np.median(after) <= t.moving_camera_shift / 2)
            )
            cut = bool(((cuts > end) & (cuts <= end + 1.0 + IMPACT)).any())
            collision = close and not cut and (vanished or halted)
            sure = due <= t.near_miss_ttc_seconds * (1 - t.review_margin)
            if collision:
                sure = sure and halted  # a tracker also loses people who come to no harm
                what = "the camera vehicle stopped abruptly" if halted else "went out of sight"
                reason = (
                    f"{capital(who)} was {due:.1f} s from the camera vehicle, then {what} at close "
                    "range. This may be a collision."
                )
            else:
                reason = f"The camera vehicle came within {due:.1f} s of {who} in its path."
            events.append(
                SafetyEvent(
                    id=0,
                    kind="possible_collision" if collision else "near_miss",
                    certainty=certainty(sure, samples),
                    t_start=p.t[first],
                    t_peak=p.t[peak],
                    t_end=end,
                    track_ids=[p.id],
                    measurements={"seconds_to_contact": round(due, 1)},
                    reason=reason,
                )
            )
    return events


def _camera_shift(
    camera: CameraMotion, clock: dict[int, float], frame_size: tuple[int, int]
) -> tuple[Floats, Floats]:
    """Background movement between sampled frames, in frame widths per second, and its times."""
    frames = sorted(clock.keys() & camera.to_reference.keys())
    if len(frames) < 2:
        return np.empty(0), np.empty(0)
    maps = np.array([[*camera.to_reference[i], 0.0, 0.0, 1.0] for i in frames]).reshape(-1, 3, 3)
    width, height = frame_size
    spots = np.array([[x * width, y * height, 1.0] for x in (0.2, 0.8) for y in (0.3, 0.8)]).T
    moved = np.linalg.solve(maps[:-1], maps[1:]) @ spots - spots
    t = np.array([clock[i] for i in frames])
    return t[1:], np.hypot(moved[:, 0], moved[:, 1]).mean(axis=1) / width / np.diff(t)


def _seen_again(p: Path, gone: float, paths: Sequence[Path]) -> bool:
    """Whether another track carries on where this one ended: the tracker only changed its id."""
    last = Box(*p.seen[-1])
    return any(
        iou(last, Box(*box)) >= 0.3
        for q in paths
        if q.id != p.id
        for box in q.seen[(q.t > gone) & (q.t <= gone + 1.0)]
    )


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
