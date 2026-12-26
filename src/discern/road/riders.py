"""People on two-wheelers: who rides what (pure code) and whether their heads are bare.

Known limits of the association. The detector often misses a pillion rider or puts two riders in
one box, so a count can be too low. Someone standing still right behind a parked two-wheeler, or
pushing one, looks the same as a rider.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from discern.config.settings import RoadThresholds
from discern.models.roles import Detection, Detector, Image
from discern.road.schemas import Rider
from discern.video.types import SampledFrame, Track
from discern.vision.boxes import Box, expand, iou, scale, union_box
from discern.vision.grouping import crop_box

TWO_WHEELERS = ("motorcycle", "bicycle")
HEAD_LABELS = ("helmet", "no_helmet")

MIN_FRAMES = 3  # fewer shared frames, or fewer clear views, are not evidence
MIN_OVERLAP = 0.5  # horizontal overlap, as a fraction of the narrower box
FEET_RANGE = (0.4, 1.15)  # where the person box ends, in vehicle heights from the vehicle's top
MIN_SHARED = 0.5  # fraction of the frames showing both in which the person is on the vehicle
MAX_DRIFT = 0.5  # sideways movement of the person relative to the vehicle, in vehicle heights
COUNT_QUANTILE = 0.7  # above the median because a hidden pillion rider is the usual error
CROP_PAD = 0.15  # margin around the vehicle and its riders in a helmet crop
HEAD_ZONE = 0.5  # a rider's head is in the top half of the person box

View = tuple[float, Image, float]  # time, RGB crop, height of the tallest rider in crop pixels


def _on_vehicle(person: Box, vehicle: Box) -> bool:
    overlap = min(person.x2, vehicle.x2) - max(person.x1, vehicle.x1)
    if overlap < MIN_OVERLAP * min(person.width, vehicle.width):
        return False
    feet = (person.y2 - vehicle.y1) / max(vehicle.height, 1.0)
    return person.y1 < vehicle.y1 + vehicle.height / 2 and FEET_RANGE[0] <= feet <= FEET_RANGE[1]


def _offset(person: Box, vehicle: Box) -> float:
    """Sideways position of the person relative to the vehicle, in vehicle heights."""
    return (person.x1 + person.x2 - vehicle.x1 - vehicle.x2) / 2 / max(vehicle.height, 1.0)


def _rides(person: Track, vehicle: Track) -> bool:
    shared = person.frames.keys() & vehicle.frames.keys()
    offsets = [
        _offset(person.frames[i], vehicle.frames[i])
        for i in shared
        if _on_vehicle(person.frames[i], vehicle.frames[i])
    ]
    if len(offsets) < max(MIN_FRAMES, MIN_SHARED * len(shared)):
        return False
    low, high = np.percentile(offsets, (10, 90))
    return bool(high - low <= MAX_DRIFT)


def find_riders(tracks: Sequence[Track]) -> list[Rider]:
    """One entry per two-wheeler that has people on it, with the number of people voted over its
    frames, so fragments of one person's track do not add up."""
    people = [t for t in tracks if t.label == "person"]
    vehicles = [t for t in tracks if t.label in TWO_WHEELERS]
    pairs = [(p, v) for p in people for v in vehicles if _rides(p, v)]
    aboard: dict[int, dict[int, list[Track]]] = {}  # vehicle id -> frame index -> people
    for person in people:
        rides = [v for p, v in pairs if p is person]
        for i, box in person.frames.items():
            near = [v for v in rides if i in v.frames and _on_vehicle(box, v.frames[i])]
            if near:  # overlapping two-wheelers: the one the person is centred on
                best = min(near, key=lambda v: abs(_offset(box, v.frames[i])))
                aboard.setdefault(best.id, {}).setdefault(i, []).append(person)
    riders = []
    for vehicle in vehicles:
        frames = aboard.get(vehicle.id, {})
        if len(frames) < MIN_FRAMES:
            continue
        counts = sorted(len(on) for on in frames.values())
        clearest = max(frames, key=lambda i: max(p.frames[i].area for p in frames[i]))
        riders.append(
            Rider(
                vehicle_track=vehicle.id,
                person_tracks=sorted({p.id for on in frames.values() for p in on}),
                riders=counts[int(COUNT_QUANTILE * len(counts))],
                frames_seen=len(frames),
                t_best=vehicle.timestamps[clearest],
            )
        )
    return riders


def _people_at(rider: Rider, tracks: Sequence[Track], index: int) -> list[Box]:
    return [t.frames[index] for t in tracks if t.id in rider.person_tracks and index in t.frames]


def _view_box(vehicle: Box, people: list[Box]) -> Box:
    return expand(union_box([vehicle, *people]), CROP_PAD)


def rider_view(rider: Rider, tracks: Sequence[Track], frame: SampledFrame) -> View | None:
    """The crop `judge_helmets` expects of this two-wheeler in this frame."""
    vehicle = next(t for t in tracks if t.id == rider.vehicle_track).frames.get(frame.index)
    people = _people_at(rider, tracks, frame.index)
    if vehicle is None or not people:
        return None
    to_working = frame.scale_factor
    crop = crop_box(frame.image, scale(_view_box(vehicle, people), to_working), 0.0)
    return frame.time, crop.copy(), max(p.height for p in people) * to_working


def _rider_heads(heads: list[Detection], vehicle: Box, people: list[Box], height: float
                 ) -> list[Detection]:
    """Heads on the riders, not on bystanders in the crop: centred in the top half of a rider."""
    to_crop = height / max(p.height for p in people)
    view = _view_box(vehicle, people)
    x0, y0 = max(view.x1, 0.0), max(view.y1, 0.0)
    kept: list[Detection] = []
    for head in sorted(heads, key=lambda d: -d.score):
        x = (head.box.x1 + head.box.x2) / 2 / to_crop + x0
        y = (head.box.y1 + head.box.y2) / 2 / to_crop + y0
        on_rider = any(
            p.x1 <= x <= p.x2 and p.y1 <= y <= p.y1 + HEAD_ZONE * p.height for p in people
        )
        if on_rider and all(iou(head.box, k.box) < 0.5 for k in kept):
            kept.append(head)
    return kept


def judge_helmets(
    riders: Sequence[Rider],
    tracks: Sequence[Track],
    crops: Mapping[int, Sequence[View]],
    classifier: Detector,
    thresholds: RoadThresholds,
) -> list[Rider]:
    """Vote bare and helmeted heads over the clear views (`rider_view`) of each two-wheeler.

    A count needs more than half of the views that show a head, so views that disagree, and
    riders that are too small, leave the counts at 0.
    """
    by_id = {t.id: t for t in tracks}
    judged = []
    for rider in riders:
        vehicle = by_id[rider.vehicle_track]
        index_at = {t: i for i, t in vehicle.timestamps.items()}
        votes: list[list[Detection]] = []
        for time, crop, height in crops.get(rider.vehicle_track, ()):
            if height < thresholds.rider_min_height_px:
                continue
            index = index_at[time]
            found = [
                d for d in classifier.detect(crop, HEAD_LABELS)
                if d.score >= thresholds.helmet_score
            ]
            people = _people_at(rider, tracks, index)
            heads = _rider_heads(found, vehicle.frames[index], people, height)
            if heads:
                votes.append(heads)
        if len(votes) < MIN_FRAMES:
            judged.append(rider)
            continue
        helmeted, bare = (
            sorted(sum(d.label == label for d in heads) for heads in votes)[(len(votes) - 1) // 2]
            for label in HEAD_LABELS
        )
        winner = "no_helmet" if bare else "helmet"
        scores = [d.score for heads in votes for d in heads if d.label == winner]
        judged.append(
            rider.model_copy(
                update={
                    "bare_heads": bare,
                    "helmeted_heads": helmeted,
                    "helmet_score": sum(scores) / len(scores) if bare or helmeted else 0.0,
                }
            )
        )
    return judged
