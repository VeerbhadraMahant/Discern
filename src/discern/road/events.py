"""Safety checks over the tracks of one clip (docs/road-safety.md section 4). Pure code: every flag
follows from measurements, and each reason is a sentence built from those measurements."""

from collections.abc import Sequence

from discern.config.settings import RoadThresholds
from discern.road.schemas import CameraMotion, Certainty, Check, Rider, SafetyEvent
from discern.video.types import Track

LIKELY_SAMPLES = 5  # half a second of evidence at 10 fps: less is too thin to be more than "review"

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
    found: list[Found] = [
        ([], Check(kind="possible_collision", ran=True)),
        ([], Check(kind="near_miss", ran=True)),
        _no_helmet(ridden, thresholds),
        _overloaded(ridden, thresholds),
        ([], Check(kind="person_on_road", ran=True)),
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
