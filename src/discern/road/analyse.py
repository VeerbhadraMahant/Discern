"""One clip in, one `SafetyReport` out (docs/road-safety.md section 3). An image is a clip of one
frame: counts, riders and helmets work, and the checks that need motion are returned as not run."""

from collections import Counter
from collections.abc import Callable, Collection, Sequence

from discern.models.roles import VLM, Detector, Embedder
from discern.road.crash import CrashWatch, with_crashes
from discern.road.detect import (
    detect_road_users,
    relabel_auto_rickshaws,
    without_own_vehicle,
)
from discern.road.events import run_checks
from discern.road.motion import CameraMotionEstimator
from discern.road.on_foot import watch_people, with_people
from discern.road.riders import View, find_riders, judge_helmets, rider_view
from discern.road.schemas import CameraMotion, Check, Rider, SafetyEvent, SafetyReport
from discern.trace import TraceCollector
from discern.video.io import NATIVE_SIZE, is_image, iter_sampled_frames, working_size
from discern.video.pipeline import VideoIngest
from discern.video.tracks import TrackBuilder, merge_tracks
from discern.video.types import Track

Progress = Callable[[float, str], None]  # fraction done, what is happening

VIEWS_PER_RIDER = 7  # clear views judged per two-wheeler
CLEAR_POOL = 3 * VIEWS_PER_RIDER  # they are spread over this many of the largest views
STILL_SECONDS = (0.0, 0.25, 0.5, 0.75, 1.0)  # see `_held`
RIDER_CHECKS = frozenset({"no_helmet", "overloaded_two_wheeler"})  # they need no motion
NEEDS_VIDEO = "This check needs a video: one image shows no movement."
NO_HELMET_MODEL = "The helmet model could not be loaded, so helmets were not checked."
TOO_SHORT = "The clip is too short to follow anyone in it."


def _held(track: Track) -> Track:
    """An object of an image as if filmed standing still for a second: the rider and helmet code
    votes over several frames and drops anything it saw for less time."""
    (box,), (score,) = track.frames.values(), track.scores.values()
    steps = range(len(STILL_SECONDS))
    return track.model_copy(
        update={
            "frames": dict.fromkeys(steps, box),
            "timestamps": dict(enumerate(STILL_SECONDS)),
            "scores": dict.fromkeys(steps, score),
        }
    )


def _clear_views(rider: Rider, tracks: dict[int, Track], min_height: float) -> list[int]:
    """Frames in which the riders are largest and at least `min_height` pixels of the original
    frame tall, spread out: neighbouring frames repeat an error."""
    people = [tracks[p].frames for p in rider.person_tracks]
    height = {
        i: max(p[i].height for p in people if i in p)
        for i in tracks[rider.vehicle_track].frames
        if any(i in p for p in people)
    }
    tall = [i for i in height if height[i] >= min_height]
    pool = sorted(sorted(tall, key=lambda i: -height[i])[:CLEAR_POOL])
    return pool[:: max(1, len(pool) // VIEWS_PER_RIDER)]


def _rider_views(
    ingest: VideoIngest, riders: Sequence[Rider], tracks: Sequence[Track]
) -> dict[int, list[View]]:
    """Clear views of each two-wheeler, cut from full-resolution frames: a head is a few pixels
    wide, so the downscaled working copy would lose it."""
    by_id = {t.id: t for t in tracks}
    info, long_side = ingest.info, ingest.settings.profile.max_long_side_px
    # The floor is set in pixels of the working frame; full resolution only sharpens the crop.
    shrunk = working_size(info.width, info.height, long_side)[0] / info.width
    min_height = ingest.settings.thresholds.road.rider_min_height_px / shrunk
    wanted: dict[int, list[Rider]] = {}
    for rider in riders:
        for index in _clear_views(rider, by_id, min_height):
            wanted.setdefault(index, []).append(rider)
    views: dict[int, list[View]] = {}
    fps = ingest.settings.profile.sample_fps
    for frame in iter_sampled_frames(ingest.path, fps, NATIVE_SIZE, only=wanted):
        for rider in wanted[frame.index]:
            view = rider_view(rider, tracks, frame)
            if view is not None:
                views.setdefault(rider.vehicle_track, []).append(view)
    if is_image(ingest.path):
        return {k: [(t, *view[1:]) for t in STILL_SECONDS] for k, (view,) in views.items()}
    return views


def _not_run(checks: Sequence[Check], kinds: Collection[str], reason: str) -> list[Check]:
    return [
        Check(kind=c.kind, ran=False, reason=reason) if c.kind in kinds else c for c in checks
    ]


def _still_results(
    events: Sequence[SafetyEvent], checks: Sequence[Check]
) -> tuple[list[SafetyEvent], list[Check]]:
    """What the checks may say about an image. One view is thin evidence, so always "review"."""
    kept = [e for e in events if e.kind in RIDER_CHECKS]
    return [
        e.model_copy(
            update={
                "id": i,
                "certainty": "review",
                "t_start": 0.0,
                "t_end": 0.0,
                "t_peak": 0.0,
                "measurements": {k: v for k, v in e.measurements.items() if k != "frames_seen"},
            }
        )
        for i, e in enumerate(kept, start=1)
    ], _not_run(checks, {c.kind for c in checks} - RIDER_CHECKS, NEEDS_VIDEO)


def _track(
    ingest: VideoIngest, detector: Detector, trace: TraceCollector, progress: Progress
) -> tuple[list[Track], CameraMotion]:
    thresholds, fps = ingest.settings.thresholds, ingest.settings.profile.sample_fps
    builder = TrackBuilder(thresholds.video, fps, thresholds.grouping.alpha)
    motion = CameraMotionEstimator(thresholds.road)
    with trace.span("road.track") as span:
        shot_id = ingest.shots[0].id
        frames = detections = 0
        for shot, frame in ingest.frames():
            if shot.id != shot_id:
                builder.new_shot()
                motion.new_shot()
            shot_id = shot.id
            found = detect_road_users(detector, frame.image, thresholds.road.detection_score)
            if not is_image(ingest.path):  # a photo may well be filled by one car
                found = without_own_vehicle(found, frame.image)
            step = motion.update(frame, [d.box for d in found])
            builder.update(frame, found, step)
            frames += 1
            detections += len(found)
            done = min(frame.time / ingest.info.duration, 1.0) if ingest.info.duration else 1.0
            progress(0.8 * done, "finding and tracking road users")
        tracks, camera = builder.tracks(), motion.result()
        span.input_summary = f"{frames} frames at {fps:g} per second"
        span.decision = f"{detections} detections, {len(tracks)} tracks, {camera.kind} camera"
    return tracks, camera


def analyse(
    ingest: VideoIngest,
    detector: Detector,
    helmet_classifier: Detector | None,
    embedder: Embedder,
    trace: TraceCollector,
    progress: Progress | None = None,
    crashes: CrashWatch | None = None,
    vlm: VLM | None = None,
) -> SafetyReport:
    """Detect and track every road user, then run the seven checks and add the `crashes` the
    vision model saw. With a `vlm`, people on foot whom the rules did not flag are looked at too.
    Without a helmet classifier the helmet check is returned as not run."""
    report = progress or (lambda fraction, message: None)
    info, thresholds = ingest.info, ingest.settings.thresholds
    road, image = thresholds.road, is_image(ingest.path)
    cuts = [s.t_start for s in ingest.shots[1:]]
    raw, camera = _track(ingest, detector, trace, report)
    with trace.span("road.confirm") as span:
        joined = merge_tracks(raw, embedder, thresholds.video, cuts)
        merged = relabel_auto_rickshaws(joined, embedder)
        tracks = [t for t in merged if image or t.t_end - t.t_start >= road.min_track_seconds]
        span.decision = f"{len(raw)} tracks, {len(tracks)} kept"
        span.rationale = f"tracks under {road.min_track_seconds:g} s are treated as flicker"
    seen = [_held(t) for t in tracks] if image else tracks
    report(0.85, "checking riders and helmets")
    with trace.span("road.riders") as span:
        riders = find_riders(seen)
        if helmet_classifier is not None:
            views = _rider_views(ingest, riders, seen)
            riders = judge_helmets(riders, seen, views, helmet_classifier, road)
        span.decision = f"{len(riders)} two-wheelers with riders"
    report(0.95, "running the safety checks")
    with trace.span("road.checks") as span:
        events, checks = run_checks(
            seen, riders, camera, (info.width, info.height), info.duration, road, cuts
        )
        if crashes is not None:
            events, checks = with_crashes(events, checks, crashes)
        if vlm is not None and not image:
            report(0.97, "looking at people on foot")
            watch = watch_people(ingest, tracks, riders, camera, events, vlm, trace)
            events, checks = with_people(events, checks, watch)
        if helmet_classifier is None and riders:
            checks = _not_run(checks, {"no_helmet"}, NO_HELMET_MODEL)
        if not image and info.duration < road.min_track_seconds:
            checks = _not_run(checks, {c.kind for c in checks}, TOO_SHORT)
        if image:
            events, checks = _still_results(events, checks)
            riders = [r.model_copy(update={"frames_seen": 1, "t_best": 0.0}) for r in riders]
        span.decision = f"{len(events)} events from {sum(c.ran for c in checks)} checks"
    on_two_wheelers = {p for r in riders for p in r.person_tracks}
    counts = Counter(t.label for t in tracks if t.id not in on_two_wheelers)
    return SafetyReport(
        duration=info.duration,
        fps=info.fps,
        width=info.width,
        height=info.height,
        analysed_fps=0.0 if image else ingest.settings.profile.sample_fps,
        camera=camera,
        shots=ingest.shots,
        plans=ingest.plans,
        tracks=tracks,
        riders=riders,
        counts=dict(counts),
        checks=checks,
        events=events,
    )
