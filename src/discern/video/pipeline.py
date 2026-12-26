"""Video orchestration: ingest (decode, shots, per-shot SAIR plan) and tracking (detect,
track, re-identify, adjudicate). Detection is supplied by the caller as a callable."""

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from discern.agent.nodes.adjudicate_track import adjudicate_track
from discern.agent.nodes.restorer_select import NONE
from discern.agent.sair import plan_image
from discern.agent.schemas import SceneProfile, ShotPlan
from discern.config.settings import Settings, load_settings
from discern.models.roles import VLM, Detection, Embedder, Image, Restorer
from discern.trace import TraceCollector
from discern.video.io import decode_limit, iter_sampled_frames, probe, validate
from discern.video.shots import detect_shots
from discern.video.tracks import TrackBuilder, merge_tracks
from discern.video.types import SampledFrame, Shot, Track, VideoError, VideoInfo
from discern.vision.dehaze import clear_view

logger = logging.getLogger(__name__)

# Per-frame detection: (shot, working-resolution RGB frame) -> fused detections in that frame's
# pixel coordinates (for example multi-detector proposals fused with `group_detections`).
FrameDetector = Callable[[Shot, Image], list[Detection]]

# Cuts are searched for on frames of this size; at 1280 it took a third to a half of an analysis.
SHOT_LONG_SIDE_PX = 640

# Time windows (start, end) in seconds, both inclusive, that limit which frames are processed.
Windows = Sequence[tuple[float, float]]


def _window_index(t: float, windows: Windows) -> int | None:
    """Index of the first window containing time `t`, or None."""
    return next((i for i, (start, end) in enumerate(windows) if start <= t <= end), None)


def profile_from_plan(plan: ShotPlan) -> SceneProfile:
    """Rebuild the perceived profile from the key recorded in the plan's first decision."""
    scene, illum, vis, scale, density = plan.decisions[0].split(": ", 1)[1].split("|")
    return SceneProfile.model_validate(
        {
            "scene_label": scene,
            "illumination": illum,
            "visibility": vis,
            "object_scale": scale,
            "object_density": density,
            "confidence": 1.0,
        }
    )


@dataclass
class VideoIngest:
    path: Path
    info: VideoInfo
    settings: Settings
    shots: list[Shot]
    plans: dict[int, ShotPlan]  # shot id -> cached SAIR plan
    restorers: Mapping[str, Restorer]
    # shot id -> (keyframe, the cleaned picture to show, None when nothing was cleaned)
    previews: dict[int, tuple[Image, Image | None]] = field(default_factory=dict)

    def shot_at(self, t: float) -> Shot:
        eligible = [s for s in self.shots if s.t_start <= t + 1e-6]
        return eligible[-1] if eligible else self.shots[0]

    def frames(self, windows: Windows | None = None) -> Iterator[tuple[Shot, SampledFrame]]:
        """Re-decode the sampled frames, applying each shot's plan with the same restorer and
        parameters to every frame of that shot. Frames are not cached in memory. With `windows`,
        only frames inside them are restored and yielded, and decoding stops after the last one."""
        profile = self.settings.profile
        last = max((end for _, end in windows), default=-1.0) if windows is not None else None
        for frame in iter_sampled_frames(
            self.path, profile.sample_fps, profile.max_long_side_px, decode_limit(self.settings)
        ):
            if last is not None and frame.time > last:
                break
            if windows is not None and _window_index(frame.time, windows) is None:
                continue
            shot = self.shot_at(frame.time)
            plan = self.plans[shot.id]
            if plan.use_restored and plan.restorer != NONE:
                try:
                    restored = self.restorers[plan.restorer].restore(frame.image)
                except Exception:
                    logger.exception("restorer %s failed on frame %d", plan.restorer, frame.index)
                else:
                    frame = frame.model_copy(update={"image": restored})
            yield shot, frame


def ingest_video(
    path: Path,
    vlm: VLM,
    trace: TraceCollector,
    restorers: Mapping[str, Restorer],
    settings: Settings | None = None,
) -> VideoIngest:
    """Probe and validate, split into shots, and plan SAIR once per shot on its keyframe. An
    image is a clip of one frame.

    Super-resolution is never applied to video, so it is not decided either.
    """
    settings = settings or load_settings()
    profile = settings.profile
    info = probe(path)
    validate(info, profile)
    with trace.span("video_ingest") as span:
        span.input_summary = (
            f"{info.width}x{info.height}, {info.fps:.2f} fps, {info.duration:.1f}s, "
            f"sample_fps={profile.sample_fps}"
        )
        with trace.span("shots") as cutting:
            shots = detect_shots(
                iter_sampled_frames(
                    path, profile.sample_fps, SHOT_LONG_SIDE_PX, decode_limit(settings)
                ),
                profile.sample_fps,
                info.duration,
                settings.thresholds.video,
            )
            cutting.decision = f"{len(shots)} shots"
        if not shots:
            raise VideoError("this video has no frames that could be decoded")
        wanted = {s.keyframe_index: s.id for s in shots}
        keyframes = {
            wanted[frame.index]: frame.image
            for frame in iter_sampled_frames(
                path, profile.sample_fps, profile.max_long_side_px, only=wanted
            )
        }
        plans: dict[int, ShotPlan] = {}
        previews: dict[int, tuple[Image, Image | None]] = {}
        for shot in shots:
            key = keyframes[shot.id]
            plan, chosen = plan_image(
                vlm, trace, key, restorers, settings, super_resolution=False
            )
            shown = chosen if plan.use_restored else None
            if profile_from_plan(plan).scene_label == "fog":
                shown = clear_view(key)  # for display only; detection uses the plan's choice
            plans[shot.id], previews[shot.id] = plan, (key, shown)
        span.decision = f"{len(shots)} shots; restorers: " + ", ".join(
            f"{s.id}={plans[s.id].restorer if plans[s.id].use_restored else NONE}" for s in shots
        )
    return VideoIngest(path, info, settings, shots, plans, restorers, previews)


def track_video(
    ingest: VideoIngest,
    detect: FrameDetector,
    embedder: Embedder,
    vlm: VLM,
    trace: TraceCollector,
    targets: Sequence[str],
    windows: Windows | None = None,
) -> list[Track]:
    """Detect on every sampled frame (only those inside `windows` when given; tracks never span
    two windows), track, re-identify, then adjudicate each track once.
    Rejected tracks stay in the result with status "rejected"."""
    settings = ingest.settings
    thresholds = settings.thresholds
    builder = TrackBuilder(thresholds.video, settings.profile.sample_fps, thresholds.grouping.alpha)
    with trace.span("track") as span:
        span.input_summary = f"targets={list(targets)}, shots={len(ingest.shots)}"
        current: tuple[int, int | None] | None = None
        for shot, frame in ingest.frames(windows):
            key = (shot.id, None if windows is None else _window_index(frame.time, windows))
            if current is not None and key != current:
                builder.new_shot()
            current = key
            builder.update(frame, detect(shot, frame.image))
        raw = builder.tracks()
        span.decision = f"{len(raw)} tracks"
    with trace.span("reid") as span:
        span.input_summary = f"tracks={len(raw)}"
        merged = merge_tracks(
            raw, embedder, thresholds.video, [s.t_start for s in ingest.shots[1:]]
        )
        span.decision = f"{len(raw)} -> {len(merged)} tracks"
    result: list[Track] = []
    for track in merged:
        verdict = adjudicate_track(vlm, trace, track, targets, settings)
        result.append(
            track.model_copy(
                update={
                    "status": "accepted" if verdict.accept else "rejected",
                    "label": verdict.label if verdict.accept and verdict.label else track.label,
                    "rationale": verdict.rationale,
                }
            )
        )
    return result
