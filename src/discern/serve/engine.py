"""The serving engine: everything the UI calls, with no gradio import (system-design 8).

Models are built lazily through `ModelManager` and `load_adapter`; tests inject a `loader` that
returns fakes. GPU-bound work lives in private `_..._gpu` methods wrapped by `gpu(...)`. Those
return their results and trace events instead of mutating caller state, so the same code is correct
whether the wrapped call runs in this process or in a ZeroGPU worker.
"""

import dataclasses
import gc
import hashlib
import logging
import os
import secrets
import tempfile
import time
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from PIL import Image as PILImage
from pydantic import ValidationError

from discern.agent.nodes.query_parse import needs_no_model
from discern.config.settings import Settings, load_settings
from discern.feedback.schema import Feedback, FeedbackStore, StoredFeedback
from discern.index.video_index import Segment, VideoIndex, build_index
from discern.models.loading import load_adapter
from discern.models.manager import ModelManager, RegistryEntry
from discern.models.registry import load_registry
from discern.models.roles import SCORE_FLOOR, Detection, Image
from discern.query.executors import Services
from discern.query.schemas import ConversationState, ResultSet
from discern.query.session import answer_question
from discern.road.analyse import analyse
from discern.road.crash import PER_SECOND, watch_for_crashes
from discern.road.schemas import SafetyReport
from discern.serve.gpu import Done, gpu, gpu_available, streamed
from discern.serve.session import SessionStore, validate_upload
from discern.trace import TraceCollector, TraceEvent
from discern.video.io import NATIVE_SIZE, is_image, iter_sampled_frames, probe, validate
from discern.video.pipeline import VideoIngest, ingest_video, track_video
from discern.video.render import plays_in_browser, transcode
from discern.video.types import Shot, Track, VideoError
from discern.vision.boxes import Box, scale, union_box
from discern.vision.grouping import crop_box, group_detections

logger = logging.getLogger(__name__)

# Ultralytics reads this when it is first imported, which happens when a model loads: a missing
# package must fail, not be installed while a visitor waits.
os.environ["YOLO_AUTOINSTALL"] = "false"

ProgressCallback = Callable[[float, str], None]
Loader = Callable[[RegistryEntry], object]
SESSIONS_ENV_VAR = "DISCERN_SESSIONS_DIR"
FEEDBACK_ENV_VAR = "DISCERN_FEEDBACK_DIR"
JPEG_QUALITY = 90
THUMB_MARGIN = 0.5  # context kept around the road users of an event
PLAN_SHARE = 0.1  # of the analysis progress: looking at the scene
CRASH_SHARE = 0.5  # and then for crashes, before detection starts
GPU_SHARE = 0.9  # of the whole progress: the rest prepares pictures and playback
NO_DETECTOR = "the search models could not be loaded, so nothing was searched; try again later"
EXPIRED = "this session is unknown or has expired; please upload again"
_NON_COMMERCIAL_MARKERS = ("nc", "non-commercial", "academic")
_SECONDS_PER_MINUTE = 60.0


class EngineError(ValueError):
    """A request the engine refuses; the message is safe to show the user."""


class LimitError(EngineError):
    """A configured limit was reached."""


@dataclass
class Session:
    """One upload and everything computed from it. The fields from `playable` on are set by
    `Engine.analyse`, `report` last."""

    id: str
    kind: Literal["image", "video"]
    media: Path  # the stored upload
    playable: Path | None = None  # the upload or a copy of it that a browser can show
    ingest: VideoIngest | None = None
    # what the models found; kept so that a failure in the steps after it costs no GPU time again
    analysed: tuple[SafetyReport, list[TraceEvent]] | None = None
    thumbs: dict[int, Image] = field(default_factory=dict)  # event id -> the moment it points at
    trace: list[TraceEvent] = field(default_factory=list)  # of the analysis
    seconds: float = 0.0  # wall time of the analysis
    report: SafetyReport | None = None
    index: VideoIndex | None = None  # built by the first question that needs it
    conversation: ConversationState = field(default_factory=ConversationState)

    @property
    def queries_asked(self) -> int:
        return len(self.conversation.turns)


@dataclass(frozen=True)
class Answer:
    text: str
    result: ResultSet | None  # None: the answer asks the visitor what they mean
    trace: list[TraceEvent]


class LazyRoles(Mapping[str, Any]):
    """Models of the profile roles with one prefix (for example `restorer_`), keyed by short name
    and loaded through the `ModelManager` on first use. Membership never loads a model."""

    def __init__(
        self, manager: Callable[[], ModelManager], roles: Mapping[str, tuple[str, str]]
    ) -> None:
        self._manager = manager
        self._roles = dict(roles)  # key -> (role, registry entry name)

    def __getitem__(self, key: str) -> Any:
        role, name = self._roles[key]
        try:
            return self._manager().get(role, name)
        except Exception:
            logger.exception("loading %s failed", name)
            raise KeyError(key) from None

    def __iter__(self) -> Iterator[str]:
        return iter(self._roles)

    def __len__(self) -> int:
        return len(self._roles)

    def __contains__(self, key: object) -> bool:
        return key in self._roles


class _OnUse:
    """A model fetched from the manager for every call, so evicting it really frees its memory."""

    def __init__(self, get: Callable[[], Any]) -> None:
        self._get = get

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get(), name)


def default_device() -> str:
    return "cuda" if gpu_available() else "cpu"


def free_gpu(model: object) -> None:
    del model
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass


Answered = tuple[ResultSet | None, str, ConversationState, VideoIndex | None, list[TraceEvent]]


def _analyse_seconds(engine: "Engine", path: Path, clip_seconds: float) -> int:
    t = engine.settings.thresholds.serve.gpu_seconds
    return round(t.analyse + t.analyse_per_second * clip_seconds)


def _ask_seconds(engine: "Engine", *args: object) -> int:
    return engine.settings.thresholds.serve.gpu_seconds.ask


def _event_thumbs(ingest: VideoIngest, report: SafetyReport) -> dict[int, Image]:
    """Event id -> the road users involved, at the sampled frame nearest to the event's peak. The
    whole frame for a crash only the vision model saw: it names no road user."""
    by_id = {t.id: t for t in report.tracks}
    profile = ingest.settings.profile
    size = profile.max_long_side_px
    seen = {e.t_peak: e.id for e in report.events if not e.track_ids}
    thumbs = {
        seen[frame.time]: frame.image  # the same frames as the crash question, so times are equal
        for frame in (iter_sampled_frames(ingest.path, PER_SECOND, size) if seen else ())
        if frame.time in seen
    }
    wanted: dict[int, list[tuple[int, Box]]] = {}  # frame index -> (event id, box)
    for event in report.events:
        involved = [by_id[i] for i in event.track_ids if i in by_id]
        times = {i: t for track in involved for i, t in track.timestamps.items()}
        if times:
            index = min(times, key=lambda i: abs(times[i] - event.t_peak))
            box = union_box([t.frames[index] for t in involved if index in t.frames])
            wanted.setdefault(index, []).append((event.id, box))
    return thumbs | {
        event_id: crop_box(frame.image, scale(box, frame.scale_factor), THUMB_MARGIN).copy()
        for frame in iter_sampled_frames(ingest.path, profile.sample_fps, size, only=wanted)
        for event_id, box in wanted[frame.index]
    }


# id() -> engine. A forked ZeroGPU worker finds its copy of the engine, with the loaded models,
# under the same id.
_LIVE: "weakref.WeakValueDictionary[int, Engine]" = weakref.WeakValueDictionary()


def _live_engine(key: int) -> "Engine":
    return _LIVE[key]


class Engine:
    def __init__(
        self,
        settings: Settings,
        registry: Mapping[str, RegistryEntry],
        *,
        loader: Loader | None = None,
        store: SessionStore | None = None,
        feedback_root: Path | None = None,
    ) -> None:
        self.settings = settings
        self.registry = dict(registry)
        self._loader: Loader = loader or (lambda entry: load_adapter(entry, default_device()))
        serve = settings.thresholds.serve
        self.store = store or SessionStore(
            Path(os.environ.get(SESSIONS_ENV_VAR) or Path(tempfile.gettempdir()) / "discern"),
            serve.ttl_seconds,
        )
        self.feedback = FeedbackStore(
            feedback_root or Path(os.environ.get(FEEDBACK_ENV_VAR, "data/feedback"))
        )
        self._manager: ModelManager | None = None
        self._sessions: dict[str, Session] = {}
        self._gpu_ms: dict[str, list[float]] = {}
        _LIVE[id(self)] = self

    def __reduce__(self) -> tuple[Callable[[int], "Engine"], tuple[int]]:
        """ZeroGPU pickles the arguments of a wrapped call, `self` included: send a reference."""
        return _live_engine, (id(self),)

    # ---- models ------------------------------------------------------------------------------

    @property
    def manager(self) -> ModelManager:
        if self._manager is None:
            profile = self.settings.profile
            self._manager = ModelManager(
                self.registry, profile.models, profile.vram_budget_gb, self._loader, free_gpu
            )
        return self._manager

    def _get_manager(self) -> ModelManager:
        return self.manager

    def warm_up(self) -> list[str]:
        """Load every model of the profile now (on ZeroGPU this is the CPU-side startup load).
        Returns the names that failed to load; they are logged, not raised."""
        failed: list[str] = []
        for role, name in self.settings.profile.models.items():
            try:
                self.manager.get(role, name)
            except Exception:
                logger.exception("warm-up could not load %s", name)
                failed.append(name)
        return failed

    @property
    def restorers(self) -> LazyRoles:
        models = self.settings.profile.models
        prefix = "restorer_"
        return LazyRoles(
            self._get_manager,
            {r.removeprefix(prefix): (r, n) for r, n in models.items() if r.startswith(prefix)},
        )

    @property
    def detectors(self) -> LazyRoles:
        """Open-vocabulary detectors keyed by registry entry name. `detector_road` knows only the
        COCO classes and belongs to the safety analysis."""
        models = self.settings.profile.models
        return LazyRoles(
            self._get_manager,
            {
                n: (r, n)
                for r, n in models.items()
                if r.startswith("detector_") and r != "detector_road"
            },
        )

    @property
    def _gpu_is_small(self) -> bool:
        """The profile's models do not fit together. The VLM next to detectors then fills the card
        and slows everything about ten times, so the two never stay loaded at the same time."""
        profile = self.settings.profile
        needed = sum(self.registry[n].vram_gb for n in profile.models.values())
        return needed > profile.vram_budget_gb

    def _load_vlm(self) -> Any:
        name = self.settings.profile.models["agent_vlm"]
        if self._gpu_is_small and name not in self.manager.loaded_names:
            for other in self.manager.loaded_names:
                self.manager.evict(other)
        return self.manager.get("agent_vlm")

    def _release_vlm(self) -> None:
        if self._gpu_is_small:
            self.manager.evict(self.settings.profile.models["agent_vlm"])

    def _vlm(self) -> Any:
        return _OnUse(self._load_vlm)

    def _embedder(self) -> Any:
        return _OnUse(lambda: self.manager.get("embedder"))

    def _road_detector(self) -> Any:
        return _OnUse(lambda: self.manager.get("detector_road"))

    def _helmet_classifier(self) -> Any:
        """None when its weight is missing: the analysis then says helmets were not checked."""
        try:
            self.manager.get("helmet_classifier")
        except Exception as err:
            logger.warning("the helmet model is not available: %s", err)
            return None
        return _OnUse(lambda: self.manager.get("helmet_classifier"))

    # ---- measurement -------------------------------------------------------------------------

    def record_gpu_ms(self, name: str, ms: float) -> None:
        self._gpu_ms.setdefault(name, []).append(ms)

    def _gpu_total_ms(self) -> float:
        return sum(sum(v) for v in self._gpu_ms.values())

    def measured_gpu_seconds(self) -> float | None:
        """Total wall seconds of GPU-decorated calls so far; None until something was measured."""
        return self._gpu_total_ms() / 1000.0 if self._gpu_ms else None

    def _gpu_event(self, kind: str, before_ms: float) -> list[TraceEvent]:
        spent = self._gpu_total_ms() - before_ms
        if spent <= 0:
            return []
        return [
            TraceEvent(
                node="gpu_calls",
                started_at=datetime.now(UTC),
                duration_ms=spent,
                gpu_ms=spent,
                input_summary=kind,
                decision="wall time of GPU-decorated calls, including any ZeroGPU queue wait",
            )
        ]

    # ---- uploads and sessions ----------------------------------------------------------------

    def register_upload(self, path: str | Path) -> Session:
        """Validate type and size, then copy into a new session directory. A rejected upload
        leaves no session behind."""
        source = Path(path)
        max_mb = self.settings.thresholds.serve.max_upload_mb
        validate_upload(source.name, source.stat().st_size, max_mb)
        session_id = self.store.create()
        try:
            stored = self.store.save_upload(session_id, source.name, source.read_bytes(), max_mb)
        except Exception:
            self.store.delete(session_id)
            raise
        session = Session(session_id, "image" if is_image(stored) else "video", stored)
        self._sessions[session_id] = session
        return session

    def session(self, session_id: str) -> Session:
        """The session, marked as just used. An unknown, malformed or expired id is refused."""
        try:
            self.store.touch(session_id)
            return self._sessions[session_id]
        except KeyError:
            raise EngineError(EXPIRED) from None

    def cleanup(self) -> list[str]:
        """Delete expired sessions (files and in-memory state); returns the deleted ids."""
        deleted = self.store.cleanup_expired()
        for session_id in deleted:
            self._sessions.pop(session_id, None)
        return deleted

    def delete_session(self, session_id: str) -> None:
        """Delete one session now (files and in-memory state). An unknown id raises `KeyError`."""
        self.store.delete(session_id)
        self._sessions.pop(session_id, None)

    # ---- analysis ----------------------------------------------------------------------------

    def _analyse(
        self, path: Path, report: ProgressCallback
    ) -> tuple[VideoIngest, SafetyReport, list[TraceEvent]]:
        trace = TraceCollector()
        report(0.0, "looking at the scene")
        ingest = ingest_video(path, self._vlm(), trace, self.restorers, settings=self.settings)
        crashes = watch_for_crashes(
            ingest,
            self._vlm(),
            trace,
            lambda done: report(PLAN_SHARE + CRASH_SHARE * done, "looking for crashes"),
        )
        self._release_vlm()
        looked = PLAN_SHARE + CRASH_SHARE
        report(looked, "loading the detectors")
        result = analyse(
            ingest,
            self._road_detector(),
            self._helmet_classifier(),
            self._embedder(),
            trace,
            lambda fraction, message: report(looked + (1 - looked) * fraction, message),
            crashes,
            self._vlm(),
        )
        return ingest, result, trace.events

    @gpu(duration=_analyse_seconds)
    def _analyse_gpu(self, path: Path, clip_seconds: float) -> Iterator[Any]:
        """Progress items, then `Done`. A `VideoError` is yielded, not raised, because ZeroGPU
        would hide its message."""
        try:
            yield from streamed(lambda report: self._analyse(path, report))
        except VideoError as err:
            yield err

    def analyse(self, session_id: str, progress: ProgressCallback | None = None) -> Session:
        """Analyse the upload of a session once and keep the report with the session."""
        report = progress or (lambda fraction, message: None)
        session = self.session(session_id)
        if session.report is not None:
            return session
        # an earlier try that failed after the analysis took time too
        started, before = time.perf_counter() - session.seconds, self._gpu_total_ms()
        report(0.0, "checking the upload")
        info = probe(session.media)
        max_pixels = self.settings.thresholds.serve.max_pixels
        if session.kind == "image" and info.width * info.height > max_pixels:
            raise LimitError(
                f"this image is {info.width}x{info.height}; at most {max_pixels} pixels are allowed"
            )
        validate(info, self.settings.profile)
        if session.analysed is None:
            for item in self._analyse_gpu(session.media, info.duration):
                self.session(session_id)  # a long analysis must not outlive its own session
                if isinstance(item, VideoError):
                    raise item
                if isinstance(item, Done):
                    session.ingest, found, events = item.value
                else:
                    report(GPU_SHARE * item[0], item[1])
            session.analysed = found, events + self._gpu_event("analyse", before)
            session.seconds = time.perf_counter() - started
        report(GPU_SHARE, "preparing the report")
        assert session.ingest is not None and session.analysed is not None
        result, session.trace = session.analysed
        session.thumbs = _event_thumbs(session.ingest, result)
        session.playable = self._playable(session)
        session.seconds = time.perf_counter() - started
        session.report = result
        return self.session(session_id)

    def _playable(self, session: Session) -> Path:
        media = session.media
        copy = media.with_name(f"playable-{secrets.token_hex(8)}")
        if session.kind == "image":
            if media.suffix in (".jpg", ".jpeg"):
                return media
            copy = copy.with_suffix(".jpg")
            (frame,) = iter_sampled_frames(media, 1.0, NATIVE_SIZE)
            PILImage.fromarray(frame.image).save(copy, quality=JPEG_QUALITY)
            return copy
        if plays_in_browser(media):
            return media
        copy = copy.with_suffix(".mp4")
        transcode(media, copy, self.settings.profile.max_long_side_px)
        return copy

    # ---- questions ---------------------------------------------------------------------------

    def _frame_detector(self, targets: Sequence[str]) -> Callable[[Shot, Image], list[Detection]]:
        """Fused proposals from the fast-class detectors of the profile (no VLM per frame)."""
        fast = [n for n in self.detectors if self.registry[n].speed_class == "fast"]
        floor = max(self.settings.thresholds.video.detection_threshold, SCORE_FLOOR)

        def detect(shot: Shot, image: Image) -> list[Detection]:
            pooled: list[Detection] = []
            usable = 0
            for name in fast:
                try:
                    detector = self.detectors[name]
                except KeyError:
                    continue
                usable += 1
                pooled += [d for d in detector.detect(image, targets) if d.score >= floor]
            if not usable:  # an empty result would be read as "there are none"
                raise EngineError(NO_DETECTOR)
            groups = group_detections(image, pooled, self.settings.thresholds.grouping)
            return [g.anchor for g in groups]

        return detect

    @gpu(duration=_ask_seconds)
    def _ask_gpu(self, session: Session, question: str) -> Answered | EngineError:
        try:
            return self._answer(session, question)
        except EngineError as err:  # raised in the Space's GPU worker it would lose its text
            return err

    def _answer(self, session: Session, question: str) -> Answered:
        trace = TraceCollector()
        vlm, embedder = self._vlm(), self._embedder()
        assert session.ingest is not None
        profile = self.settings.profile
        slower = profile.model_copy(update={"sample_fps": profile.question_fps})
        settings = self.settings.model_copy(update={"profile": slower})
        ingest = dataclasses.replace(session.ingest, settings=settings)

        def index() -> VideoIndex:
            if session.index is None:
                session.index = build_index(ingest, embedder, vlm, trace)
            return session.index

        def detect(targets: Sequence[str], segments: Sequence[Segment] | None) -> list[Track]:
            windows = None if segments is None else [(s.t_start, s.t_end) for s in segments]
            self._release_vlm()
            return track_video(
                ingest, self._frame_detector(targets), embedder, vlm, trace, targets, windows
            )

        services = Services(
            index=index,
            embedder=embedder,
            vlm=vlm,
            trace=trace,
            settings=self.settings,
            frame_size=(ingest.info.width, ingest.info.height),
            detect=detect,
            report=session.report,
        )
        state = session.conversation
        result, text = answer_question(state, question, services)
        return result, text, state, session.index, trace.events

    def ask(self, session_id: str, question: str) -> Answer:
        """Answer one question (follow-ups share the session's conversation state)."""
        question = question.strip()
        if not question:
            raise EngineError("type a question first")
        session = self.session(session_id)
        if session.report is None:
            raise EngineError("analyse this upload before asking about it")
        limit = self.settings.thresholds.serve.max_queries_per_session
        if session.queries_asked >= limit:
            raise LimitError(f"this session allows {limit} questions; upload the file again")
        before = self._gpu_total_ms()
        # a visitor of the Space has few GPU runs a day, so none is spent on reading the report
        answer = self._answer if needs_no_model(question) else self._ask_gpu
        answered = answer(session, question)
        if isinstance(answered, EngineError):
            raise answered
        result, text, session.conversation, session.index, events = answered
        return Answer(text, result, events + self._gpu_event("ask", before))

    # ---- feedback, notes ---------------------------------------------------------------------

    def submit_feedback(
        self, session_id: str, event_id: int | None, verdict: str, note: str, retain_media: bool
    ) -> StoredFeedback:
        """Store feedback on one event, or on the whole report without an event id. The session's
        media is kept only when `retain_media` is set."""
        session = self.session(session_id)
        events = {e.id: e for e in session.report.events} if session.report else {}
        if event_id is not None and event_id not in events:
            raise EngineError("the report has no such event")
        try:
            feedback = Feedback.model_validate(
                {
                    "verdict": verdict,
                    "event": None if event_id is None else events[event_id],
                    "note": note.strip(),
                    "retain_media": retain_media,
                    "session_ref": hashlib.sha256(session_id.encode()).hexdigest()[:16],
                }
            )
        except ValidationError:
            raise EngineError(
                "the verdict must be correct, wrong or missing, the note at most 2000 characters"
            ) from None
        return self.feedback.add(feedback, session.media if retain_media else None)

    def non_commercial_models(self) -> list[RegistryEntry]:
        """Registry entries of the active profile whose license restricts commercial use."""
        used = set(self.settings.profile.models.values())
        return [
            e
            for e in self.registry.values()
            if e.name in used and any(m in e.license.lower() for m in _NON_COMMERCIAL_MARKERS)
        ]

    def notes_markdown(self) -> str:
        """Limits, retention and license notes for the fallback page."""
        p, s = self.settings.profile, self.settings.thresholds.serve
        restricted = ", ".join(f"{e.name} ({e.license})" for e in self.non_commercial_models())
        return (
            f"Clips up to {p.max_video_seconds} s and {s.max_upload_mb:g} MB, "
            f"{s.max_queries_per_session} questions per upload. Uploads are deleted "
            f"{s.ttl_seconds / _SECONDS_PER_MINUTE:g} minutes after they were last used.\n\n"
            f"Models licensed for non-commercial use only: {restricted or 'none'}."
        )


def build_engine(profile_name: str | None = None) -> Engine:
    """Engine for the active profile (`DISCERN_PROFILE` when no name is given)."""
    return Engine(load_settings(profile_name), load_registry())
