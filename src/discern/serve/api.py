"""The JSON API behind the React frontend (contract: frontend/API.md). No gradio import.

`DiscernApi` has one method per endpoint. Each returns a JSON-serialisable dict and never raises:
any failure becomes `{"ok": false, "error": "<message>"}`. Messages of the engine's own refusals
(`EngineError`, `UploadRejected`, `VideoError`) and of ZeroGPU (for example a used-up quota) are
shown with any file path replaced; every other exception is logged server-side and replaced by a
generic message.

How media reaches the browser. Every image or video a response mentions is a file inside the
session directory (`SessionStore`), under an unguessable name (`<prefix>-<16 hex>.<ext>`, inside a
directory named by the 43-character session token). The `*_url` fields are root-relative Gradio
file URLs, `/gradio_api/file=<absolute posix path>`. The browser resolves them against the Gradio
root (`client.config.root`, for example the Space URL). Gradio serves such a path only if it lies
under a directory passed to `launch(allowed_paths=[...])`; `gradio_app.launch_kwargs` passes the
session root and nothing else, so no other part of the disk is exposed. Files vanish with the
session (TTL sweep or `discern_cleanup`). `file_url` is the single place that builds a URL; the
`url_for` constructor argument replaces it.
"""

import logging
import math
import re
import secrets
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
from PIL import Image as PILImage

from discern.query.answer import EVENT_NAMES, format_time
from discern.road.schemas import Rider
from discern.serve.engine import JPEG_QUALITY, Answer, Engine, EngineError, Session
from discern.serve.gpu import Done, streamed
from discern.serve.session import UploadRejected
from discern.trace import TraceEvent
from discern.video.pipeline import profile_from_plan
from discern.video.types import Track, VideoError

logger = logging.getLogger(__name__)

FILE_ROUTE = "/gradio_api/file="
GENERIC_ERROR = "Something went wrong while processing this request. Please try again."
_SAFE_ERRORS = (EngineError, UploadRejected, VideoError)
_PATH_PATTERN = re.compile(r"(?:[A-Za-z]:)?[\\/][^\s'\"]+[\\/][^\s'\"]*")
_ZEROGPU_CRASH = "ZeroGPU worker error"  # title of an error whose message says nothing useful
_MIN_PROGRESS_STEP = 0.01
_TIME_DECIMALS, _BOX_DECIMALS = 3, 1

Json = dict[str, Any]
UrlFor = Callable[[Path], str]


def file_url(path: Path) -> str:
    """Root-relative Gradio file URL of an absolute path (percent-encoded)."""
    return FILE_ROUTE + quote(path.resolve().as_posix(), safe="/:")


def _fail(message: str) -> Json:
    return {"ok": False, "error": message}


def _event(e: TraceEvent) -> Json:
    return {
        "node": e.node,
        "started_at": e.started_at.isoformat(),
        "duration_ms": e.duration_ms,
        "gpu_ms": e.gpu_ms,
        "prompt_version": e.prompt_version,
        "input_summary": e.input_summary,
        "decision": e.decision,
        "rationale": e.rationale,
        "fallback_used": e.fallback_used,
    }


def _events(events: Sequence[TraceEvent]) -> list[Json]:
    return [_event(e) for e in events]


def _seconds(value: float) -> float:
    return round(float(value), _TIME_DECIMALS)


def summary_markdown(report: Json) -> str:
    """The report as plain text for the fallback page."""
    counts = ", ".join(f"{n} {name.replace('_', '-')}" for name, n in report["counts"].items())
    lines = [f"**Road users seen:** {counts or 'none'}", "", "**Worth a look**", ""]
    lines += [
        f"- {format_time(e['t_peak'])}, {EVENT_NAMES[e['kind']][0]} ({e['certainty']}): "
        f"{e['reason']}"
        for e in report["events"]
    ] or ["- Nothing was flagged by the checks that ran."]
    skipped = [c for c in report["checks"] if not c["ran"]]
    if skipped:
        lines += ["", "**Not checked**", ""]
        lines += [f"- {EVENT_NAMES[c['kind']][1].capitalize()}: {c['reason']}" for c in skipped]
    return "\n".join(lines)


class DiscernApi:
    def __init__(self, engine: Engine, url_for: UrlFor = file_url) -> None:
        self.engine = engine
        self._url_for = url_for

    # ---- error handling ----------------------------------------------------------------------

    def _message(self, err: Exception) -> str:
        from_gradio = type(err).__module__.partition(".")[0] in ("gradio", "spaces")
        if isinstance(err, _SAFE_ERRORS) or (
            from_gradio and getattr(err, "title", "") != _ZEROGPU_CRASH
        ):
            root = self.engine.store.root
            text = re.sub(r"<[^>]+>", "", str(getattr(err, "message", err)))
            text = text.replace(str(root.parent), "<path>").replace(str(root), "<path>")
            return _PATH_PATTERN.sub("<path>", text)
        logger.error("request failed", exc_info=err)
        return GENERIC_ERROR

    def _safe(self, call: Callable[[], Json]) -> Json:
        try:
            return call()
        except Exception as err:
            if isinstance(err, _SAFE_ERRORS):
                logger.info("request refused: %s", err)
            return _fail(self._message(err))

    # ---- media -------------------------------------------------------------------------------

    def _write_image(self, session_id: str, prefix: str, image: np.ndarray) -> str:
        directory = self.engine.store.path(session_id)
        path = directory / f"{prefix}-{secrets.token_hex(8)}.jpg"
        PILImage.fromarray(image).convert("RGB").save(path, quality=JPEG_QUALITY)
        return self._url_for(path)

    def _optional_image(self, session_id: str, prefix: str, image: np.ndarray | None) -> str | None:
        return None if image is None else self._write_image(session_id, prefix, image)

    # ---- endpoints ---------------------------------------------------------------------------

    def info(self) -> Json:
        def run() -> Json:
            e = self.engine
            profile, serve = e.settings.profile, e.settings.thresholds.serve
            return {
                "ok": True,
                "profile": profile.name,
                "limits": {
                    "max_upload_mb": serve.max_upload_mb,
                    "max_video_seconds": profile.max_video_seconds,
                    "max_queries": serve.max_queries_per_session,
                    "ttl_seconds": serve.ttl_seconds,
                    "max_pixels": serve.max_pixels,
                },
                "models": [
                    {"role": role, "name": name, "license": e.registry[name].license}
                    for role, name in profile.models.items()
                ],
                "measured_gpu_seconds": e.measured_gpu_seconds(),
            }

        return self._safe(run)

    def upload(self, file: str | None) -> Json:
        def run() -> Json:
            if not file:
                raise EngineError("choose an image or a video first")
            source = Path(file)
            session = self.engine.register_upload(source)
            return {
                "ok": True,
                "session_id": session.id,
                "kind": session.kind,
                "name": source.name,
                "size_bytes": session.media.stat().st_size,
            }

        return self._safe(run)

    def analyse(self, session_id: str) -> Iterator[Json]:
        """Progress dicts with increasing `progress`, then the report. An error arrives as one
        `ok: false` dict."""
        last = -1.0
        try:
            for item in streamed(lambda report: self.engine.analyse(session_id, report)):
                if isinstance(item, Done):
                    yield self._report(item.value)
                elif item[0] >= last + _MIN_PROGRESS_STEP:
                    last = item[0]
                    yield {
                        "ok": True,
                        "stage": "progress",
                        "progress": round(last, 3),
                        "message": item[1],
                    }
        except Exception as err:
            yield _fail(self._message(err))

    def _report(self, session: Session) -> Json:
        report, ingest = session.report, session.ingest
        assert report is not None and ingest is not None and session.playable is not None
        shots = []
        for shot in report.shots:
            plan = report.plans[shot.id]
            before, after = ingest.previews.get(shot.id, (None, None))
            profile = profile_from_plan(plan).model_dump(mode="json")
            shots.append(
                {
                    "id": shot.id,
                    "t_start": _seconds(shot.t_start),
                    "t_end": _seconds(shot.t_end),
                    "scene_label": profile["scene_label"],
                    "illumination": profile["illumination"],
                    "visibility": profile["visibility"],
                    "restorer": plan.restorer,
                    "used_restored": plan.use_restored,
                    "before_url": self._optional_image(session.id, "before", before),
                    "after_url": self._optional_image(session.id, "after", after),
                }
            )
        media_url = self._url_for(session.playable)
        riders = {r.vehicle_track: r for r in report.riders}
        return {
            "ok": True,
            "stage": "done",
            "kind": session.kind,
            "media_url": media_url,
            "poster_url": next((s["before_url"] for s in shots if s["before_url"]), None),
            "duration": _seconds(report.duration),
            "fps": _seconds(report.fps),
            "width": report.width,
            "height": report.height,
            "analysed_fps": _seconds(report.analysed_fps),
            "camera": {
                "kind": report.camera.kind,
                "median_shift": round(float(report.camera.median_shift), 5),
            },
            "counts": report.counts,
            "checks": [c.model_dump() for c in report.checks],
            "events": [
                {
                    "id": e.id,
                    "kind": e.kind,
                    "certainty": e.certainty,
                    "t_start": _seconds(e.t_start),
                    "t_end": _seconds(e.t_end),
                    "t_peak": _seconds(e.t_peak),
                    "track_ids": e.track_ids,
                    "measurements": {
                        k: _seconds(v) for k, v in e.measurements.items() if math.isfinite(v)
                    },
                    "reason": e.reason,
                    "thumb_url": self._optional_image(
                        session.id, "event", session.thumbs.get(e.id)
                    ),
                }
                for e in report.events
            ],
            "tracks": [self._track(session.id, t, riders.get(t.id)) for t in report.tracks],
            "shots": shots,
            "seconds": round(session.seconds, 1),
            "trace": _events(session.trace),
        }

    def _track(self, session_id: str, track: Track, rider: Rider | None = None) -> Json:
        frames = sorted(track.frames)
        judged = rider is not None and rider.bare_heads + rider.helmeted_heads > 0
        return {
            "id": track.id,
            "label": track.label,
            "t_start": _seconds(track.t_start),
            "t_end": _seconds(track.t_end),
            "mean_score": round(float(track.mean_score), 3),
            "times": [_seconds(track.timestamps[i]) for i in frames],
            "boxes": [[round(float(v), _BOX_DECIMALS) for v in track.frames[i]] for i in frames],
            "crop_url": self._write_image(session_id, "crop", track.best_crops[0].image)
            if track.best_crops
            else None,
            "riders": rider.riders if rider else None,
            "bare_heads": rider.bare_heads if rider and judged else None,
        }

    def ask(self, session_id: str, question: str) -> Json:
        def run() -> Json:
            answer: Answer = self.engine.ask(session_id, question or "")
            report, result = self.engine.session(session_id).report, answer.result
            known = {t.id for t in report.tracks} if report else set()
            tracks = result.tracks if result else []
            return {
                "ok": True,
                "answer": answer.text,
                "grounded": result is not None and result.facts.grounded,
                "clarification": result is None,
                "result_set_id": result.id if result else None,
                "track_ids": [t.id for t in tracks if t.id in known],
                "event_ids": [e.id for e in result.facts.events] if result else [],
                "extra_tracks": [self._track(session_id, t) for t in tracks if t.id not in known],
                "trace": _events(answer.trace),
            }

        return self._safe(run)

    def feedback(
        self,
        session_id: str,
        event_id: int | None,
        verdict: str,
        note: str,
        retain_media: bool,
    ) -> Json:
        def run() -> Json:
            self.engine.submit_feedback(
                session_id,
                None if event_id is None else int(event_id),
                verdict,
                note or "",
                retain_media is True,
            )
            return {"ok": True}

        return self._safe(run)

    def cleanup(self, session_id: str) -> Json:
        def run() -> Json:
            try:
                self.engine.delete_session(session_id)
            except KeyError:
                pass  # already gone: the visitor's goal is met
            return {"ok": True}

        return self._safe(run)
