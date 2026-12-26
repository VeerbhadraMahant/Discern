# ruff: noqa: F811  (fixtures imported from another test module)
import json
import math
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest

from discern.models.fakes import FakeVLM
from discern.road.analyse import NEEDS_VIDEO, NO_HELMET_MODEL
from discern.serve.api import FILE_ROUTE, GENERIC_ERROR, DiscernApi, summary_markdown
from discern.serve.engine import Engine, EngineError
from tests.synth_video import settings_for, write_clip
from tests.test_road_analyse import KINDS, SIZE, scene
from tests.test_serve_engine import (
    SETTINGS,
    Clock,
    SceneVLM,
    clip,  # noqa: F401  (fixture)
    image_path,  # noqa: F401  (fixture)
    make_engine,
    no_gpu,  # noqa: F401  (autouse fixture)
    with_serve,
)
from tests.test_video_pipeline import profile_json

TRACE_KEYS = {
    "node", "started_at", "duration_ms", "gpu_ms", "prompt_version", "input_summary", "decision",
    "rationale", "fallback_used",
}
REPORT_KEYS = {
    "ok", "stage", "kind", "media_url", "poster_url", "duration", "fps", "width", "height",
    "analysed_fps", "camera", "counts", "checks", "events", "tracks", "shots", "seconds", "trace",
}
TRACK_KEYS = {
    "id", "label", "t_start", "t_end", "mean_score", "times", "boxes", "crop_url", "riders",
    "bare_heads",
}
EVENT_KEYS = {
    "id", "kind", "certainty", "t_start", "t_end", "t_peak", "track_ids", "measurements",
    "reason", "thumb_url",
}
SHOT_KEYS = {
    "id", "t_start", "t_end", "scene_label", "illumination", "visibility", "restorer",
    "used_restored", "before_url", "after_url",
}
ASK_KEYS = {
    "ok", "answer", "grounded", "clarification", "result_set_id", "track_ids", "event_ids",
    "extra_tracks", "trace",
}


def served_path(url: str, engine: Engine) -> Path:
    """The file a `*_url` points at, which must lie inside the session root."""
    assert url.startswith(FILE_ROUTE)
    path = Path(unquote(url.removeprefix(FILE_ROUTE)))
    assert path.resolve().is_relative_to(engine.store.root.resolve())
    assert path.is_file()
    return path


def assert_failure(out: dict[str, Any], tmp_path: Path) -> str:
    assert out["ok"] is False and set(out) == {"ok", "error"}
    text = json.dumps(out)
    assert str(tmp_path) not in text and "Traceback" not in text and ".py" not in text
    return str(out["error"])


def make_api(tmp_path: Path, *replies: str, **options: Any) -> DiscernApi:
    vlm = SceneVLM([profile_json("normal"), *replies])
    return DiscernApi(make_engine(tmp_path, vlm, settings_for(sample_fps=10.0), **options))


def analysed(api: DiscernApi, source: Path) -> dict[str, Any]:
    """The report, with its session id added."""
    sid = api.upload(str(source))["session_id"]
    return {**list(api.analyse(sid))[-1], "sid": sid}


def test_info_reports_real_values_and_null_when_unmeasured(tmp_path: Path) -> None:
    engine = make_engine(tmp_path, FakeVLM([]))
    out = DiscernApi(engine).info()
    serve = SETTINGS.thresholds.serve
    assert out["ok"] is True and out["profile"] == SETTINGS.profile.name
    assert out["limits"] == {
        "max_upload_mb": serve.max_upload_mb,
        "max_video_seconds": SETTINGS.profile.max_video_seconds,
        "max_queries": serve.max_queries_per_session,
        "ttl_seconds": serve.ttl_seconds,
        "max_pixels": serve.max_pixels,
    }
    assert out["measured_gpu_seconds"] is None
    licenses = {m["name"]: m["license"] for m in out["models"]}
    assert licenses["zero-dce-pp"] == "CC-BY-NC-4.0"
    assert {m["role"] for m in out["models"]} == set(SETTINGS.profile.models)
    json.dumps(out)


# ---- upload -----------------------------------------------------------------------------------


def test_upload_returns_a_session_and_kind(tmp_path: Path, image_path: Path, clip: Path) -> None:
    api = make_api(tmp_path)
    out = api.upload(str(image_path))
    assert out["ok"] and out["kind"] == "image" and out["name"] == "photo.png"
    assert out["size_bytes"] == image_path.stat().st_size and len(out["session_id"]) >= 32
    assert api.upload(str(clip))["kind"] == "video"


def test_upload_refuses_a_wrong_type_a_large_file_and_no_file(
    tmp_path: Path, image_path: Path
) -> None:
    script = tmp_path / "run.exe"
    script.write_bytes(b"x")
    api = DiscernApi(make_engine(tmp_path, FakeVLM([]), settings=with_serve(max_upload_mb=1e-5)))
    assert "not allowed" in assert_failure(api.upload(str(script)), tmp_path)
    assert "exceeds" in assert_failure(api.upload(str(image_path)), tmp_path)
    assert "choose" in assert_failure(api.upload(None), tmp_path)
    assert list(api.engine.store.root.iterdir()) == []


# ---- analyse ----------------------------------------------------------------------------------


def test_analyse_yields_rising_progress_then_the_contract_report(
    tmp_path: Path, clip: Path
) -> None:
    api = make_api(tmp_path)
    sid = api.upload(str(clip))["session_id"]
    *updates, report = list(api.analyse(sid))
    assert len(updates) > 10
    assert all(set(u) == {"ok", "stage", "progress", "message"} for u in updates)
    progress = [u["progress"] for u in updates]
    assert progress == sorted(progress) and 0 <= progress[0] and progress[-1] <= 1

    json.dumps(report, allow_nan=False)
    assert set(report) == REPORT_KEYS and report["ok"] and report["stage"] == "done"
    assert (report["kind"], report["width"], report["height"]) == ("video", *SIZE)
    assert report["counts"] == {"motorcycle": 1}
    assert set(report["camera"]) == {"kind", "median_shift"}
    assert [c["kind"] for c in report["checks"]] == KINDS
    assert all(set(c) == {"kind", "ran", "reason"} for c in report["checks"])
    assert served_path(report["media_url"], api.engine).suffix == ".mp4"
    served_path(report["poster_url"], api.engine)

    (event,) = report["events"]
    assert set(event) == EVENT_KEYS and event["kind"] == "no_helmet"
    served_path(event["thumb_url"], api.engine)
    tracks = {t["label"]: t for t in report["tracks"]}
    for track in tracks.values():
        assert set(track) == TRACK_KEYS and len(track["times"]) == len(track["boxes"]) > 5
        assert track["times"] == sorted(track["times"])
        assert (track["times"][0], track["times"][-1]) == (track["t_start"], track["t_end"])
        served_path(track["crop_url"], api.engine)
    assert (tracks["motorcycle"]["riders"], tracks["motorcycle"]["bare_heads"]) == (1, 1)
    assert (tracks["person"]["riders"], tracks["person"]["bare_heads"]) == (None, None)
    (shot,) = report["shots"]
    assert set(shot) == SHOT_KEYS and shot["scene_label"] == "normal"
    assert shot["used_restored"] is False and shot["after_url"] is None
    served_path(shot["before_url"], api.engine)
    assert all(set(e) == TRACE_KEYS for e in report["trace"])


def test_an_image_gives_the_same_report_with_the_motion_checks_not_run(
    tmp_path: Path, image_path: Path
) -> None:
    api = make_api(tmp_path)
    report = analysed(api, image_path)
    json.dumps(report, allow_nan=False)
    assert report["kind"] == "image" and report["counts"] == {"motorcycle": 1}
    assert served_path(report["media_url"], api.engine).suffix == ".jpg"
    assert [c["kind"] for c in report["checks"]] == KINDS
    assert {c["reason"] for c in report["checks"] if not c["ran"]} == {NEEDS_VIDEO}
    assert all(len(t["boxes"]) == 1 and t["times"] == [0.0] for t in report["tracks"])


def test_heads_nobody_judged_are_null_not_zero(tmp_path: Path, clip: Path) -> None:
    report = analysed(make_api(tmp_path, helmet=False), clip)
    motorcycle = next(t for t in report["tracks"] if t["label"] == "motorcycle")
    assert (motorcycle["riders"], motorcycle["bare_heads"]) == (1, None)
    check = next(c for c in report["checks"] if c["kind"] == "no_helmet")
    assert (check["ran"], check["reason"]) == (False, NO_HELMET_MODEL)


def test_a_measurement_that_is_not_a_number_never_reaches_the_browser(
    tmp_path: Path, clip: Path
) -> None:
    api = make_api(tmp_path)
    sid = analysed(api, clip)["sid"]
    event = api.engine.session(sid).report.events[0]  # type: ignore[union-attr]
    event.measurements.update(gap=math.inf, speed=math.nan, riders=1.0)
    (shown,) = list(api.analyse(sid))[-1]["events"]
    assert shown["measurements"]["riders"] == 1.0
    assert not {"gap", "speed"} & set(shown["measurements"])


def test_a_codec_browsers_do_not_play_is_served_as_a_copy(tmp_path: Path) -> None:
    frames = [scene(20 + 5 * i) for i in range(12)]
    source = write_clip(tmp_path / "ride.mov", frames, fps=10, pix_fmt="yuv444p")
    api = make_api(tmp_path)
    media = served_path(analysed(api, source)["media_url"], api.engine)
    assert media.name.startswith("playable-") and media.suffix == ".mp4"


def test_a_corrupt_upload_ends_with_one_readable_error(tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    api = make_api(tmp_path)
    *updates, last = list(api.analyse(api.upload(str(broken))["session_id"]))
    assert "could not be read as a video" in assert_failure(last, tmp_path)
    assert all(u["stage"] == "progress" for u in updates)


def test_a_clip_over_the_length_limit_is_refused(tmp_path: Path, clip: Path) -> None:
    profile = SETTINGS.profile.model_copy(update={"max_video_seconds": 1})
    settings = SETTINGS.model_copy(update={"profile": profile})
    api = DiscernApi(make_engine(tmp_path, FakeVLM([]), settings=settings))
    last = list(api.analyse(api.upload(str(clip))["session_id"]))[-1]
    assert "at most 1 s" in assert_failure(last, tmp_path)


# ---- sessions and errors ----------------------------------------------------------------------


def test_unknown_malformed_and_expired_sessions_are_errors(
    tmp_path: Path, image_path: Path
) -> None:
    clock = Clock()
    api = make_api(tmp_path, clock=clock)
    expired = api.upload(str(image_path))["session_id"]
    clock.now += SETTINGS.thresholds.serve.ttl_seconds + 1
    api.engine.cleanup()
    for sid in (expired, "nope", "A" * 43, ""):
        for out in (
            list(api.analyse(sid))[-1],
            api.ask(sid, "q"),
            api.feedback(sid, None, "correct", "", False),
        ):
            assert "expired" in assert_failure(out, tmp_path)


def failing(api: DiscernApi, monkeypatch: pytest.MonkeyPatch, err: Exception) -> dict[str, Any]:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise err

    monkeypatch.setattr(api.engine, "analyse", fail)
    return list(api.analyse("any"))[-1]


def test_unexpected_errors_become_a_generic_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = RuntimeError(f"boom in {tmp_path}/secret/engine.py line 3")
    out = failing(make_api(tmp_path), monkeypatch, error)
    assert assert_failure(out, tmp_path) == GENERIC_ERROR


def test_paths_in_engine_messages_are_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = EngineError(f"cannot read {tmp_path}/sessions/x/upload.png or C:\\data\\x.png")
    message = assert_failure(failing(make_api(tmp_path), monkeypatch, error), tmp_path)
    assert message.startswith("cannot read <path>") and "x.png" not in message


def test_a_used_up_zerogpu_quota_is_explained_but_a_worker_crash_is_not_echoed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Error(Exception):  # stands in for gradio.Error, which CI does not install
        def __init__(self, title: str, message: str) -> None:
            self.title, self.message = title, message

    Error.__module__ = "gradio.exceptions"
    api = make_api(tmp_path)
    quota = Error("ZeroGPU quota exceeded", "You have exceeded your quota. <a href='x'>Log in</a>")
    out = failing(api, monkeypatch, quota)
    assert assert_failure(out, tmp_path) == "You have exceeded your quota. Log in"
    crash = Error("ZeroGPU worker error", "RuntimeError")
    assert assert_failure(failing(api, monkeypatch, crash), tmp_path) == GENERIC_ERROR


def test_cleanup_deletes_the_session_and_can_be_repeated(tmp_path: Path, clip: Path) -> None:
    api = make_api(tmp_path)
    report = analysed(api, clip)
    media = served_path(report["media_url"], api.engine)
    assert api.cleanup(report["sid"]) == {"ok": True} == api.cleanup(report["sid"])
    assert not media.exists()
    assert "expired" in assert_failure(api.ask(report["sid"], "q"), tmp_path)


# ---- ask --------------------------------------------------------------------------------------


def test_a_road_user_question_points_at_the_report(tmp_path: Path, clip: Path) -> None:
    api = make_api(
        tmp_path, '{"query_type": "count", "targets": ["scooter"]}', '{"answer": "I see 1."}'
    )
    report = analysed(api, clip)
    out = api.ask(report["sid"], "How many scooters?")
    json.dumps(out, allow_nan=False)
    assert set(out) == ASK_KEYS and out["answer"] == "I see 1."
    assert out["grounded"] and not out["clarification"] and out["result_set_id"] == "R1"
    motorcycle = next(t["id"] for t in report["tracks"] if t["label"] == "motorcycle")
    assert (out["track_ids"], out["event_ids"], out["extra_tracks"]) == ([motorcycle], [], [])


def test_a_safety_question_points_at_the_events(tmp_path: Path, clip: Path) -> None:
    api = make_api(tmp_path, '{"query_type": "safety", "checks": ["no_helmet"]}')
    report = analysed(api, clip)
    out = api.ask(report["sid"], "Did anyone ride without a helmet?")
    (event,) = report["events"]
    assert out["event_ids"] == [event["id"]] and event["reason"] in out["answer"]
    assert set(event["track_ids"]) == set(out["track_ids"]) and out["extra_tracks"] == []


def test_a_skipped_check_is_never_answered_with_no(tmp_path: Path, clip: Path) -> None:
    api = make_api(
        tmp_path, '{"query_type": "count", "targets": ["person without helmet"]}', helmet=False
    )
    out = api.ask(analysed(api, clip)["sid"], "Did anyone ride without a helmet?")
    assert NO_HELMET_MODEL in out["answer"] and "Not checked" in out["answer"]
    assert "No " not in out["answer"]


def test_other_objects_come_back_as_extra_tracks(tmp_path: Path, clip: Path) -> None:
    api = make_api(
        tmp_path,
        '{"query_type": "count", "targets": ["handcart"]}',
        '{"accept": true, "label": "handcart", "rationale": "a cart"}',
        '{"answer": "I counted 1 handcart."}',
    )
    report = analysed(api, clip)
    out = api.ask(report["sid"], "How many handcarts?")
    (extra,) = out["extra_tracks"]
    assert set(extra) == TRACK_KEYS and extra["label"] == "handcart" and extra["riders"] is None
    assert extra["id"] not in {t["id"] for t in report["tracks"]} and out["track_ids"] == []
    served_path(extra["crop_url"], api.engine)


def test_ask_before_the_analysis_and_an_empty_question_are_errors(
    tmp_path: Path, clip: Path
) -> None:
    api = make_api(tmp_path)
    sid = api.upload(str(clip))["session_id"]
    assert "analyse" in assert_failure(api.ask(sid, "how many cars?"), tmp_path)
    assert "question" in assert_failure(api.ask(sid, "  "), tmp_path)


# ---- feedback ---------------------------------------------------------------------------------


def test_feedback_on_an_event_keeps_a_copy_of_it_and_no_media(tmp_path: Path, clip: Path) -> None:
    api = make_api(tmp_path)
    report = analysed(api, clip)
    event_id = report["events"][0]["id"]
    assert api.feedback(report["sid"], event_id, "wrong", " it is a cap ", False) == {"ok": True}
    (stored,) = api.engine.feedback.load()
    assert stored.feedback.event is not None and stored.feedback.event.kind == "no_helmet"
    assert stored.feedback.note == "it is a cap"
    assert stored.media_file is None and not api.engine.feedback.media_dir.exists()
    assert stored.feedback.session_ref and report["sid"] not in stored.model_dump_json()


def test_feedback_with_opt_in_keeps_the_media(tmp_path: Path, clip: Path) -> None:
    api = make_api(tmp_path)
    report = analysed(api, clip)
    assert api.feedback(report["sid"], None, "missing", "a near miss at 0:02", True)["ok"]
    (stored,) = api.engine.feedback.load()
    assert stored.feedback.event is None and stored.media_file is not None
    assert (api.engine.feedback.media_dir / stored.media_file).is_file()


def test_feedback_refuses_an_unknown_event_or_verdict(tmp_path: Path, clip: Path) -> None:
    api = make_api(tmp_path)
    sid = analysed(api, clip)["sid"]
    assert "no such event" in assert_failure(api.feedback(sid, 99, "wrong", "", False), tmp_path)
    assert "verdict" in assert_failure(api.feedback(sid, None, "maybe", "", False), tmp_path)
    assert api.engine.feedback.load() == []


# ---- the fallback page ------------------------------------------------------------------------


def test_the_summary_lists_events_and_checks_that_did_not_run(tmp_path: Path, clip: Path) -> None:
    text = summary_markdown(analysed(make_api(tmp_path), clip))
    assert "1 motorcycle" in text and "bare-headed rider" in text and "Not checked" in text
    text = summary_markdown(analysed(make_api(tmp_path / "b", helmet=False), clip))
    assert "Nothing was flagged by the checks that ran" in text and NO_HELMET_MODEL in text


def test_build_app_exposes_exactly_the_contract(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    from discern.serve.gradio_app import build_app, launch_kwargs

    engine = make_engine(tmp_path, FakeVLM([]))
    app = build_app(engine)
    names = {"info", "upload", "analyse", "ask", "feedback", "cleanup"}
    assert set(app.get_api_info()["named_endpoints"]) == {f"/discern_{n}" for n in names}
    exposed = {d["api_name"]: d for d in app.config["dependencies"] if d.get("api_name")}
    assert exposed["discern_analyse"]["types"]["generator"] is True
    kwargs = launch_kwargs(engine)
    assert kwargs["allowed_paths"] == [str(engine.store.root.resolve())]
    assert kwargs["strict_cors"] is True
