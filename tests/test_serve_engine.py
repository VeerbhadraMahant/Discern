import ast
import pickle
import sys
import weakref
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from PIL import Image as PILImage

import discern.serve.engine as engine_module
import discern.serve.gpu as gpu_module
from discern.config.settings import Settings, load_settings
from discern.models.fakes import FakeDetector, FakeRestorer, FakeVLM
from discern.models.manager import RegistryEntry
from discern.models.registry import load_registry
from discern.models.roles import Detection, Image
from discern.query.schemas import Turn
from discern.road.analyse import NO_HELMET_MODEL
from discern.serve.engine import (
    Engine,
    EngineError,
    LimitError,
    _analyse_seconds,
    _ask_seconds,
)
from discern.serve.gpu import Done, gpu, streamed
from discern.serve.session import SessionStore, UploadRejected
from discern.video.render import plays_in_browser
from discern.video.types import VideoError
from discern.vision.boxes import Box
from tests.synth_video import (
    BLUE,
    ColourEmbedder,
    background,
    find_box,
    settings_for,
    write_clip,
)
from tests.test_road_analyse import SIZE, BareHeads, RoadDetector, scene
from tests.test_video_pipeline import profile_json

SETTINGS = load_settings("local_lite")
CART = Detection(box=Box(200, 20, 240, 60), label="handcart", score=0.9, detector="d")


def make_loader(vlm: FakeVLM, helmet: bool = True) -> Any:
    """The road detector sees the synthetic motorcycle and rider; the others see a handcart."""

    def loader(entry: RegistryEntry) -> object:
        if entry.role == "agent_vlm":
            return vlm
        if entry.role == "embedder":
            return ColourEmbedder()
        if entry.role == "detector_road":
            return RoadDetector()
        if entry.role == "helmet_classifier":
            if not helmet:
                raise FileNotFoundError(entry.model_id)
            return BareHeads()
        if entry.role.startswith("detector_"):
            return FakeDetector(entry.name, [CART])
        return FakeRestorer(entry.name)

    return loader


class SceneVLM(FakeVLM):
    """Sees no crash; every other question takes the next scripted reply."""

    def generate(self, prompt: str, images: Sequence[Image] = ()) -> str:
        if prompt.startswith("These "):
            return '{"what_happens": "traffic passes", "hit": false}'
        return super().generate(prompt, images)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_engine(
    tmp_path: Path,
    vlm: FakeVLM,
    settings: Settings = SETTINGS,
    clock: Clock | None = None,
    helmet: bool = True,
    loader: Any = None,
) -> Engine:
    store = SessionStore(
        tmp_path / "sessions", settings.thresholds.serve.ttl_seconds, clock or Clock()
    )
    return Engine(
        settings,
        load_registry(),
        loader=loader or make_loader(vlm, helmet),
        store=store,
        feedback_root=tmp_path / "feedback",
    )


def with_serve(**changes: Any) -> Settings:
    serve = SETTINGS.thresholds.serve.model_copy(update=changes)
    return SETTINGS.model_copy(
        update={"thresholds": SETTINGS.thresholds.model_copy(update={"serve": serve})}
    )


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_module, "gpu_available", lambda: False)
    monkeypatch.delenv("SPACE_ID", raising=False)


@pytest.fixture
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / "photo.png"
    PILImage.fromarray(scene(100)).save(path)
    return path


@pytest.fixture(scope="session")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("serve") / "ride.mp4"
    return write_clip(path, [scene(20 + 5 * i) for i in range(30)], fps=10)


def ready(tmp_path: Path, source: Path, *replies: str, **options: Any) -> tuple[Engine, str]:
    """An engine whose session `source` is analysed; the VLM then gives `replies`."""
    vlm = SceneVLM([profile_json("normal"), *replies])
    engine = make_engine(tmp_path, vlm, settings_for(sample_fps=10.0), **options)
    session = engine.register_upload(source)
    engine.analyse(session.id)
    return engine, session.id


# ---- gpu decorator and progress ---------------------------------------------------------------


def test_gpu_is_a_no_op_off_space() -> None:
    @gpu(duration=7)
    def add(a: int, b: int) -> int:
        return a + b

    assert add(2, 3) == 5 and add.__name__ == "add"


def test_gpu_is_a_no_op_on_a_space_without_the_spaces_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/space")
    monkeypatch.setitem(sys.modules, "spaces", None)  # makes `import spaces` raise ImportError
    assert not gpu_module.on_space()

    @gpu(duration=7)
    def one() -> int:
        return 1

    assert one() == 1


def test_gpu_wraps_with_spaces_gpu_on_a_space(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    fake = ModuleType("spaces")

    def GPU(duration: int) -> Any:  # noqa: N802  (mirrors the real name)
        def decorate(fn: Any) -> Any:
            calls.append(duration)
            return fn

        return decorate

    fake.GPU = GPU  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spaces", fake)
    monkeypatch.setenv("SPACE_ID", "owner/space")

    @gpu(duration=11)
    def two() -> int:
        return 2

    assert calls == [11] and two() == 2


def test_gpu_durations_come_from_config_and_grow_with_the_clip(tmp_path: Path) -> None:
    engine = make_engine(tmp_path, FakeVLM([]))
    t = SETTINGS.thresholds.serve.gpu_seconds
    assert _ask_seconds(engine, "anything") == t.ask
    assert _analyse_seconds(engine, Path("x"), 0.0) == t.analyse
    assert _analyse_seconds(engine, Path("x"), 30.0) == t.analyse + 30 * t.analyse_per_second


def test_a_generator_stays_a_generator_under_the_decorator() -> None:
    @gpu(duration=7)
    def count() -> Iterator[int]:
        yield 1
        yield 2

    assert gpu_module.inspect.isgeneratorfunction(count) and list(count()) == [1, 2]


def test_streamed_work_yields_progress_then_its_result_and_raises_its_error() -> None:
    def work(report: Any) -> str:
        report(0.5, "half")
        return "result"

    assert list(streamed(work)) == [(0.5, "half"), Done("result")]

    def fail(report: Any) -> None:
        raise VideoError("bad file")

    with pytest.raises(VideoError, match="bad file"):
        list(streamed(fail))


def test_work_stops_when_nobody_reads_its_progress_any_more() -> None:
    steps: list[int] = []
    release, stopped = gpu_module.threading.Event(), gpu_module.threading.Event()

    def work(report: Any) -> None:
        try:
            report(0.0, "started")
            release.wait(5)
            for i in range(100):
                report(0.1, "more")
                steps.append(i)
        finally:
            stopped.set()

    progress = streamed(work)
    next(progress)
    progress.close()  # type: ignore[attr-defined]
    release.set()
    assert stopped.wait(5) and steps == []


def test_a_zerogpu_worker_finds_the_live_engine_instead_of_a_copy(tmp_path: Path) -> None:
    """ZeroGPU pickles every argument of a wrapped call, and models must not travel with it."""
    engine = make_engine(tmp_path, FakeVLM([]))
    assert pickle.loads(pickle.dumps(engine)) is engine
    restorers = pickle.loads(pickle.dumps(engine.restorers))
    assert set(restorers) == set(engine.restorers) and restorers["dehaze"] is not None


def test_everything_that_crosses_to_the_worker_can_be_pickled(tmp_path: Path, clip: Path) -> None:
    engine, sid = ready(tmp_path, clip)
    session = pickle.loads(pickle.dumps(engine.session(sid)))
    assert session.report.counts == {"motorcycle": 1} and session.thumbs


# ---- measurement and notes --------------------------------------------------------------------


def test_nothing_is_measured_without_a_gpu(tmp_path: Path, image_path: Path) -> None:
    engine, _ = ready(tmp_path, image_path)
    assert engine.measured_gpu_seconds() is None


def test_measured_gpu_time_is_recorded_in_the_trace(
    tmp_path: Path, image_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gpu_module, "gpu_available", lambda: True)
    engine, sid = ready(tmp_path, image_path)
    measured = engine.measured_gpu_seconds()
    assert measured is not None and measured > 0
    assert any(e.node == "gpu_calls" and e.gpu_ms > 0 for e in engine.session(sid).trace)


def test_notes_list_non_commercial_models_from_the_registry(tmp_path: Path) -> None:
    engine = make_engine(tmp_path, FakeVLM([]))
    names = {e.name for e in engine.non_commercial_models()}
    assert "zero-dce-pp" in names and "mprnet-derain" in names
    assert "swinir-denoise" not in names
    text = engine.notes_markdown()
    assert "zero-dce-pp" in text and "CC-BY-NC-4.0" in text


# ---- uploads, limits, TTL ---------------------------------------------------------------------


def test_upload_with_a_disallowed_type_is_rejected_and_leaves_no_session(tmp_path: Path) -> None:
    engine = make_engine(tmp_path, FakeVLM([]))
    script = tmp_path / "run.exe"
    script.write_bytes(b"x")
    with pytest.raises(UploadRejected):
        engine.register_upload(script)
    assert list(engine.store.root.iterdir()) == []


def test_upload_over_the_size_limit_is_rejected(tmp_path: Path, image_path: Path) -> None:
    engine = make_engine(tmp_path, FakeVLM([]), settings=with_serve(max_upload_mb=0.00001))
    with pytest.raises(UploadRejected):
        engine.register_upload(image_path)
    assert list(engine.store.root.iterdir()) == []


def test_an_image_over_the_pixel_cap_is_refused_before_decoding(
    tmp_path: Path, image_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = make_engine(tmp_path, FakeVLM([]), settings=with_serve(max_pixels=100))
    session = engine.register_upload(image_path)
    monkeypatch.setattr(PILImage.Image, "load", lambda self: pytest.fail("decoded"))
    with pytest.raises(LimitError, match="100 pixels"):
        engine.analyse(session.id)


def test_question_limit_is_enforced(tmp_path: Path, image_path: Path) -> None:
    engine, sid = ready(tmp_path, image_path)
    limit = SETTINGS.thresholds.serve.max_queries_per_session
    engine.session(sid).conversation.turns.extend(
        Turn(question="q", answer="a", result_set_id=None) for _ in range(limit)
    )
    with pytest.raises(LimitError):
        engine.ask(sid, "one more?")


def test_expired_sessions_are_swept_with_their_in_memory_state(
    tmp_path: Path, image_path: Path
) -> None:
    clock = Clock()
    engine = make_engine(tmp_path, FakeVLM([]), clock=clock)
    session = engine.register_upload(image_path)
    assert engine.cleanup() == []
    clock.now += SETTINGS.thresholds.serve.ttl_seconds + 1
    assert engine.cleanup() == [session.id]
    assert not session.media.exists()
    with pytest.raises(EngineError, match="expired"):
        engine.session(session.id)


def test_using_a_session_extends_its_life(tmp_path: Path, image_path: Path) -> None:
    clock = Clock()
    engine = make_engine(tmp_path, FakeVLM([]), clock=clock)
    session = engine.register_upload(image_path)
    ttl = SETTINGS.thresholds.serve.ttl_seconds
    clock.now += ttl * 0.75
    engine.session(session.id)
    clock.now += ttl * 0.75
    assert engine.cleanup() == []


# ---- analysis ---------------------------------------------------------------------------------


def test_a_clip_is_analysed_once_with_rising_progress(tmp_path: Path, clip: Path) -> None:
    engine = make_engine(
        tmp_path, SceneVLM([profile_json("normal")]), settings_for(sample_fps=10.0)
    )
    session = engine.register_upload(clip)
    said: list[tuple[float, str]] = []
    engine.analyse(session.id, lambda fraction, message: said.append((fraction, message)))
    fractions = [f for f, _ in said]
    assert fractions == sorted(fractions) and len(set(fractions)) > 20 and fractions[-1] < 1
    report = session.report
    assert report is not None and report.counts == {"motorcycle": 1}
    assert session.playable == session.media  # H.264 in mp4 is served as uploaded
    assert session.seconds > 0 and {"video_ingest"} <= {e.node for e in session.trace}
    (event,) = report.events
    thumb = session.thumbs[event.id]
    assert thumb.shape[0] > 50 and thumb.shape[1] < SIZE[0]  # the riders, not the whole frame
    engine.analyse(session.id)  # the VLM has no reply left: a second run would fail
    assert session.report is report


def test_a_crash_the_vision_model_saw_is_flagged_with_the_whole_frame(
    tmp_path: Path, clip: Path
) -> None:
    quiet = '{"what_happens": "traffic passes", "hit": false}'
    crash = '{"what_happens": "it falls over", "hit": true, "hit_frame": 3}'
    clean = '{"what_is_seen": "traffic", "crashed": false}'
    vlm = FakeVLM([profile_json("normal"), quiet, crash, crash, clean])
    engine = make_engine(tmp_path, vlm, settings_for(sample_fps=10.0))
    session = engine.analyse(engine.register_upload(clip).id)
    assert session.report is not None
    event = next(e for e in session.report.events if e.kind == "possible_collision")
    assert (event.certainty, event.track_ids) == ("review", [])
    assert event.t_peak == pytest.approx(1.6, abs=0.05)
    shown = session.thumbs[event.id]
    assert shown.shape[:2] == (SIZE[1], SIZE[0])
    motorcycle = find_box(shown, 0)
    assert motorcycle is not None and motorcycle.x1 == pytest.approx(20 + 5 * 16, abs=4)  # 1.6 s


def test_somebody_the_rules_do_not_flag_is_looked_at_by_the_vision_model(tmp_path: Path) -> None:
    walker = background(3, 90, SIZE).copy()
    walker[60:130, 100:130] = BLUE  # no vehicle has shown where the road is
    clip = write_clip(tmp_path / "walker.mp4", [walker] * 30, fps=10)
    on_road = '{"what_is_seen": "asphalt", "place": "road"}'
    others: list[weakref.ref[Any]] = []

    class Watcher(SceneVLM):
        def generate(self, prompt: str, images: Sequence[Image] = ()) -> str:
            # the small card does not hold the detectors next to the vision model
            assert [ref() for ref in others if ref() is not None] == []
            return super().generate(prompt, images)

    vlm = Watcher([profile_json("normal"), *[on_road] * 3])
    load = make_loader(vlm)

    def loader(entry: RegistryEntry) -> object:
        model = load(entry)
        if model is not vlm:
            others.append(weakref.ref(model))
        return model

    engine = make_engine(tmp_path, vlm, settings_for(sample_fps=10.0), loader=loader)
    sid = engine.register_upload(clip).id
    engine.analyse(sid)
    report = engine.session(sid).report
    assert report is not None
    (event,) = report.events
    assert (event.kind, event.certainty, event.track_ids) == ("person_on_road", "review", [1])
    assert next(c for c in report.checks if c.kind == event.kind).ran
    assert "place_check" in {e.node for e in engine.session(sid).trace}


def test_a_failure_after_the_analysis_does_not_cost_the_analysis_again(
    tmp_path: Path, clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vlm = SceneVLM([profile_json("normal")])  # no reply for a second analysis
    engine = make_engine(tmp_path, vlm, settings_for(sample_fps=10.0))
    sid = engine.register_upload(clip).id

    def broken(path: Path) -> bool:
        raise VideoError("no copy")

    with monkeypatch.context() as patched, pytest.raises(VideoError):
        patched.setattr(engine_module, "plays_in_browser", broken)
        engine.analyse(sid)
    assert engine.session(sid).report is None
    engine.session(sid).seconds = 100.0  # as if the analysis had taken this long
    assert engine.analyse(sid).report is not None
    assert engine.session(sid).seconds > 100.0


def test_a_session_does_not_expire_during_its_own_analysis(tmp_path: Path, clip: Path) -> None:
    clock = Clock()
    settings = settings_for(sample_fps=10.0)
    engine = make_engine(tmp_path, SceneVLM([profile_json("normal")]), settings, clock)

    def slow(fraction: float, message: str) -> None:
        clock.now += settings.thresholds.serve.ttl_seconds / 2
        assert engine.cleanup() == []

    assert engine.analyse(engine.register_upload(clip).id, slow).report is not None


def test_a_missing_helmet_weight_skips_only_that_check(tmp_path: Path, clip: Path) -> None:
    engine, sid = ready(tmp_path, clip, helmet=False)
    report = engine.session(sid).report
    assert report is not None and report.counts == {"motorcycle": 1}
    skipped = [(c.kind, c.reason) for c in report.checks if not c.ran]
    assert ("no_helmet", NO_HELMET_MODEL) in skipped


def test_an_upload_the_browser_cannot_play_gets_a_playable_copy(tmp_path: Path) -> None:
    source = write_clip(
        tmp_path / "ride.mov", [scene(20 + 5 * i) for i in range(12)], fps=10, pix_fmt="yuv444p"
    )
    engine, sid = ready(tmp_path, source)
    session = engine.session(sid)
    assert session.playable is not None and session.playable != session.media
    assert session.playable.parent == session.media.parent and plays_in_browser(session.playable)


def test_a_png_is_shown_as_a_jpeg_of_the_same_size(tmp_path: Path, image_path: Path) -> None:
    engine, sid = ready(tmp_path, image_path)
    session = engine.session(sid)
    assert session.kind == "image" and session.playable is not None
    with PILImage.open(session.playable) as shown:
        assert shown.format == "JPEG" and shown.size == SIZE
    assert session.report is not None and session.report.counts == {"motorcycle": 1}


def test_a_damaged_upload_is_refused_with_a_reason(tmp_path: Path) -> None:
    engine = make_engine(tmp_path, FakeVLM([]))
    for name in ("broken.mp4", "broken.png"):
        (tmp_path / name).write_bytes(b"not a media file")
        session = engine.register_upload(tmp_path / name)
        with pytest.raises(VideoError, match="could not be read"):
            engine.analyse(session.id)
        assert session.report is None


def test_on_a_small_gpu_the_vlm_is_evicted_before_detection(tmp_path: Path, clip: Path) -> None:
    loaded: list[tuple[str, tuple[str, ...]]] = []
    engine = make_engine(tmp_path, SceneVLM([profile_json("normal")]))
    inner = engine._loader

    def loader(entry: RegistryEntry) -> object:
        loaded.append((entry.role, tuple(engine.manager.loaded_names)))
        return inner(entry)

    engine._loader = loader
    engine.analyse(engine.register_upload(clip).id)
    vlm = SETTINGS.profile.models["agent_vlm"]
    before_detector = next(names for role, names in loaded if role == "detector_road")
    assert vlm not in before_detector


# ---- questions --------------------------------------------------------------------------------


def test_road_users_are_answered_from_the_report_without_new_detection(
    tmp_path: Path, clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, sid = ready(
        tmp_path, clip, '{"query_type": "count", "targets": ["bike"]}', '{"answer": "There is 1."}'
    )
    monkeypatch.setattr(RoadDetector, "detect", lambda *a: pytest.fail("detected again"))
    monkeypatch.setattr(FakeDetector, "detect", lambda *a: pytest.fail("detected again"))
    answer = engine.ask(sid, "How many bikes?")
    assert answer.text == "There is 1." and answer.result is not None
    report = engine.session(sid).report
    assert report is not None and answer.result.tracks[0] in report.tracks


def test_a_question_about_a_check_needs_no_gpu_and_no_model(
    tmp_path: Path, clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, sid = ready(tmp_path, clip)  # the VLM has no reply left
    monkeypatch.setattr(Engine, "_ask_gpu", lambda *a: pytest.fail("spent a GPU run"))
    answer = engine.ask(sid, "Is anyone riding without a helmet?")
    assert answer.result is not None and "helmet" in answer.text
    assert "query_parse" in {e.node for e in answer.trace}


def test_anything_else_is_searched_for_with_ids_that_do_not_clash(
    tmp_path: Path, clip: Path
) -> None:
    engine, sid = ready(
        tmp_path,
        clip,
        '{"query_type": "count", "targets": ["handcart"]}',
        '{"accept": true, "label": "handcart", "rationale": "a cart"}',
        '{"answer": "I counted 1 handcart."}',
    )
    answer = engine.ask(sid, "How many handcarts?")
    report = engine.session(sid).report
    assert answer.result is not None and report is not None
    assert [t.label for t in answer.result.tracks] == ["handcart"]
    assert answer.result.tracks[0].id not in {t.id for t in report.tracks}
    # searched at question_fps (2), not at the 10 frames per second of the analysis
    assert len(answer.result.tracks[0].frames) <= 7


def test_nothing_is_reported_absent_when_no_search_model_loads(tmp_path: Path, clip: Path) -> None:
    reply = '{"query_type": "count", "targets": ["traffic cone"]}'
    engine, sid = ready(tmp_path, clip, reply, reply)
    working = engine.manager._loader

    def loader(entry: RegistryEntry) -> object:
        if entry.role.startswith("detector_"):
            raise MemoryError(entry.name)
        return working(entry)

    engine.manager._loader = loader
    with pytest.raises(EngineError, match="nothing was searched"):
        engine.ask(sid, "How many traffic cones are there?")
    # on a Space an error raised in the GPU worker loses its text, so it comes back as a result
    result = engine._ask_gpu(engine.session(sid), "How many traffic cones are there?")
    assert isinstance(result, EngineError)


def test_the_road_detector_takes_no_part_in_open_questions(
    tmp_path: Path, clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, sid = ready(tmp_path, clip, '{"query_type": "count", "targets": ["dog"]}')
    assert SETTINGS.profile.models["detector_road"] not in engine.detectors
    monkeypatch.setattr(RoadDetector, "detect", lambda *a: pytest.fail("used for a question"))
    assert engine.ask(sid, "How many dogs are there?").text == "No dogs were found."


def test_the_index_is_built_by_the_first_question_that_needs_it(
    tmp_path: Path, clip: Path
) -> None:
    engine, sid = ready(
        tmp_path,
        clip,
        '{"query_type": "describe", "targets": []}',
        '{"caption": "a rider on a road"}',
        '{"answer": "A rider passes."}',
    )
    assert engine.session(sid).index is None
    answer = engine.ask(sid, "What is this clip about?")
    assert "A rider passes." in answer.text
    index = engine.session(sid).index
    assert index is not None and index.captions[0] == "a rider on a road"


def test_a_question_needs_an_analysed_upload(tmp_path: Path, image_path: Path) -> None:
    engine = make_engine(tmp_path, FakeVLM([]))
    session = engine.register_upload(image_path)
    with pytest.raises(EngineError, match="analyse this upload"):
        engine.ask(session.id, "how many?")


# ---- the UI module ----------------------------------------------------------------------------


def test_gradio_app_has_no_hardcoded_limits() -> None:
    """Numbers shown or enforced come from config."""
    path = Path(__file__).parents[1] / "src" / "discern" / "serve" / "gradio_app.py"
    numbers = [
        n.value
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(n, ast.Constant) and type(n.value) in (int, float)
    ]
    assert numbers == []


def test_gradio_blocks_expire_their_cache_with_the_session(tmp_path: Path) -> None:
    """Gradio copies uploads into its own cache; it must be swept on the session TTL."""
    pytest.importorskip("gradio")
    from discern.serve.gradio_app import build_app

    serve = SETTINGS.thresholds.serve
    demo = build_app(make_engine(tmp_path, FakeVLM([])))
    assert demo.delete_cache == (int(serve.cleanup_interval_seconds), int(serve.ttl_seconds))
