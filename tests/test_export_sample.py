# ruff: noqa: F811  (fixtures imported from another test module)
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from discern.models.fakes import FakeVLM
from tests.synth_video import settings_for
from tests.test_serve_engine import SceneVLM, clip, make_engine, no_gpu  # noqa: F401  (fixtures)
from tests.test_video_pipeline import profile_json

SOURCE = {"title": "t", "author": "a", "license": "l", "license_url": "u", "url": "v"}


@pytest.fixture
def script() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "export_sample.py"
    spec = importlib.util.spec_from_file_location("export_sample", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_sample_holds_the_report_the_answers_and_every_file_they_name(
    script: ModuleType, tmp_path: Path, clip: Path
) -> None:
    vlm = SceneVLM([profile_json("normal"), '{"query_type": "safety"}'])
    engine = make_engine(tmp_path, vlm, settings_for(sample_fps=10.0))
    out = tmp_path / "samples" / "ride"
    script.export_sample(engine, clip, out, SOURCE, ["What should I look at first?"])
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["source"] == SOURCE and report["stage"] == "done"
    (asked,) = report["asks"]
    assert asked["question"] == "What should I look at first?" and asked["ok"]
    names = {report["media_url"], report["poster_url"], report["shots"][0]["before_url"]}
    names |= {t["crop_url"] for t in report["tracks"]} | {e["thumb_url"] for e in report["events"]}
    assert names == {p.name for p in out.iterdir()} - {"report.json"}
    assert list(engine.store.root.iterdir()) == []  # the session is deleted
    with pytest.raises(script.ExportError, match="exists"):
        script.export_sample(engine, clip, out, SOURCE, [])


def test_nothing_is_written_when_the_engine_refuses(script: ModuleType, tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"x")
    engine = make_engine(tmp_path, FakeVLM([]))
    with pytest.raises(script.ExportError, match="could not be read"):
        script.export_sample(engine, broken, tmp_path / "out", SOURCE, [])
    assert not (tmp_path / "out").exists()
