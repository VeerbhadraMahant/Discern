from pathlib import Path

import pytest
from pydantic import ValidationError

from discern.feedback.schema import Feedback, FeedbackStore

BOX = (10.0, 20.0, 110.0, 220.0)
MEDIA_BYTES = b"\x89PNG-secret-pixels-0123456789"


def media(tmp_path: Path) -> Path:
    path = tmp_path / "upload.png"
    path.write_bytes(MEDIA_BYTES)
    return path


def all_bytes(root: Path) -> bytes:
    return b"".join(p.read_bytes() for p in root.rglob("*") if p.is_file())


def fb(verdict: str, box: tuple[float, float, float, float] | None, label: str = "car") -> Feedback:
    return Feedback.model_validate(
        {
            "result_set_id": "R1",
            "verdict": verdict,
            "box": box,
            "label": label,
            "retain_media": True,
            "image_size": (640, 480),
        }
    )


def test_no_media_retained_without_opt_in(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "fb")
    feedback = Feedback(result_set_id="R1", verdict="correct", box=BOX, label="car")
    assert feedback.retain_media is False
    stored = store.add(feedback, media=media(tmp_path))
    assert stored.media_file is None
    assert not store.media_dir.exists()
    assert b"secret-pixels" not in all_bytes(store.root)
    assert "110.0" in store.path.read_text(encoding="utf-8")  # box coordinates are kept
    assert store.load() == [stored]


def test_media_copied_with_opt_in(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "fb")
    stored = store.add(fb("correct", BOX), media=media(tmp_path))
    assert stored.media_file is not None and stored.media_file.endswith(".png")
    assert (store.media_dir / stored.media_file).read_bytes() == MEDIA_BYTES


def test_missing_requires_a_box() -> None:
    with pytest.raises(ValidationError):
        Feedback(result_set_id="R1", verdict="missing", label="car")


def test_bad_media_type_rejected(tmp_path: Path) -> None:
    exe = tmp_path / "x.exe"
    exe.write_bytes(b"x")
    with pytest.raises(ValueError):
        FeedbackStore(tmp_path / "fb").add(fb("wrong", BOX), media=exe)
