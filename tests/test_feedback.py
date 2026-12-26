from pathlib import Path

import pytest

from discern.feedback.schema import Feedback, FeedbackStore
from discern.road.schemas import SafetyEvent

MEDIA_BYTES = b"\x89PNG-secret-pixels-0123456789"


def media(tmp_path: Path) -> Path:
    path = tmp_path / "upload.png"
    path.write_bytes(MEDIA_BYTES)
    return path


def all_bytes(root: Path) -> bytes:
    return b"".join(p.read_bytes() for p in root.rglob("*") if p.is_file())


EVENT = SafetyEvent(
    id=4,
    kind="near_miss",
    certainty="review",
    t_start=1.0,
    t_end=2.0,
    t_peak=1.5,
    track_ids=[1, 2],
    reason="A car passed close to a pedestrian.",
)


def test_no_media_retained_without_opt_in(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "fb")
    feedback = Feedback(verdict="correct", event=EVENT)
    assert feedback.retain_media is False
    stored = store.add(feedback, media=media(tmp_path))
    assert stored.media_file is None
    assert not store.media_dir.exists()
    assert b"secret-pixels" not in all_bytes(store.root)
    assert store.load() == [stored] and store.load()[0].feedback.event == EVENT


def test_media_copied_with_opt_in(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "fb")
    stored = store.add(Feedback(verdict="missing", retain_media=True), media=media(tmp_path))
    assert stored.media_file is not None and stored.media_file.endswith(".png")
    assert (store.media_dir / stored.media_file).read_bytes() == MEDIA_BYTES


def test_bad_media_type_rejected(tmp_path: Path) -> None:
    exe = tmp_path / "x.exe"
    exe.write_bytes(b"x")
    with pytest.raises(ValueError):
        FeedbackStore(tmp_path / "fb").add(
            Feedback(verdict="wrong", retain_media=True), media=exe
        )
