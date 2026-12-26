from fractions import Fraction
from pathlib import Path

import av
import pytest

from discern.video.io import iter_sampled_frames, probe
from discern.video.render import plays_in_browser, transcode
from tests.synth_video import SIZE, find_box, moving_box_frames, write_clip


def write_with(codec: str, path: Path, pix_fmt: str = "yuv420p") -> Path:
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=Fraction(10, 1))
        stream.width, stream.height, stream.pix_fmt = *SIZE, pix_fmt
        for image in moving_box_frames(10):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(stream.encode())
    return path


@pytest.mark.parametrize(
    ("codec", "name", "pix_fmt", "plays"),
    [
        ("libx264", "a.mp4", "yuv420p", True),
        ("libx264", "a.mov", "yuv420p", False),  # served as video/quicktime
        ("libx264", "b.mp4", "yuv444p", False),
        ("libvpx-vp9", "a.webm", "yuv420p", True),
        ("libsvtav1", "c.mp4", "yuv420p", True),
        ("libx265", "d.mp4", "yuv420p", False),
        ("mpeg4", "e.mp4", "yuv420p", False),
    ],
)
def test_only_browser_codecs_are_served_as_uploaded(
    tmp_path: Path, codec: str, name: str, pix_fmt: str, plays: bool
) -> None:
    if codec not in av.codecs_available:
        pytest.skip(f"this PyAV build cannot write {codec}")
    assert plays_in_browser(write_with(codec, tmp_path / name, pix_fmt)) is plays


def test_transcoding_gives_a_browser_file_with_the_same_picture_at_the_same_times(
    tmp_path: Path,
) -> None:
    # variable frame rate: a stall of 1.5 s before frame 10
    times = [100 * i for i in range(10)] + [2400 + 100 * i for i in range(10)]
    src = write_clip(tmp_path / "a.mov", moving_box_frames(20), pix_fmt="yuv444p", times_ms=times)
    dst = tmp_path / "out.mp4"
    transcode(src, dst, 1280)
    assert plays_in_browser(dst)
    before, after = (list(iter_sampled_frames(p, 50.0, 1280)) for p in (src, dst))
    assert len(before) == len(after) == 20
    for a, b in zip(before, after, strict=True):
        assert b.time == pytest.approx(a.time, abs=2e-3)
        box_a, box_b = find_box(a.image), find_box(b.image)
        assert box_a is not None and box_b is not None
        assert tuple(box_b) == pytest.approx(tuple(box_a), abs=3)


def test_transcoding_downscales_to_even_sides(tmp_path: Path) -> None:
    src = write_clip(tmp_path / "a.mov", moving_box_frames(5))
    transcode(src, tmp_path / "out.mp4", 90)
    info = probe(tmp_path / "out.mp4")
    assert (info.width, info.height) == (90, 54)
