"""Probe and decode video with PyAV. File names are only ever passed to the decoder,
never interpolated into a shell command.

An image file reads as a clip of one frame, so an analysis handles both the same way. Frames come
out the way a browser shows them: phone rotation (display matrix, EXIF) is already applied."""

from collections.abc import Collection, Iterator
from pathlib import Path

import av
import av.error
import av.video.frame
import numpy as np
from PIL import Image as PILImage
from PIL import ImageOps

from discern.config.settings import Profile, Settings
from discern.models.roles import Image
from discern.video.types import SampledFrame, VideoError, VideoInfo

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
NATIVE_SIZE = 1 << 30  # as `max_long_side`: do not downscale
ORIENTATION_TAG = 0x0112  # EXIF orientation; values from SIDEWAYS on swap width and height
SIDEWAYS = 5


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def _open_image(path: Path) -> PILImage.Image:
    try:
        return PILImage.open(path)
    except (OSError, PILImage.DecompressionBombError) as err:
        raise VideoError("this file could not be read as an image") from err


def open_video(path: Path) -> av.container.InputContainer:
    if not path.is_file():
        raise VideoError(f"video file not found: {path.name}")
    try:
        return av.open(str(path))
    except (av.error.FFmpegError, OSError) as err:
        raise VideoError("this file could not be read as a video") from err


def probe(path: Path) -> VideoInfo:
    """Read fps, duration, size and frame count from the headers. An image has no frame rate and
    no duration, and is not decoded here."""
    if is_image(path):
        with _open_image(path) as still:
            width, height = still.size
            # the PNG reader's own getexif decodes the picture first
            if PILImage.Image.getexif(still).get(ORIENTATION_TAG, 1) >= SIDEWAYS:
                width, height = height, width
        return VideoInfo(fps=0.0, duration=0.0, width=width, height=height, frame_count=1)
    with open_video(path) as container:
        if not container.streams.video:
            raise VideoError("this file has no video in it")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        if rate is None or float(rate) <= 0:
            raise VideoError("this video has no usable frame rate")
        fps = float(rate)
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / av.time_base
        else:
            duration = stream.frames / fps
        frames = stream.frames or round(duration * fps)
        try:
            first = next(container.decode(stream), None)
        except av.error.FFmpegError as err:
            raise VideoError("this video is damaged and could not be decoded") from err
        if first is None or duration <= 0:
            raise VideoError("this video is empty")
        width, height = upright_size(first)
    return VideoInfo(fps=fps, duration=duration, width=width, height=height, frame_count=frames)


LENGTH_TOLERANCE = 0.5  # seconds: a clip trimmed to the limit often ends a few frames later


def validate(info: VideoInfo, profile: Profile) -> None:
    """Reject videos longer than the profile allows. Resolution is not a limit: frames are
    downscaled to `max_long_side_px` at decode time instead."""
    if info.duration > profile.max_video_seconds + LENGTH_TOLERANCE:
        raise VideoError(
            f"this video is {info.duration:.1f} s long; at most {profile.max_video_seconds:g} s "
            "are allowed"
        )


def decode_limit(settings: Settings) -> float:
    """Decoded time (seconds) past which decoding stops: the profile maximum duration plus the
    configured margin. Headers can understate the duration, so decoding enforces it too."""
    return settings.profile.max_video_seconds + settings.thresholds.video.duration_margin_seconds


def working_size(width: int, height: int, max_long_side: int) -> tuple[int, int]:
    """Downscale so the long side is at most max_long_side; never upscale."""
    factor = min(1.0, max_long_side / max(width, height))
    return max(1, round(width * factor)), max(1, round(height * factor))


def _quarter_turns(frame: av.video.frame.VideoFrame) -> int:
    """Counter-clockwise quarter turns that show the frame upright."""
    return round(frame.rotation / 90) % 4


def upright_size(frame: av.video.frame.VideoFrame) -> tuple[int, int]:
    size = frame.width, frame.height
    return size if _quarter_turns(frame) % 2 == 0 else size[::-1]


def upright_rgb(frame: av.video.frame.VideoFrame, size: tuple[int, int]) -> Image:
    """The frame as RGB, turned upright, at `size` (width, height)."""
    turns = _quarter_turns(frame)
    width, height = size if turns % 2 == 0 else size[::-1]
    rgb = frame.reformat(width=width, height=height, format="rgb24").to_ndarray()
    return np.ascontiguousarray(np.rot90(rgb, turns), np.uint8)


def _read_image(path: Path, max_long_side: int) -> SampledFrame:
    try:
        with _open_image(path) as still:
            upright = ImageOps.exif_transpose(still).convert("RGB")
    except (OSError, SyntaxError, ValueError) as err:
        raise VideoError("this image is damaged and could not be decoded") from err
    size = working_size(*upright.size, max_long_side)
    shown = upright if size == upright.size else upright.resize(size)
    return SampledFrame(
        index=0, time=0.0, image=np.asarray(shown, np.uint8), original_size=upright.size
    )


def iter_sampled_frames(
    path: Path,
    sample_fps: float,
    max_long_side: int,
    max_seconds: float | None = None,
    only: Collection[int] | None = None,
) -> Iterator[SampledFrame]:
    """Yield frames about every 1/sample_fps seconds (all frames if the video is slower),
    as RGB uint8 arrays downscaled to the working resolution. With `max_seconds`, a frame
    decoded later than that raises `VideoError` (see `decode_limit`). With `only`, just the
    sampled frames with these indices are converted and yielded, and decoding stops after the
    last one."""
    if only is not None and not only:
        return
    if is_image(path):
        yield _read_image(path, max_long_side)
        return
    last = None if only is None else max(only)
    with open_video(path) as container:
        if not container.streams.video:
            raise VideoError("this file has no video in it")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        fallback_fps = float(stream.average_rate or stream.guessed_rate or 1)
        next_time = 0.0
        step = 1.0 / sample_fps
        size: tuple[int, int] | None = None
        try:
            for index, frame in enumerate(container.decode(stream)):
                t = float(frame.time) if frame.time is not None else index / fallback_fps
                if max_seconds is not None and t > max_seconds:
                    raise VideoError(
                        f"this video runs past {max_seconds:g}s while decoding; "
                        "its header understates the duration"
                    )
                if t + 1e-6 < next_time:
                    continue
                next_time += step
                if next_time <= t:  # a timestamp gap or offset: restart the grid at this frame
                    next_time = t + step
                if only is None or index in only:
                    original = upright_size(frame)
                    size = size or working_size(*original, max_long_side)
                    yield SampledFrame(
                        index=index, time=t, image=upright_rgb(frame, size), original_size=original
                    )
                if index == last:
                    return
        except av.error.FFmpegError as err:
            raise VideoError("this video is damaged and could not be decoded") from err
