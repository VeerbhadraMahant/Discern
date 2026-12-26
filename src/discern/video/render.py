"""A copy of an upload that every browser plays, made only when the upload itself would not."""

from fractions import Fraction
from pathlib import Path

import av
import av.error
from av.video.stream import VideoStream

from discern.video.io import open_video, upright_rgb, upright_size, working_size
from discern.video.types import VideoError

# file suffix (which decides the MIME type the server sends) -> codecs browsers play in it
PLAYABLE = {".mp4": {"h264", "vp9", "av1"}, ".webm": {"vp9", "av1"}}
PIXEL_FORMATS = {"yuv420p", "yuvj420p"}  # 8-bit 4:2:0
MAX_RATE_DENOMINATOR = 1001  # keeps 29.97 fps as 30000/1001


def plays_in_browser(path: Path) -> bool:
    with open_video(path) as container:
        codec = container.streams.video[0].codec_context
        return (
            codec.codec.canonical_name in PLAYABLE.get(path.suffix.lower(), ())
            and codec.pix_fmt in PIXEL_FORMATS
        )


def transcode(src: Path, dst: Path, max_long_side: int) -> None:
    """Write `src` to `dst` as H.264 without sound, upright and downscaled to `max_long_side`.
    Every frame keeps its time, so boxes computed on `src` stay in step."""
    stream: VideoStream | None = None
    size = (0, 0)
    try:
        with (
            open_video(src) as source,
            av.open(str(dst), "w", options={"movflags": "+faststart"}) as out,
        ):
            in_stream = source.streams.video[0]
            in_stream.thread_type = "AUTO"
            for frame in source.decode(in_stream):
                if stream is None:
                    width, height = working_size(*upright_size(frame), max_long_side)
                    size = max(2, width & ~1), max(2, height & ~1)  # 4:2:0 needs even sides
                    rate = float(in_stream.average_rate or in_stream.guessed_rate or 25)
                    stream = out.add_stream(
                        "libx264", Fraction(rate).limit_denominator(MAX_RATE_DENOMINATOR)
                    )
                    stream.width, stream.height = size
                    stream.pix_fmt = "yuv420p"
                    stream.options = {"preset": "veryfast", "crf": "23"}
                    stream.codec_context.time_base = in_stream.time_base
                shown = av.VideoFrame.from_ndarray(upright_rgb(frame, size), format="rgb24")
                shown.pts, shown.time_base = frame.pts, frame.time_base
                out.mux(stream.encode(shown))
            if stream is not None:
                out.mux(stream.encode())
    except av.error.FFmpegError as err:
        raise VideoError("this video could not be converted for playback") from err
