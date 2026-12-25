"""Camera motion from sparse optical flow on the background (docs/road-safety.md section 3)."""

from collections.abc import Sequence

import cv2
import numpy as np
import numpy.typing as npt

from discern.config.settings import RoadThresholds
from discern.road.schemas import IDENTITY, Affine, CameraMotion
from discern.video.types import SampledFrame
from discern.vision.boxes import Box

FLOW_WIDTH = 640  # flow runs on a grey copy this wide
MAX_POINTS = 400
MIN_POINTS = 12  # fewer matched background points say nothing about the camera
RANSAC_PX = 1.5  # inlier distance at FLOW_WIDTH
# The shift is this quantile over the points, not the median: far scenery, the dashboard and
# burnt-in text stand still while the camera moves.
SHIFT_QUANTILE = 0.75
WINDOW_SECONDS = 1.0  # a camera that moves for this long is moving, even if it then stops

_Grey = npt.NDArray[np.uint8]


def _outside(boxes: Sequence[Box], size: tuple[int, int], scale: float) -> _Grey:
    """Mask (width, height) of the pixels outside every box."""
    mask = np.full((size[1], size[0]), 255, np.uint8)
    for box in boxes:
        x1, y1, x2, y2 = (max(0, round(c * scale)) for c in box)
        mask[y1 : y2 + 1, x1 : x2 + 1] = 0
    return mask


def _busiest_window(times: Sequence[float], shifts: Sequence[float]) -> float:
    """Median shift of the WINDOW_SECONDS stretch in which the background moved most."""
    if not times:
        return 0.0
    ends = np.searchsorted(times, np.array(times) + WINDOW_SECONDS)
    last = int(np.searchsorted(times, times[-1] - WINDOW_SECONDS))  # start of the last full window
    return max(float(np.median(shifts[i:end])) for i, end in enumerate(ends[: last + 1]))


class CameraMotionEstimator:
    """Feed sampled frames in order with the road-user boxes found on them (working-resolution
    pixels, as detected); the flow ignores what is inside those boxes."""

    def __init__(self, thresholds: RoadThresholds) -> None:
        self._moving_shift = thresholds.moving_camera_shift
        self._times: list[float] = []
        self._shifts: list[float] = []  # per step: background shift per second, in frame widths
        self._maps: dict[int, Affine] = {}
        self.new_shot()

    def new_shot(self) -> None:
        """A cut: the next frame becomes the reference of the new shot."""
        self._previous: tuple[float, _Grey, _Grey] | None = None  # time, grey frame, mask
        self._map = np.eye(3)  # latest frame -> reference, original pixels

    def update(self, frame: SampledFrame, boxes: Sequence[Box]) -> None:
        width, height = frame.size
        scale = min(1.0, FLOW_WIDTH / width)
        size = round(width * scale), round(height * scale)
        small = cv2.resize(frame.image, size, interpolation=cv2.INTER_AREA)
        grey = np.asarray(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), np.uint8)
        if self._previous is not None:
            time, before, mask = self._previous
            step, shift = _background_step(before, grey, mask, frame.original_size[0] / size[0])
            self._map = self._map @ step
            self._times.append(frame.time)
            self._shifts.append(shift / (frame.time - time))
        self._maps[frame.index] = (*self._map[0].tolist(), *self._map[1].tolist())
        self._previous = frame.time, grey, _outside(boxes, size, scale)

    def result(self) -> CameraMotion:
        shift = _busiest_window(self._times, self._shifts)
        return CameraMotion(
            kind="moving" if shift > self._moving_shift else "fixed",
            to_reference=self._maps,
            median_shift=shift,
        )


def _background_step(
    before: _Grey, after: _Grey, mask: _Grey, to_original: float
) -> tuple[npt.NDArray[np.float64], float]:
    """Map from `after` back to `before` in original pixels, and how far the background moved as
    a fraction of the frame width. No movement when too few points can be followed."""
    unknown = np.eye(3), 0.0
    points = cv2.goodFeaturesToTrack(before, MAX_POINTS, 0.01, 8, mask=mask)
    if points is None or len(points) < MIN_POINTS:
        return unknown
    moved, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, points.copy())
    found = status[:, 0] == 1
    old, new = points[found, 0], moved[found, 0]
    if len(old) < MIN_POINTS:
        return unknown
    step, _ = cv2.estimateAffinePartial2D(
        new * to_original, old * to_original, method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_PX * to_original,
    )
    if step is None:
        return unknown
    distances = np.linalg.norm(new - old, axis=1)
    shift = float(np.quantile(distances, SHIFT_QUANTILE)) / before.shape[1]
    return np.vstack([step, [0.0, 0.0, 1.0]]), shift


def to_reference(
    motion: CameraMotion, frame_index: int, point: tuple[float, float]
) -> tuple[float, float]:
    """Map a point of a sampled frame into the first sampled frame of its shot."""
    a, b, tx, c, d, ty = motion.to_reference.get(frame_index, IDENTITY)
    x, y = point
    return a * x + b * y + tx, c * x + d * y + ty
