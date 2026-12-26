"""Camera motion from sparse optical flow on the background (docs/road-safety.md section 3)."""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from discern.config.settings import RoadThresholds
from discern.road.schemas import IDENTITY, Affine, CameraKind, CameraMotion
from discern.video.types import SampledFrame
from discern.vision.boxes import Box

FLOW_WIDTH = 640  # flow runs on a grey copy this wide
MAX_POINTS = 400
MIN_POINTS = 12  # fewer matched background points say nothing about the camera
RANSAC_PX = 1.5  # inlier distance at FLOW_WIDTH
# The shift is this quantile over the points, not the median: far scenery, the dashboard and
# burnt-in text stand still while the camera moves.
SHIFT_QUANTILE = 0.75
ANCHOR_INLIERS = 0.5  # share of an anchor's points that must still match to keep using it
# A camera that moves for this long is moving, even if it then stops. Measured on real clips: fixed
# cameras shift up to 0.004 of the width per second, a hand-held standing phone 0.020, and cameras
# on moving vehicles 0.10 or more.
WINDOW_SECONDS = 2.0
MOVING_STEPS = 20  # measured steps (2 s at 10 a second) that show movement when most show nothing

_Grey = npt.NDArray[np.uint8]
_Points = npt.NDArray[np.float32]  # (n, 2), pixels at FLOW_WIDTH
_Matrix = npt.NDArray[np.float64]  # 3x3, original pixels


@dataclass(frozen=True)
class _View:
    time: float
    grey: _Grey
    points: _Points  # background corners to follow from here
    to_reference: _Matrix


def _background_corners(grey: _Grey, boxes: Sequence[Box], scale: float) -> _Points:
    mask = np.full(grey.shape, 255, np.uint8)
    for box in boxes:
        x1, y1, x2, y2 = (max(0, round(c * scale)) for c in box)
        mask[y1 : y2 + 1, x1 : x2 + 1] = 0
    corners = cv2.goodFeaturesToTrack(grey, MAX_POINTS, 0.01, 8, mask=mask)
    return np.asarray([] if corners is None else corners, np.float32).reshape(-1, 2)


def _follow(view: _View, grey: _Grey) -> tuple[_Points, _Points]:
    """The view's corners that are found again in `grey`: where they were, where they are."""
    if not len(view.points):
        return view.points, view.points
    moved, status, _ = cv2.calcOpticalFlowPyrLK(view.grey, grey, view.points, view.points.copy())
    found = np.asarray(status)[:, 0] == 1
    return view.points[found], np.asarray(moved, np.float32)[found]


def _fit(old: _Points, new: _Points, to_original: float, least: float) -> _Matrix | None:
    """Map from `new` back to `old` in original pixels, None with fewer than `least` inliers."""
    if len(old) < MIN_POINTS:
        return None
    step, inliers = cv2.estimateAffinePartial2D(
        new * to_original, old * to_original, method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_PX * to_original,
    )
    if step is None or np.count_nonzero(inliers) < least:
        return None
    return np.vstack([step, [0.0, 0.0, 1.0]])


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
        self._unmeasured = 0  # steps with too little background to follow
        self._maps: dict[int, Affine] = {}
        self.new_shot()

    def new_shot(self) -> None:
        """A cut: the next frame becomes the reference of the new shot."""
        self._previous: _View | None = None
        self._anchor: _View | None = None
        self._from_anchor = np.eye(3)  # maps the previous frame into the anchor

    def update(self, frame: SampledFrame, boxes: Sequence[Box]) -> tuple[float, float]:
        """Returns the step from where the centre of this frame is now to where it was in the
        frame before, in working pixels: (0, 0) at the start of a shot or when it is not known."""
        width, height = frame.size
        scale = min(1.0, FLOW_WIDTH / width)
        size = round(width * scale), round(height * scale)
        small = cv2.resize(frame.image, size, interpolation=cv2.INTER_AREA)
        grey = np.asarray(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), np.uint8)
        position = np.eye(3)
        back = np.eye(3)
        if self._previous is not None and self._anchor is not None:
            to_original = frame.original_size[0] / size[0]
            old, new = _follow(self._previous, grey)
            if len(old) >= MIN_POINTS:
                moved = np.linalg.norm(new - old, axis=1)
                shift = float(np.quantile(moved, SHIFT_QUANTILE)) / size[0]
                self._times.append(frame.time)
                self._shifts.append(shift / (frame.time - self._previous.time))
            else:
                self._unmeasured += 1
            # Matching an older anchor frame keeps errors from adding up step by step.
            step = _fit(
                *_follow(self._anchor, grey), to_original,
                least=ANCHOR_INLIERS * len(self._anchor.points),
            )
            if step is None:
                self._anchor, self._from_anchor = self._previous, np.eye(3)
                step = _fit(old, new, to_original, least=MIN_POINTS)
            step = np.eye(3) if step is None else step
            position = self._anchor.to_reference @ step
            back, self._from_anchor = np.linalg.inv(self._from_anchor) @ step, step
        self._maps[frame.index] = (*position[0].tolist(), *position[1].tolist())
        self._previous = _View(
            frame.time, grey, _background_corners(grey, boxes, scale), position
        )
        self._anchor = self._anchor or self._previous
        centre = np.array([*frame.original_size, 2.0]) / 2
        dx, dy, _ = (back @ centre - centre) * frame.scale_factor
        return float(dx), float(dy)

    def result(self) -> CameraMotion:
        shift = _busiest_window(self._times, self._shifts)
        kind: CameraKind = "moving" if shift > self._moving_shift else "fixed"
        few = len(self._times) < MOVING_STEPS  # a light that passed by
        if self._unmeasured > len(self._times) and (kind == "fixed" or few):  # may move unseen
            kind = "unknown"
        return CameraMotion(
            kind=kind,
            to_reference=self._maps,
            median_shift=shift,
        )


def to_reference(
    motion: CameraMotion, frame_index: int, point: tuple[float, float]
) -> tuple[float, float]:
    """Map a point of a sampled frame into the first sampled frame of its shot."""
    a, b, tx, c, d, ty = motion.to_reference.get(frame_index, IDENTITY)
    x, y = point
    return a * x + b * y + tx, c * x + d * y + ty
