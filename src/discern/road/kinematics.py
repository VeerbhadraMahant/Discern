"""Motion of road users from jittery boxes (docs/road-safety.md section 4): smoothed positions and
velocities in stabilised coordinates, and what moving vehicles teach about the road surface."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from discern.road.schemas import IDENTITY, MOTOR_VEHICLES, CameraMotion
from discern.video.types import Track

Floats = NDArray[np.floating]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]

SMOOTH_SECONDS = 0.5  # centred line fit: long enough to beat box jitter, short enough for braking
SIZE_SECONDS = 2.0  # sizes change slowly, so a long median hides brief occlusion
BORDER = 0.005  # a box within this fraction of the frame edge is cut off and its motion is not real
MIN_HEIGHT = 0.03  # of the frame height: jitter dominates the motion of anything smaller
RESHAPE = 0.5  # per second: width and height drifting apart faster than this means an occluder
CORE = 0.7  # central part of a footprint; box corners often lie beside the road user, not under it
GRID_COLUMNS = 128  # a metre of road depth is only a few pixels tall at a distance
ROAD_MIN_VEHICLES = 2  # one vehicle alone may have driven over a pavement
FLOW_AGREEMENT = 0.9  # length of the mean unit direction: below this the traffic in a cell is mixed


@dataclass(frozen=True, eq=False)
class Path:
    """A track's untruncated samples. `box`, `vel` and `size` are stabilised pixels (reference
    frame; on a moving camera at the scale of the current frame) and `growth` is their relative
    growth per second. `seen` is the smoothed box in frame pixels and `looming` its growth.
    `intact` marks the samples whose box kept its shape: elsewhere something covers or uncovers
    the road user and the motion of the box is not theirs."""

    id: int
    label: str
    frame: Ints
    t: Floats
    seen: Floats
    looming: Floats
    box: Floats
    vel: Floats
    size: Floats
    growth: Floats
    intact: Bools

    @property
    def speed(self) -> Floats:
        """Own lengths per second."""
        return np.asarray(np.hypot(self.vel[:, 0], self.vel[:, 1]) / self.size)

    @property
    def foot(self) -> Floats:
        """Bottom centre of the box."""
        return np.stack([(self.box[:, 0] + self.box[:, 2]) / 2, self.box[:, 3]], axis=1)


def build_path(track: Track, camera: CameraMotion, frame_size: tuple[int, int]) -> Path | None:
    width, height = frame_size
    frame = np.array(sorted(track.frames), dtype=np.int64)
    raw = np.array([track.frames[i] for i in frame], dtype=np.float64)
    t = np.array([track.timestamps[i] for i in frame], dtype=np.float64)
    mx, my = BORDER * width, BORDER * height
    ok = (raw[:, 0] > mx) & (raw[:, 1] > my) & (raw[:, 2] < width - mx) & (raw[:, 3] < height - my)
    ok &= raw[:, 3] - raw[:, 1] >= MIN_HEIGHT * height
    frame, raw, t = frame[ok], raw[ok], t[ok]
    enough = _window(t, SMOOTH_SECONDS)[2] >= 3
    frame, raw, t = frame[enough], raw[enough], t[enough]
    if len(t) < 3:
        return None
    seen, seen_rate = _line_fit(t, raw)
    stabilised, zoom = _stabilise(raw, frame, camera)
    box, rate = _line_fit(t, stabilised)
    if camera.kind == "moving":  # driving forward shrinks the reference frame without end
        box, rate = box / zoom[:, None], rate / zoom[:, None]
    # An occluder hides one side of a road user, which moves only the edge it covers. Real motion
    # moves both edges, so the smaller agreeing one is what is certain.
    vel = np.stack([agreed(rate[:, 0], rate[:, 2]), agreed(rate[:, 1], rate[:, 3])], axis=1)
    sizes = np.sqrt((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]))
    lo, hi, _ = _window(t, SIZE_SECONDS)
    walks = track.label == "person"
    looming_wide, looming_tall = _growth(seen, seen_rate)
    wide, tall = _growth(box, rate)
    return Path(
        id=track.id,
        label=track.label,
        frame=frame,
        t=t,
        seen=seen,
        # a walking person's width swings with every step
        looming=looming_tall if walks else np.minimum(looming_tall, looming_wide),
        box=box,
        vel=vel,
        size=np.array([np.median(sizes[a:b]) for a, b in zip(lo, hi, strict=True)]),
        growth=tall if walks else agreed(tall, wide),
        intact=np.abs(wide - tall) <= RESHAPE if not walks else np.ones(len(t), dtype=bool),
    )


def _growth(box: Floats, rate: Floats) -> tuple[Floats, Floats]:
    """Relative growth per second of the width and of the height."""
    wide, tall = ((rate[:, k + 2] - rate[:, k]) / (box[:, k + 2] - box[:, k]) for k in (0, 1))
    return wide, tall


def agreed(a: Floats, b: Floats) -> Floats:
    """The part of two rates that both share: the smaller one, or 0 if their signs differ."""
    smaller = np.where(np.abs(a) < np.abs(b), a, b)
    return np.where(a * b > 0, smaller, 0.0)


def _window(t: Floats, seconds: float) -> tuple[Ints, Ints, Ints]:
    """First and last-plus-one sample within half of `seconds` of each sample, and how many."""
    lo = np.searchsorted(t, t - seconds / 2 - 1e-6)
    hi = np.searchsorted(t, t + seconds / 2 + 1e-6)
    return lo, hi, hi - lo


def _line_fit(t: Floats, values: Floats) -> tuple[Floats, Floats]:
    """Value and slope at each sample of a straight line fitted to its neighbourhood."""
    lo, hi, n = _window(t, SMOOTH_SECONDS)

    def total(v: Floats) -> Floats:
        sums = np.concatenate([np.zeros((1, *v.shape[1:])), np.cumsum(v, axis=0)])
        return np.asarray(sums[hi] - sums[lo])

    s = t - t[0]
    mean_s, mean_v = total(s) / n, total(values) / n[:, None]
    spread = total(s * s) - n * mean_s**2
    slope = (total(s[:, None] * values) - (n * mean_s)[:, None] * mean_v) / np.maximum(
        spread, 1e-9
    )[:, None]
    return mean_v + slope * (s - mean_s)[:, None], slope


def _stabilise(raw: Floats, frame: Ints, camera: CameraMotion) -> tuple[Floats, Floats]:
    """Boxes in the reference frame and the scale of each map. A box is mapped by its bottom
    centre and scale, so a camera roll does not inflate it."""
    m = np.array([camera.to_reference.get(int(i), IDENTITY) for i in frame], dtype=np.float64)
    x, y = (raw[:, 0] + raw[:, 2]) / 2, raw[:, 3]
    cx, cy = m[:, 0] * x + m[:, 1] * y + m[:, 2], m[:, 3] * x + m[:, 4] * y + m[:, 5]
    zoom = np.sqrt(np.abs(m[:, 0] * m[:, 4] - m[:, 1] * m[:, 3]))
    half, tall = zoom * (raw[:, 2] - raw[:, 0]) / 2, zoom * (raw[:, 3] - raw[:, 1])
    return np.stack([cx - half, cy - tall, cx + half, cy], axis=1), zoom


def runs(mask: Bools, t: Floats, max_gap: float) -> list[tuple[int, int]]:
    """(first, last) indices of the stretches where `mask` holds, bridging gaps up to `max_gap`."""
    out: list[tuple[int, int]] = []
    for i in np.flatnonzero(mask):
        if out and t[i] - t[out[-1][1]] <= max_gap + 1e-6:
            out[-1] = (out[-1][0], int(i))
        else:
            out.append((int(i), int(i)))
    return out


class RoadMap:
    """What moving vehicles teach about the road (fixed camera): how many drove over each cell of
    a coarse grid, and in which direction."""

    def __init__(
        self,
        paths: Iterable[Path],
        hidden: dict[int, Bools],
        frame_size: tuple[int, int],
        moving: float,
    ) -> None:
        self.cell = frame_size[0] / GRID_COLUMNS
        self.shape = (int(np.ceil(frame_size[1] / self.cell)), GRID_COLUMNS)
        self.vehicles = np.zeros(self.shape, dtype=np.int64)
        self.flow = np.zeros((*self.shape, 2))
        self._own: dict[int, tuple[Bools, Floats]] = {}
        for p in paths:
            if p.label not in MOTOR_VEHICLES:
                continue
            # a vehicle whose wheels are hidden seems to stand further away than it does
            going = np.flatnonzero((p.speed >= moving) & ~hidden[p.id])
            direction = np.zeros((*self.shape, 2), dtype=np.float32)
            for i in going:
                direction[self.footprint(p.box[i])] += p.vel[i] / np.hypot(*p.vel[i])
            length = np.hypot(direction[..., 0], direction[..., 1])
            direction /= np.where(length > 0, length, 1.0)[..., None]
            self._own[p.id] = (length > 0, direction)
            self.vehicles += length > 0
            self.flow += direction

    def footprint(self, box: Floats) -> tuple[slice, slice]:
        """Cells under the core of the bottom quarter of a box."""
        x, half = (box[0] + box[2]) / 2, CORE * (box[2] - box[0]) / 2
        (r1, r2), (c1, c2) = (
            np.clip(np.array(ends) // self.cell, 0, n - 1).astype(int)
            for ends, n in zip(
                ((box[3] - (box[3] - box[1]) / 4, box[3]), (x - half, x + half)),
                self.shape,
                strict=True,
            )
        )
        return slice(r1, r2 + 1), slice(c1, c2 + 1)

    def cells(self, points: Floats) -> tuple[Ints, Ints]:
        """(row, column) of each point, clamped to the frame."""
        rc = np.clip(points[:, ::-1] // self.cell, 0, np.array(self.shape) - 1).astype(np.int64)
        return rc[:, 0], rc[:, 1]

    def others(self, track_id: int) -> tuple[Ints, Floats]:
        """Vehicle count and summed directions per cell, without this vehicle's own share."""
        if track_id not in self._own:
            return self.vehicles, self.flow
        been, direction = self._own[track_id]
        return self.vehicles - been, self.flow - direction


def by_frame(paths: Sequence[Path]) -> list[Ints]:
    """Positions in the concatenated samples of all paths, grouped by video frame."""
    frame = np.concatenate([p.frame for p in paths]) if paths else np.empty(0, dtype=np.int64)
    order = np.argsort(frame, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(frame[order])) + 1)


def build_paths(
    tracks: Sequence[Track], camera: CameraMotion, frame_size: tuple[int, int]
) -> list[Path]:
    built = (build_path(t, camera, frame_size) for t in tracks)
    return [p for p in built if p is not None]
