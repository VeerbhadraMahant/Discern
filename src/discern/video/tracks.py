"""Tracking: ByteTrack (supervision) over per-frame fused detections, box interpolation for
rendering, and embedding-based re-identification of fragmented tracks."""

import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import supervision as sv

from discern.config.settings import VideoThresholds
from discern.models.roles import Detection, Embedder
from discern.video.types import SampledFrame, Track, TrackCrop
from discern.vision.boxes import Box
from discern.vision.grouping import crop_box
from discern.vision.stats import laplacian_variance

MAX_CROPS = 3  # best crops kept per track (system-design 5.2 item 8)
SUPERVISION_FPS_REFERENCE = 30  # lost_track_buffer is expressed in frames at this frame rate
# ByteTrack links a box when 1 - IoU x score is at most this. Its default, 0.8, asks a detection
# scoring 0.3 for an IoU of 0.67, which fast or small road users miss at 10 frames per second.
MATCH_COST = 0.9
# Re-identification: how far from the expected place, in mean box sizes, a track may reappear.
# Looks alone do not tell road users apart: without this, 205 tracks of a busy junction became 80.
REID_MAX_DISTANCE = 0.5
# A camera that swings by more than this share of the frame width between two samples moves people
# past their own box, and none is linked. About half the width of a near pedestrian; the tracker's
# own motion model copes with less, and correcting every small step lost people it had followed.
FAST_PAN = 0.02
SPEED_FRAMES = 6  # sampled frames at the end of a track that give its last speed
EMBED_BATCH = 64


def _best_first(crops: Sequence[TrackCrop]) -> list[TrackCrop]:
    return sorted(crops, key=lambda c: -c.rank)[:MAX_CROPS]


@dataclass
class _Observations:
    frames: dict[int, Box] = field(default_factory=dict)
    timestamps: dict[int, float] = field(default_factory=dict)
    scores: dict[int, float] = field(default_factory=dict)
    labels: Counter[str] = field(default_factory=Counter)
    crops: list[TrackCrop] = field(default_factory=list)


class TrackBuilder:
    """Feed sampled frames in order with their fused detections (working-resolution boxes);
    `tracks()` returns tracks with boxes mapped back to original-frame coordinates."""

    def __init__(self, thresholds: VideoThresholds, sample_fps: float, crop_alpha: float) -> None:
        self._thresholds = thresholds
        self._fps = sample_fps
        self._alpha = crop_alpha
        self._observations: dict[tuple[int, bool, int], _Observations] = {}
        self._shot = 0
        self._panned = np.zeros(2)  # sum of the fast camera steps so far, working pixels
        self._trackers = self._new_trackers()

    def _new_trackers(self) -> dict[bool, sv.ByteTrack]:
        """People get their own tracker: a rider's box overlaps the vehicle's, and one tracker
        lets a track jump from one to the other."""
        return {is_person: self._new_tracker() for is_person in (False, True)}

    def _new_tracker(self) -> sv.ByteTrack:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # ByteTrack deprecated, kept to 0.30
            return sv.ByteTrack(
                track_activation_threshold=self._thresholds.track_activation_score,
                lost_track_buffer=round(
                    self._thresholds.track_lost_seconds * SUPERVISION_FPS_REFERENCE
                ),
                frame_rate=max(1, round(self._fps)),
                minimum_matching_threshold=MATCH_COST,
            )

    def new_shot(self) -> None:
        """A cut ends every open track; ids in the next shot are independent."""
        self._shot += 1
        self._trackers = self._new_trackers()

    def update(
        self,
        frame: SampledFrame,
        detections: Sequence[Detection],
        camera_step: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """`camera_step`: see `CameraMotionEstimator.update`."""
        if np.hypot(*camera_step) >= FAST_PAN * frame.size[0]:
            self._panned += camera_step
        for is_person in self._trackers:
            self._update(
                frame, [d for d in detections if (d.label == "person") == is_person], is_person
            )

    def _update(
        self, frame: SampledFrame, detections: Sequence[Detection], is_person: bool
    ) -> None:
        tracker = self._trackers[is_person]
        if not detections:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                tracker.update_with_detections(sv.Detections.empty())
            return
        boxes = np.array([tuple(d.box) for d in detections]) + np.tile(self._panned, 2)
        found = sv.Detections(
            xyxy=boxes.astype(np.float32),
            confidence=np.array([d.score for d in detections], np.float32),
            class_id=np.arange(len(detections)),  # carries the detection index through
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            tracked = tracker.update_with_detections(found)
        if tracked.tracker_id is None or tracked.class_id is None:
            return
        for tracker_id, index in zip(tracked.tracker_id, tracked.class_id, strict=True):
            det = detections[int(index)]
            obs = self._observations.setdefault(
                (self._shot, is_person, int(tracker_id)), _Observations()
            )
            original = frame.to_original(det.box)
            obs.frames[frame.index] = original
            obs.timestamps[frame.index] = frame.time
            obs.scores[frame.index] = det.score
            obs.labels[det.label] += 1
            crop = crop_box(frame.image, det.box, self._alpha)
            rank = det.box.area * det.score * laplacian_variance(crop)
            obs.crops = _best_first(
                [*obs.crops, TrackCrop(
                    frame_index=frame.index, time=frame.time, box=original, rank=rank,
                    image=crop.copy(),
                )]
            )

    def tracks(self) -> list[Track]:
        ordered = sorted(
            self._observations.values(), key=lambda o: min(o.timestamps.values())
        )
        return [
            Track(
                id=i,
                frames=o.frames,
                timestamps=o.timestamps,
                scores=o.scores,
                label=o.labels.most_common(1)[0][0],
                best_crops=o.crops,
            )
            for i, o in enumerate(ordered, start=1)
        ]


def _mean_embedding(embeddings: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    mean = embeddings.astype(np.float64).mean(axis=0)
    norm = float(np.linalg.norm(mean))
    return np.asarray(mean / norm if norm > 0 else mean)


def track_embeddings(
    tracks: Sequence[Track], embedder: Embedder
) -> list[npt.NDArray[np.float64]]:
    """One unit vector per track: the mean over its best crops. Every track needs a crop."""
    crops = [c.image for t in tracks for c in t.best_crops]
    embedded = [
        embedder.embed_images(crops[i : i + EMBED_BATCH])
        for i in range(0, len(crops), EMBED_BATCH)
    ]
    ends = np.cumsum([len(t.best_crops) for t in tracks])[:-1]
    return [_mean_embedding(e) for e in np.split(np.concatenate(embedded), ends)] if crops else []


def _centre(box: Box) -> npt.NDArray[np.float64]:
    return np.array([box.x1 + box.x2, box.y1 + box.y2]) / 2


def _reappears(lost: Track, found: Track) -> bool:
    """Whether `found` starts where `lost` ended, or where its last speed would have taken it."""
    last = sorted(lost.frames)[-SPEED_FRAMES:]
    end, start = lost.frames[last[-1]], found.frames[min(found.frames)]
    offset = _centre(start) - _centre(end)
    seconds = lost.timestamps[last[-1]] - lost.timestamps[last[0]]
    travelled = np.zeros(2)
    if seconds > 0:
        speed = (_centre(end) - _centre(lost.frames[last[0]])) / seconds
        travelled = speed * (found.t_start - lost.t_end)
    distance = min(np.linalg.norm(offset), np.linalg.norm(offset - travelled))
    size = (end.width + end.height + start.width + start.height) / 4
    return bool(distance <= REID_MAX_DISTANCE * size)


def merge_tracks(
    tracks: Sequence[Track],
    embedder: Embedder,
    thresholds: VideoThresholds,
    cuts: Sequence[float] = (),
) -> list[Track]:
    """Merge a track into an earlier one when the labels match, the gap between them is at most
    `reid_max_gap_seconds`, they do not overlap in time, none of the `cuts` (seconds) lies between
    them, it reappears where the earlier one was heading, and the cosine similarity of their mean
    crop embeddings is at least `reid_cosine`. The best earlier candidate wins."""
    chains: list[Track] = []
    ends: list[float] = []  # t_end of each chain
    embeddings: dict[int, npt.NDArray[np.float64]] = {}  # chain index -> embedding, when needed
    for track in sorted(tracks, key=lambda t: t.t_start):
        start = track.t_start
        candidates = [
            i
            for i, chain in enumerate(chains)
            if chain.label == track.label
            and 0 < start - ends[i] <= thresholds.reid_max_gap_seconds
            and not any(ends[i] < cut <= start for cut in cuts)
            and _reappears(chain, track)
        ]
        if not candidates:
            chains.append(track)
            ends.append(track.t_end)
            continue
        missing = [i for i in candidates if i not in embeddings]
        emb, *others = track_embeddings([track, *(chains[i] for i in missing)], embedder)
        embeddings.update(zip(missing, others, strict=True))
        best = max(candidates, key=lambda i: float(np.dot(embeddings[i], emb)))
        if float(np.dot(embeddings[best], emb)) < thresholds.reid_cosine:
            embeddings[len(chains)] = emb
            chains.append(track)
            ends.append(track.t_end)
            continue
        head = chains[best]
        chains[best] = head.model_copy(
            update={
                "frames": {**head.frames, **track.frames},
                "timestamps": {**head.timestamps, **track.timestamps},
                "scores": {**head.scores, **track.scores},
                "best_crops": _best_first([*head.best_crops, *track.best_crops]),
            }
        )
        ends[best] = track.t_end
        embeddings[best] = _mean_embedding(np.stack([embeddings[best], emb]))
    return chains
