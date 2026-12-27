"""People on the road as the vision model sees them (docs/road-safety.md section 4).

The rule in `events` only knows the road where vehicles drove past a fixed camera, and the strip
ahead of a moving one. For people on foot whom it did not flag, the model says where they stand in
single pictures; code picks the pictures and turns the answers into times. Such a flag is always
for review.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw

from discern.agent.llm_io import load_prompt, structured_call
from discern.agent.schemas import PlaceCheck
from discern.models.roles import VLM, Image
from discern.road.events import people_on_foot, stay_events
from discern.road.kinematics import Path, build_paths, runs
from discern.road.schemas import CameraMotion, Check, Rider, SafetyEvent
from discern.trace import TraceCollector
from discern.video.io import NATIVE_SIZE, iter_sampled_frames
from discern.video.pipeline import VideoIngest
from discern.video.types import SampledFrame, Track
from discern.vision.boxes import Box, scale

STRETCH_SECONDS = 6.0  # somebody seen for longer is asked about once per stretch of this length
MAX_QUESTIONS = 16  # per clip, nearest people first: a hosted call that runs too long is stopped
PARTS = 3  # of a stretch, each judged by the picture in its middle
REACH = 3.0  # own heights of street shown to each side: the ground around the feet tells the place
LEAST_VIEW = 0.25  # of the frame height, for people far away
LONG_SIDE_PX = 640
ONLY_SEEN = "Only the vision model saw this, and it is sometimes wrong, so watch the moment."
ONLY_LOOKED = "Only the vision model looked for people on the road here."
SKIPPED = "The vision model did not judge {} of {} further moments with people on foot."


@dataclass
class PeopleWatch:
    """What the model saw: (start, end, track id, likely) of each stay on the road."""

    stays: list[tuple[float, float, int, bool]] = field(default_factory=list)
    stretches: int = 0  # moments with people on foot that the rule did not flag
    judged: int = 0


def _stretches(
    people: Sequence[Path], flagged: Sequence[tuple[float, float]], least: float
) -> list[tuple[Path, int, int]]:
    """(who, first sample, last sample) of the times without a flag, nearest people first."""
    out = []
    for p in people:
        free = np.array([not any(a <= t <= b for a, b in flagged) for t in p.t])
        for first, last in runs(free, p.t, max_gap=1.0):
            seconds = p.t[last] - p.t[first]
            if seconds < least:
                continue
            parts = int(np.ceil(seconds / STRETCH_SECONDS))
            at = np.searchsorted(p.t, np.linspace(p.t[first], p.t[last], parts + 1) - 1e-6)
            out += [(p, int(a), int(b)) for a, b in zip(at[:-1], at[1:], strict=True)]
    height = {p.id: float(np.median(p.seen[:, 3] - p.seen[:, 1])) for p in people}
    return sorted(out, key=lambda s: -height[s[0].id])


def _marked(frame: SampledFrame, box: Box) -> Image:
    """The person in a red box, with the street around them."""
    x1, y1, x2, y2 = scale(box, frame.scale_factor, frame.scale_factor)
    (width, height), tall = frame.size, max(y2 - y1, 1.0)
    line = max(2, round(tall / 60))
    picture = PILImage.fromarray(frame.image)
    ImageDraw.Draw(picture).rectangle(
        (x1 - line, y1 - line, x2 + line, y2 + line), outline="red", width=line
    )
    x, y, half = (x1 + x2) / 2, (y1 + y2) / 2, max(REACH * tall, LEAST_VIEW * height)
    crop = picture.crop((
        int(max(0, x - half)), int(max(0, y - 0.75 * half)),
        int(min(width, x + half)), int(min(height, y + 0.75 * half)),
    ))
    zoom = LONG_SIDE_PX / max(crop.size)
    size = round(crop.width * zoom), round(crop.height * zoom)
    return np.asarray(crop.resize(size, PILImage.Resampling.LANCZOS))


def watch_people(
    ingest: VideoIngest,
    tracks: Sequence[Track],
    riders: Sequence[Rider],
    camera: CameraMotion,
    events: Sequence[SafetyEvent],
    vlm: VLM,
    trace: TraceCollector,
) -> PeopleWatch:
    """Ask about everybody on foot at the times that have no flag yet."""
    size = ingest.info.width, ingest.info.height
    least = ingest.settings.thresholds.road.person_on_road_seconds
    people = people_on_foot(build_paths(tracks, camera, size), riders, camera)
    flagged = [(e.t_start, e.t_end) for e in events if e.kind == "person_on_road"]
    stretches = _stretches(people, flagged, least)
    watch = PeopleWatch(stretches=len(stretches))
    edges = [np.linspace(p.t[a], p.t[b], PARTS + 1) for p, a, b in stretches[:MAX_QUESTIONS]]
    samples = [
        [int(np.abs(p.t - middle).argmin()) for middle in (e[:-1] + e[1:]) / 2]
        for (p, _, _), e in zip(stretches, edges, strict=False)
    ]
    boxes = {t.id: t.frames for t in tracks}
    wanted: dict[int, list[tuple[int, int]]] = {}  # frame -> (stretch, part)
    for k, at in enumerate(samples):
        for part, i in enumerate(at):
            wanted.setdefault(int(stretches[k][0].frame[i]), []).append((k, part))
    pictures: dict[tuple[int, int], Image] = {}
    fps = ingest.settings.profile.sample_fps
    for frame in iter_sampled_frames(ingest.path, fps, NATIVE_SIZE, only=wanted):
        for k, part in wanted[frame.index]:
            pictures[k, part] = _marked(frame, boxes[stretches[k][0].id][frame.index])

    prompt, asked = load_prompt("place_check"), 0

    def place(k: int, part: int) -> str:
        nonlocal asked
        repeated = part != 1 and samples[k][part] == samples[k][1]  # nobody was seen in between
        if repeated or (k, part) not in pictures or asked == MAX_QUESTIONS:
            return "unclear"
        asked += 1
        p, i = stretches[k][0], samples[k][part]
        about = {"person": p.id, "seconds": f"{p.t[i]:.1f}"}  # for the trace
        shown = [pictures[k, part]]
        answer = structured_call(vlm, prompt, about, PlaceCheck, PlaceCheck, trace, shown)
        return "off_road" if answer.on_a_vehicle else answer.place

    for k, edge in enumerate(edges):
        middle = place(k, 1)  # no two neighbouring parts are on the road without it
        sides = [place(k, 0), place(k, 2)] if middle == "road" else []
        before, after = (side == "road" for side in sides or ("", ""))
        start, end = float(edge[0 if before else 1]), float(edge[3 if after else 2])
        stayed = (before or after) and end - start >= least
        if stayed:
            watch.stays.append((start, end, stretches[k][0].id, False))
        watch.judged += stayed or "unclear" not in (middle, *sides)
    return watch


def with_people(
    events: Sequence[SafetyEvent], checks: Sequence[Check], watch: PeopleWatch
) -> tuple[list[SafetyEvent], list[Check]]:
    """Add what the model saw to the results of the rule."""
    seen = [
        e.model_copy(update={"reason": f"{e.reason} {ONLY_SEEN}"})
        for e in stay_events(watch.stays)
    ]
    merged = sorted([*events, *seen], key=lambda e: e.t_start)
    left = watch.stretches - watch.judged

    def noted(check: Check) -> Check:
        looked = watch.judged > 0
        notes = [check.reason]
        if looked and not check.ran:
            notes.append(ONLY_LOOKED)
        if left:
            notes.append(SKIPPED.format(left, watch.stretches))
        reason = " ".join(filter(None, notes))
        return check.model_copy(update={"ran": check.ran or looked, "reason": reason})

    return [e.model_copy(update={"id": i}) for i, e in enumerate(merged, start=1)], [
        noted(c) if c.kind == "person_on_road" else c for c in checks
    ]
