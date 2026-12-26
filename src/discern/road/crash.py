"""Crashes as the vision model sees them (docs/road-safety.md section 4).

The rules in `contact` need both road users tracked up to the moment they touch, and a crash is
where tracking fails: people fall, cars spin, the view shakes. So the model also looks at every two
seconds of a clip. It only says whether and in which frame something is hit; code picks the frames
and turns the answer into a time. Such a flag is always for review.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw

from discern.agent.llm_io import Prompt, load_prompt, structured_call
from discern.agent.schemas import CrashCheck, WreckCheck
from discern.models.roles import VLM, Image
from discern.road.contact import SAME_SITUATION
from discern.road.schemas import Check, SafetyEvent
from discern.trace import TraceCollector
from discern.video.io import decode_limit, is_image, iter_sampled_frames
from discern.video.pipeline import VideoIngest
from discern.video.types import SampledFrame

FRAMES = 6  # per question
PER_SECOND = 2.5  # so one question covers two seconds
STEP = 2  # frames between questions: a crash seen by one window was missed by its neighbours
LONG_SIDE_PX = 640
REASON = (
    "The vision model saw something being hit here. It does not say which road users were "
    "involved, and it is sometimes wrong, so watch the moment."
)
UNSAID = "Something is hit."  # the claim to doubt when a hit comes without a description
ONLY_SEEN = "Only the vision model looked for collisions here."
UNANSWERED = "The vision model could not judge {} of {} moments, so a crash may be missed."


@dataclass
class CrashWatch:
    """What the model saw: (start, end, moment of contact) of each hit, in time order."""

    hits: list[tuple[float, float, float]] = field(default_factory=list)
    asked: int = 0
    unanswered: int = 0


def _numbered(image: Image, number: int) -> Image:
    picture = PILImage.fromarray(image)
    ImageDraw.Draw(picture).text(
        (6, 4), str(number), fill="red", font_size=28, stroke_width=2, stroke_fill="white"
    )
    return np.asarray(picture)


def _starts(count: int) -> list[int]:
    last = max(0, count - FRAMES)
    return sorted({*range(0, last, STEP), last})


def watch_for_crashes(
    ingest: VideoIngest,
    vlm: VLM,
    trace: TraceCollector,
    progress: Callable[[float], None] = lambda fraction: None,
) -> CrashWatch:
    """Ask about every window of every shot. A reported hit is asked about once more, as a claim to
    doubt, with the hit in the middle of the frames. Then the first picture is judged alone: a
    wreck in it is from an earlier crash. An image shows no movement: it is not asked."""
    watch = CrashWatch()
    if is_image(ingest.path):
        return watch
    # shortcut: every frame stays in memory, about 1 GB for 10 minutes; stream them for longer clips
    shots: dict[int, list[SampledFrame]] = {}
    for frame in iter_sampled_frames(
        ingest.path, PER_SECOND, LONG_SIDE_PX, decode_limit(ingest.settings)
    ):
        shots.setdefault(ingest.shot_at(frame.time).id, []).append(frame)

    def contact(prompt: Prompt, window: Sequence[SampledFrame], claim: str) -> CrashCheck:
        seconds = window[-1].time - window[0].time
        answer = structured_call(
            vlm,
            prompt,
            {"n": len(window), "seconds": f"{seconds:.1f}", "claim": claim or UNSAID},
            CrashCheck,
            CrashCheck,
            trace,
            [_numbered(frame.image, i) for i, frame in enumerate(window, start=1)],
        )
        # a hit without a usable frame number is taken to be in the middle
        number = min(max(answer.hit_frame or 0, 0) or len(window) // 2 + 1, len(window))
        # contact in frame 1 is what an earlier window saw
        return answer.model_copy(update={"hit": answer.hit and number > 1, "hit_frame": number})

    def wrecked(frame: SampledFrame) -> bool:
        before = load_prompt("crash_before")
        answer = structured_call(vlm, before, {}, WreckCheck, WreckCheck, trace, [frame.image])
        return answer.crashed

    look, doubt = load_prompt("crash_check"), load_prompt("crash_confirm")
    windows = [(f, i) for f in shots.values() if len(f) > 1 for i in _starts(len(f))]
    for frames, i in windows:
        window = frames[i : i + FRAMES]
        answer = contact(look, window, "")
        if answer.hit:
            at = i + (answer.hit_frame or 1) - 1
            first = min(max(0, at - FRAMES // 2), max(0, len(frames) - FRAMES))
            answer = contact(doubt, frames[first : first + FRAMES], answer.what_happens)
            if answer.hit and not wrecked(window[0]):
                _add(watch.hits, window[0].time, window[-1].time, frames[at].time)
        watch.asked += 1
        watch.unanswered += not (answer.hit or answer.what_happens)
        progress(watch.asked / len(windows))
    return watch


def _add(hits: list[tuple[float, float, float]], start: float, end: float, at: float) -> None:
    """Neighbouring windows that show a hit are one situation, dated by the first."""
    if hits and start <= hits[-1][1] + SAME_SITUATION:
        start, _, at = hits.pop()
    hits.append((start, end, at))


def with_crashes(
    events: Sequence[SafetyEvent], checks: Sequence[Check], watch: CrashWatch
) -> tuple[list[SafetyEvent], list[Check]]:
    """Add what the model saw. A collision that was also measured keeps its measurements."""
    measured = [e for e in events if e.kind == "possible_collision"]
    seen = [
        SafetyEvent(
            id=0, kind="possible_collision", certainty="review", t_start=start, t_end=end,
            t_peak=at, track_ids=[], reason=REASON,
        )
        for start, end, at in watch.hits
        if not any(
            m.t_start <= end + SAME_SITUATION and start <= m.t_end + SAME_SITUATION
            for m in measured
        )
    ]
    merged = sorted([*events, *seen], key=lambda e: e.t_start)
    looked = watch.asked > watch.unanswered
    checked = [
        c.model_copy(
            update={
                "ran": c.ran or looked,
                "reason": " ".join(
                    note
                    for note, applies in (
                        (c.reason, c.reason),
                        (ONLY_SEEN, looked and not c.ran),
                        (UNANSWERED.format(watch.unanswered, watch.asked), watch.unanswered),
                    )
                    if applies
                ),
            }
        )
        if c.kind == "possible_collision" else c
        for c in checks
    ]
    return [e.model_copy(update={"id": i}) for i, e in enumerate(merged, start=1)], checked
