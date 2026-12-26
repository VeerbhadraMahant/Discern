"""Answer composition (system-design 5.5): the VLM phrases an answer from Facts only, a verifier
checks every number and timestamp in the text against Facts, and a deterministic template
replaces the text on any mismatch (Claude.md invariant 1). Answers about safety are written by code
alone: a rephrased one could turn "not checked" into "no"."""

import re
from collections.abc import Sequence

from discern.agent.llm_io import load_prompt, structured_call
from discern.agent.schemas import AnswerText
from discern.config.settings import Settings, load_settings
from discern.models.roles import VLM
from discern.query.schemas import Facts, TimeRange, TrackFact
from discern.road.schemas import EventKind
from discern.trace import TraceCollector

UNGROUNDED_LABEL = "Ungrounded (based on shot captions, not on verified detections):"
VERIFY_NODE = "answer.verify"
MAX_LISTED = 5  # tracks or events spelled out in one answer
MAX_NAMED = 2  # checks without a finding that an answer names one by one
EVENT_NAMES: dict[EventKind, tuple[str, str]] = {
    "possible_collision": ("possible collision", "possible collisions"),
    "near_miss": ("near miss", "near misses"),
    "no_helmet": ("two-wheeler with a bare-headed rider", "two-wheelers with bare-headed riders"),
    "overloaded_two_wheeler": ("overloaded two-wheeler", "overloaded two-wheelers"),
    "person_on_road": ("case of a person on the road", "cases of people on the road"),
    "wrong_way": ("vehicle going the wrong way", "vehicles going the wrong way"),
    "stopped_vehicle": ("stopped vehicle", "stopped vehicles"),
}
_IRREGULAR = {"person": "people", "bus": "buses", "lorry": "lorries"}

_CLOCK = re.compile(r"\b(\d+):(\d{2})(?::(\d{2}))?(\.\d+)?")
_DURATION = re.compile(r"(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|s)\b", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?![A-Za-z0-9_])")
_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
_TENS = "thirty forty fifty sixty seventy eighty ninety".split()
_WORDS |= {w: 10 * i for i, w in enumerate(_TENS, start=3)}
_WORDS |= {"hundred": 100, "none": 0, "both": 2, "couple": 2, "dozen": 12}
_WORD = re.compile(r"\b(" + "|".join(_WORDS) + r")\b", re.IGNORECASE)
_NO_ONE = re.compile(r"\bno[ -]one\b", re.IGNORECASE)  # a person, not the number 1
_DENIAL = re.compile(
    r"\b(?:no|not|none|never|nobody|nothing|cannot)\b|n['\u2019]t\b", re.IGNORECASE
)
# a track reference ("track 3", "tracks 1, 2 and 3", "#3") names an id, not a quantity
_TRACK_REF = re.compile(
    r"(?:\btracks?\s*#?|#)\d+(?:\s*(?:,|and|&)\s*(?:and\s*)?#?\d+(?!\d|\.\d))*", re.IGNORECASE
)


def format_time(t: float) -> str:
    return f"{t:.1f}s"


def _span(r: TimeRange) -> str:
    return f"{format_time(r.start)} to {format_time(r.end)}"


def _plural(name: str, n: int) -> str:
    name = name.replace("auto_rickshaw", "auto-rickshaw")
    if n == 1 or name in _IRREGULAR.values() or (name.endswith("s") and name != "bus"):
        return name
    return _IRREGULAR.get(name, f"{name}s")


def _join(parts: Sequence[str], word: str = "and") -> str:
    return f"{', '.join(parts[:-1])} {word} {parts[-1]}" if len(parts) > 1 else "".join(parts)


def _kinds(facts: Facts) -> str:
    return _join([f"{n} {_plural(kind, n)}" for kind, n in facts.kinds.items()])


def _seen(tracks: Sequence[TrackFact]) -> str:
    listed = "; ".join(
        f"track {t.track_id} ({_plural(t.label, 1)}) "
        + _span(TimeRange(start=t.t_start, end=t.t_end))
        for t in tracks[:MAX_LISTED]
    )
    return f"{listed}; and more" if len(tracks) > MAX_LISTED else listed


def facts_summary(facts: Facts) -> str:
    """The facts as plain lines, for the answer prompt."""
    lines = [
        f"Query type: {facts.query_type}",
        f"Grounded: {'yes' if facts.grounded else 'no'}",
        f"Targets: {', '.join(facts.targets) or 'none'}",
    ]
    if facts.count is not None:
        lines.append(f"Count: {facts.count}")
    if facts.matching:
        lines.append(f"Only those with: {facts.matching}")
    if facts.kinds:
        lines.append(f"Of which: {_kinds(facts)}")
    if facts.relation:
        lines.append(f"Relation: {facts.relation}")
    lines += [
        f"Track {t.track_id} ({_plural(t.label, 1)}): seen "
        + _span(TimeRange(start=t.t_start, end=t.t_end))
        for t in facts.tracks[:MAX_LISTED]
    ]
    if len(facts.tracks) > MAX_LISTED:
        lines.append("There are more tracks than the ones listed here.")
    lines += [
        f"Pair: track {p.subject_track} and track {p.object_track} while "
        + ", ".join(_span(r) for r in p.time_ranges)
        for p in facts.pairs
    ]
    lines += [f"Result {k}: {v} tracks" for k, v in facts.compared.items()]
    return "\n".join(lines)


def safety_answer(facts: Facts) -> str:
    """What the checks found, most urgent first, and which of them did not run and why."""
    window = f" between {_span(facts.time_ranges[0])}".replace(" to ", " and ") if (
        facts.time_ranges
    ) else ""
    lines = []
    found = [e.kind for e in facts.events]
    flagged = [
        f"{found.count(k)} {EVENT_NAMES[k][found.count(k) > 1]}" for k in dict.fromkeys(found)
    ]
    if flagged:
        lines.append(f"{_join(flagged)} {'was' if len(found) == 1 else 'were'} flagged{window}.")
    for i, event in enumerate(facts.events[:MAX_LISTED]):
        at = "Look first at" if i == 0 and len(found) > 1 else "At"
        doubt = " This one needs a person to look." if event.certainty == "review" else ""
        lines.append(f"{at} {format_time(event.t_peak)}: {event.reason}{doubt}")
    if len(found) > MAX_LISTED:
        lines.append("The report lists the rest.")
    clear = [c for c in facts.checks if c.ran and c.kind not in found]
    if len(clear) > MAX_NAMED:
        what = "Nothing else" if found else "Nothing"
        lines.append(f"{what} was flagged{window} by the checks that ran.")
    elif clear:
        names = _join([EVENT_NAMES[c.kind][0] for c in clear], "or")
        lines.append(f"No {names} was flagged{window}.")
    # a caveat matters next to its events, or when the question was about that check
    caveats = [c for c in facts.checks if c.ran and (c.kind in found or len(clear) <= MAX_NAMED)]
    lines += dict.fromkeys(c.reason for c in caveats if c.reason)
    skipped: dict[str, list[str]] = {}  # reason -> what was not checked
    for check in facts.checks:
        if not check.ran:
            skipped.setdefault(check.reason, []).append(EVENT_NAMES[check.kind][1])
    lines += [f"Not checked: {_join(names)}. {reason}" for reason, names in skipped.items()]
    return " ".join(lines)


def _nothing_found(facts: Facts) -> bool:
    return facts.query_type in ("count", "locate", "temporal") and not facts.count


def template_answer(facts: Facts, context: str = "") -> str:
    """Deterministic answer from Facts alone. Contains only numbers that Facts holds."""
    if facts.query_type == "safety":
        return safety_answer(facts)
    targets = " and ".join(_plural(t, facts.count or 0) for t in facts.targets) or "objects"
    if facts.matching:
        targets += f" with {facts.matching}"
    seen = _seen(facts.tracks)
    if facts.query_type == "describe":
        captions = context.replace("\n- ", " ").removeprefix("- ")
        return captions or "No shot captions are available, so I cannot describe the video."
    if facts.query_type == "relation":
        if not facts.pairs:
            return f"No pair matching {facts.relation or 'that relation'} was found."
        pairs = "; ".join(
            f"track {p.subject_track} and track {p.object_track} while "
            + ", ".join(_span(r) for r in p.time_ranges)
            for p in facts.pairs
        )
        return f"Found {len(facts.pairs)} pair(s) where {facts.relation}: {pairs}."
    if _nothing_found(facts):
        return f"No {targets} were found."
    if facts.query_type == "count":
        text = f"I counted {facts.count} {targets}"
        text += f": {_kinds(facts)}." if facts.kinds else "."
        return text + (f" {seen[0].upper()}{seen[1:]}." if seen else "")
    if facts.query_type == "refine":
        text = f"{facts.count} track(s) of {targets} remain."
        if facts.compared:
            text += " Counts: " + ", ".join(f"{k} has {v}" for k, v in facts.compared.items()) + "."
        return text + (f" {seen}." if seen else "")
    return f"Found {facts.count} {targets}: {seen}."


# ---- verifier ---------------------------------------------------------------------------------


def extract_numbers(text: str) -> tuple[list[float], list[float]]:
    """(times in seconds, plain numbers) found in `text`. Times are clock values like 1:05 and
    values with a unit like 3.2s or 4 seconds; plain numbers are digits and number words."""
    times: list[float] = []
    text = _NO_ONE.sub(" ", text)

    def clock(m: re.Match[str]) -> str:
        if m[3]:
            seconds = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        else:
            seconds = int(m[1]) * 60 + int(m[2])
        times.append(seconds + float(m[4] or 0))
        return " "

    def duration(m: re.Match[str]) -> str:
        value = float(m[1])
        times.append(value * 60 if m[2].lower().startswith("m") else value)
        return " "

    rest = _DURATION.sub(duration, _CLOCK.sub(clock, text))
    numbers = [float(n) for n in _NUMBER.findall(rest)]
    numbers += [float(_WORDS[w.lower()]) for w in _WORD.findall(rest)]
    return times, numbers


def _allowed(facts: Facts) -> tuple[list[float], set[int], set[int]]:
    """(times, quantities, track ids) the answer may mention. A track id is only valid as a track
    reference, so it does not make the same number a valid count."""
    ranges = [TimeRange(start=t.t_start, end=t.t_end) for t in facts.tracks] + facts.time_ranges
    times = [x for r in ranges for x in (r.start, r.end, r.end - r.start)]
    quantities = {*facts.compared.values(), *facts.kinds.values()}
    if facts.pairs:  # no pairs must not make "zero" a valid claim
        quantities |= {len(facts.pairs), len(facts.tracks)}
    if facts.count is not None:
        quantities.add(facts.count)
    ids = {t.track_id for t in facts.tracks}
    ids |= {p.subject_track for p in facts.pairs} | {p.object_track for p in facts.pairs}
    return times, quantities, ids


def verify(text: str, facts: Facts, tolerance: float) -> list[str]:
    """Mismatches between the numbers and times in `text` and `facts`; empty means verified.
    An ungrounded answer has no facts, so it may contain no numbers or times at all."""
    allowed_times, allowed_numbers, allowed_ids = (
        _allowed(facts) if facts.grounded else ([], set(), set())
    )
    ids = [int(n) for ref in _TRACK_REF.findall(text) for n in re.findall(r"\d+", ref)]
    times, numbers = extract_numbers(_TRACK_REF.sub(" ", text))
    problems = [f"track {i} is not in the facts" for i in ids if i not in allowed_ids]
    problems += [
        f"time {t:g}s is not in the facts"
        for t in times
        if not any(abs(t - a) <= tolerance for a in allowed_times)
    ]
    problems += [
        f"number {n:g} is not in the facts"
        for n in numbers
        if not any(abs(n - a) < 1e-9 for a in allowed_numbers)
    ]
    # "No motorcycles were seen" holds no number to compare; "no" may answer a comparison
    if facts.count and not facts.compared and _DENIAL.search(text):
        problems.append(f"it says no, but the facts count {facts.count}")
    return problems


def verifier_counts(trace: TraceCollector) -> tuple[int, int]:
    """(passed, fell back to the template) over all answers verified in this trace."""
    events = [e for e in trace.events if e.node == VERIFY_NODE]
    fallbacks = sum(e.fallback_used for e in events)
    return len(events) - fallbacks, fallbacks


def compose_answer(
    vlm: VLM,
    trace: TraceCollector,
    question: str,
    facts: Facts,
    context: str = "",
    settings: Settings | None = None,
) -> str:
    """Phrase an answer from Facts, verify it, and fall back to the template on any mismatch.
    Ungrounded answers carry `UNGROUNDED_LABEL`."""
    settings = settings or load_settings()
    template = template_answer(facts, context)
    # a detector can miss things: "none were found" must not be rephrased as "there are none"
    if facts.query_type == "safety" or _nothing_found(facts):
        return template
    text = structured_call(
        vlm,
        load_prompt("answer"),
        {"question": question, "facts": facts_summary(facts), "context": context or "none"},
        AnswerText,
        lambda: AnswerText(answer=template),
        trace,
    ).answer.strip()
    problems = verify(text, facts, settings.thresholds.query.time_tolerance_seconds)
    with trace.span(VERIFY_NODE) as span:
        span.input_summary = f"answer={text[:80]}"
        if problems:
            span.fallback_used = True
            span.decision = "fallback to template"
            span.rationale = "; ".join(problems)
            text = template
        else:
            span.decision = "pass"
    return text if facts.grounded else f"{UNGROUNDED_LABEL} {text}"
