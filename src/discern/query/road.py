"""Questions about road users and safety, answered from the safety report without new detection
(docs/road-safety.md section 5)."""

import re
from collections.abc import Sequence

from discern.query.schemas import TimeRange
from discern.road.schemas import (
    MOTOR_VEHICLES,
    Check,
    EventKind,
    SafetyEvent,
    SafetyReport,
)
from discern.video.types import Track

# A track's kind is its road class, except that a person is a pedestrian or a rider.
PEDESTRIAN = "pedestrian"
MOTORCYCLIST, CYCLIST = "motorcycle rider", "bicycle rider"
RIDERS = {MOTORCYCLIST, CYCLIST}
PEOPLE = {PEDESTRIAN, *RIDERS}
TWO_WHEELERS = {"motorcycle", "bicycle"}
VEHICLES = {*MOTOR_VEHICLES, "bicycle"}

# Everyday word, singular -> kinds. Words that say more than the detector can tell ("taxi", "van",
# "child", "cow") are left out on purpose: they go to the open-vocabulary detectors.
WORDS: dict[str, set[str]] = {
    **dict.fromkeys(("person", "people", "human", "someone", "somebody", "anyone"), PEOPLE),
    **dict.fromkeys(("pedestrian", "walker", "person walking", "person on foot"), {PEDESTRIAN}),
    **dict.fromkeys(("rider", "two wheeler rider"), RIDERS),
    **dict.fromkeys(("motorcyclist", "biker", "motorcycle rider", "bike rider"), {MOTORCYCLIST}),
    **dict.fromkeys(("cyclist", "bicyclist", "bicycle rider"), {CYCLIST}),
    **dict.fromkeys(("bike", "two wheeler", "2 wheeler"), TWO_WHEELERS),
    **dict.fromkeys(
        ("motorcycle", "motorbike", "motor bike", "scooter", "scooty", "moped"), {"motorcycle"}
    ),
    **dict.fromkeys(("bicycle", "cycle", "push bike", "pushbike"), {"bicycle"}),
    **dict.fromkeys(("car", "automobile", "motorcar"), {"car"}),
    **dict.fromkeys(
        ("auto", "auto rickshaw", "autorickshaw", "rickshaw", "tuk tuk", "tuktuk", "three wheeler",
         "3 wheeler"),
        {"auto_rickshaw"},
    ),
    **dict.fromkeys(("bus", "coach"), {"bus"}),
    **dict.fromkeys(("truck", "lorry"), {"truck"}),
    "animal": {"animal"},
    **dict.fromkeys(("vehicle", "traffic"), VEHICLES),
    "motor vehicle": set(MOTOR_VEHICLES),
    "road user": {*PEOPLE, *VEHICLES, "animal"},
}

# What a question may call each check. Any of these makes it a question about the report's events,
# whatever the parser made of it: searching the picture for a "near miss" would find nothing and
# answer "no" to something that may never have been checked.
_THING = r"(?! (barrier|bollard|cone|cushion|fence|guard|jacket|net|rail|sign|vest)s?\b)"
_CROSSING = r"jaywalk\w*|(cross\w*|across) the (road|street|carriageway)"
CHECK_WORDS: dict[EventKind, str] = {
    "possible_collision": rf"collisions?|collid\w+|crash\w*{_THING}|accidents?|hits?",
    "near_miss": r"near[- ]?miss(es)?|close calls?|nearly (hit|collided|crashed)",
    "no_helmet": r"helmets?|helmetless|bare[- ]?head\w*",
    "overloaded_two_wheeler": r"overload\w*|tripl\w+|too many (people|riders|persons)",
    "person_on_road": rf"{_CROSSING}|(on|onto|in) the (road|street|carriageway)",
    "wrong_way": r"wrong[- ](way|side|direction|lane)|against (the )?(traffic|flow)",
    "stopped_vehicle": r"stopped|stalled|broken[- ]?down|stationary",
}
SAFETY_WORDS = (
    rf"danger\w*|unsafe|safe|safety{_THING}|safely|risk\w*|hazard\w*|violations?|incidents?|"
    r"look at first|worth (a look|looking|checking)|flagged"
)
# "on the road" alone only says where things are ("how many cars are on the road?"), and "how many
# people are on the road?" asks for a count
_ON_ROAD_NEEDS = r"person|people|pedestrians?|any(one|body)|some(one|body)|who|walk\w*|jaywalk\w*"


def _words(text: str) -> str:
    return " ".join(re.sub(r"[-_]", " ", text.lower()).split())


def _kinds(target: str) -> set[str] | None:
    """The kinds an everyday word stands for, or None when the report does not tell them apart."""
    word = re.sub(r"^(a|an|the|any|all|every|other) ", "", _words(target))
    singulars = [word, word.removesuffix("s"), word.removesuffix("es")]
    if word.endswith("ies"):
        singulars.append(word[:-3] + "y")
    return next((WORDS[s] for s in singulars if s in WORDS), None)


def _named(pattern: str, question: str) -> bool:
    return re.search(rf"\b({pattern})\b", question, re.IGNORECASE) is not None


def asked_checks(question: str) -> list[EventKind] | None:
    """The checks a question names, all of them for a general safety question (an empty list), or
    None when it is about something else."""
    named = [k for k, words in CHECK_WORDS.items() if _named(words, question)]
    counted = _named("how many|number of|count", question) and not _named(_CROSSING, question)
    if "person_on_road" in named and (counted or not _named(_ON_ROAD_NEEDS, question)):
        named.remove("person_on_road")
    if named:
        return named
    return [] if _named(SAFETY_WORDS, question) else None


def road_tracks(report: SafetyReport, targets: Sequence[str]) -> tuple[list[Track], list[str]]:
    """(the report's tracks that the targets name, the targets the report cannot answer)."""
    wanted: set[str] = set()
    rest: list[str] = []
    for target in targets:
        kinds = _kinds(target)
        if kinds is None:
            rest.append(target)
        else:
            wanted |= kinds
    label = {t.id: t.label for t in report.tracks}
    kind = {i: PEDESTRIAN if name == "person" else name for i, name in label.items()}
    for rider in report.riders:
        kind |= dict.fromkeys(rider.person_tracks, f"{label[rider.vehicle_track]} rider")
    return [t for t in report.tracks if kind[t.id] in wanted], rest


def distinct(report: SafetyReport | None, tracks: Sequence[Track]) -> int:
    """How many road users these tracks are. The track of a rider often breaks into pieces, so the
    people on one two-wheeler count as the number voted for it."""
    left = {t.id for t in tracks}
    count = 0
    for rider in report.riders if report else ():
        aboard = left.intersection(rider.person_tracks)
        count += min(rider.riders, len(aboard))
        left -= aboard
    return count + len(left)


def safety_findings(
    report: SafetyReport, kinds: Sequence[EventKind], window: TimeRange | None
) -> tuple[list[SafetyEvent], list[Check]]:
    """The events of the asked checks (every check when none is named), most urgent first, and
    whether each of those checks ran."""
    checks = [c for c in report.checks if not kinds or c.kind in kinds]
    order = {c.kind: i for i, c in enumerate(checks)}
    events = [
        e
        for e in report.events
        if e.kind in order
        and (window is None or (e.t_start <= window.end and e.t_end >= window.start))
    ]
    return sorted(events, key=lambda e: (e.certainty != "likely", order[e.kind], e.t_peak)), checks
