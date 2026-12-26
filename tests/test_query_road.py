"""Questions answered from the safety report: everyday words, counts of people, safety events."""

import pytest

from discern.agent.nodes.query_parse import needs_no_model, query_parse
from discern.models.fakes import FakeVLM
from discern.query.answer import safety_answer, template_answer, verify
from discern.query.executors import execute
from discern.query.road import asked_checks, distinct, road_tracks
from discern.query.schemas import ConversationState, Facts, QueryPlan, TimeRange
from discern.road.schemas import CameraMotion, Check, EventKind, Rider, SafetyEvent, SafetyReport
from discern.trace import TraceCollector
from tests.query_fakes import SpyProvider, make_services, make_track, still

KINDS: tuple[EventKind, ...] = (
    "possible_collision",
    "near_miss",
    "no_helmet",
    "overloaded_two_wheeler",
    "person_on_road",
    "wrong_way",
    "stopped_vehicle",
)
BOX = (10.0, 10.0, 30.0, 40.0)
SKIPPED = "The camera moves too much, so this could not be measured."
CAVEAT = "Distances are estimates."


def event(event_id: int, kind: EventKind, certainty: str, t: float, tracks: list[int]
          ) -> SafetyEvent:
    return SafetyEvent.model_validate(
        {
            "id": event_id, "kind": kind, "certainty": certainty, "t_start": t, "t_end": t + 1,
            "t_peak": t + 0.5, "track_ids": tracks, "reason": f"Reason {kind}.",
        }
    )


def make_report(**changes: object) -> SafetyReport:
    """Tracks: 1 motorcycle ridden by 2 and 3 (and 4, a broken piece of 3), 5 a pedestrian, 6 and
    7 cars, 8 an auto-rickshaw, 9 a bicycle ridden by 10, 11 a truck."""
    labels = {
        1: "motorcycle", 2: "person", 3: "person", 4: "person", 5: "person", 6: "car", 7: "car",
        8: "auto_rickshaw", 9: "bicycle", 10: "person", 11: "truck",
    }
    report = SafetyReport(
        duration=10.0, fps=25.0, width=200, height=100, analysed_fps=10.0,
        camera=CameraMotion(kind="fixed"), shots=[], plans={},
        tracks=[make_track(i, label, still(BOX, 4)) for i, label in labels.items()],
        riders=[
            Rider(vehicle_track=1, person_tracks=[2, 3, 4], riders=2, frames_seen=9),
            Rider(vehicle_track=9, person_tracks=[10], riders=1, frames_seen=9),
        ],
        counts={},
        checks=[Check(kind=k, ran=True) for k in KINDS],
        events=[
            event(1, "stopped_vehicle", "likely", 1.0, [6]),
            event(2, "near_miss", "review", 3.0, [5, 7]),
            event(3, "near_miss", "likely", 6.0, [1, 6]),
        ],
    )
    return report.model_copy(update=changes)


REPORT = make_report()


def with_check(kind: EventKind, ran: bool, reason: str, **changes: object) -> SafetyReport:
    checks = [
        Check(kind=k, ran=ran, reason=reason) if k == kind else Check(kind=k, ran=True)
        for k in KINDS
    ]
    return make_report(checks=checks, **changes)


# ---- everyday words ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word", "ids"),
    [
        ("people", [2, 3, 4, 5, 10]),
        ("Person", [2, 3, 4, 5, 10]),
        ("pedestrians", [5]),
        ("riders", [2, 3, 4, 10]),
        ("motorcyclist", [2, 3, 4]),
        ("cyclists", [10]),
        ("autos", [8]),
        ("auto-rickshaw", [8]),
        ("tuk-tuks", [8]),
        ("scooters", [1]),
        ("bikes", [1, 9]),
        ("two-wheelers", [1, 9]),
        ("bicycle", [9]),
        ("lorries", [11]),
        ("the cars", [6, 7]),
        ("buses", []),
        ("vehicles", [1, 6, 7, 8, 9, 11]),
        ("road users", list(range(1, 12))),
    ],
)
def test_everyday_words_name_report_tracks(word: str, ids: list[int]) -> None:
    tracks, rest = road_tracks(REPORT, [word])
    assert [t.id for t in tracks] == ids and rest == []


@pytest.mark.parametrize("word", ["taxi", "traffic light", "cow", "red umbrella", "child"])
def test_words_the_report_cannot_answer_are_left_for_a_search(word: str) -> None:
    assert road_tracks(REPORT, [word]) == ([], [word])


def test_people_on_one_bike_count_as_the_number_voted_for_it() -> None:
    people, _ = road_tracks(REPORT, ["people"])
    assert len(people) == 5 and distinct(REPORT, people) == 4  # 2 on the motorcycle, 1, 1
    assert distinct(REPORT, [t for t in people if t.id == 3]) == 1


def test_a_count_reuses_report_tracks_and_searches_only_for_the_rest() -> None:
    provider = SpyProvider({"umbrella": [make_track(50, "umbrella", still(BOX, 2))]})
    services = make_services(FakeVLM([]), provider, report=REPORT)
    plan = QueryPlan(query_type="count", targets=["car"])
    facts = execute(plan, services, ConversationState()).facts
    assert facts.count == 2 and provider.calls == []
    plan = QueryPlan(query_type="count", targets=["car", "umbrella"])
    facts = execute(plan, services, ConversationState()).facts
    assert facts.count == 3 and facts.kinds == {"car": 2, "umbrella": 1}
    assert provider.calls == [(("umbrella",), False)]


def test_the_number_of_tracks_is_not_an_accepted_count_of_people() -> None:
    services = make_services(FakeVLM([]), SpyProvider({}), report=REPORT)
    plan = QueryPlan(query_type="count", targets=["people"])
    facts = execute(plan, services, ConversationState()).facts
    assert facts.count == 4 and verify(template_answer(facts), facts, 0.5) == []
    assert verify("I counted 4 people.", facts, 0.5) == []
    assert verify("I counted 5 people.", facts, 0.5) != []


# ---- which check a question is about ----------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "checks"),
    [
        ("Any near misses?", ["near_miss"]),
        ("Did anyone ride without a helmet?", ["no_helmet"]),
        ("Was there a crash?", ["possible_collision"]),
        ("Is anybody going the wrong way?", ["wrong_way"]),
        ("Is anyone tripling?", ["overloaded_two_wheeler"]),
        ("Is there a person on the road?", ["person_on_road"]),
        ("Did a vehicle break down or get stopped?", ["stopped_vehicle"]),
        ("What should I look at first?", []),
        ("Is anything dangerous here?", []),
        ("How many cars are on the road?", None),
        ("How many people are there?", None),
        ("How many people are on the road?", None),
        ("How many jaywalkers were there?", ["person_on_road"]),
        ("Did two people cross the road?", ["person_on_road"]),
        ("How many people crossed the street?", ["person_on_road"]),
        ("Did anyone step onto the road?", ["person_on_road"]),
        ("Did a car cross the road?", None),
        ("Is there a crash barrier?", None),
        ("How many safety cones are there?", None),
        ("Was there a crash?", ["possible_collision"]),
        ("Is this good for road safety?", []),
        ("What colour is the bus?", None),
    ],
)
def test_the_checks_a_question_names(question: str, checks: list[str] | None) -> None:
    assert asked_checks(question) == checks


@pytest.mark.parametrize("reply", ["not json", '{"query_type": "count", "targets": ["helmet"]}'])
def test_a_safety_question_reaches_the_report_whatever_the_parser_says(reply: str) -> None:
    plan = query_parse(
        FakeVLM([reply, reply]), TraceCollector(), "Did anyone ride without a helmet?", []
    )
    assert isinstance(plan, QueryPlan)
    assert (plan.query_type, plan.checks) == ("safety", ["no_helmet"])


@pytest.mark.parametrize(
    ("question", "free"),
    [
        ("Which one should I look at first?", True),
        ("Did two cars crash?", True),
        ("Any near misses in the first ten seconds?", False),
        ("Any near misses after 0:05?", False),
        ("Any near misses between ten and twenty?", False),
        ("Any near misses within one second?", False),
        ("Which cars are red?", False),
    ],
)
def test_only_a_time_span_or_another_subject_needs_the_model(question: str, free: bool) -> None:
    assert needs_no_model(question) is free


def test_a_time_span_in_words_is_kept() -> None:
    reply = (
        '{"query_type": "count", "targets": ["car"], "time_range": {"start": 10, "end": 20}}'
    )
    question = "How many cars between ten and twenty?"
    plan = query_parse(FakeVLM([reply]), TraceCollector(), question, [])
    assert isinstance(plan, QueryPlan) and plan.time_range is not None


def test_a_time_span_the_question_does_not_state_is_dropped() -> None:
    reply = '{"query_type": "safety", "time_range": {"start": 0, "end": 1}}'
    invented = query_parse(FakeVLM([reply]), TraceCollector(), "Any near misses?", [])
    stated = query_parse(
        FakeVLM([reply]), TraceCollector(), "Any near misses in the first 1 second?", []
    )
    assert isinstance(invented, QueryPlan) and invented.time_range is None
    assert isinstance(stated, QueryPlan) and stated.time_range is not None


# ---- answers about safety ---------------------------------------------------------------------


def ask(
    report: SafetyReport, *checks: EventKind, window: TimeRange | None = None
) -> tuple[Facts, str]:
    plan = QueryPlan(query_type="safety", checks=list(checks), time_range=window)
    services = make_services(FakeVLM([]), SpyProvider({}), report=report)
    facts = execute(plan, services, ConversationState()).facts
    return facts, safety_answer(facts)


def test_the_most_urgent_event_comes_first() -> None:
    facts, text = ask(REPORT)
    assert [e.id for e in facts.events] == [3, 1, 2]  # likely before review, then the check order
    assert "2 near misses and 1 stopped vehicle were flagged." in text
    assert "Look first at 6.5s: Reason near_miss." in text
    assert text.count("needs a person to look") == 1


def test_a_check_that_ran_and_found_nothing_is_a_plain_no() -> None:
    facts, text = ask(REPORT, "wrong_way")
    assert facts.events == [] and text == "No vehicle going the wrong way was flagged."


def test_a_quiet_clip_gets_a_short_answer_to_a_general_question() -> None:
    report = with_check("near_miss", True, CAVEAT, events=[])
    assert ask(report)[1] == "Nothing was flagged by the checks that ran."


def test_a_check_that_did_not_run_is_never_a_no() -> None:
    _, text = ask(with_check("wrong_way", False, SKIPPED), "wrong_way")
    assert text == f"Not checked: vehicles going the wrong way. {SKIPPED}"
    _, text = ask(with_check("near_miss", False, SKIPPED, events=[]))
    assert text == (
        f"Nothing was flagged by the checks that ran. Not checked: near misses. {SKIPPED}"
    )


def test_a_caveat_of_a_check_that_ran_is_passed_on() -> None:
    _, text = ask(with_check("near_miss", True, CAVEAT), "near_miss")
    assert CAVEAT in text and "Not checked" not in text


def test_a_time_window_limits_the_events_and_is_named() -> None:
    facts, text = ask(REPORT, "near_miss", window=TimeRange(start=5.0, end=8.0))
    assert [e.id for e in facts.events] == [3]
    assert "1 near miss was flagged between 5.0s and 8.0s." in text


def test_a_long_list_is_cut_short() -> None:
    events = [event(i, "near_miss", "review", float(i), [6]) for i in range(1, 9)]
    _, text = ask(make_report(events=events), "near_miss")
    assert text.startswith("8 near misses were flagged.")
    assert text.count("Reason near_miss.") == 5 and "The report lists the rest." in text
