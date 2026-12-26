"""query_parse node: question plus summaries of earlier result sets in, QueryPlan out
(system-design 5.5 and 5.6). References are checked in code; an unresolvable one yields a
clarifying question instead of a guess."""

import re
from collections.abc import Sequence

from pydantic import BaseModel

from discern.agent.llm_io import load_prompt, structured_call
from discern.models.roles import VLM
from discern.query.answer import extract_numbers
from discern.query.road import asked_checks
from discern.query.schemas import QueryPlan, ResultSetSummary
from discern.trace import TraceCollector


class Clarification(BaseModel):
    message: str


def _format(summary: ResultSetSummary) -> str:
    span = (
        f"{summary.time_range.start:.1f}s to {summary.time_range.end:.1f}s"
        if summary.time_range
        else "none"
    )
    return (
        f'{summary.id}: question="{summary.question}", targets={", ".join(summary.targets)}, '
        f'count={summary.count}, time span={span}, aliases={", ".join(summary.aliases) or "none"}'
    )


def _references(plan: QueryPlan) -> list[str]:
    refs = [plan.source_result_set] if plan.source_result_set else []
    refs += [o.value for o in plan.operations if o.kind == "compare" and o.value]
    return refs


_TIME = re.compile(r"\d|\b(seconds|secs?|minutes?|mins?)\b", re.IGNORECASE)
_AFTER = re.compile(
    r"\b(?:between|from|after|before|until|last|first|within|in|at) (\w+)", re.IGNORECASE
)


def _may_name_a_time(question: str) -> bool:
    """A digit, a unit, or a number word where a time would stand ("between ten and twenty")."""
    numbers = extract_numbers(" ".join(_AFTER.findall(question)))
    return _TIME.search(question) is not None or any(numbers)


def needs_no_model(question: str) -> bool:
    """Whether the report alone answers it: it names a safety check, and nothing that could be a
    time span, which only the model can read."""
    return asked_checks(question) is not None and not _may_name_a_time(question)


def query_parse(
    vlm: VLM,
    trace: TraceCollector,
    question: str,
    summaries: Sequence[ResultSetSummary],
) -> QueryPlan | Clarification:
    """Parse a question into a plan. Fallback: a describe query carrying the raw question.

    Code has the last word on two things a wrong plan would turn into a false "no": a question that
    names a safety check is answered from the report, and a time span needs a number to come from.

    A refine without a source, or any reference to a result set that does not exist, returns a
    `Clarification` listing the available results.
    """
    if needs_no_model(question):
        with trace.span("query_parse") as span:
            span.input_summary = f"question={question[:60]}"
            plan = QueryPlan(
                question=question, query_type="safety", checks=asked_checks(question) or []
            )
            span.decision = plan.model_dump_json()
            span.rationale = "names a safety check, so the report answers it without the model"
        return plan
    results = "\n".join(_format(s) for s in summaries) or "none"
    plan = structured_call(
        vlm,
        load_prompt("query_parse"),
        {"question": question, "results": results},
        QueryPlan,
        lambda: QueryPlan(query_type="describe"),
        trace,
    )
    if not _may_name_a_time(question):
        plan = plan.model_copy(update={"time_range": None})
    checks = asked_checks(question)
    if checks is not None:
        plan = QueryPlan(query_type="safety", checks=checks, time_range=plan.time_range)
    plan = plan.model_copy(update={"question": question})
    known = {s.id for s in summaries}
    unresolved = [r for r in _references(plan) if r not in known]
    if unresolved or (plan.query_type == "refine" and not plan.source_result_set):
        message = (
            "Which earlier result do you mean? Available results: "
            + ("; ".join(_format(s) for s in summaries) or "none yet, so ask a new question first")
            + "."
        )
        with trace.span("query_parse.guard") as span:
            span.input_summary = f"question={question[:60]}, references={_references(plan)}"
            span.decision = "clarification"
            span.rationale = f"unresolved result set reference: {unresolved or 'missing source'}"
        return Clarification(message=message)
    return plan
