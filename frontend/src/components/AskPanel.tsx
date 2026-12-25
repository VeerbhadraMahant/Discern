import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import type { DiscernError } from "../api/errors";
import type { AskResponse, SafetyEvent, Track } from "../api/types";
import { CHECKS } from "../content/checks";
import { roadUserName } from "../content/labels";
import { formatTimecode } from "../lib/format";
import { SignPlate } from "./Pictogram";

export interface Turn {
  question: string;
  answer: AskResponse | null;
}

const STARTERS = ["Were there any near misses?", "Is anyone riding without a helmet?", "How many motorcycles are there?", "Was anyone walking on the road, and when?"];
const MAX_CITED = 6;

function Answer({
  answer,
  events,
  tracks,
  onEvent,
  onTracks,
}: {
  answer: AskResponse;
  events: SafetyEvent[];
  tracks: Track[];
  onEvent: (event: SafetyEvent) => void;
  onTracks: (tracks: Track[]) => void;
}) {
  const citedEvents = events.filter((e) => answer.event_ids.includes(e.id));
  const cited = tracks.filter((t) => answer.track_ids.includes(t.id) || answer.extra_tracks.some((x) => x.id === t.id));
  return (
    <div className="flex flex-col gap-2">
      {answer.clarification && <p className="font-semibold">Discern needs a little more to answer this:</p>}
      <p className="whitespace-pre-line">{answer.answer}</p>
      {!answer.grounded && !answer.clarification && (
        <p className="border border-dashed border-line p-2 text-sm">No boxes back this answer. Treat it as a description, not as a finding.</p>
      )}
      {(citedEvents.length > 0 || cited.length > 0) && (
        <ul className="flex flex-wrap gap-2">
          {citedEvents.map((e) => (
            <li key={`e${e.id}`}>
              <button type="button" className="btn btn-small gap-2" onClick={() => onEvent(e)}>
                <SignPlate kind={e.kind} certainty={e.certainty} className="size-6!" />
                {CHECKS[e.kind].name} <span className="code">{formatTimecode(e.t_peak)}</span>
              </button>
            </li>
          ))}
          {cited.length > 1 && (
            <li>
              <button type="button" className="btn btn-small btn-main" onClick={() => onTracks(cited)}>
                Show all {cited.length} in the picture
              </button>
            </li>
          )}
          {cited.slice(0, MAX_CITED).map((t) => (
            <li key={t.id}>
              <button type="button" className="btn btn-small" onClick={() => onTracks([t])}>
                {roadUserName(t)}
              </button>
            </li>
          ))}
          {cited.length > MAX_CITED && <li className="self-center text-sm">and {cited.length - MAX_CITED} more</li>}
        </ul>
      )}
    </div>
  );
}

/** Live: a question box. Sample: the questions recorded with the analysis, `ask` is null. */
export function AskPanel({
  turns,
  ask,
  busy,
  error,
  maxQuestions,
  ...show
}: {
  turns: Turn[];
  ask: ((question: string) => void) | null;
  busy: boolean;
  error: DiscernError | null;
  maxQuestions: number | null;
  events: SafetyEvent[];
  tracks: Track[];
  onEvent: (event: SafetyEvent) => void;
  onTracks: (tracks: Track[]) => void;
}) {
  const [text, setText] = useState("");
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const scroller = end.current?.closest<HTMLElement>("[data-scroll]");
    if (ask && scroller) scroller.scrollTop = scroller.scrollHeight;
  }, [ask, turns]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const question = text.trim();
    if (!question || busy || !ask) return;
    ask(question);
    setText("");
  };

  return (
    <div className="flex flex-col gap-4 py-4">
      {!ask && <p className="text-[15px]">These questions and answers were recorded with the analysis. To ask your own, open a clip.</p>}
      {ask && turns.length === 0 && (
        <div className="flex flex-col items-start gap-2">
          <p>Ask about what was counted, flagged or seen. For example:</p>
          {STARTERS.map((q) => (
            <button key={q} type="button" className="btn btn-small text-left" disabled={busy} onClick={() => ask(q)}>
              {q}
            </button>
          ))}
        </div>
      )}
      <div role="log" aria-label="Questions and answers" className="flex flex-col">
        {turns.map((turn, i) => (
          <div key={i} className="flex flex-col gap-2 border-b border-rule py-4 first:pt-0">
            <p className="sign text-lg">{turn.question}</p>
            {turn.answer ? <Answer answer={turn.answer} {...show} /> : <p className="text-muted">Looking at the clip</p>}
          </div>
        ))}
      </div>
      {error && (
        <p role="alert">
          {error.message} {error.next}
        </p>
      )}
      {ask && (
        <form onSubmit={submit} className="flex flex-col gap-2">
          <label htmlFor="question" className="font-semibold">
            Your question
          </label>
          <div className="flex gap-2">
            <input id="question" className="field" value={text} maxLength={300} autoComplete="off" onChange={(e) => setText(e.target.value)} />
            <button type="submit" className="btn btn-main" disabled={busy || !text.trim()}>
              Ask
            </button>
          </div>
          {maxQuestions !== null && <p className="text-sm text-muted">Up to {maxQuestions} questions for each clip.</p>}
        </form>
      )}
      <div ref={end} />
    </div>
  );
}
