import { useId, useState } from "react";
import { toDiscernError } from "../api/errors";
import type { FeedbackRequest } from "../api/types";

export type SendFeedback = (req: Omit<FeedbackRequest, "session_id">) => Promise<unknown>;

/** "Was this flag right?" for one event, or a missed moment when `eventId` is null. */
export function Feedback({ eventId, send }: { eventId: number | null; send: SendFeedback }) {
  const id = useId();
  const missing = eventId === null;
  const [verdict, setVerdict] = useState<FeedbackRequest["verdict"] | null>(missing ? "missing" : null);
  const [note, setNote] = useState("");
  const [retain, setRetain] = useState(false);
  const [state, setState] = useState<"open" | "sending" | "sent">("open");
  const [error, setError] = useState<string | null>(null);

  if (state === "sent") return <p role="status">Thank you. Your answer was saved{retain ? " with this clip" : " without the clip"}.</p>;

  return (
    <form
      className="flex flex-col gap-3"
      onSubmit={(e) => {
        e.preventDefault();
        if (!verdict) return;
        setState("sending");
        setError(null);
        send({ event_id: eventId, verdict, note: note.trim(), retain_media: retain }).then(
          () => setState("sent"),
          (err: unknown) => {
            const problem = toDiscernError(err);
            setError(`${problem.message} ${problem.next}`);
            setState("open");
          },
        );
      }}
    >
      {!missing && (
        <fieldset className="flex flex-wrap items-center gap-2">
          <legend className="float-left mr-3 py-1 font-semibold">Was this flag right?</legend>
          {(["correct", "wrong"] as const).map((v) => (
            <button key={v} type="button" className={`btn btn-small ${verdict === v ? "btn-main" : ""}`} aria-pressed={verdict === v} onClick={() => setVerdict(v)}>
              {v === "correct" ? "Yes" : "No"}
            </button>
          ))}
        </fieldset>
      )}
      {verdict && (
        <>
          <div>
            <label htmlFor={`${id}-note`} className="mb-1 block text-sm">
              {missing ? "What was missed, and at what time?" : "What did it see, or get wrong? (optional)"}
            </label>
            <textarea id={`${id}-note`} rows={2} maxLength={500} required={missing} className="field" value={note} onChange={(e) => setNote(e.target.value)} />
          </div>
          <label className="flex min-h-6 cursor-pointer items-start gap-2 text-sm">
            <input type="checkbox" className="mt-0.5 size-4.5 shrink-0" checked={retain} onChange={(e) => setRetain(e.target.checked)} />
            Also keep my clip to improve Discern. Without this, the clip is deleted as usual.
          </label>
          <button type="submit" className="btn self-start" disabled={state === "sending"}>
            {state === "sending" ? "Sending" : "Send feedback"}
          </button>
        </>
      )}
      {error && <p role="alert">{error}</p>}
    </form>
  );
}
