import { Play } from "@phosphor-icons/react";
import { useEffect, useRef, useState } from "react";
import type { Check, SafetyEvent, Track } from "../api/types";
import { CHECKS } from "../content/checks";
import { CERTAINTY, roadUserName } from "../content/labels";
import { formatTimecode } from "../lib/format";
import { Feedback } from "./Feedback";
import type { SendFeedback } from "./Feedback";
import { SignPlate } from "./Pictogram";

function Measurements({ values }: { values: Record<string, number> }) {
  const entries = Object.entries(values);
  if (!entries.length) return null;
  return (
    <dl className="grid grid-cols-[1fr_auto] gap-x-4 text-sm">
      {entries.map(([name, value]) => (
        <div key={name} className="contents">
          <dt className="border-t border-rule py-1 text-muted">{name.replace(/_s(econds)?$/, " in seconds").replaceAll("_", " ")}</dt>
          <dd className="code border-t border-rule py-1">{Number(value.toFixed(2))}</dd>
        </div>
      ))}
    </dl>
  );
}

export function EventList({
  events,
  tracks,
  checks,
  isVideo,
  selectedId,
  onSelect,
  onPlay,
  sendFeedback,
}: {
  events: SafetyEvent[];
  tracks: Track[];
  checks: Check[];
  isVideo: boolean;
  selectedId: number | null;
  onSelect: (event: SafetyEvent) => void;
  onPlay: (event: SafetyEvent) => void;
  sendFeedback: SendFeedback | null;
}) {
  const list = useRef<HTMLOListElement>(null);
  const [reporting, setReporting] = useState(false);
  const ordered = [...events].sort((a, b) => a.t_peak - b.t_peak);

  // Selecting a sign on the road brings its row into view, but only inside the panel, never the page.
  useEffect(() => {
    const row = list.current?.querySelector<HTMLElement>('[data-selected="true"]');
    const scroller = list.current?.closest<HTMLElement>("[data-scroll]");
    if (!row || !scroller || scroller.scrollHeight <= scroller.clientHeight) return;
    const top = row.getBoundingClientRect().top - scroller.getBoundingClientRect().top;
    if (top < 0 || top + row.offsetHeight > scroller.clientHeight) scroller.scrollTop += top - 8;
  }, [selectedId]);

  const skipped = checks.filter((c) => !c.ran);

  return (
    <div className="flex flex-col">
      {ordered.length === 0 && (
        <p className="border-b border-rule py-4">
          {checks.some((c) => c.ran) ? "The checks that ran found nothing to flag." : "No check could run on this clip."} This is not proof that nothing happened.
        </p>
      )}
      <ol ref={list}>
        {ordered.map((e) => {
          const open = e.id === selectedId;
          return (
            <li key={e.id} data-selected={open} className={`border-b border-rule ${open ? "bg-blue-tint" : ""}`}>
              <button type="button" onClick={() => onSelect(e)} aria-expanded={open} className={`grid w-full grid-cols-[auto_1fr_auto] items-start gap-x-3 p-3 text-left focus-visible:-outline-offset-3 ${open ? "" : "hover:bg-verge"}`}>
                <SignPlate kind={e.kind} certainty={e.certainty} />
                <span className="min-w-0">
                  <span className="sign block text-xl">{CHECKS[e.kind].name}</span>
                  <span className="text-sm">
                    {CERTAINTY[e.certainty]}
                    {isVideo && (
                      <>
                        {" at "}
                        <span className="code">{formatTimecode(e.t_peak)}</span>
                      </>
                    )}
                  </span>
                  <span className={`mt-1 text-[15px] leading-snug ${open ? "block" : "line-clamp-3"}`}>{e.reason}</span>
                </span>
                {e.thumb_url && !open && <img src={e.thumb_url} alt="" loading="lazy" className="h-14 w-20 bg-road object-cover" />}
              </button>
              {open && (
                <div className="flex flex-col gap-4 px-3 pb-4 pl-14">
                  {e.thumb_url && <img src={e.thumb_url} alt={`${e.track_ids.length ? "Close view of the road users in" : "The whole picture at the moment of"} this ${CHECKS[e.kind].name.toLowerCase()} flag`} className="max-h-44 max-w-full self-start bg-road object-contain" />}
                  <p className="text-sm">
                    <span className="font-semibold">Road users: </span>
                    {e.track_ids.map((id) => tracks.find((t) => t.id === id)).filter((t) => t !== undefined).map(roadUserName).join(", ") || "not identified"}
                  </p>
                  <Measurements values={e.measurements} />
                  {isVideo && (
                    <button type="button" className="btn btn-main self-start" onClick={() => onPlay(e)}>
                      <Play weight="fill" aria-hidden="true" /> Play this moment
                    </button>
                  )}
                  {sendFeedback && <Feedback eventId={e.id} send={sendFeedback} />}
                </div>
              )}
            </li>
          );
        })}
      </ol>
      {skipped.length > 0 && (
        <p className="border-b border-rule p-3 text-[15px]">
          Not checked on this clip: {skipped.map((c) => CHECKS[c.kind].name.toLowerCase()).join(", ")}.{" "}
          <button type="button" className="min-h-6 underline underline-offset-4" onClick={() => document.getElementById("checked")?.scrollIntoView()}>
            See why
          </button>
        </p>
      )}
      {sendFeedback && (
        <div className="p-3">
          {reporting ? (
            <Feedback eventId={null} send={sendFeedback} />
          ) : (
            <button type="button" className="min-h-11 underline underline-offset-4" onClick={() => setReporting(true)}>
              Report a moment it missed
            </button>
          )}
        </div>
      )}
    </div>
  );
}
