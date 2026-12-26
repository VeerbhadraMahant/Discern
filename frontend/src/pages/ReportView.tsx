import { DownloadSimple, Trash } from "@phosphor-icons/react";
import { useCallback, useMemo, useRef, useState } from "react";
import type { KeyboardEvent, ReactNode } from "react";
import { toDiscernError } from "../api/errors";
import type { DiscernError } from "../api/errors";
import type { AskResponse, Report, SafetyEvent, SampleReport, Track } from "../api/types";
import { AskPanel } from "../components/AskPanel";
import type { Turn } from "../components/AskPanel";
import { Attribution } from "../components/Attribution";
import { EventList } from "../components/EventList";
import type { SendFeedback } from "../components/Feedback";
import type { Highlight } from "../components/Overlay";
import { Player } from "../components/Player";
import { CheckResults, Conditions, Counts, TraceTable } from "../components/ReportSections";
import { formatTime } from "../lib/format";
import { bestMoment } from "../lib/tracks";
import { verdict } from "../lib/verdict";
import { Playback } from "../state/playback";

export interface LiveActions {
  ask: (question: string) => Promise<AskResponse>;
  feedback: SendFeedback;
  remove: () => void;
  maxQuestions: number | null;
}

type Focus = { event: SafetyEvent } | { tracks: Track[]; label: string | null } | null;

function download(report: Report, name: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `${name.replace(/\.\w+$/, "")}-discern-report.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function DeleteButton({ onDelete }: { onDelete: () => void }) {
  const [asking, setAsking] = useState(false);
  if (!asking) {
    return (
      <button type="button" className="btn" onClick={() => setAsking(true)}>
        <Trash size={20} aria-hidden="true" /> Delete my clip now
      </button>
    );
  }
  return (
    <div role="group" aria-label="Confirm deletion" className="flex flex-wrap items-center gap-2">
      <span>Delete the clip and this report for good?</span>
      <button type="button" className="btn" autoFocus onClick={onDelete}>
        Delete
      </button>
      <button type="button" className="btn" onClick={() => setAsking(false)}>
        Keep
      </button>
    </div>
  );
}

const TABS = ["events", "ask"] as const;

function Section({ title, id, children }: { title: string; id?: string; children: ReactNode }) {
  return (
    <section id={id} className="min-w-0">
      <h2 className="mb-3 text-3xl">{title}</h2>
      {children}
    </section>
  );
}

/** One report page for a live analysis (`live`) and for a recorded sample (`sample`). */
const CAMERA = { fixed: "fixed camera", moving: "moving camera", unknown: "camera movement not measurable" };

export function ReportView({ report, name, live, sample }: { report: Report; name: string; live?: LiveActions; sample?: Pick<SampleReport, "source" | "asks"> }) {
  const isVideo = report.kind === "video";
  const [playback] = useState(() => new Playback(isVideo ? report.duration : 0));
  const [focus, setFocus] = useState<Focus>(null);
  const [tab, setTab] = useState<(typeof TABS)[number]>("events");
  const [turns, setTurns] = useState<Turn[]>(() => sample?.asks.map(({ question, ...answer }) => ({ question, answer })) ?? []);
  const [busy, setBusy] = useState(false);
  const [askError, setAskError] = useState<DiscernError | null>(null);
  const player = useRef<HTMLDivElement>(null);
  const { title, caveat } = verdict(report);

  const tracks = useMemo(() => {
    const known = new Set(report.tracks.map((t) => t.id));
    const extra = turns.flatMap((t) => t.answer?.extra_tracks ?? []).filter((t) => !known.has(t.id) && known.add(t.id));
    return extra.length ? [...report.tracks, ...extra] : report.tracks;
  }, [report.tracks, turns]);

  const highlight = useMemo<Highlight | null>(() => {
    if (!focus) return null;
    if ("event" in focus) return { ids: new Set(focus.event.track_ids), tone: focus.event.certainty };
    return { ids: new Set(focus.tracks.map((t) => t.id)), tone: "blue" };
  }, [focus]);
  const selectedId = focus && "event" in focus ? focus.event.id : null;

  const showAt = useCallback(
    (t: number) => {
      playback.pause();
      playback.seek(t);
      player.current?.scrollIntoView({ block: "nearest" });
    },
    [playback],
  );
  const selectEvent = useCallback(
    (event: SafetyEvent) => {
      setFocus({ event });
      setTab("events");
      showAt(event.t_peak);
    },
    [showAt],
  );
  const toggleEvent = (event: SafetyEvent) => (event.id === selectedId ? setFocus(null) : selectEvent(event));
  const selectTracks = (list: Track[], label: string | null = null) => {
    if (label && focus && "label" in focus && focus.label === label) return setFocus(null);
    setFocus({ tracks: list, label });
    showAt(bestMoment(list));
  };

  const ask = (question: string) => {
    if (!live) return;
    setBusy(true);
    setAskError(null);
    setTurns((prev) => [...prev, { question, answer: null }]);
    live
      .ask(question)
      .then(
        (answer) => setTurns((prev) => [...prev.slice(0, -1), { question, answer }]),
        (e: unknown) => {
          setTurns((prev) => prev.slice(0, -1));
          setAskError(toDiscernError(e));
        },
      )
      .finally(() => setBusy(false));
  };

  const onTabKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const next = tab === "events" ? "ask" : "events";
    setTab(next);
    e.currentTarget.querySelector<HTMLElement>(`#tab-${next}`)?.focus();
  };

  return (
    <main id="main" className="page flex flex-col gap-10 pt-1 pb-16">
      <div className="flex flex-col gap-4">
        <div className="panel px-6 py-4 sm:px-8">
          <h1 className="text-[clamp(1.75rem,3.4vw,2.75rem)]">{title}</h1>
          {caveat && <p className="mt-1 max-w-[110ch] text-pretty">{caveat}</p>}
          <p className="mt-1 text-[15px]">
            {sample && <strong className="font-semibold">Recorded sample, a real analysis. </strong>}
            {name}
            {isVideo && `, ${formatTime(report.duration)} long, ${CAMERA[report.camera.kind]}, analysed at ${Number(report.analysed_fps.toFixed(1))} frames a second`}
          </p>
        </div>

        <div className="grid gap-x-6 gap-y-4 lg:grid-cols-[minmax(0,1fr)_minmax(20rem,26rem)]">
          <div className="min-w-0">
            <div ref={player}>
              <Player report={report} playback={playback} tracks={tracks} highlight={highlight} selectedId={selectedId} onSelect={selectEvent} />
            </div>
            {sample && (
              <p className="mt-2 text-sm">
                <Attribution source={sample.source} />
              </p>
            )}
          </div>

          <div className="relative min-w-0 lg:min-h-[28rem]">
            <div className="flex flex-col lg:absolute lg:inset-0">
              <div role="tablist" aria-label="Report" className="flex border-b-2 border-ink" onKeyDown={onTabKey}>
                {TABS.map((t) => (
                  <button
                    key={t}
                    id={`tab-${t}`}
                    type="button"
                    role="tab"
                    aria-selected={tab === t}
                    aria-controls="side-panel"
                    tabIndex={tab === t ? 0 : -1}
                    onClick={() => setTab(t)}
                    className={`sign min-h-11 rounded-t-plate px-4 text-xl focus-visible:-outline-offset-3 ${tab === t ? "bg-ink text-sheet [--focus:var(--color-sheet)]" : "hover:bg-verge"}`}
                  >
                    {t === "events" ? `Flagged moments (${report.events.length})` : "Ask"}
                  </button>
                ))}
              </div>
              <div id="side-panel" role="tabpanel" aria-labelledby={`tab-${tab}`} data-scroll className="min-h-0 grow lg:overflow-y-auto lg:[scrollbar-width:thin]">
                {tab === "events" ? (
                  <EventList
                    events={report.events}
                    tracks={tracks}
                    checks={report.checks}
                    isVideo={isVideo}
                    selectedId={selectedId}
                    onSelect={toggleEvent}
                    onPlay={(e) => {
                      player.current?.scrollIntoView({ block: "nearest" });
                      playback.playRange(Math.max(0, e.t_start - 1), e.t_end + 0.5);
                    }}
                    sendFeedback={live?.feedback ?? null}
                  />
                ) : (
                  <AskPanel
                    turns={turns}
                    ask={live ? ask : null}
                    busy={busy}
                    error={askError}
                    maxQuestions={live?.maxQuestions ?? null}
                    events={report.events}
                    tracks={tracks}
                    onEvent={(event) => {
                      setFocus({ event });
                      showAt(event.t_peak);
                    }}
                    onTracks={(list) => selectTracks(list)}
                  />
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="grid gap-x-12 gap-y-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,3fr)]">
        <Section title="What was checked" id="checked">
          <CheckResults report={report} onSelect={selectEvent} />
        </Section>
        <Section title="Road users counted">
          <Counts report={report} active={focus && "label" in focus ? focus.label : null} onSelect={(label, list) => selectTracks(list, label)} />
        </Section>
      </div>
      <Section title="Conditions and cleaning">
        <Conditions shots={report.shots} isVideo={isVideo} />
      </Section>
      <TraceTable trace={report.trace} seconds={report.seconds} />
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" className="btn" onClick={() => download(report, name)}>
          <DownloadSimple size={20} aria-hidden="true" /> Download report (JSON)
        </button>
        {live && <DeleteButton onDelete={live.remove} />}
      </div>
    </main>
  );
}
