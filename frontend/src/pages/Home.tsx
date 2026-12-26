import { ArrowClockwise } from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import type { SampleReport } from "../api/types";
import { Attribution } from "../components/Attribution";
import { REPO } from "../components/Chrome";
import { DropZone } from "../components/DropZone";
import { Pictogram } from "../components/Pictogram";
import { Player } from "../components/Player";
import { CHECKS, EVENT_KINDS } from "../content/checks";
import { RESULTS } from "../content/results";
import { SAMPLES, loadSample } from "../content/samples";
import type { SampleInfo } from "../content/samples";
import { formatTime, plural } from "../lib/format";
import { verdict } from "../lib/verdict";
import { useLive } from "../state/live";
import { Playback } from "../state/playback";

function SamplePlayer({ report, info }: { report: SampleReport; info: SampleInfo }) {
  const [playback] = useState(() => new Playback(report.kind === "video" ? report.duration : 0));
  const [selected, setSelected] = useState<number | null>(null);
  const event = report.events.find((e) => e.id === selected);
  return (
    <>
      <Player
        report={report}
        playback={playback}
        tracks={report.tracks}
        highlight={event ? { ids: new Set(event.track_ids), tone: event.certainty } : null}
        selectedId={selected}
        onSelect={(e) => {
          if (e.id === selected) return setSelected(null);
          setSelected(e.id);
          playback.pause();
          playback.seek(e.t_peak);
        }}
        autoPlay
        maxHeight="58vh"
      />
      <div className="mt-3 flex flex-wrap items-start justify-between gap-x-6 gap-y-3">
        <div className="min-w-0 flex-1 basis-72">
          <p aria-live="polite">{event ? event.reason : `${verdict(report).title}. Choose a sign on the road to see why.`}</p>
          <p className="mt-1 text-sm text-muted">
            Recorded sample, a real analysis. <Attribution source={report.source} />
          </p>
        </div>
        <a href={`#/sample/${info.name}`} className="btn">
          Open this report
        </a>
      </div>
    </>
  );
}

function LeadSample({ info }: { info: SampleInfo }) {
  const [report, setReport] = useState<SampleReport | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let live = true;
    loadSample(info.name).then(
      (r) => live && setReport(r),
      () => live && setFailed(true),
    );
    return () => {
      live = false;
    };
  }, [info]);
  if (report) return <SamplePlayer report={report} info={info} />;
  return (
    <div className="mb-60">
      <div className="mx-auto w-full bg-road" style={{ aspectRatio: `${info.width} / ${info.height}`, maxHeight: "58vh" }} />
      <p role="status" className="mt-2">
        {failed ? "The sample report could not be loaded. Reload the page to try again." : "Loading the sample report"}
      </p>
    </div>
  );
}

function SampleList({ samples }: { samples: SampleInfo[] }) {
  return (
    <section id="samples" className="page">
      <h2 className="mb-4 text-3xl">More recorded reports</h2>
      <ul className="grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
        {samples.map((s) => (
          <li key={s.name}>
            <a href={`#/sample/${s.name}`} className="group block no-underline">
              {s.poster && <img src={s.poster} alt="" loading="lazy" className="aspect-video w-full bg-road object-cover" />}
              <span className="sign mt-2 block text-xl underline-offset-4 group-hover:underline">{s.title}</span>
              <span className="text-[15px]">
                {s.kind === "video" && `${formatTime(s.duration)}, `}
                {s.flagged ? `${plural(s.flagged, "moment")} flagged` : "nothing flagged"}
              </span>
              <span className="block text-sm text-muted">
                {s.author}, {s.license}
              </span>
            </a>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Checks() {
  return (
    <section id="checks" className="page">
      <h2 className="text-4xl">Seven checks on every clip</h2>
      <p className="mt-2 mb-5 max-w-[70ch]">
        A check that cannot run on your clip is listed as not checked, with the reason. Each flag is marked likely, or to review when the evidence is thin.
      </p>
      <table className="block w-full text-left lg:table">
        <thead className="max-lg:sr-only">
          <tr className="border-b-2 border-ink">
            {["Check", "Flagged when", "Needs", "Limit"].map((h) => (
              <th key={h} scope="col" className="py-2 pr-6 font-semibold">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="block max-lg:border-t-2 max-lg:border-ink lg:table-row-group">
          {EVENT_KINDS.map((kind) => {
            const c = CHECKS[kind];
            return (
              <tr key={kind} className="block border-b border-rule py-4 lg:table-row lg:align-top">
                <th scope="row" className="block lg:table-cell lg:w-80 lg:py-4 lg:pr-6">
                  <span className="flex items-center gap-3">
                    <span className="flex size-11 shrink-0 items-center justify-center rounded-plate bg-ink text-sheet">
                      <Pictogram kind={kind} className="size-7" />
                    </span>
                    <span className="sign text-xl">{c.name}</span>
                  </span>
                </th>
                <td className="block pt-2 lg:table-cell lg:w-[32%] lg:py-4 lg:pr-6">{c.flags}</td>
                <td className="block pt-1 lg:table-cell lg:py-4 lg:pr-6">
                  <span className="font-semibold lg:hidden">Needs: </span>
                  {c.needs}
                </td>
                <td className="block pt-1 lg:table-cell lg:py-4">
                  <span className="font-semibold lg:hidden">Limit: </span>
                  {c.limit}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}

function Accuracy() {
  return (
    <section id="accuracy" className="page">
      <h2 className="text-4xl">How accurate it is</h2>
      {RESULTS.length ? (
        <dl className="mt-5 border-t-2 border-ink">
          {RESULTS.map((r) => (
            <div key={r.what + r.metric + r.data} className="grid gap-x-6 border-b border-rule py-3 sm:grid-cols-[16rem_7rem_1fr]">
              <dt className="font-semibold">{r.what}</dt>
              <dd className="sign text-2xl">{r.value}</dd>
              <dd>
                {r.metric}. <span className="text-muted">Measured on {r.data}.</span>
              </dd>
            </div>
          ))}
        </dl>
      ) : (
        <p className="mt-2 max-w-[70ch]">No measured results are published yet. Until they are, treat every flag as a place to look, not as a finding.</p>
      )}
    </section>
  );
}

const STEPS = [
  ["Open", "Your clip is split into shots, and each shot is checked for fog, rain, darkness and noise."],
  ["Clean", "A shot is cleaned only when that helps detection. The report shows before and after."],
  ["Track", "Road users are found in ten frames a second and followed from frame to frame."],
  ["Check", "Seven fixed rules measure distances, movement and time. A vision model also looks for crashes and for people on the road; what only it saw is marked for review."],
  ["Report", "You get the flagged moments with their boxes, and you can ask questions about the clip."],
];

export function Home() {
  const { open, info, backend, badSpace, reconnect } = useLive();
  const [lead, ...others] = SAMPLES;

  useEffect(() => {
    const id = location.hash.replace(/^#\/?/, "");
    if (id) document.getElementById(id)?.scrollIntoView();
  }, []);

  return (
    <main id="main" className="flex flex-col gap-20 pt-2 pb-20">
      <div className={`page grid items-start gap-x-8 gap-y-8 ${lead ? "lg:grid-cols-[minmax(0,5fr)_minmax(0,8fr)]" : ""}`}>
        <div className={`panel grid content-start gap-x-14 gap-y-5 p-7 sm:p-9 lg:p-10 ${lead ? "" : "items-center lg:grid-cols-2"}`}>
          <div className="flex flex-col gap-5">
            <h1 className="max-w-[16ch] text-[clamp(2.5rem,4.6vw,4.5rem)] leading-[0.98]">Find the dangerous moments in road footage</h1>
            <p className="max-w-[46ch] text-lg">
              Open a clip from a roadside camera or a dashcam. Discern tracks the road users, runs seven safety checks, and shows you when to look and why.
            </p>
          </div>
          <div className="flex flex-col gap-5">
            <DropZone limits={info?.limits ?? null} onFile={open} />
            {backend === "unreachable" && (
              <div role="status" className="flex flex-col items-start gap-3">
                <p>
                  Live analysis needs the Discern analyser, which cannot be reached right now.
                  {lead && " The recorded reports on this page are real analyses and work without it."}
                </p>
                {reconnect && (
                  <button type="button" className="btn" onClick={reconnect}>
                    <ArrowClockwise size={20} aria-hidden="true" /> Try to connect again
                  </button>
                )}
              </div>
            )}
            {badSpace && <p>The link asked for an analyser at an address this page does not trust, so it was ignored: {badSpace.slice(0, 80)}</p>}
          </div>
        </div>
        {lead && (
          <section aria-label="Sample report" className="min-w-0">
            <LeadSample info={lead} />
          </section>
        )}
      </div>

      {others.length > 0 && <SampleList samples={others} />}
      <Checks />
      <Accuracy />

      <section id="how" className="page">
        <h2 className="mb-5 text-4xl">How it works</h2>
        <ol className="grid gap-x-8 gap-y-6 border-t-2 border-ink pt-5 sm:grid-cols-2 lg:grid-cols-5">
          {STEPS.map(([name, text], i) => (
            <li key={name}>
              <h3 className="text-2xl">
                {i + 1}. {name}
              </h3>
              <p className="mt-1 max-w-[40ch]">{text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section id="privacy" className="page grid gap-x-16 gap-y-10 md:grid-cols-2">
        <div className="max-w-[60ch]">
          <h2 className="mb-3 text-3xl">What happens to your clip</h2>
          <p>
            It is stored only for your session and deleted when the session ends
            {info && `, after ${plural(Math.round(info.limits.ttl_seconds / 60), "minute")} without use`}. You can delete it at once from the report. It is kept longer only if you tick a box to allow it.
          </p>
        </div>
        <div className="max-w-[60ch]">
          <h2 className="mb-3 text-3xl">What it does not do</h2>
          <p>
            It does not measure speed in km/h, detect red-light jumping, read number plates, recognise faces or watch live streams. The reasons are in the{" "}
            <a href={REPO}>documentation</a>.
          </p>
        </div>
      </section>
    </main>
  );
}
