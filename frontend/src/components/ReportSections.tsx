import type { Report, SafetyEvent, Shot, Track, TraceEvent } from "../api/types";
import { CHECKS } from "../content/checks";
import { roadUserClass } from "../content/labels";
import { formatTime, plural } from "../lib/format";
import { BeforeAfter } from "./BeforeAfter";
import { Pictogram, RoadUserIcon } from "./Pictogram";

/** All seven checks, always, with the reason when one did not run. */
export function CheckResults({ report, onSelect }: { report: Report; onSelect: (event: SafetyEvent) => void }) {
  return (
    <ul className="border-t-2 border-ink">
      {report.checks.map((check) => {
        const found = report.events.filter((e) => e.kind === check.kind);
        const first = found[0];
        return (
          <li key={check.kind} className="grid grid-cols-[auto_1fr] items-start gap-x-3 border-b border-rule py-3 sm:grid-cols-[auto_12rem_1fr]">
            <span className={`flex size-9 items-center justify-center rounded-plate border-2 ${check.ran ? "border-ink bg-ink text-sheet" : "border-dashed border-line text-muted"}`}>
              <Pictogram kind={check.kind} className="size-6" />
            </span>
            <span className="sign self-center text-xl">{CHECKS[check.kind].name}</span>
            <span className="col-start-2 self-center sm:col-start-3">
              {!check.ran ? (
                <>
                  <strong className="font-semibold">Not checked.</strong> {check.reason || "The analyser gave no reason."}
                </>
              ) : first ? (
                <button type="button" className="text-left font-semibold underline underline-offset-4" onClick={() => onSelect(first)}>
                  {plural(found.length, "moment")} flagged
                </button>
              ) : (
                "Checked, nothing flagged."
              )}
              {check.ran && check.reason && <span className="block text-sm text-muted">{check.reason}</span>}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

export function Counts({ report, active, onSelect }: { report: Report; active: string | null; onSelect: (label: string, tracks: Track[]) => void }) {
  const rows = Object.entries(report.counts).sort((a, b) => b[1] - a[1]);
  if (!rows.length) return <p>No road users were found in this {report.kind === "video" ? "clip" : "picture"}.</p>;
  return (
    <>
      <ul className="border-t-2 border-ink">
        {rows.map(([label, n]) => {
          const tracks = report.tracks.filter((t) => t.label === label);
          return (
            <li key={label} className="border-b border-rule">
              <button
                type="button"
                aria-pressed={active === label}
                disabled={!tracks.length}
                onClick={() => onSelect(label, tracks)}
                className={`flex w-full items-center gap-3 px-1 py-2 text-left ${active === label ? "bg-blue-tint" : "hover:bg-verge"}`}
              >
                <RoadUserIcon label={label} />
                <span className="grow">{roadUserClass(label, true)}</span>
                <span className="sign text-2xl tabular-nums">{n}</span>
              </button>
            </li>
          );
        })}
      </ul>
      <p className="mt-2 text-sm text-muted">Choose a type to see its boxes. Riders are counted with their vehicle, not as people on foot.</p>
    </>
  );
}

const words = (s: string) => s.replaceAll("_", " ");

const SCENES: Record<string, string> = { normal: "Clear conditions", fog: "Fog or haze", rain: "Rain", underwater: "Underwater", low_light: "Low light", noise: "A noisy picture" };
const CLEANERS: Record<string, string> = { dehaze: "haze removal", derain: "rain removal", denoise: "noise removal", lowlight: "low-light correction" };
const cleaner = (name: string) => CLEANERS[name.replace("restorer_", "")] ?? words(name);

function cleaning(shot: Shot): string {
  if (!shot.restorer || shot.restorer === "none") return "The picture was clear enough, so it was analysed as it is.";
  return shot.used_restored
    ? `Cleaned with ${cleaner(shot.restorer)}, and the cleaned picture was used for detection.`
    : `Cleaning with ${cleaner(shot.restorer)} was tried, but the original picture was better for detection and was used.`;
}

export function Conditions({ shots, isVideo }: { shots: Shot[]; isVideo: boolean }) {
  return (
    <ul className="border-t-2 border-ink">
      {shots.map((shot) => (
        <li key={shot.id} className="flex flex-col gap-3 border-b border-rule py-3">
          <p>
            {isVideo && (
              <span className="code mr-2">
                {formatTime(shot.t_start)} to {formatTime(shot.t_end)}
              </span>
            )}
            <strong className="font-semibold">{SCENES[shot.scene_label] ?? words(shot.scene_label)}.</strong> The light is {words(shot.illumination)} and visibility is {words(shot.visibility)}. {cleaning(shot)}
          </p>
          {shot.before_url && shot.after_url && (
            <div className="max-w-xl">
              <BeforeAfter beforeUrl={shot.before_url} afterUrl={shot.after_url} label={`Shot ${shot.id}`} />
            </div>
          )}
        </li>
      ))}
    </ul>
  );
}

export function TraceTable({ trace, seconds }: { trace: TraceEvent[]; seconds: number }) {
  return (
    <details className="border-y-2 border-ink py-3">
      <summary className="sign min-h-8 text-2xl">How this was analysed</summary>
      <p className="mt-2 max-w-[70ch]">
        Every step the analyser took, in order. The whole analysis took {seconds.toFixed(1)} seconds.
      </p>
      <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Analysis steps">
        <table className="w-full min-w-[720px] text-left text-sm">
          <thead>
            <tr className="border-b-2 border-ink align-bottom">
              {["Step", "Input", "Decision", "Why", "Time", "GPU time"].map((h) => (
                <th key={h} scope="col" className="py-2 pr-4 font-semibold">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {trace.map((e, i) => (
              <tr key={i} className="border-b border-rule align-top">
                <th scope="row" className="py-2 pr-4 font-semibold">
                  {words(e.node)}
                </th>
                <td className="py-2 pr-4">{e.input_summary}</td>
                <td className="py-2 pr-4">
                  {e.decision}
                  {e.fallback_used && " (fallback rule used)"}
                </td>
                <td className="py-2 pr-4">{e.rationale}</td>
                <td className="code py-2 pr-4 whitespace-nowrap">{Math.round(e.duration_ms)} ms</td>
                <td className="code py-2 whitespace-nowrap">{Math.round(e.gpu_ms)} ms</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
