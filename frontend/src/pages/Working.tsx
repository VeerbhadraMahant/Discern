import type { Job } from "../state/live";
import { RoadCar } from "../components/RoadTimeline";

/** Shown while the analysis streams. Every word and the percentage come from the server or from what this page is doing. */
export function Working({ job, onCancel }: { job: Extract<Job, { status: "working" }>; onCancel: () => void }) {
  const percent = job.progress === null ? null : Math.round(Math.min(1, Math.max(0, job.progress)) * 100);
  return (
    <main id="main" className="page flex max-w-4xl! flex-col gap-6 pt-8 pb-24">
      <div>
        <h1 className="text-4xl">Analysing your clip</h1>
        <p className="mt-1">{job.name}</p>
      </div>
      <div
        role="progressbar"
        aria-label="Analysis progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent ?? undefined}
        className="relative h-14 overflow-hidden bg-road"
      >
        <span className="absolute inset-x-0 top-1 h-0.5 bg-paint" />
        <span className="absolute inset-x-0 bottom-1 h-0.5 bg-paint" />
        <svg className="absolute inset-0 size-full" aria-hidden="true">
          <line x1="0" x2="100%" y1="50%" y2="50%" stroke="var(--color-paint)" strokeWidth="3" strokeDasharray="14 14" />
        </svg>
        <span className="absolute inset-y-1.5 left-0 bg-blue transition-[width] duration-300" style={{ width: `${percent ?? 0}%` }} />
        <span className="absolute top-1/2 -translate-y-1/2 transition-[left] duration-300" style={{ left: `clamp(4px, calc(${percent ?? 0}% - 17px), calc(100% - 38px))` }}>
          <RoadCar />
        </span>
      </div>
      <p className="flex flex-wrap justify-between gap-x-6 text-lg">
        <span role="status">{job.messages.at(-1)}</span>
        {percent !== null && <span className="sign text-2xl">{percent}%</span>}
      </p>
      {job.messages.length > 1 && (
        <ol aria-label="Finished steps" className="border-t border-rule text-muted">
          {job.messages.slice(0, -1).map((m, i) => (
            <li key={i} className="border-b border-rule py-1.5">
              {m}
            </li>
          ))}
        </ol>
      )}
      <p className="max-w-[65ch]">Keep this tab open. The report opens here when the analysis ends.</p>
      <button type="button" className="btn self-start" onClick={onCancel}>
        Stop and delete the clip
      </button>
    </main>
  );
}
