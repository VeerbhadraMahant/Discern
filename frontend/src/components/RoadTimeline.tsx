import { useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent, RefObject } from "react";
import type { SafetyEvent } from "../api/types";
import { CHECKS } from "../content/checks";
import { CERTAINTY } from "../content/labels";
import { formatTime, formatTimecode, plural } from "../lib/format";
import { keyToTime, layoutPlates, niceStep, timeToX, xToTime } from "../lib/timeline";
import type { Playback } from "../state/playback";
import { SignPlate } from "./Pictogram";

const PLATE = 32;
const ROW = 30;
const LANE = 44;
const PAD = 20;

function useWidth(ref: RefObject<HTMLElement | null>): number {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(() => setWidth(el.clientWidth));
    observer.observe(el);
    return () => observer.disconnect();
  }, [ref]);
  return width;
}

/** A car seen from above. The line through it is the exact time. */
export function RoadCar() {
  return (
    <svg viewBox="0 0 34 18" width="34" height="18" className="block" aria-hidden="true">
      <rect x="0.5" y="0.5" width="33" height="17" rx="5" fill="var(--color-sheet)" stroke="var(--color-ink)" />
      <path d="M21 3h3.5a3 3 0 0 1 2.5 3v6a3 3 0 0 1-2.5 3H21zM6 4h3v10H6z" fill="var(--color-road)" />
    </svg>
  );
}

/**
 * The clip as a strip of road. The lane dashes are the time scale, every event stands at its time as a
 * sign, and its duration is painted on the carriageway.
 */
export function RoadTimeline({
  playback,
  events,
  selectedId,
  onSelect,
}: {
  playback: Playback;
  events: SafetyEvent[];
  selectedId: number | null;
  onSelect: (event: SafetyEvent) => void;
}) {
  const { duration } = playback;
  const box = useRef<HTMLDivElement>(null);
  const slider = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);
  const width = useWidth(box);
  const scale = useMemo(() => ({ duration, width, pad: PAD }), [duration, width]);
  const plates = useMemo(() => (width ? layoutPlates(events, scale, PLATE + 2, width < 600 ? 2 : 3) : []), [events, scale, width]);
  const [tabStop, setTabStop] = useState(0);

  const rows = Math.max(1, ...plates.map((p) => p.row + 1));
  const signs = events.length ? PLATE + 12 + (rows - 1) * ROW : 14;
  const dash = niceStep(scale, 12);
  const labels = niceStep(scale, 58, dash);
  const marks = (step: number) => (width ? Array.from({ length: Math.floor(duration / step + 1e-6) + 1 }, (_, i) => i * step) : []);

  useEffect(() => {
    const update = () => {
      if (head.current) head.current.style.transform = `translateX(${timeToX(scale, playback.time)}px)`;
      const el = slider.current;
      if (!el) return;
      const text = `${formatTimecode(playback.time)} of ${formatTimecode(duration)}`;
      if (el.getAttribute("aria-valuetext") !== text) {
        el.setAttribute("aria-valuenow", playback.time.toFixed(1));
        el.setAttribute("aria-valuetext", text);
      }
    };
    update();
    return playback.subscribe(update);
  }, [playback, scale, duration]);

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key === " ") {
      e.preventDefault();
      playback.toggle();
      return;
    }
    const t = keyToTime(e.key, e.shiftKey, playback.time, duration);
    if (t === null || e.ctrlKey || e.metaKey || e.altKey) return;
    e.preventDefault();
    playback.pause();
    playback.seek(t);
  };

  const scrub = (e: PointerEvent<HTMLDivElement>) => {
    if (e.type === "pointerdown") {
      if (e.button !== 0) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      playback.pause();
    } else if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    playback.seek(xToTime(scale, e.clientX - e.currentTarget.getBoundingClientRect().left));
  };

  const onPlateKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    const next = Math.min(plates.length - 1, Math.max(0, Math.min(tabStop, plates.length - 1) + step));
    if (!step) return;
    e.preventDefault();
    setTabStop(next);
    e.currentTarget.querySelectorAll("button")[next]?.focus();
  };

  return (
    <>
    <div ref={box} className="relative w-full select-none" style={{ height: signs + LANE + 24 }}>
      <div className="absolute inset-x-0 top-0 bg-verge" style={{ height: signs }} />
      <svg className="absolute left-0" style={{ top: signs }} width={width} height={LANE + 24} aria-hidden="true">
        <rect width={width} height={LANE} fill="var(--color-road)" />
        {[...events.filter((e) => e.certainty === "review"), ...events.filter((e) => e.certainty === "likely")].map((e) => (
          <rect
            key={e.id}
            x={timeToX(scale, e.t_start)}
            width={Math.max(4, timeToX(scale, e.t_end) - timeToX(scale, e.t_start))}
            y={5}
            height={LANE - 10}
            fill={`var(--color-${e.certainty})`}
          />
        ))}
        <path d={`M0 4H${width}M0 ${LANE - 4}H${width}`} stroke="var(--color-paint)" strokeWidth="2" />
        {marks(dash).map((t) => {
          const x = timeToX(scale, t);
          const end = Math.min(timeToX(scale, t + dash / 2), width - PAD);
          return end > x ? <rect key={t} x={x} y={LANE / 2 - 1.5} width={end - x} height={3} fill="var(--color-paint)" /> : null;
        })}
        {marks(labels).map((t) => {
          const x = timeToX(scale, t);
          const last = t > 0 && x > width - 44;
          return (
            <g key={t}>
              <path d={`M${x} ${LANE}v5`} stroke="var(--color-ink)" strokeWidth="2" />
              <text x={last ? width : x} y={LANE + 19} textAnchor={last ? "end" : t === 0 ? "start" : "middle"} dx={t === 0 ? -6 : 0} className="code" fontSize="13" fill="var(--color-muted)">
                {formatTime(t)}
              </text>
            </g>
          );
        })}
      </svg>

      <div
        ref={slider}
        role="slider"
        tabIndex={0}
        aria-label="Position in the clip"
        aria-valuemin={0}
        aria-valuemax={duration}
        aria-valuenow={0}
        aria-describedby="scrub-help"
        className="absolute inset-0 cursor-ew-resize touch-pan-y focus-visible:-outline-offset-2"
        onKeyDown={onKeyDown}
        onPointerDown={scrub}
        onPointerMove={scrub}
      />
      <p id="scrub-help" className="sr-only">
        Arrow keys move a tenth of a second, with Shift a second, Page Up and Page Down five seconds. Space plays or pauses.
      </p>

      <div ref={head} className="pointer-events-none absolute top-0 left-0 w-0" style={{ height: signs + LANE }}>
        <span className="absolute -left-px w-0.5 bg-blue" style={{ height: signs }} />
        <span className="absolute -left-px w-0.5 bg-sheet" style={{ top: signs, height: LANE }} />
        <span className="absolute -left-[17px]" style={{ top: signs + LANE / 2 - 9 }}>
          <RoadCar />
        </span>
      </div>

      {plates.length > 0 && (
        <div role="group" aria-label="Flagged moments on the road, arrow keys move between signs" onKeyDown={onPlateKey}>
          {plates.map((p, i) => {
            const at = p.events.findIndex((e) => e.id === selectedId);
            const front = p.events[Math.max(0, at)]!;
            const more = p.events.length - 1;
            const bottom = 10 + p.row * ROW;
            return (
              <div key={p.events[0]!.id} className="planted absolute top-0 w-0" style={{ left: p.x, height: signs, zIndex: at >= 0 ? 2 : 1, animationDelay: `${Math.min(i, 12) * 40}ms` }}>
                <span className="pointer-events-none absolute bottom-0 -left-px w-0.5 bg-ink" style={{ height: bottom }} />
                <button
                  type="button"
                  tabIndex={i === Math.min(tabStop, plates.length - 1) ? 0 : -1}
                  onFocus={() => setTabStop(i)}
                  onClick={() => onSelect(p.events[(at + 1) % p.events.length]!)}
                  aria-pressed={at >= 0}
                  aria-label={`${CHECKS[front.kind].name}, ${CERTAINTY[front.certainty].toLowerCase()}, at ${formatTimecode(front.t_peak)}${more ? `, and ${more} more close by` : ""}`}
                  title={`${CHECKS[front.kind].name} at ${formatTimecode(front.t_peak)}${more ? `, and ${more} more close by` : ""}`}
                  className={`absolute -left-4 size-8 transition-transform duration-150 hover:scale-115 ${front.certainty === "likely" ? "rounded-[6px]" : "rounded-full"} ${at >= 0 ? "scale-115 outline-3 outline-offset-1 outline-blue" : ""}`}
                  style={{ bottom }}
                >
                  <SignPlate kind={front.kind} certainty={front.certainty} />
                  {more > 0 && <span className="sign absolute -top-2 -right-2 min-w-5 rounded-full bg-ink px-1 text-center text-[13px] leading-5 text-sheet">{p.events.length}</span>}
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
    <p className="text-right text-sm text-muted">One lane dash is {plural(dash, "second")}</p>
    </>
  );
}
