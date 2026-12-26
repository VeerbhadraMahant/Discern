import type { SafetyEvent } from "../api/types";

/** Linear map between seconds and pixels, with room at both ends for a sign plate to stand at 0 and at the end. */
export interface TimeScale {
  duration: number;
  width: number;
  pad: number;
}

export function timeToX({ duration, width, pad }: TimeScale, t: number): number {
  const f = duration > 0 ? Math.min(1, Math.max(0, t / duration)) : 0;
  return pad + f * Math.max(0, width - 2 * pad);
}

export function xToTime({ duration, width, pad }: TimeScale, x: number): number {
  const span = width - 2 * pad;
  return span > 0 ? Math.min(1, Math.max(0, (x - pad) / span)) * duration : 0;
}

const STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600];

/** Smallest round step in seconds, a multiple of `unit`, that keeps marks at least `minPx` apart. */
export function niceStep(scale: TimeScale, minPx: number, unit = 1): number {
  const pxPerSecond = (scale.width - 2 * scale.pad) / Math.max(scale.duration, 1e-6);
  return STEPS.find((s) => s % unit === 0 && s * pxPerSecond >= minPx) ?? STEPS[STEPS.length - 1]!;
}

/** Keyboard step of the scrubber. Returns the new time, or null when the key is not ours. */
export function keyToTime(key: string, shift: boolean, t: number, duration: number): number | null {
  const by = (d: number) => Math.min(duration, Math.max(0, Math.round((t + d) * 1000) / 1000));
  switch (key) {
    case "ArrowRight":
    case "ArrowUp":
      return by(shift ? 1 : 0.1);
    case "ArrowLeft":
    case "ArrowDown":
      return by(shift ? -1 : -0.1);
    case "PageUp":
      return by(5);
    case "PageDown":
      return by(-5);
    case "Home":
      return 0;
    case "End":
      return duration;
    default:
      return null;
  }
}

export interface Plate {
  x: number;
  row: number;
  /** More than one when the road is too crowded to give each event its own sign. */
  events: SafetyEvent[];
}

/** Stand each event at its time, on the lowest free row; when all rows are taken, share the nearest sign. */
export function layoutPlates(events: SafetyEvent[], scale: TimeScale, plateWidth: number, rows: number): Plate[] {
  const last: (Plate | undefined)[] = Array.from({ length: rows });
  const plates: Plate[] = [];
  for (const event of [...events].sort((a, b) => a.t_peak - b.t_peak)) {
    const x = timeToX(scale, event.t_peak);
    const row = last.findIndex((p) => !p || p.x + plateWidth <= x);
    if (row >= 0) {
      const plate = { x, row, events: [event] };
      last[row] = plate;
      plates.push(plate);
    } else {
      const nearest = last.reduce((a, b) => (b!.x > a!.x ? b : a))!;
      nearest.events.push(event);
    }
  }
  return plates;
}
