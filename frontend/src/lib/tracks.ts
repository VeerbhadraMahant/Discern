import type { Box, Track } from "../api/types";

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Box of a track at `t`: linear interpolation between samples, null outside `t_start..t_end`. */
export function boxAt(track: Track, t: number): Box | null {
  const { times, boxes } = track;
  const n = Math.min(times.length, boxes.length);
  if (n === 0 || t < track.t_start || t > track.t_end) return null;
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (times[mid]! <= t) lo = mid;
    else hi = mid - 1;
  }
  const a = boxes[lo]!;
  const b = boxes[lo + 1];
  const t0 = times[lo]!;
  const t1 = times[lo + 1];
  if (!b || t1 === undefined || t <= t0 || t1 <= t0) return a;
  const f = (t - t0) / (t1 - t0);
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f, a[3] + (b[3] - a[3]) * f];
}

/** Where a `mediaW` x `mediaH` picture lands inside a box when shown with `object-fit: contain`. */
export function containRect(boxW: number, boxH: number, mediaW: number, mediaH: number): Rect {
  if (!(boxW > 0 && boxH > 0 && mediaW > 0 && mediaH > 0)) return { x: 0, y: 0, w: 0, h: 0 };
  const scale = Math.min(boxW / mediaW, boxH / mediaH);
  const w = mediaW * scale;
  const h = mediaH * scale;
  return { x: (boxW - w) / 2, y: (boxH - h) / 2, w, h };
}

/** The moment when most of these tracks are visible together, to show them all at once. */
export function bestMoment(tracks: Track[]): number {
  let best = 0;
  let most = 0;
  for (const { t_start: t } of tracks) {
    const visible = tracks.filter((o) => o.t_start <= t && t <= o.t_end).length;
    if (visible > most) {
      most = visible;
      best = t;
    }
  }
  return best;
}
