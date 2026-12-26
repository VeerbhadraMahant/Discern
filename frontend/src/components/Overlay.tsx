import { useEffect, useRef } from "react";
import type { SafetyEvent, Track } from "../api/types";
import { roadUserName } from "../content/labels";
import { boxAt, containRect } from "../lib/tracks";
import type { Playback } from "../state/playback";

export type Tone = "likely" | "review" | "blue";
/** The road users the page is pointing at, and in which colour. */
export interface Highlight {
  ids: ReadonlySet<number>;
  tone: Tone;
}

const cssVar = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Boxes over the picture, drawn on a canvas so 200 road users still redraw within a frame. */
export function Overlay({
  playback,
  tracks,
  events,
  width,
  height,
  highlight,
  showAll,
}: {
  playback: Playback;
  tracks: Track[];
  events: SafetyEvent[];
  width: number;
  height: number;
  highlight: Highlight | null;
  showAll: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const color = { likely: cssVar("--color-likely"), review: cssVar("--color-review"), blue: cssVar("--color-blue"), ink: cssVar("--color-ink"), sheet: cssVar("--color-sheet") };
    const font = cssVar("--font-sans");

    /** A label standing on `y`, or hanging from `below` when there is no room or another label is there. */
    let taken: [number, number, number, number][] = [];
    const plate = (text: string, x: number, y: number, below: number, size: number, bg: string, fg: string, maxX: number) => {
      ctx.font = `600 ${size}px ${font}`;
      const w = ctx.measureText(text).width + size * 0.7;
      const h = size * 1.4;
      const left = Math.max(0, Math.min(x, maxX - w));
      const clash = taken.some(([l, t, r, b]) => left < r && left + w > l && y - h < b && y > t);
      const top = clash ? below : Math.max(0, y - h);
      taken.push([left, top, left + w, top + h]);
      ctx.fillStyle = bg;
      ctx.fillRect(left, top, w, h);
      ctx.fillStyle = fg;
      ctx.fillText(text, left + size * 0.35, top + h * 0.74);
    };

    const draw = () => {
      const cw = canvas.clientWidth;
      const ch = canvas.clientHeight;
      const dpr = window.devicePixelRatio || 1;
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }
      const r = containRect(cw, ch, width, height);
      const s = r.w / width;
      ctx.setTransform(dpr, 0, 0, dpr, r.x * dpr, r.y * dpr);
      ctx.clearRect(-r.x, -r.y, cw, ch);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, r.w, r.h);
      ctx.clip();
      const t = playback.frame;
      taken = [];

      // Nothing selected: point at whatever is flagged at this moment.
      const tones = new Map<number, Tone>();
      if (highlight) for (const id of highlight.ids) tones.set(id, highlight.tone);
      else for (const e of events) if (t >= e.t_start && t <= e.t_end) for (const id of e.track_ids) if (tones.get(id) !== "likely") tones.set(id, e.certainty);

      const quiet = tones.size > 0;
      const loud: [Track, number, number, number, number, Tone][] = [];
      for (const track of tracks) {
        const tone = tones.get(track.id);
        if (!tone && !showAll) continue;
        const b = boxAt(track, t);
        if (!b) continue;
        const x = b[0] * s;
        const y = b[1] * s;
        const w = (b[2] - b[0]) * s;
        const h = (b[3] - b[1]) * s;
        if (tone) {
          loud.push([track, x, y, w, h, tone]);
          continue;
        }
        ctx.globalAlpha = quiet ? 0.45 : 1;
        ctx.lineWidth = 3;
        ctx.strokeStyle = color.ink;
        ctx.strokeRect(x, y, w, h);
        ctx.lineWidth = 1.25;
        ctx.strokeStyle = color.sheet;
        ctx.strokeRect(x, y, w, h);
        // Small boxes carry the number only, and none has a label while others are pointed at.
        if (!quiet && w >= 18) plate(w >= 64 ? roadUserName(track) : String(track.id), x, y, y, 11, color.ink, color.sheet, r.w);
        ctx.globalAlpha = 1;
      }
      for (const [, x, y, w, h, tone] of loud) {
        ctx.lineWidth = 6;
        ctx.strokeStyle = tone === "review" ? color.ink : color.sheet;
        ctx.strokeRect(x, y, w, h);
        ctx.lineWidth = 3;
        ctx.strokeStyle = color[tone];
        ctx.strokeRect(x, y, w, h);
      }
      for (const [track, x, y, , h, tone] of loud) {
        plate(roadUserName(track), x - 3, y - 3, y + h + 3, 14, color[tone], tone === "review" ? color.ink : color.sheet, r.w);
      }
      ctx.restore();
    };

    draw();
    let shown = playback.frame;
    const stop = playback.subscribe(() => {
      if (playback.frame !== shown) {
        shown = playback.frame;
        draw();
      }
    });
    const resize = new ResizeObserver(draw);
    resize.observe(canvas);
    void document.fonts?.ready.then(draw);
    return () => {
      stop();
      resize.disconnect();
    };
  }, [playback, tracks, events, width, height, highlight, showAll]);

  return <canvas ref={ref} className="pointer-events-none absolute inset-0 size-full" aria-hidden="true" />;
}
