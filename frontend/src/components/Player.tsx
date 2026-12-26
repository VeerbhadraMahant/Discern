import { CornersIn, CornersOut, Pause, Play, SkipBack, SkipForward } from "@phosphor-icons/react";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import type { Report, SafetyEvent, Track } from "../api/types";
import { formatTimecode } from "../lib/format";
import type { Playback } from "../state/playback";
import { Overlay } from "./Overlay";
import type { Highlight } from "./Overlay";
import { RoadTimeline } from "./RoadTimeline";

function Timecode({ playback }: { playback: Playback }) {
  const text = useSyncExternalStore(playback.subscribe, () => formatTimecode(playback.time));
  return (
    <span className="code text-[15px] whitespace-nowrap">
      {text} <span className="text-muted max-sm:hidden">/ {formatTimecode(playback.duration)}</span>
    </span>
  );
}

const ICON_BUTTON = "inline-flex size-9 items-center justify-center rounded-plate hover:bg-verge sm:size-11";

/** The picture with its boxes, the controls, and the road timeline. An image gets the picture only. */
export function Player({
  report,
  playback,
  tracks,
  highlight,
  selectedId,
  onSelect,
  autoPlay = false,
  maxHeight = "max(18rem, calc(100dvh - 24.5rem))",
}: {
  report: Report;
  playback: Playback;
  tracks: Track[];
  highlight: Highlight | null;
  selectedId: number | null;
  onSelect: (event: SafetyEvent) => void;
  autoPlay?: boolean;
  maxHeight?: string;
}) {
  const frame = useRef<HTMLElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const [showAll, setShowAll] = useState(true);
  const [full, setFull] = useState(false);
  const [broken, setBroken] = useState(false);
  const playing = useSyncExternalStore(playback.subscribe, () => playback.playing);
  const { width, height, events } = report;
  const isVideo = report.kind === "video";

  useEffect(() => (video.current ? playback.attach(video.current) : undefined), [playback]);

  useEffect(() => {
    const onChange = () => setFull(document.fullscreenElement === frame.current && frame.current !== null);
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);

  const step = (dir: 1 | -1) => {
    const byTime = [...events].sort((a, b) => a.t_peak - b.t_peak);
    const at = byTime.findIndex((e) => e.id === selectedId);
    if (at >= 0) return byTime[at + dir];
    return dir > 0 ? byTime.find((e) => e.t_peak > playback.time + 0.05) : byTime.findLast((e) => e.t_peak < playback.time - 0.05);
  };
  const jump = (dir: 1 | -1) => {
    const next = step(dir);
    if (next) onSelect(next);
  };

  const media = { className: "absolute inset-0 size-full object-contain", onError: () => setBroken(true) };

  return (
    <figure ref={frame} className="player min-w-0">
      <div className="stage relative mx-auto w-full overflow-hidden bg-road" style={{ aspectRatio: `${width} / ${height}`, maxHeight }}>
        {isVideo ? (
          <video
            {...media}
            ref={video}
            src={report.media_url}
            preload="auto" // no poster: it is a later picture, and the boxes on top are those of 0:00
            muted
            playsInline
            loop={autoPlay}
            autoPlay={autoPlay && !matchMedia("(prefers-reduced-motion: reduce)").matches}
            onClick={playback.toggle}
            aria-label="The analysed clip"
          />
        ) : (
          <img {...media} src={report.media_url} alt="The analysed picture" />
        )}
        <Overlay playback={playback} tracks={tracks} events={events} width={width} height={height} highlight={highlight} showAll={showAll} />
        {broken && (
          <p role="alert" className="absolute inset-x-4 top-4 rounded-plate bg-sheet p-3">
            The {isVideo ? "clip" : "picture"} can no longer be loaded. It may have been deleted when the session ended. Open the file again to analyse it.
          </p>
        )}
      </div>

      <div className="flex flex-wrap items-center py-1 sm:gap-x-1">
        {isVideo && (
          <>
            <button type="button" className={ICON_BUTTON} onClick={playback.toggle} aria-label={playing ? "Pause" : "Play"}>
              {playing ? <Pause weight="fill" size={22} aria-hidden="true" /> : <Play weight="fill" size={22} aria-hidden="true" />}
            </button>
            {events.length > 0 && (
              <>
                <button type="button" className={ICON_BUTTON} onClick={() => jump(-1)} aria-label="Previous flagged moment">
                  <SkipBack weight="fill" size={20} aria-hidden="true" />
                </button>
                <button type="button" className={ICON_BUTTON} onClick={() => jump(1)} aria-label="Next flagged moment">
                  <SkipForward weight="fill" size={20} aria-hidden="true" />
                </button>
              </>
            )}
            <span className="px-1 sm:px-2">
              <Timecode playback={playback} />
            </span>
          </>
        )}
        <label className="ml-auto flex min-h-11 cursor-pointer items-center gap-2 px-1 sm:px-2">
          <input type="checkbox" className="size-4.5" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} />
          All boxes
        </label>
        {document.fullscreenEnabled && (
          <button
            type="button"
            className={ICON_BUTTON}
            onClick={() => void (full ? document.exitFullscreen() : frame.current?.requestFullscreen())}
            aria-label={full ? "Leave full screen" : "Full screen"}
          >
            {full ? <CornersIn size={22} aria-hidden="true" /> : <CornersOut size={22} aria-hidden="true" />}
          </button>
        )}
      </div>
      {isVideo && <RoadTimeline playback={playback} events={events} selectedId={selectedId} onSelect={onSelect} />}
    </figure>
  );
}
