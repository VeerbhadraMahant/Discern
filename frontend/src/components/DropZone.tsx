import { UploadSimple } from "@phosphor-icons/react";
import { useId, useState } from "react";
import type { InfoResponse } from "../api/types";
import { formatBytes, formatTime } from "../lib/format";

type Limits = InfoResponse["limits"];

/** The types the analyser takes (serve/session.py). */
const VIDEO = /\.(mp4|mov|webm)$/i;
const IMAGE = /\.(jpe?g|png|webp)$/i;

/** Length of a local video, or null when this browser cannot read it: the server then decides. */
function readDuration(file: File): Promise<number | null> {
  return new Promise((resolve) => {
    const video = document.createElement("video");
    const url = URL.createObjectURL(file);
    const done = (seconds: number | null) => {
      clearTimeout(timer);
      URL.revokeObjectURL(url);
      resolve(seconds);
    };
    const timer = setTimeout(() => done(null), 3000);
    video.preload = "metadata";
    video.onloadedmetadata = () => done(Number.isFinite(video.duration) ? video.duration : null);
    video.onerror = () => done(null);
    video.src = url;
  });
}

/** What is wrong with a file and what to do about it, before anything is uploaded. */
export async function checkFile(file: File, limits: Limits | null, duration = readDuration): Promise<string | null> {
  const isVideo = VIDEO.test(file.name);
  if (!isVideo && !IMAGE.test(file.name)) return `${file.name} cannot be read here. Choose an MP4, MOV, WebM, JPEG, PNG or WebP file.`;
  if (file.size === 0) return `${file.name} is empty. Choose another file.`;
  if (!limits) return null;
  if (file.size > limits.max_upload_mb * 1024 * 1024) {
    return `${file.name} is ${formatBytes(file.size)} and the limit is ${limits.max_upload_mb} MB. Trim it, or export it at a lower resolution.`;
  }
  const seconds = isVideo ? await duration(file) : null;
  if (seconds !== null && seconds > limits.max_video_seconds + 0.5) {
    return `${file.name} is ${formatTime(seconds)} long and the limit is ${formatTime(limits.max_video_seconds)}. Trim it to the part you care about.`;
  }
  return null;
}

/** Lives on the blue sign panel. */
export function DropZone({ limits, onFile }: { limits: Limits | null; onFile: (file: File) => void }) {
  const id = useId();
  const [error, setError] = useState<string | null>(null);
  const [over, setOver] = useState(false);

  const accept = async (file: File | undefined) => {
    if (!file) return;
    const problem = await checkFile(file, limits);
    setError(problem);
    if (!problem) onFile(file);
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setOver(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        void accept(e.dataTransfer.files[0]);
      }}
      className={`flex flex-col items-center gap-3 rounded-plate border-2 border-dashed border-sheet p-5 text-center transition-colors duration-150 ${over ? "bg-blue-dark" : ""}`}
    >
      <label htmlFor={id} className="btn text-lg has-[:focus-visible]:outline-3 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-sheet">
        <UploadSimple size={22} weight="bold" aria-hidden="true" />
        Open a clip
        <input
          id={id}
          type="file"
          accept=".mp4,.mov,.webm,.jpg,.jpeg,.png,.webp"
          className="sr-only"
          aria-describedby={`${id}-help`}
          aria-invalid={error !== null}
          onChange={(e) => {
            void accept(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </label>
      <p id={`${id}-help`} className="text-[15px]">
        or drop a video or picture here
        {limits && `. Up to ${limits.max_upload_mb} MB, at most ${formatTime(limits.max_video_seconds)} long.`}
      </p>
      {error && (
        <p role="alert" className="w-full rounded-plate bg-sheet p-3 text-left text-ink">
          {error}
        </p>
      )}
    </div>
  );
}
