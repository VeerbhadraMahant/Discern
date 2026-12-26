import { absolutizeMedia } from "../api/client";
import type { MediaKind, SampleReport } from "../api/types";

/** What vite.config.ts reads from every public/samples/<name>/report.json at build time. */
export interface SampleInfo {
  name: string;
  dir: string;
  title: string;
  author: string;
  license: string;
  kind: MediaKind;
  duration: number;
  width: number;
  height: number;
  flagged: number;
  poster: string | null;
}

/** Sorted by folder name; the first one plays on the home page. */
export const SAMPLES: SampleInfo[] = __SAMPLES__;

export async function loadSample(name: string): Promise<SampleReport> {
  const info = SAMPLES.find((s) => s.name === name);
  if (!info) throw new Error(`There is no sample report called "${name}".`);
  const res = await fetch(`${info.dir}report.json`);
  if (!res.ok) throw new Error("The sample report could not be loaded.");
  const report = (await res.json()) as SampleReport;
  return absolutizeMedia(report, new URL(info.dir, location.href).toString());
}
