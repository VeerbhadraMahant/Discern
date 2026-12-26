import type { Certainty, Track } from "../api/types";

export const CERTAINTY: Record<Certainty, string> = { likely: "Likely", review: "To review" };

const PLURALS: Record<string, string> = { person: "People on foot", bicycle: "Bicycles", motorcycle: "Motorcycles", car: "Cars", auto_rickshaw: "Auto-rickshaws", bus: "Buses", truck: "Trucks", animal: "Animals" };

export function roadUserClass(label: string, many = false): string {
  if (many && PLURALS[label]) return PLURALS[label];
  if (label === "auto_rickshaw") return "Auto-rickshaw";
  const words = label.replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function roadUserName(track: Pick<Track, "id" | "label">): string {
  return `${roadUserClass(track.label)} ${track.id}`;
}
