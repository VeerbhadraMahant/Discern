import type { Report } from "../api/types";
import { listWords, plural } from "./format";

/** The report's headline and what it does not cover. An empty list must never read as "safe". */
export function verdict({ events, checks }: Pick<Report, "events" | "checks">): { title: string; caveat: string | null } {
  const ran = checks.filter((c) => c.ran).length;
  const skipped = checks.length - ran;
  const notRun = skipped ? `${plural(skipped, "check")} could not run on this clip, so this report says nothing about ${skipped === 1 ? "it" : "them"}.` : null;
  if (events.length) {
    const likely = events.filter((e) => e.certainty === "likely").length;
    const parts = [likely && `${likely} likely`, events.length - likely && `${events.length - likely} to review`].filter(Boolean) as string[];
    return { title: `${plural(events.length, "moment")} flagged: ${listWords(parts)}`, caveat: notRun };
  }
  if (!ran) return { title: "No check could run on this clip", caveat: "Nothing was looked for, so nothing here says the road is safe." };
  return {
    title: `Nothing flagged by the ${plural(ran, "check")} that ran`,
    caveat: [notRun, "That is not proof that the road is safe."].filter(Boolean).join(" "),
  };
}
