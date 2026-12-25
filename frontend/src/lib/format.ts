function clock(seconds: number, whole: string): string {
  const total = Math.floor(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${whole}` : `${m}:${whole}`;
}

/** m:ss under an hour, h:mm:ss from an hour up. */
export function formatTime(seconds: number): string {
  const s = Math.max(0, seconds);
  return clock(s, String(Math.floor(s) % 60).padStart(2, "0"));
}

/** m:ss.t, for a moment that must be found exactly. */
export function formatTimecode(seconds: number): string {
  const s = Math.floor(Math.max(0, seconds) * 10 + 1e-6) / 10;
  return clock(s, (s % 60).toFixed(1).padStart(4, "0"));
}

export function formatBytes(n: number): string {
  return n < 1024 * 1024 ? `${(n / 1024).toFixed(1)} KB` : `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}

/** "a", "a and b", "a, b and c". */
export function listWords(items: string[]): string {
  return items.length < 2 ? (items[0] ?? "") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`;
}
