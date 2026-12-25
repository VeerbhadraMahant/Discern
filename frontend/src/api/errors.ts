export type DiscernErrorKind = "network" | "quota" | "too_large" | "unreadable" | "expired" | "backend" | "invalid";

/** An error with what happened (`message`) and what to do next (`next`), both shown to the visitor. */
export class DiscernError extends Error {
  readonly kind: DiscernErrorKind;
  readonly next: string;

  constructor(kind: DiscernErrorKind, message: string, next: string) {
    super(message);
    this.name = "DiscernError";
    this.kind = kind;
    this.next = next;
  }
}

/** The backend sends one human readable sentence; its wording decides which recovery we can offer. */
const PATTERNS: [RegExp, DiscernErrorKind, string][] = [
  [/session .*expired|unknown session/i, "expired", "Open the clip again to analyse it in a new session."],
  [/quota/i, "quota", "The free GPU allowance resets within a day. Signing in to Hugging Face raises it. The sample reports work without it."],
  [/exceeds|too (large|long|big)|at most|longer than|limit/i, "too_large", "Trim the clip to the seconds you care about, or export it at a lower resolution, then open it again."],
  [/could not be (read|opened|decoded)|can(not|'t) (be )?(read|open|decode)|unsupported|corrupt|not (a|an) (valid )?(image|video)/i, "unreadable", "Export the clip as an MP4 (H.264) or a JPEG and open it again."],
];

function sentence(text: string): string {
  const s = text.trim();
  if (!s) return "";
  const cap = s.charAt(0).toUpperCase() + s.slice(1);
  return /[.!?]$/.test(cap) ? cap : `${cap}.`;
}

export function backendError(message: string): DiscernError {
  const text = sentence(message) || "The analyser could not finish that request.";
  const hit = PATTERNS.find(([re]) => re.test(text));
  if (!hit) return new DiscernError("backend", text, "Try again. If it keeps failing, open a different clip.");
  return new DiscernError(hit[1], hit[1] === "expired" ? "Your session has ended and its files were deleted." : text, hit[2]);
}

export function networkError(): DiscernError {
  return new DiscernError(
    "network",
    "The analyser cannot be reached.",
    "Check your connection and try again. The sample reports work without it.",
  );
}

export function invalidError(what: string): DiscernError {
  return new DiscernError(
    "invalid",
    `The analyser sent a reply this page does not understand (${what}).`,
    "Reload the page. If it happens again, the page and the analyser are out of date with each other.",
  );
}

/** Errors thrown by the Gradio client: a failed event carries `stage: "error"`, anything else is the network. */
export function toDiscernError(e: unknown): DiscernError {
  if (e instanceof DiscernError) return e;
  if (e instanceof Error && ("stage" in e || /quota/i.test(e.message))) return backendError(e.message);
  return networkError();
}
