import { backendError, invalidError, networkError, toDiscernError } from "./errors";
import type { AnalyseMessage, AskResponse, DiscernClient, FeedbackRequest, InfoResponse, UploadResponse } from "./types";

/** The slice of the Gradio client this wrapper needs; faked in tests. */
export interface GradioLike {
  predict(endpoint: string, payload?: Record<string, unknown>): Promise<{ data: unknown }>;
  submit(
    endpoint: string,
    payload?: Record<string, unknown>,
  ): AsyncIterable<{ type?: string; data?: unknown; stage?: string; message?: unknown }>;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** Unwrap a Gradio data array into the endpoint's JSON object, mapping `{ok:false}` to a typed error. */
export function unwrap<T>(data: unknown, endpoint: string): T {
  const first = Array.isArray(data) ? data[0] : data;
  if (!isRecord(first) || typeof first.ok !== "boolean") throw invalidError(endpoint);
  if (!first.ok) throw backendError(typeof first.error === "string" ? first.error : "");
  return first as T;
}

/**
 * The backend returns media as root-relative Gradio file URLs ("/gradio_api/file=..."). Resolve every
 * `*_url` string against the Gradio server (keeping any path prefix it is mounted under) so the browser
 * fetches them from there, not from this app's origin.
 */
export function absolutizeMedia<T>(value: T, root: string): T {
  if (Array.isArray(value)) return value.map((v) => absolutizeMedia(v, root)) as unknown as T;
  if (!isRecord(value)) return value;
  const out: Record<string, unknown> = {};
  for (const [key, v] of Object.entries(value)) {
    out[key] =
      key.endsWith("_url") && typeof v === "string" && v !== ""
        ? new URL(v.replace(/^\/+/, ""), root.endsWith("/") ? root : `${root}/`).toString()
        : absolutizeMedia(v, root);
  }
  return out as T;
}

export class GradioDiscernClient implements DiscernClient {
  private readonly app: GradioLike;
  private readonly root: string;

  constructor(app: GradioLike, root: string) {
    this.app = app;
    this.root = root;
  }

  /** The Gradio client is a large part of our JavaScript, so it loads only when a backend is used. */
  static async connect(url: string): Promise<GradioDiscernClient> {
    try {
      const { Client } = await import("@gradio/client");
      // Without "status" a failed stream just ends, and the reason (a used-up GPU quota) is lost.
      const app = await Client.connect(url, { events: ["data", "status"] });
      const u = new URL(url);
      return new GradioDiscernClient(app as unknown as GradioLike, `${u.origin}${u.pathname.replace(/\/+$/, "")}/`);
    } catch {
      throw networkError();
    }
  }

  private async call<T>(endpoint: string, payload: Record<string, unknown> = {}): Promise<T> {
    let res: { data: unknown };
    try {
      res = await this.app.predict(endpoint, payload);
    } catch (e) {
      throw toDiscernError(e);
    }
    return absolutizeMedia(unwrap<T>(res.data, endpoint), this.root);
  }

  info() {
    return this.call<InfoResponse>("/discern_info");
  }
  async upload(file: File) {
    const { handle_file } = await import("@gradio/client");
    return this.call<UploadResponse>("/discern_upload", { file: handle_file(file) });
  }
  async *analyse(sid: string): AsyncGenerator<AnalyseMessage, void, void> {
    try {
      for await (const msg of this.app.submit("/discern_analyse", { session_id: sid })) {
        if (msg.type === "status" && msg.stage === "error") {
          throw backendError(typeof msg.message === "string" ? msg.message : "");
        }
        if (msg.type !== undefined && msg.type !== "data") continue;
        const data = absolutizeMedia(unwrap<AnalyseMessage>(msg.data, "/discern_analyse"), this.root);
        yield data;
        if (data.stage === "done") return;
      }
    } catch (e) {
      throw toDiscernError(e);
    }
    throw backendError("The analysis stopped before it finished");
  }
  ask(sid: string, question: string) {
    return this.call<AskResponse>("/discern_ask", { session_id: sid, question });
  }
  feedback(req: FeedbackRequest) {
    return this.call<{ ok: true }>("/discern_feedback", { ...req });
  }
  cleanup(sid: string) {
    return this.call<{ ok: true }>("/discern_cleanup", { session_id: sid });
  }
}
