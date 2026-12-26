import type { AskResponse, DiscernClient, InfoResponse, Report, SafetyEvent, SampleReport, Track } from "../api/types";
import { EVENT_KINDS } from "../content/checks";

export function track(id: number, over: Partial<Track> = {}): Track {
  return { id, label: "car", t_start: 0, t_end: 10, mean_score: 0.9, times: [0, 10], boxes: [[0, 0, 10, 10], [100, 0, 110, 10]], crop_url: null, riders: null, bare_heads: null, ...over };
}

export function event(id: number, t: number, over: Partial<SafetyEvent> = {}): SafetyEvent {
  return { id, kind: "near_miss", certainty: "review", t_start: t - 0.5, t_end: t + 0.5, t_peak: t, track_ids: [1, 2], measurements: { gap_lengths: 0.42 }, reason: `Car 1 closed on bus 2 at ${t} s.`, thumb_url: null, ...over };
}

export function report(over: Partial<Report> = {}): Report {
  return {
    ok: true,
    stage: "done",
    kind: "video",
    media_url: "http://app/clip.mp4",
    poster_url: null,
    duration: 10,
    fps: 30,
    width: 640,
    height: 360,
    analysed_fps: 10,
    camera: { kind: "moving", median_shift: 0.2 },
    counts: { car: 1, bus: 1 },
    checks: EVENT_KINDS.map((kind) =>
      kind === "wrong_way" || kind === "stopped_vehicle" ? { kind, ran: false, reason: "The camera moves." } : { kind, ran: true, reason: "" },
    ),
    events: [event(1, 3), event(2, 7, { kind: "no_helmet", certainty: "likely", track_ids: [3] })],
    tracks: [track(1), track(2, { label: "bus" }), track(3, { label: "motorcycle" })],
    shots: [{ id: 1, t_start: 0, t_end: 10, scene_label: "fog", illumination: "dim", visibility: "poor", restorer: "restorer_dehaze", used_restored: true, before_url: "http://app/b.jpg", after_url: "http://app/a.jpg" }],
    seconds: 12,
    trace: [{ node: "detect", started_at: "2026-01-01T00:00:00Z", duration_ms: 900, gpu_ms: 700, prompt_version: null, input_summary: "100 frames", decision: "3 tracks", rationale: "", fallback_used: false }],
    ...over,
  };
}

export function answer(over: Partial<AskResponse> = {}): AskResponse {
  return { ok: true, answer: "I counted 1 car.", grounded: true, clarification: false, result_set_id: "r", track_ids: [1], event_ids: [], extra_tracks: [], trace: [], ...over };
}

export function sample(): SampleReport {
  return {
    ...report({ media_url: "clip.mp4" }),
    source: { title: "Bypass at noon", author: "A. Person", license: "CC BY 4.0", license_url: "https://creativecommons.org/licenses/by/4.0/", url: "https://example.org/clip" },
    asks: [{ question: "How many cars are there?", ...answer() }],
  };
}

export const INFO: InfoResponse = {
  ok: true,
  profile: "test",
  limits: { max_upload_mb: 1, max_video_seconds: 60, max_queries: 10, ttl_seconds: 1800, max_pixels: 1 },
  models: [],
  measured_gpu_seconds: null,
};

export function fakeClient(over: Partial<DiscernClient> = {}): DiscernClient {
  return {
    info: async () => INFO,
    upload: async (file) => ({ ok: true, session_id: "s1", kind: "video", name: file.name, size_bytes: file.size }),
    analyse: async function* () {
      yield { ok: true, stage: "progress", progress: 0.5, message: "Finding road users" };
      yield report();
    },
    ask: async () => answer(),
    feedback: async () => ({ ok: true }),
    cleanup: async () => ({ ok: true }),
    ...over,
  };
}
