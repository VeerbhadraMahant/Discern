/** Shapes of the v2 contract, see frontend/API.md. */
export type MediaKind = "image" | "video";
export type RoadClass = "person" | "bicycle" | "motorcycle" | "car" | "auto_rickshaw" | "bus" | "truck" | "animal";
export type EventKind =
  | "possible_collision"
  | "near_miss"
  | "no_helmet"
  | "overloaded_two_wheeler"
  | "person_on_road"
  | "wrong_way"
  | "stopped_vehicle";
export type Certainty = "likely" | "review";
export type Box = [number, number, number, number];

export interface InfoResponse {
  ok: true;
  profile: string;
  limits: { max_upload_mb: number; max_video_seconds: number; max_queries: number; ttl_seconds: number; max_pixels: number };
  models: { role: string; name: string; license: string }[];
  measured_gpu_seconds: number | null;
}

export interface UploadResponse {
  ok: true;
  session_id: string;
  kind: MediaKind;
  name: string;
  size_bytes: number;
}

export interface Track {
  id: number;
  label: RoadClass | (string & {});
  t_start: number;
  t_end: number;
  mean_score: number;
  times: number[];
  boxes: Box[];
  crop_url: string | null;
  riders: number | null;
  bare_heads: number | null;
}

export interface SafetyEvent {
  id: number;
  kind: EventKind;
  certainty: Certainty;
  t_start: number;
  t_end: number;
  t_peak: number;
  track_ids: number[];
  measurements: Record<string, number>;
  reason: string;
  thumb_url: string | null;
}

export interface Check {
  kind: EventKind;
  ran: boolean;
  reason: string;
}

export interface Shot {
  id: number;
  t_start: number;
  t_end: number;
  scene_label: string;
  illumination: string;
  visibility: string;
  restorer: string;
  used_restored: boolean;
  before_url: string | null;
  after_url: string | null;
}

export interface TraceEvent {
  node: string;
  started_at: string;
  duration_ms: number;
  gpu_ms: number;
  prompt_version: string | null;
  input_summary: string;
  decision: string;
  rationale: string;
  fallback_used: boolean;
}

export interface Report {
  ok: true;
  stage: "done";
  kind: MediaKind;
  media_url: string;
  poster_url: string | null;
  duration: number;
  fps: number;
  width: number;
  height: number;
  analysed_fps: number;
  camera: { kind: "fixed" | "moving" | "unknown"; median_shift: number };
  counts: Partial<Record<RoadClass, number>>;
  checks: Check[];
  events: SafetyEvent[];
  tracks: Track[];
  shots: Shot[];
  seconds: number;
  trace: TraceEvent[];
}

export interface AnalyseProgress {
  ok: true;
  stage: "progress";
  progress: number;
  message: string;
}
export type AnalyseMessage = AnalyseProgress | Report;

export interface AskResponse {
  ok: true;
  answer: string;
  grounded: boolean;
  clarification: boolean;
  result_set_id: string | null;
  track_ids: number[];
  event_ids: number[];
  extra_tracks: Track[];
  trace: TraceEvent[];
}

export interface FeedbackRequest {
  session_id: string;
  event_id: number | null;
  verdict: "correct" | "wrong" | "missing";
  note: string;
  retain_media: boolean;
}

export interface SampleReport extends Report {
  source: { title: string; author: string; license: string; license_url: string; url: string };
  asks: (AskResponse & { question: string })[];
}

export interface DiscernClient {
  info(): Promise<InfoResponse>;
  upload(file: File): Promise<UploadResponse>;
  analyse(sessionId: string): AsyncGenerator<AnalyseMessage, void, void>;
  ask(sessionId: string, question: string): Promise<AskResponse>;
  feedback(req: FeedbackRequest): Promise<{ ok: true }>;
  cleanup(sessionId: string): Promise<{ ok: true }>;
}
