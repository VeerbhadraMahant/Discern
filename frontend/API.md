# Discern frontend API contract (v2, road safety)

The browser talks to the Gradio app (a local `python space/app.py`, or the Hugging Face Space) with the
Gradio JS client (`@gradio/client`): `client.predict("/discern_x", {...})` for one-shot calls and
`client.submit("/discern_analyse", {...})` (an async iterator) for progress. The backend exposes these
endpoints with explicit `api_name`s from `src/discern/serve/api.py`, registered by `gradio_app.py`.
All responses are JSON objects; media are returned as root-relative URLs the browser resolves against the
Gradio root. Calls are made from the visitor's browser, so the visitor's own ZeroGPU quota applies.

Errors: every endpoint returns `{ "ok": false, "error": "<human readable message>" }` instead of raising;
success responses have `"ok": true`.

## Endpoints

1. `/discern_info` () -> `{ok, profile, limits:{max_upload_mb, max_video_seconds, max_queries, ttl_seconds, max_pixels}, models:[{role, name, license}], measured_gpu_seconds: number|null}`
2. `/discern_upload` (file) -> `{ok, session_id, kind:"image"|"video", name, size_bytes}`
3. `/discern_analyse` (session_id), a generator: yields `{ok:true, stage:"progress", progress:0..1, message}` and then one final `Report` (below) with `ok:true, stage:"done"`
4. `/discern_ask` (session_id, question) -> `{ok, answer, grounded: boolean, clarification: boolean, result_set_id: string|null, track_ids: number[], event_ids: number[], extra_tracks: Track[], trace: TraceEvent[]}`. `track_ids` and `event_ids` refer to the report; `extra_tracks` are objects found only for this question (ids do not clash with the report's)
5. `/discern_feedback` (session_id, event_id: number|null, verdict:"correct"|"wrong"|"missing", note: string, retain_media: boolean) -> `{ok}`
6. `/discern_cleanup` (session_id) -> `{ok}` (delete the visitor's session now)

## Report

```
Report = {
  ok: true, stage: "done", kind: "image"|"video",
  media_url, poster_url,                    // media_url always plays in a browser (H.264, VP9 or a JPEG)
  duration, fps, width, height,             // boxes below use this width and height
  analysed_fps,
  camera: { kind: "fixed"|"moving"|"unknown", median_shift: number },
  counts: { [RoadClass]: number },          // only classes that were seen; riders are not "person"
  checks: [{ kind: EventKind, ran: boolean, reason: string }],   // always all seven, in this order
  events: [{ id, kind: EventKind, certainty: "likely"|"review", t_start, t_end, t_peak,
             track_ids: number[], measurements: {[name]: number}, reason: string, thumb_url: string|null }],
  tracks: Track[],
  shots: [{ id, t_start, t_end, scene_label, illumination, visibility,
            restorer: string, used_restored: boolean, before_url: string|null, after_url: string|null }],
  seconds: number,                          // wall time of the analysis
  trace: TraceEvent[]
}
Track = { id, label: RoadClass|string, t_start, t_end, mean_score, times: number[], boxes: [x1,y1,x2,y2][],
          crop_url: string|null, riders: number|null, bare_heads: number|null }
RoadClass = "person"|"bicycle"|"motorcycle"|"car"|"auto_rickshaw"|"bus"|"truck"|"animal"
EventKind = "possible_collision"|"near_miss"|"no_helmet"|"overloaded_two_wheeler"|"person_on_road"|"wrong_way"|"stopped_vehicle"
TraceEvent = {node, started_at, duration_ms, gpu_ms, prompt_version|null, input_summary, decision, rationale, fallback_used}
```

An event with an empty `track_ids` was seen by the vision model alone: it is always `review`, has no
measurements, and its `thumb_url` shows the whole frame.

`times` and `boxes` have equal length; draw a box between two samples by linear interpolation and draw
nothing outside `t_start..t_end`.

`retain_media` defaults to false in the UI and is sent as true only after an explicit checkbox.

## Sample reports

`frontend/public/samples/<name>/report.json` holds a real `Report` recorded from the backend, with media
URLs relative to that directory, plus `source: {title, author, license, license_url, url}` and
`asks: [{question, ...the /discern_ask response}]`. Nothing in a sample is written by hand.
`scripts/export_sample.py` produces it.
