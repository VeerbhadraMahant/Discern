import { describe, expect, it } from "vitest";
import { report } from "../test/fixtures";
import { GradioDiscernClient, absolutizeMedia } from "./client";
import type { GradioLike } from "./client";
import { DiscernError, backendError, toDiscernError } from "./errors";
import type { AnalyseMessage } from "./types";

const PROGRESS = { ok: true, stage: "progress", progress: 0.4, message: "Finding road users" };

function clientFor(messages: object[], predict: GradioLike["predict"] = async () => ({ data: [{ ok: true }] })) {
  const calls: unknown[] = [];
  const app: GradioLike = {
    predict: (endpoint, payload) => {
      calls.push([endpoint, payload]);
      return predict(endpoint, payload);
    },
    submit: async function* (endpoint, payload) {
      calls.push([endpoint, payload]);
      yield* messages;
    },
  };
  return { client: new GradioDiscernClient(app, "https://a.hf.space/"), calls };
}

async function collect(messages: object[]): Promise<{ seen: AnalyseMessage[]; error: DiscernError | null }> {
  const seen: AnalyseMessage[] = [];
  try {
    for await (const m of clientFor(messages).client.analyse("s1")) seen.push(m);
  } catch (e) {
    return { seen, error: e as DiscernError };
  }
  return { seen, error: null };
}

describe("analyse stream", () => {
  it("yields progress, then the report with media resolved against the backend, then ends", async () => {
    const { seen, error } = await collect([
      { type: "status", stage: "pending" },
      { type: "data", data: [PROGRESS] },
      { type: "data", data: [report({ media_url: "/gradio_api/file=x.mp4" })] },
      { type: "data", data: [PROGRESS] },
    ]);
    expect(error).toBeNull();
    expect(seen.map((m) => m.stage)).toEqual(["progress", "done"]);
    expect(seen[1]).toMatchObject({ media_url: "https://a.hf.space/gradio_api/file=x.mp4" });
  });
  it("turns {ok:false} into a typed error after the progress already shown", async () => {
    const { seen, error } = await collect([{ type: "data", data: [PROGRESS] }, { type: "data", data: [{ ok: false, error: "this file could not be read as a video" }] }]);
    expect(seen).toHaveLength(1);
    expect(error).toMatchObject({ kind: "unreadable", message: "This file could not be read as a video." });
  });
  it("reports a failed event, which is how a used-up GPU quota arrives", async () => {
    const { error } = await collect([{ type: "status", stage: "error", message: "You have exceeded your GPU quota (60s requested vs. 12s left)." }]);
    expect(error).toMatchObject({ kind: "quota" });
  });
  it("does not pass off a stream that just stops as a finished analysis", async () => {
    const { error } = await collect([{ type: "data", data: [PROGRESS] }]);
    expect(error).toMatchObject({ kind: "backend", message: "The analysis stopped before it finished." });
  });
  it("rejects a reply of the wrong shape", async () => {
    expect((await collect([{ type: "data", data: ["hello"] }])).error).toMatchObject({ kind: "invalid" });
  });
});

it("sends the contract's endpoint names and arguments", async () => {
  const { client, calls } = clientFor([]);
  await client.ask("s1", "How many cars?");
  await client.feedback({ session_id: "s1", event_id: 2, verdict: "wrong", note: "", retain_media: false });
  await client.cleanup("s1");
  expect(calls).toEqual([
    ["/discern_ask", { session_id: "s1", question: "How many cars?" }],
    ["/discern_feedback", { session_id: "s1", event_id: 2, verdict: "wrong", note: "", retain_media: false }],
    ["/discern_cleanup", { session_id: "s1" }],
  ]);
});

it("resolves media but leaves absolute addresses, nulls and other text alone", () => {
  const value = { crop_url: "clip.jpg", list: [{ thumb_url: null, license_url: "https://x.org/l" }], reason: "/not/media" };
  expect(absolutizeMedia(value, "https://site.org/samples/a/")).toEqual({
    crop_url: "https://site.org/samples/a/clip.jpg",
    list: [{ thumb_url: null, license_url: "https://x.org/l" }],
    reason: "/not/media",
  });
});

describe("errors", () => {
  it.each([
    ["this session is unknown or has expired; please upload again", "expired"],
    ["this session has expired; please upload again", "expired"],
    ["You have exceeded your GPU quota", "quota"],
    ["the upload exceeds 100 MB", "too_large"],
    ["this video is 300 s long; at most 120 s are accepted", "too_large"],
    ["this file could not be read as an image", "unreadable"],
    ["Something went wrong while processing this request. Please try again.", "backend"],
    ["", "backend"],
  ])("%s is %s and says what to do next", (message, kind) => {
    const error = backendError(message);
    expect(error.kind).toBe(kind);
    expect(error.next.length).toBeGreaterThan(20);
  });
  it("treats an unknown exception as an unreachable backend", () => {
    expect(toDiscernError(new TypeError("Failed to fetch")).kind).toBe("network");
    expect(toDiscernError(Object.assign(new Error("quota exceeded"), { stage: "error" })).kind).toBe("quota");
  });
});
