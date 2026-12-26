import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { backendError, networkError } from "./api/errors";
import type { DiscernClient } from "./api/types";
import { checkFile } from "./components/DropZone";
import { SAMPLES } from "./content/samples";
import { LiveProvider, addMessage } from "./state/live";
import { INFO, fakeClient, sample } from "./test/fixtures";

const CLIP = new File(["x"], "junction.mp4", { type: "video/mp4" });
/** jsdom cannot read the length of a video, so the flows open a picture. */
const PICTURE = new File(["x"], "junction.jpg", { type: "image/jpeg" });

function start(connect: () => Promise<DiscernClient>) {
  return render(
    <LiveProvider connect={connect}>
      <App />
    </LiveProvider>,
  );
}
const open = async () => userEvent.upload(screen.getByLabelText("Open a clip"), PICTURE);

afterEach(() => {
  SAMPLES.length = 0;
  vi.restoreAllMocks();
});

describe("a live analysis", () => {
  it("shows the server's own messages, then the report, and deletes it on request", async () => {
    let finish = () => {};
    const gate = new Promise<void>((resolve) => (finish = resolve));
    const cleanup = vi.fn(async () => ({ ok: true }) as const);
    const base = fakeClient();
    const client = fakeClient({
      cleanup,
      analyse: async function* (id) {
        const stream = base.analyse(id);
        yield (await stream.next()).value!;
        await gate;
        yield (await stream.next()).value!;
      },
    });
    start(async () => client);
    await open();
    expect(await screen.findByText("Finding road users")).toBeInTheDocument();
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "50");
    finish();
    expect(await screen.findByRole("heading", { level: 1, name: /2 moments flagged/ })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Delete my clip now" }));
    await userEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(await screen.findByText("Your clip and its report were deleted.")).toBeInTheDocument();
    expect(cleanup).toHaveBeenCalledWith("s1");
    expect(sessionStorage).toHaveLength(0);
  });

  it.each([
    ["You have exceeded your GPU quota", "Your free GPU time is used up", true],
    ["this file could not be read as a video", "This file could not be read", false],
    ["this video is 300 s long; at most 120 s are accepted", "This file is over the limit", false],
    ["Something went wrong", "The analysis failed", true],
  ])("%s: says so and offers a retry only when it can help", async (message, title, retry) => {
    // eslint-disable-next-line require-yield
    const client = fakeClient({ analyse: async function* () { throw backendError(message); } });
    start(async () => client);
    await open();
    expect(await screen.findByRole("heading", { level: 1, name: title })).toBeInTheDocument();
    expect(screen.queryAllByRole("button", { name: "Try this clip again" })).toHaveLength(retry ? 1 : 0);
  });

  it("explains an unreachable backend on the home page and after opening a clip", async () => {
    start(async () => Promise.reject(networkError()));
    expect(await screen.findByText(/Live analysis needs the Discern analyser/)).toBeInTheDocument();
    await open();
    expect(await screen.findByRole("heading", { level: 1, name: "The analyser cannot be reached" })).toBeInTheDocument();
  });
});

describe("samples", () => {
  const info = { name: "bypass", dir: "/samples/bypass/", title: "Bypass at noon", author: "A. Person", license: "CC BY 4.0", kind: "video" as const, duration: 10, width: 640, height: 360, flagged: 2, poster: null };

  it("opens a recorded report with no backend, with its media resolved next to it", async () => {
    SAMPLES.push(info);
    const fetch = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({ ...sample(), poster_url: "middle.jpg" })));
    location.hash = "#/sample/bypass";
    start(async () => Promise.reject(networkError()));
    expect(await screen.findByRole("heading", { level: 1, name: /2 moments flagged/ })).toBeInTheDocument();
    expect(fetch).toHaveBeenCalledWith("/samples/bypass/report.json");
    expect(screen.getByLabelText("The analysed clip")).toHaveAttribute("src", `${location.origin}/samples/bypass/clip.mp4`);
    expect(screen.getByLabelText("The analysed clip")).not.toHaveAttribute("poster"); // boxes of 0:00 would be drawn on it
  });
  it("says when a sample does not exist", async () => {
    location.hash = "#/sample/nothing";
    start(async () => fakeClient());
    expect(await screen.findByRole("heading", { level: 1, name: "This sample report did not open" })).toBeInTheDocument();
  });
  it("shows the measured accuracy, and no sample while there is none", async () => {
    start(async () => fakeClient());
    expect(await screen.findByText("4 of 5")).toBeInTheDocument();
    expect(screen.queryByText(/Recorded sample/)).not.toBeInTheDocument();
  });
});

describe("checkFile", () => {
  const { limits } = INFO;
  it("accepts a clip within the limits, or whose length the browser cannot read", async () => {
    expect(await checkFile(CLIP, limits, async () => 59)).toBeNull();
    expect(await checkFile(CLIP, limits, async () => null)).toBeNull();
  });
  it("names the problem and the limit", async () => {
    expect(await checkFile(new File(["x"], "a.pdf", { type: "application/pdf" }), limits)).toMatch(/cannot be read here/);
    // the analyser refuses these, so they must not be uploaded first
    for (const name of ["a.mkv", "a.heic"]) {
      expect(await checkFile(new File(["x"], name), limits)).toMatch(/cannot be read here/);
    }
    expect(await checkFile(new File([], "a.mp4"), limits)).toMatch(/is empty/);
    expect(await checkFile(new File([new Uint8Array(1024 * 1024 + 1)], "a.jpg", { type: "image/jpeg" }), limits)).toMatch(/the limit is 1 MB/);
    expect(await checkFile(CLIP, limits, async () => 75)).toMatch(/is 1:15 long and the limit is 1:00/);
  });
});

it("counts frames in place instead of listing every one", () => {
  expect(addMessage(["Reading", "Frame 1 of 9"], "Frame 2 of 9")).toEqual(["Reading", "Frame 2 of 9"]);
  expect(addMessage(["Frame 9 of 9"], "Checking")).toEqual(["Frame 9 of 9", "Checking"]);
});
