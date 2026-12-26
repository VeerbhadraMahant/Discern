import { expect, it, vi } from "vitest";
import { Playback } from "./playback";

/** A video whose seeks finish only when the test says so. */
function setup(duration = 10, methods: Partial<HTMLVideoElement> = {}) {
  const video = Object.assign(document.createElement("video"), methods);
  let current = 0;
  const seeks: number[] = [];
  let seeking = false;
  Object.defineProperties(video, {
    currentTime: { get: () => current, set: (t: number) => { current = t; seeking = true; seeks.push(t); } },
    seeking: { get: () => seeking },
  });
  const playback = new Playback(duration);
  playback.attach(video);
  const finish = () => {
    seeking = false;
    video.dispatchEvent(new Event("seeked"));
  };
  return { playback, video, seeks, finish };
}

it("moves the playhead at once and keeps only the latest seek while scrubbing", () => {
  const { playback, seeks, finish } = setup();
  for (const t of [1, 2, 3, 4]) playback.seek(t);
  expect(playback.time).toBe(4);
  expect(seeks).toEqual([1]);
  finish();
  expect(seeks).toEqual([1, 4]);
  finish();
  expect(playback.frame).toBe(4);
});

it("keeps the wanted time when the paused frame is slightly earlier", () => {
  const { playback, finish } = setup();
  playback.seek(4.9);
  finish();
  expect(playback.time).toBe(4.9);
});

it("clamps to the clip and tells its listeners", () => {
  const { playback } = setup();
  const heard = vi.fn();
  const stop = playback.subscribe(heard);
  playback.seek(99);
  expect(playback.time).toBe(10);
  playback.seek(-1);
  expect(playback.time).toBe(0);
  expect(heard).toHaveBeenCalledTimes(2);
  stop();
  playback.seek(1);
  expect(heard).toHaveBeenCalledTimes(2);
});

it("shows the boxes of the picture on screen when a frame callback is lost", () => {
  const { playback, finish } = setup(10, { requestVideoFrameCallback: () => 1 }); // never calls back
  playback.seek(6);
  finish();
  expect(playback.frame).toBe(6);
});
