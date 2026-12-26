import { describe, expect, it } from "vitest";
import { track } from "../test/fixtures";
import { bestMoment, boxAt, containRect } from "./tracks";

describe("boxAt", () => {
  const t = track(1, { t_start: 1, t_end: 3, times: [1, 2, 3], boxes: [[0, 0, 10, 10], [10, 20, 20, 30], [10, 20, 40, 50]] });
  it("returns the sample itself at a sample time", () => {
    expect(boxAt(t, 1)).toEqual([0, 0, 10, 10]);
    expect(boxAt(t, 2)).toEqual([10, 20, 20, 30]);
    expect(boxAt(t, 3)).toEqual([10, 20, 40, 50]);
  });
  it("interpolates every edge between two samples", () => {
    expect(boxAt(t, 1.5)).toEqual([5, 10, 15, 20]);
    expect(boxAt(t, 2.25)).toEqual([10, 20, 25, 35]);
  });
  it("draws nothing before the start or after the end", () => {
    expect(boxAt(t, 0.99)).toBeNull();
    expect(boxAt(t, 3.01)).toBeNull();
  });
  it("copes with one sample, no samples and a repeated time", () => {
    expect(boxAt(track(1, { t_start: 0, t_end: 0, times: [0], boxes: [[1, 2, 3, 4]] }), 0)).toEqual([1, 2, 3, 4]);
    expect(boxAt(track(1, { times: [], boxes: [] }), 0)).toBeNull();
    expect(boxAt(track(1, { times: [0, 0], boxes: [[0, 0, 1, 1], [5, 5, 6, 6]] }), 0)).toEqual([5, 5, 6, 6]);
  });
});

describe("containRect", () => {
  it("fills a box of the same shape", () => {
    expect(containRect(1280, 720, 640, 360)).toEqual({ x: 0, y: 0, w: 1280, h: 720 });
  });
  it("centres a portrait picture between side bars and a wide one between top and bottom bars", () => {
    expect(containRect(1000, 500, 100, 200)).toEqual({ x: 375, y: 0, w: 250, h: 500 });
    expect(containRect(400, 400, 200, 100)).toEqual({ x: 0, y: 100, w: 400, h: 200 });
  });
  it("is empty before the box has a size", () => {
    expect(containRect(0, 0, 100, 100)).toEqual({ x: 0, y: 0, w: 0, h: 0 });
  });
});

it("bestMoment picks the time when most tracks are visible", () => {
  expect(bestMoment([track(1, { t_start: 0, t_end: 2 }), track(2, { t_start: 5, t_end: 9 }), track(3, { t_start: 6, t_end: 8 })])).toBe(6);
  expect(bestMoment([])).toBe(0);
});
