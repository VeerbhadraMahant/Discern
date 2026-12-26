import { describe, expect, it } from "vitest";
import { event } from "../test/fixtures";
import { formatTime, formatTimecode } from "./format";
import { keyToTime, layoutPlates, niceStep, timeToX, xToTime } from "./timeline";

const scale = { duration: 20, width: 440, pad: 20 };

describe("time and position", () => {
  it("maps the start, the middle and the end inside the padding", () => {
    expect([0, 10, 20].map((t) => timeToX(scale, t))).toEqual([20, 220, 420]);
  });
  it("maps back to the same time", () => {
    for (const t of [0, 0.1, 7.3, 19.9, 20]) expect(xToTime(scale, timeToX(scale, t))).toBeCloseTo(t, 6);
  });
  it("clamps outside the road and survives a zero width or duration", () => {
    expect(xToTime(scale, -50)).toBe(0);
    expect(xToTime(scale, 9999)).toBe(20);
    expect(xToTime({ ...scale, width: 0 }, 5)).toBe(0);
    expect(timeToX({ ...scale, duration: 0 }, 5)).toBe(20);
  });
});

describe("niceStep", () => {
  it("uses one dash per second while there is room, then a round step", () => {
    expect(niceStep(scale, 12)).toBe(1);
    expect(niceStep({ duration: 600, width: 900, pad: 20 }, 12)).toBe(10);
  });
  it("keeps labels on a multiple of the dash", () => {
    const s = { duration: 600, width: 900, pad: 20 };
    expect(niceStep(s, 58, 10) % 10).toBe(0);
    expect(niceStep(s, 58, 10)).toBe(60);
  });
});

describe("keyToTime", () => {
  it("moves by a tenth, a second and five seconds", () => {
    expect(keyToTime("ArrowRight", false, 5, 20)).toBe(5.1);
    expect(keyToTime("ArrowLeft", true, 5, 20)).toBe(4);
    expect(keyToTime("PageUp", false, 5, 20)).toBe(10);
    expect(keyToTime("Home", false, 5, 20)).toBe(0);
    expect(keyToTime("End", false, 5, 20)).toBe(20);
  });
  it("stays inside the clip and ignores other keys", () => {
    expect(keyToTime("ArrowLeft", false, 0, 20)).toBe(0);
    expect(keyToTime("PageUp", false, 18, 20)).toBe(20);
    expect(keyToTime("a", false, 5, 20)).toBeNull();
  });
});

describe("layoutPlates", () => {
  it("stands signs that fit on the lowest row, at their exact time", () => {
    const plates = layoutPlates([event(2, 15), event(1, 5)], scale, 34, 3);
    expect(plates.map((p) => [p.x, p.row, p.events[0]!.id])).toEqual([[120, 0, 1], [320, 0, 2]]);
  });
  it("raises crowded signs, then shares one, and never drops an event", () => {
    const events = Array.from({ length: 60 }, (_, i) => event(i, i / 3));
    const plates = layoutPlates(events, scale, 34, 2);
    expect(plates.flatMap((p) => p.events)).toHaveLength(60);
    expect(Math.max(...plates.map((p) => p.row))).toBe(1);
    for (const row of [0, 1]) {
      const xs = plates.filter((p) => p.row === row).map((p) => p.x);
      xs.slice(1).forEach((x, i) => expect(x - xs[i]!).toBeGreaterThanOrEqual(34));
    }
  });
});

it("formats times", () => {
  expect(formatTime(65.9)).toBe("1:05");
  expect(formatTime(3671)).toBe("1:01:11");
  expect(formatTimecode(12.8)).toBe("0:12.8");
  expect(formatTimecode(59.99)).toBe("0:59.9");
  expect(formatTimecode(3600)).toBe("1:00:00.0");
});
