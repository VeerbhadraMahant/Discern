import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { contrastRatio } from "./contrast";

const SRC = join(import.meta.dirname, "..");
const css = readFileSync(join(SRC, "index.css"), "utf8");
const token = (name: string) => {
  const value = new RegExp(`--color-${name}: (#[0-9a-f]{6});`).exec(css)?.[1];
  if (!value) throw new Error(`no token --color-${name}`);
  return value;
};

describe("colour tokens", () => {
  it.each([
    ["ink", "sheet"],
    ["ink", "verge"],
    ["ink", "blue-tint"],
    ["muted", "sheet"],
    ["muted", "verge"],
    ["muted", "blue-tint"],
    ["blue", "sheet"],
    ["blue", "blue-tint"],
    ["sheet", "blue-dark"],
    ["sheet", "likely"],
    ["ink", "review"],
    ["paint", "road"],
  ])("%s text on %s reaches 4.5:1", (fg, bg) => {
    expect(contrastRatio(token(fg), token(bg))).toBeGreaterThanOrEqual(4.5);
  });
  it.each([
    ["line", "sheet"],
    ["review", "road"],
    ["blue", "verge"],
  ])("%s marks on %s reach 3:1", (fg, bg) => {
    expect(contrastRatio(token(fg), token(bg))).toBeGreaterThanOrEqual(3);
  });
});

it("the source has no emoji, em dash, gradient or all-caps styling", () => {
  const files = readdirSync(SRC, { recursive: true, encoding: "utf8" }).filter((f) => /\.(tsx?|css)$/.test(f) && !/\.test\./.test(f));
  expect(files.length).toBeGreaterThan(20);
  const bad = new RegExp(`\\p{Extended_Pictographic}|${String.fromCharCode(0x2014)}|gradient|uppercase`, "u");
  expect(files.filter((f) => bad.test(readFileSync(join(SRC, f), "utf8")))).toEqual([]);
});
