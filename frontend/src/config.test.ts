import { describe, expect, it } from "vitest";
import { DEV_URL, resolveConfig } from "./config";

const PROD = { VITE_SPACE_URL: "https://owner-discern.hf.space", DEV: false };

describe("resolveConfig", () => {
  it("uses VITE_SPACE_URL, the local app only in development, and nothing otherwise", () => {
    expect(resolveConfig("", PROD).url).toBe("https://owner-discern.hf.space");
    expect(resolveConfig("", { DEV: true }).url).toBe(DEV_URL);
    expect(resolveConfig("", { DEV: false }).url).toBeNull();
    expect(resolveConfig("", { DEV: false, VITE_SPACE_URL: "not a url" }).url).toBeNull();
  });
  it("lets ?space= point at a Space or a local server", () => {
    expect(resolveConfig("?space=https://a.hf.space", PROD).url).toBe("https://a.hf.space");
    expect(resolveConfig("?space=http://localhost:7861", { DEV: false }).url).toBe("http://localhost:7861");
  });
  it.each([
    "https://evil.example",
    "https://evilhf.space",
    "https://hf.space.evil.example",
    "https://hf.space",
    "http://a.hf.space",
    "https://user:pw@a.hf.space",
    "http://localhost.evil.example",
    "javascript:alert(1)",
  ])("ignores %s, so a link cannot redirect uploads", (bad) => {
    expect(resolveConfig(`?space=${encodeURIComponent(bad)}`, PROD)).toEqual({ url: PROD.VITE_SPACE_URL, badSpace: bad });
  });
});
