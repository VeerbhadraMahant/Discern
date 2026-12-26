import { expect, it } from "vitest";
import { parseHash } from "./route";

it("knows the report and sample pages, and treats every other hash as home", () => {
  expect(parseHash("#/report")).toEqual({ page: "report" });
  expect(parseHash("#/sample/bypass_1-a")).toEqual({ page: "sample", name: "bypass_1-a" });
  for (const hash of ["", "#", "#/", "#checks", "#/sample", "#/sample/", "#/sample/..%2Fx"]) expect(parseHash(hash), hash).toEqual({ page: "home" });
});
