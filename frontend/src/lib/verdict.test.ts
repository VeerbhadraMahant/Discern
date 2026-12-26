import { describe, expect, it } from "vitest";
import { event, report } from "../test/fixtures";
import { verdict } from "./verdict";

describe("verdict", () => {
  it("splits likely from review and says what was not covered", () => {
    expect(verdict(report())).toEqual({
      title: "2 moments flagged: 1 likely, 1 to review",
      caveat: "2 checks could not run on this clip, so this report says nothing about them.",
    });
    expect(verdict(report({ events: [event(1, 2)] })).title).toBe("1 moment flagged, to review");
  });
  it("never lets an empty list read as safe", () => {
    const none = verdict(report({ events: [] }));
    expect(none.title).toBe("Nothing flagged by the 5 checks that ran");
    expect(none.caveat).toMatch(/not proof that the road is safe/);
    const blind = verdict(report({ events: [], checks: report().checks.map((c) => ({ ...c, ran: false })) }));
    expect(blind.title).toBe("No check could run on this clip");
  });
});
