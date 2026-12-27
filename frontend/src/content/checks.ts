import type { EventKind } from "../api/types";

/** The seven checks in contract order, worded from the table in docs/road-safety.md. */
export const CHECKS: Record<EventKind, { name: string; flags: string; needs: string; limit: string }> = {
  possible_collision: {
    name: "Possible collision",
    flags: "Two road users touch at road level and at least one changes speed abruptly at that moment, or the vision model sees something being hit.",
    needs: "Any camera",
    limit: "It does not decide who was at fault. The vision model can mistake a wiper or an old wreck for a crash, so what only it saw is always for review.",
  },
  near_miss: {
    name: "Near miss",
    flags: "Two road users close fast enough to touch within about a second, then do not.",
    needs: "Any camera. On a dashcam, also a road user in your path.",
    limit: "Speeds and gaps are measured in vehicle lengths, not in km/h or metres.",
  },
  no_helmet: {
    name: "No helmet",
    flags: "A rider's head looks bare in most of the clear views.",
    needs: "Any camera that sees the rider's head clearly",
    limit: "Riders who are far away or hidden cannot be judged.",
  },
  overloaded_two_wheeler: {
    name: "Overloaded two-wheeler",
    flags: "More than two people ride one two-wheeler in most of the clear views.",
    needs: "Any camera that sees the riders clearly",
    limit: "A passenger hidden behind another can be missed.",
  },
  person_on_road: {
    name: "Person on the road",
    flags: "Someone on foot stays on the carriageway for a second or more, by the measurements or as the vision model sees it.",
    needs: "Any camera. Vehicles that show where the carriageway is make it surer.",
    limit: "It cannot tell whether crossing there is allowed. The vision model can mistake a pavement for the road, so what only it saw is always for review.",
  },
  wrong_way: {
    name: "Wrong way",
    flags: "A vehicle moves against the established flow on that stretch of road.",
    needs: "A fixed camera, and enough traffic to learn the direction",
    limit: "It cannot run on a dashcam or any other moving camera.",
  },
  stopped_vehicle: {
    name: "Stopped vehicle",
    flags: "A vehicle stands still for eight seconds or more where traffic normally moves.",
    needs: "A fixed camera, and traffic that shows what is normal",
    limit: "Vehicles waiting in a queue, and those that never move during the clip, are left out on purpose.",
  },
};
export const EVENT_KINDS = Object.keys(CHECKS) as EventKind[];
