import { Bicycle, Bus, Car, Motorcycle, PawPrint, PersonSimpleWalk, Truck } from "@phosphor-icons/react";
import type { ReactNode } from "react";
import type { Certainty, EventKind } from "../api/types";

/** One set on one 24 unit grid: solid shapes and 2.4 unit round strokes, in the current text colour. */
const DRAWINGS: Record<EventKind, ReactNode> = {
  possible_collision: (
    <>
      <rect x="1" y="12" width="11" height="8" rx="2" fill="currentColor" stroke="none" transform="rotate(9 6.5 16)" />
      <rect x="12" y="12" width="11" height="8" rx="2" fill="currentColor" stroke="none" transform="rotate(-9 17.5 16)" />
      <path d="M12 8V3M8 8.6 5.4 5M16 8.6 18.6 5" />
    </>
  ),
  near_miss: (
    <>
      <rect x="1" y="12" width="8" height="8" rx="2" fill="currentColor" stroke="none" />
      <rect x="15" y="12" width="8" height="8" rx="2" fill="currentColor" stroke="none" />
      <path d="M2 6h7M6.4 3.2 9.2 6 6.4 8.8M22 6h-7M17.6 3.2 14.8 6l2.8 2.8" />
    </>
  ),
  no_helmet: (
    <>
      <circle cx="12" cy="13" r="3.9" fill="currentColor" stroke="none" />
      <path d="M4.6 23c0-3.4 3.2-5.4 7.4-5.4s7.4 2 7.4 5.4z" fill="currentColor" stroke="none" />
      <path d="M5.6 8.2C5.6 4.4 8.4 2 12 2s6.4 2.4 6.4 6.2z" />
    </>
  ),
  overloaded_two_wheeler: (
    <>
      <circle cx="5" cy="18.6" r="3.2" />
      <circle cx="19" cy="18.6" r="3.2" />
      <path d="M5 18.6h14M19 18.6l-1.6-5.2" />
      <circle cx="5.6" cy="4.6" r="2.2" fill="currentColor" stroke="none" />
      <circle cx="11" cy="4.6" r="2.2" fill="currentColor" stroke="none" />
      <circle cx="16.4" cy="4.6" r="2.2" fill="currentColor" stroke="none" />
      <path d="M5.6 9.2v4.6M11 9.2v4.6M16.4 9.2v2" strokeWidth="3.6" />
    </>
  ),
  person_on_road: (
    <>
      <circle cx="12.4" cy="3.2" r="2.4" fill="currentColor" stroke="none" />
      <path d="M12.2 7.6v5.2l3.4 5M12.2 12.8 8.4 17.8M12.2 8.2 8 11M12.2 8.2l4.2 2.6" />
      <path d="M2 22h4M10 22h4M18 22h4" />
    </>
  ),
  wrong_way: (
    <>
      <path d="M4.5 21V4M1.8 7l2.7-3 2.7 3M19.5 21V4M16.8 7l2.7-3 2.7 3" />
      <path d="M12 3v13.5" strokeWidth="4" strokeLinecap="butt" />
      <path d="m7.6 15 4.4 7 4.4-7z" fill="currentColor" stroke="none" />
    </>
  ),
  stopped_vehicle: (
    <>
      <path
        d="M6.2 9h11.6l1.9 4.6c1 .3 1.5 1 1.5 2V21h-3.4v-1.8H6.2V21H2.8v-5.4c0-1 .5-1.7 1.5-2zM7.8 11l-1 2.6h10.4l-1-2.6z"
        fill="currentColor"
        stroke="none"
        fillRule="evenodd"
      />
      <path d="M9.4 2v3.4M14.6 2v3.4" strokeWidth="2.8" />
    </>
  ),
};

export function Pictogram({ kind, className = "size-6" }: { kind: EventKind; className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {DRAWINGS[kind]}
    </svg>
  );
}

/** "likely" is a red square plate, "review" an amber round one, so the two differ without colour. */
export function SignPlate({ kind, certainty, className = "" }: { kind: EventKind; certainty: Certainty; className?: string }) {
  return (
    <span
      className={`inline-flex size-8 shrink-0 items-center justify-center border-2 ${
        certainty === "likely" ? "rounded-[6px] border-sheet bg-likely text-sheet" : "rounded-full border-ink bg-review text-ink"
      } ${className}`}
    >
      <Pictogram kind={kind} className="size-[62%]" />
    </span>
  );
}

const ROAD_USERS = { person: PersonSimpleWalk, bicycle: Bicycle, motorcycle: Motorcycle, car: Car, bus: Bus, truck: Truck, animal: PawPrint };

export function RoadUserIcon({ label }: { label: string }) {
  if (label === "auto_rickshaw") {
    return (
      <svg viewBox="0 0 256 256" className="size-6 shrink-0" fill="currentColor" aria-hidden="true">
        <path d="M40 48h108c30 0 52 24 60 60l8 36a24 24 0 0 1 16 22v18a8 8 0 0 1-8 8h-10a28 28 0 0 1-56 0H98a28 28 0 0 1-56 0H32a8 8 0 0 1-8-8V64a16 16 0 0 1 16-16zm4 24v44h52V72zm76 0v72h68l-6-30c-6-26-18-42-36-42z" fillRule="evenodd" />
      </svg>
    );
  }
  const Icon = ROAD_USERS[label as keyof typeof ROAD_USERS];
  return Icon ? <Icon weight="fill" className="size-6 shrink-0" aria-hidden="true" /> : null;
}
