import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { Playback } from "../state/playback";
import { event } from "../test/fixtures";
import { RoadTimeline } from "./RoadTimeline";

function setup(events = [event(1, 3), event(2, 7, { kind: "no_helmet", certainty: "likely" })]) {
  const playback = new Playback(10);
  const onSelect = vi.fn();
  render(<RoadTimeline playback={playback} events={events} selectedId={null} onSelect={onSelect} />);
  return { playback, onSelect, slider: screen.getByRole("slider", { name: "Position in the clip" }) };
}

it("is a slider that moves with the keyboard and says where it is", async () => {
  const { playback, slider } = setup();
  slider.focus();
  await userEvent.keyboard("{ArrowRight}{ArrowRight}{Shift>}{ArrowRight}{/Shift}{PageUp}");
  expect(playback.time).toBeCloseTo(6.2);
  expect(slider).toHaveAttribute("aria-valuenow", "6.2");
  expect(slider).toHaveAttribute("aria-valuetext", "0:06.2 of 0:10.0");
  await userEvent.keyboard("{End}");
  expect(playback.time).toBe(10);
});

it("scrubs to the time under the pointer, and only while it is pressed", () => {
  const { playback, slider } = setup();
  Object.assign(slider, { setPointerCapture: vi.fn(), hasPointerCapture: () => false });
  fireEvent.pointerMove(slider, { clientX: 100 });
  expect(playback.time).toBe(0);
  fireEvent.pointerDown(slider, { clientX: 220, button: 0 });
  expect(playback.time).toBe(5);
});

it("gives every event a sign that says what, how sure and when", async () => {
  const { onSelect } = setup();
  expect(screen.getByRole("button", { name: "Near miss, to review, at 0:03.0" })).toBeInTheDocument();
  await userEvent.click(screen.getByRole("button", { name: "No helmet, likely, at 0:07.0" }));
  expect(onSelect).toHaveBeenCalledWith(expect.objectContaining({ id: 2 }));
});

it("is one tab stop for the signs, with arrow keys between them", async () => {
  setup();
  const signs = screen.getAllByRole("button");
  expect(signs.filter((s) => s.tabIndex === 0)).toHaveLength(1);
  signs[0]!.focus();
  await userEvent.keyboard("{ArrowRight}");
  expect(signs[1]).toHaveFocus();
});

it("says how much time one lane dash stands for", () => {
  setup([]);
  expect(screen.getByText("One lane dash is 1 second")).toBeInTheDocument();
});
