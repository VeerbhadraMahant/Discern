import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { backendError } from "../api/errors";
import { answer, report, sample, track } from "../test/fixtures";
import { ReportView } from "./ReportView";

function live(over = {}) {
  return { ask: vi.fn(async () => answer()), feedback: vi.fn(async () => ({ ok: true })), remove: vi.fn(), maxQuestions: 10, ...over };
}
const checked = () => screen.getByRole("heading", { name: "What was checked" }).closest("section")!;

describe("checks", () => {
  it("lists all seven, and shows a skipped one as not checked with its reason", () => {
    render(<ReportView report={report()} name="clip.mp4" live={live()} />);
    const rows = within(checked()).getAllByRole("listitem");
    expect(rows).toHaveLength(7);
    expect(rows[5]).toHaveTextContent("Wrong wayNot checked. The camera moves.");
    expect(rows[0]).toHaveTextContent("Possible collisionChecked, nothing flagged.");
    expect(rows[1]).toHaveTextContent("1 moment flagged");
  });
  it("does not read as safe when nothing was flagged", () => {
    render(<ReportView report={report({ events: [] })} name="clip.mp4" live={live()} />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Nothing flagged by the 5 checks that ran");
    expect(screen.getByRole("tabpanel")).toHaveTextContent("This is not proof that nothing happened.");
    expect(screen.getByRole("tabpanel")).toHaveTextContent("Not checked on this clip: wrong way, stopped vehicle.");
  });
});

describe("events", () => {
  it("opens an event from the list, and sends feedback without the clip unless asked", async () => {
    const actions = live();
    render(<ReportView report={report()} name="clip.mp4" live={actions} />);
    const panel = within(screen.getByRole("tabpanel"));
    await userEvent.click(panel.getByRole("button", { name: /Near miss/ }));
    expect(panel.getByText("Car 1, Bus 2")).toBeInTheDocument();
    await userEvent.click(panel.getByRole("button", { name: "No" }));
    expect(panel.getByRole("checkbox")).not.toBeChecked();
    await userEvent.click(panel.getByRole("button", { name: "Send feedback" }));
    expect(actions.feedback).toHaveBeenCalledWith({ event_id: 1, verdict: "wrong", note: "", retain_media: false });
    expect(await panel.findByRole("status")).toHaveTextContent("saved without the clip");
  });
});

describe("questions", () => {
  it("links an answer to its road users, objects found only for it, and events", async () => {
    const extra = track(900, { label: "traffic cone" });
    const actions = live({ ask: vi.fn(async () => answer({ event_ids: [2], extra_tracks: [extra] })) });
    render(<ReportView report={report()} name="clip.mp4" live={actions} />);
    await userEvent.click(screen.getByRole("tab", { name: "Ask" }));
    await userEvent.type(screen.getByLabelText("Your question"), "Any cones?{Enter}");
    const log = within(screen.getByRole("log"));
    expect(await log.findByRole("button", { name: "Car 1" })).toBeInTheDocument();
    expect(log.getByRole("button", { name: "Traffic cone 900" })).toBeInTheDocument();
    await userEvent.click(log.getByRole("button", { name: /No helmet/ }));
    expect(screen.getByRole("button", { name: "No helmet, likely, at 0:07.0" })).toHaveAttribute("aria-pressed", "true");
  });
  it("labels an ungrounded answer", async () => {
    render(<ReportView report={report()} name="clip.mp4" live={live({ ask: async () => answer({ grounded: false, track_ids: [] }) })} />);
    await userEvent.click(screen.getByRole("tab", { name: "Ask" }));
    await userEvent.click(screen.getByRole("button", { name: "Were there any near misses?" }));
    expect(await screen.findByText(/No boxes back this answer/)).toBeInTheDocument();
  });
  it("shows why a question failed and lets the visitor ask again", async () => {
    render(<ReportView report={report()} name="clip.mp4" live={live({ ask: async () => Promise.reject(backendError("this session has expired; please upload again")) })} />);
    await userEvent.click(screen.getByRole("tab", { name: "Ask" }));
    await userEvent.type(screen.getByLabelText("Your question"), "Any?{Enter}");
    expect(await screen.findByRole("alert")).toHaveTextContent("Your session has ended and its files were deleted. Open the clip again");
    await waitFor(() => expect(screen.getByLabelText("Your question")).toBeEnabled());
  });
});

it("a sample shows its attribution and recorded questions, and offers nothing that needs a session", async () => {
  const s = sample();
  render(<ReportView report={s} name={s.source.title} sample={s} />);
  expect(screen.getByText("Recorded sample, a real analysis.")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "CC BY 4.0" })).toHaveAttribute("href", s.source.license_url);
  expect(screen.queryByRole("button", { name: /Delete/ })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: /missed/ })).not.toBeInTheDocument();
  await userEvent.click(screen.getByRole("tab", { name: "Ask" }));
  expect(screen.getByText("How many cars are there?")).toBeInTheDocument();
  expect(screen.queryByLabelText("Your question")).not.toBeInTheDocument();
});

it("a picture has no timeline, player controls or times", () => {
  render(<ReportView report={report({ kind: "image", duration: 0 })} name="a.jpg" live={live()} />);
  expect(screen.getByAltText("The analysed picture")).toBeInTheDocument();
  expect(screen.queryByRole("slider", { name: "Position in the clip" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Play" })).not.toBeInTheDocument();
});

it("asks before deleting", async () => {
  const actions = live();
  render(<ReportView report={report()} name="clip.mp4" live={actions} />);
  await userEvent.click(screen.getByRole("button", { name: "Delete my clip now" }));
  expect(actions.remove).not.toHaveBeenCalled();
  await userEvent.click(screen.getByRole("button", { name: "Delete" }));
  expect(actions.remove).toHaveBeenCalledOnce();
});
