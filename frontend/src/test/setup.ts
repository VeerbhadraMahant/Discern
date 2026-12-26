import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

/** What jsdom lacks. Every element is 440 px wide, so a timeline has 400 px between its paddings. */
class FakeResizeObserver {
  private readonly run: () => void;
  constructor(run: () => void) {
    this.run = run;
  }
  observe() {
    this.run();
  }
  disconnect() {}
  unobserve() {}
}
vi.stubGlobal("ResizeObserver", FakeResizeObserver);
vi.stubGlobal("matchMedia", () => ({ matches: false }));
vi.stubGlobal("scrollTo", () => undefined);
Object.defineProperty(HTMLElement.prototype, "clientWidth", { configurable: true, get: () => 440 });
Element.prototype.scrollIntoView = () => undefined;
HTMLCanvasElement.prototype.getContext = (() => null) as never;
HTMLMediaElement.prototype.play = () => Promise.resolve();
HTMLMediaElement.prototype.pause = () => undefined;

afterEach(() => {
  cleanup();
  sessionStorage.clear();
  location.hash = "";
});
