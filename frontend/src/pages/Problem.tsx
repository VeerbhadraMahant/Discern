import { Warning } from "@phosphor-icons/react";
import type { ReactNode } from "react";
import { SAMPLES } from "../content/samples";

/** One layout for every failure: what happened, what to do next, and the buttons for it. */
export function Problem({ title, detail, next, children }: { title: string; detail?: string; next: string; children?: ReactNode }) {
  return (
    <main id="main" className="page max-w-4xl! pt-8 pb-24">
      <div role="alert">
        <h1 className="flex items-start gap-3 text-4xl">
          <Warning weight="fill" className="mt-0.5 size-9 shrink-0" aria-hidden="true" />
          {title}
        </h1>
        {detail && <p className="mt-4 max-w-[65ch] text-lg">{detail}</p>}
        <p className="mt-2 max-w-[65ch] text-lg">{next}</p>
      </div>
      <div className="mt-6 flex flex-wrap gap-3">
        {children}
        <a href="#/" className="btn">
          {SAMPLES.length ? "Home and sample reports" : "Home"}
        </a>
      </div>
    </main>
  );
}
