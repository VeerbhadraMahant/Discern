import { useEffect, useRef, useState } from "react";
import type { DiscernErrorKind } from "./api/errors";
import type { SampleReport } from "./api/types";
import { Footer, Header } from "./components/Chrome";
import { SAMPLES, loadSample } from "./content/samples";
import { go, useRoute } from "./lib/route";
import { Home } from "./pages/Home";
import { Problem } from "./pages/Problem";
import { ReportView } from "./pages/ReportView";
import { Working } from "./pages/Working";
import { useLive } from "./state/live";

const ERROR_TITLES: Record<DiscernErrorKind, string> = {
  network: "The analyser cannot be reached",
  quota: "Your free GPU time is used up",
  too_large: "This file is over the limit",
  unreadable: "This file could not be read",
  expired: "Your session has ended",
  backend: "The analysis failed",
  invalid: "The page and the analyser do not match",
};

function SamplePage({ name }: { name: string }) {
  const [report, setReport] = useState<SampleReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    loadSample(name).then(
      (r) => live && setReport(r),
      (e: Error) => live && setError(e.message),
    );
    return () => {
      live = false;
    };
  }, [name]);
  if (error) return <Problem title="This sample report did not open" detail={error} next="Check your connection and reload the page, or choose another report." />;
  if (!report) {
    return (
      <main id="main" className="page min-h-screen pt-8">
        <p role="status">Loading the sample report</p>
      </main>
    );
  }
  return <ReportView report={report} name={report.source.title} sample={report} />;
}

function LivePage({ onRemoved }: { onRemoved: (ok: boolean) => void }) {
  const { job, client, info, retry, remove } = useLive();
  const removeAndLeave = () => {
    void remove().then(onRemoved);
    go("#/");
  };
  switch (job.status) {
    case "idle":
      return <Problem title="There is no report open" next="Open a clip to analyse it. A report lasts as long as this browser tab and your session." />;
    case "working":
      return <Working job={job} onCancel={removeAndLeave} />;
    case "failed":
      return (
        <Problem title={ERROR_TITLES[job.error.kind]} detail={`${job.name}: ${job.error.message}`} next={job.error.next + (SAMPLES.length && ["network", "quota"].includes(job.error.kind) ? " The sample reports work without the analyser." : "")}>
          {retry && !["too_large", "unreadable"].includes(job.error.kind) && (
            <button type="button" className="btn btn-main" onClick={retry}>
              Try this clip again
            </button>
          )}
        </Problem>
      );
    case "ready":
      return (
        <ReportView
          key={job.sessionId}
          report={job.report}
          name={job.name}
          live={{
            ask: async (question) => {
              if (!client) throw new Error("not connected");
              return client.ask(job.sessionId, question);
            },
            feedback: async (req) => {
              if (!client) throw new Error("not connected");
              return client.feedback({ ...req, session_id: job.sessionId });
            },
            remove: removeAndLeave,
            maxQuestions: info?.limits.max_queries ?? null,
          }}
        />
      );
  }
}

const TITLES = { home: "Discern: find the dangerous moments in road footage", report: "Your report, Discern", sample: "Sample report, Discern" };

export function App() {
  const route = useRoute();
  const { job } = useLive();
  const [notice, setNotice] = useState<string | null>(null);
  const shown = useRef<string | null>(null);
  const key = route.page === "sample" ? `sample/${route.name}` : route.page === "report" ? `report/${job.status}` : "home";

  // A new page starts at its top, and a screen reader hears about it.
  useEffect(() => {
    document.title = TITLES[route.page];
    const changed = shown.current !== null && shown.current !== key;
    shown.current = key;
    if (changed && /^#\/|^$/.test(location.hash)) {
      window.scrollTo({ top: 0, behavior: "instant" });
      document.getElementById("main")?.setAttribute("tabindex", "-1");
      document.getElementById("main")?.focus({ preventScroll: true });
    }
  }, [key, route.page]);

  return (
    <>
      <a href="#main" className="btn btn-main sr-only absolute top-2 left-2 z-10 focus:not-sr-only" onClick={(e) => { e.preventDefault(); document.getElementById("main")?.setAttribute("tabindex", "-1"); document.getElementById("main")?.focus(); }}>
        Skip to the content
      </a>
      <Header />
      {notice && route.page === "home" && (
        <p role="status" className="page pb-3 font-semibold">
          {notice}
        </p>
      )}
      {route.page === "home" ? (
        <Home />
      ) : route.page === "sample" ? (
        <SamplePage key={route.name} name={route.name} />
      ) : (
        <LivePage onRemoved={(ok) => setNotice(ok ? "Your clip and its report were deleted." : "The analyser did not confirm the deletion. Your clip is deleted when the session ends.")} />
      )}
      <Footer />
    </>
  );
}
