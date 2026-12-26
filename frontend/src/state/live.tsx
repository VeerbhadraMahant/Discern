import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { GradioDiscernClient } from "../api/client";
import { networkError, toDiscernError } from "../api/errors";
import type { DiscernError } from "../api/errors";
import type { DiscernClient, InfoResponse, Report } from "../api/types";
import { resolveConfig } from "../config";
import { go } from "../lib/route";

export type Backend = "connecting" | "ready" | "unreachable";

export type Job =
  | { status: "idle" }
  /** `progress` is null while the server has not reported any: connecting and uploading. */
  | { status: "working"; name: string; progress: number | null; messages: string[] }
  | { status: "failed"; name: string; error: DiscernError }
  | { status: "ready"; name: string; sessionId: string; report: Report };

export interface Live {
  backend: Backend;
  badSpace: string | null;
  info: InfoResponse | null;
  job: Job;
  client: DiscernClient | null;
  open: (file: File) => void;
  /** Run the last file again; null when there is none, as after a reload. */
  retry: (() => void) | null;
  /** Stop or close the current job and delete the visitor's files on the server. */
  remove: () => Promise<boolean>;
  /** Null when the site was built without a backend. */
  reconnect: (() => void) | null;
}

const KEY = "discern.report";
type Ready = Extract<Job, { status: "ready" }>;

/** The contract has no way to fetch a finished report again, so a reload reads it from this tab's storage. */
function loadJob(): Job {
  try {
    const saved = JSON.parse(sessionStorage.getItem(KEY) ?? "null") as Ready | null;
    if (saved?.status === "ready" && saved.sessionId && saved.report.stage === "done") return saved;
  } catch {
    /* unreadable or blocked storage: start empty */
  }
  return { status: "idle" };
}

function saveJob(job: Ready | null) {
  try {
    if (job) sessionStorage.setItem(KEY, JSON.stringify(job));
    else sessionStorage.removeItem(KEY);
  } catch {
    /* over the storage quota: the report only lasts until the page is reloaded */
  }
}

/** Add a stage message; "frame 60 of 150" replaces "frame 50 of 150" instead of listing every step. */
export function addMessage(messages: string[], next: string): string[] {
  const shape = (s: string | undefined) => s?.replace(/\d+/g, "#");
  return [...(shape(messages.at(-1)) === shape(next) ? messages.slice(0, -1) : messages), next];
}

const Ctx = createContext<Live | null>(null);

export function LiveProvider({ children, connect }: { children: ReactNode; connect?: () => Promise<DiscernClient> }) {
  const config = useMemo(() => resolveConfig(), []);
  const [backend, setBackend] = useState<Backend>("connecting");
  const [info, setInfo] = useState<InfoResponse | null>(null);
  const [client, setClient] = useState<DiscernClient | null>(null);
  const [job, setJob] = useState<Job>(loadJob);
  const [file, setFile] = useState<File | null>(null);
  const connection = useRef<Promise<DiscernClient> | null>(null);
  const session = useRef<string | null>(job.status === "ready" ? job.sessionId : null);
  /** Bumped when a job is replaced or removed, so late replies to the old one are dropped. */
  const epoch = useRef(0);

  const dial = useCallback(async (): Promise<DiscernClient> => {
    try {
      if (!connect && !config.url) throw networkError();
      const c = await (connect ? connect() : GradioDiscernClient.connect(config.url!));
      const i = await c.info();
      setClient(c);
      setInfo(i);
      setBackend("ready");
      return c;
    } catch (e) {
      connection.current = null;
      setBackend("unreachable");
      throw toDiscernError(e);
    }
  }, [connect, config]);

  const getClient = useCallback(() => (connection.current ??= dial()), [dial]);

  useEffect(() => {
    getClient().catch(() => undefined);
  }, [getClient]);

  const reconnect = useCallback(() => {
    setBackend("connecting");
    getClient().catch(() => undefined);
  }, [getClient]);

  const drop = useCallback(() => {
    epoch.current += 1;
    const id = session.current;
    session.current = null;
    saveJob(null);
    return id;
  }, []);

  const open = useCallback(
    (next: File) => {
      const old = drop();
      if (old) getClient().then((c) => c.cleanup(old)).catch(() => undefined);
      const mine = epoch.current;
      const name = next.name;
      const say = (message: string, progress: number | null = null) =>
        setJob((prev) => ({ status: "working", name, progress, messages: addMessage(prev.status === "working" ? prev.messages : [], message) }));
      setFile(next);
      setJob({ status: "working", name, progress: null, messages: ["Connecting to the analyser"] });
      go("#/report");

      const run = async () => {
        const c = await getClient();
        if (mine !== epoch.current) return;
        say("Uploading the file");
        const up = await c.upload(next);
        if (mine !== epoch.current) {
          void c.cleanup(up.session_id).catch(() => undefined);
          return;
        }
        session.current = up.session_id;
        say("Waiting for the analysis to start");
        for await (const msg of c.analyse(up.session_id)) {
          if (mine !== epoch.current) return;
          if (msg.stage === "progress") say(msg.message, msg.progress);
          else {
            const done: Ready = { status: "ready", name, sessionId: up.session_id, report: msg };
            setJob(done);
            saveJob(done);
          }
        }
      };
      run().catch((e: unknown) => {
        if (mine === epoch.current) setJob({ status: "failed", name, error: toDiscernError(e) });
      });
    },
    [drop, getClient],
  );

  const remove = useCallback(async () => {
    const id = drop();
    setJob({ status: "idle" });
    setFile(null);
    if (!id) return true;
    try {
      await (await getClient()).cleanup(id);
      return true;
    } catch {
      return false;
    }
  }, [drop, getClient]);

  const retry = useMemo(() => (file ? () => open(file) : null), [file, open]);

  const value: Live = { backend, badSpace: config.badSpace, info, job, client, open, retry, remove, reconnect: connect || config.url ? reconnect : null };
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useLive(): Live {
  const live = useContext(Ctx);
  if (!live) throw new Error("useLive must be used inside LiveProvider");
  return live;
}
