/** The local Gradio app, used only while developing. */
export const DEV_URL = "http://127.0.0.1:7860";

export interface AppConfig {
  /** Null when the build was given no backend: the site then works with the sample reports only. */
  url: string | null;
  /** Set when ?space= was present but not allowed, so it was ignored. */
  badSpace: string | null;
}

function parseUrl(value: unknown): URL | null {
  if (typeof value !== "string" || !URL.canParse(value)) return null;
  const u = new URL(value);
  return u.protocol === "http:" || u.protocol === "https:" ? u : null;
}

const LOCAL_HOSTS = ["localhost", "127.0.0.1", "[::1]"];

/**
 * A link may only point the app at a Hugging Face Space (https, *.hf.space), a local server, or the
 * build-time URL. Otherwise a crafted `?space=` link would send the visitor's uploads to a third party.
 */
export function isTrustedSpace(value: string, envUrl: string | null): boolean {
  const u = parseUrl(value);
  if (!u || u.username || u.password) return false;
  if (envUrl && u.origin === new URL(envUrl).origin) return true;
  if (u.protocol === "http:" && LOCAL_HOSTS.includes(u.hostname)) return true;
  return u.protocol === "https:" && u.hostname.endsWith(".hf.space") && u.hostname.length > ".hf.space".length;
}

export function resolveConfig(
  search: string = location.search,
  env: Record<string, unknown> = import.meta.env,
): AppConfig {
  const envUrl = parseUrl(env.VITE_SPACE_URL) ? String(env.VITE_SPACE_URL) : env.DEV ? DEV_URL : null;
  const space = new URLSearchParams(search).get("space");
  if (!space) return { url: envUrl, badSpace: null };
  return isTrustedSpace(space, envUrl) ? { url: space, badSpace: null } : { url: envUrl, badSpace: space };
}
