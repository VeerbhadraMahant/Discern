import { useEffect, useState } from "react";

export type Route = { page: "home" } | { page: "report" } | { page: "sample"; name: string };

export function parseHash(hash: string): Route {
  const [page, name] = hash.replace(/^#\/?/, "").split("/");
  if (page === "report") return { page: "report" };
  if (page === "sample" && name && /^[\w-]+$/.test(name)) return { page: "sample", name };
  return { page: "home" };
}

/** `#/report` and `#/sample/<name>` are pages; any other hash is home, where `#checks` and the like still scroll. */
export function useRoute(): Route {
  const [hash, setHash] = useState(() => location.hash);
  useEffect(() => {
    const onChange = () => setHash(location.hash);
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return parseHash(hash);
}

export const go = (hash: string) => {
  location.hash = hash;
};
