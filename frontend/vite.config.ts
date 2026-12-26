import { existsSync, readdirSync, readFileSync } from "node:fs";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";
import type { SampleReport } from "./src/api/types.ts";
import type { SampleInfo } from "./src/content/samples.ts";

/** Adding a sample is adding its folder: the site lists whatever public/<folder>/<name>/report.json exists. */
function readSamples(folder: string): SampleInfo[] {
  const root = new URL(`./public/${folder}/`, import.meta.url);
  if (!existsSync(root)) return [];
  return readdirSync(root)
    .sort()
    .filter((name) => existsSync(new URL(`${name}/report.json`, root)))
    .map((name) => {
      const r = JSON.parse(readFileSync(new URL(`${name}/report.json`, root), "utf8")) as SampleReport;
      const dir = `/${folder}/${name}/`;
      return {
        name,
        dir,
        title: r.source.title,
        author: r.source.author,
        license: r.source.license,
        kind: r.kind,
        duration: r.duration,
        width: r.width,
        height: r.height,
        flagged: r.events.length,
        poster: r.poster_url ? dir + r.poster_url : null,
      };
    });
}

export default defineConfig(({ command, mode }) => {
  const samples = mode === "test" ? [] : [...readSamples("samples"), ...(command === "serve" ? readSamples("samples-dev") : [])];
  return {
    plugins: [react(), tailwindcss()],
    define: { __SAMPLES__: JSON.stringify(samples) },
    test: { environment: "jsdom", globals: true, setupFiles: ["./src/test/setup.ts"], css: false },
  };
});
