# Discern frontend

The Discern website: open a road clip, see which moments were flagged and why, and ask about it. React 19,
TypeScript, Tailwind v4 and Vite. The backend contract is in [API.md](API.md), the visual rules in
[DESIGN.md](DESIGN.md).

## Run it

```bash
cd frontend
npm ci
npm run dev      # http://localhost:5173
```

Live analysis needs the Gradio app (`python space/app.py`). In development the site looks for it at
`http://127.0.0.1:7860`. Without it the site still opens and the sample reports work.

| Setting | Meaning |
|-|-|
| `VITE_SPACE_URL` | Backend URL, read at build time. A production build without it offers the samples only |
| `?space=<url>` | Overrides the backend for one visit. Only `https://*.hf.space`, a local server or the build-time URL are accepted, because the visitor's clip is sent there |

Calls go from the visitor's browser to the Space, so the visitor's own ZeroGPU quota applies: 2 minutes and
only a few runs a day without a Hugging Face login. An analysis is one run. A question is one too, except when
it names a safety check, because the report alone answers that.

## Check it

```bash
npm run typecheck
npm run lint
npm test -- --run
npm run build
```

## Samples

A sample is a folder `public/samples/<name>/` with the `report.json` and media that `scripts/export_sample.py`
writes (see API.md). The build finds the folders by itself. They are sorted by name and the first one plays on the
home page. Samples must be real recorded analyses of footage whose licence allows it.

`public/samples-dev/` works the same way in `npm run dev` only and is ignored by git. Use it for layout tests.

Measured accuracy goes in `src/content/results.ts`. While that list is empty the site says no results are published.

## Where things are

| Folder | What |
|-|-|
| `src/api/` | Contract types, Gradio client, error kinds |
| `src/state/` | The live job, and the playback clock that runs outside React |
| `src/lib/` | Box interpolation, timeline maths, formatting, routes |
| `src/components/`, `src/pages/` | Interface |
| `src/content/` | Names of the checks, samples, measured results |

Routes are in the hash (`#/`, `#/report`, `#/sample/<name>`), so a static host needs no rewrites.

## Deploy

On Vercel set the project's Root Directory to `frontend` and add `VITE_SPACE_URL`. `vercel.json` here does the rest.
