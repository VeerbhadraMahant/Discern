import type { SampleReport } from "../api/types";

export function Attribution({ source }: { source: SampleReport["source"] }) {
  return (
    <>
      Footage: <a href={source.url}>{source.title}</a> by {source.author}, <a href={source.license_url}>{source.license}</a>
    </>
  );
}
