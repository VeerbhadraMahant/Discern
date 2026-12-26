"""Record a sample report for the frontend: run the real engine on a clip or photo and write
frontend/public/samples/<name>/report.json with its media (frontend/API.md, "Sample reports").

Usage: uv run python scripts/export_sample.py CLIP NAME --title T --author A --license L
       --license-url U --url U --ask "Any near misses?" [--ask ...]
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from discern.serve.api import DiscernApi
from discern.serve.engine import Engine, build_engine

SAMPLES = Path(__file__).resolve().parents[1] / "frontend" / "public" / "samples"


class ExportError(RuntimeError):
    """The engine refused the clip or a question; nothing was written."""


def _checked(response: dict[str, Any]) -> dict[str, Any]:
    if not response["ok"]:
        raise ExportError(response["error"])
    return response


def export_sample(
    engine: Engine, clip: Path, out: Path, source: dict[str, str], questions: list[str]
) -> dict[str, Any]:
    """Analyse `clip`, ask `questions` and write the sample into `out`, which must not exist."""
    if out.exists():
        raise ExportError(f"{out} exists; remove it first")
    media: list[Path] = []

    def url_for(path: Path) -> str:
        media.append(path)
        return path.name

    api = DiscernApi(engine, url_for)
    session_id = _checked(api.upload(str(clip)))["session_id"]
    try:
        for update in api.analyse(session_id):
            report = _checked(update)
        report["source"] = source
        report["asks"] = [
            {"question": q, **_checked(api.ask(session_id, q))} for q in questions
        ]
        out.mkdir(parents=True)
        for path in media:
            shutil.copyfile(path, out / path.name)
        (out / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
    finally:
        api.cleanup(session_id)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clip", type=Path)
    ap.add_argument("name", help="directory name of the sample: a-z, 0-9, _ and -")
    for field in ("title", "author", "license", "license-url", "url"):
        ap.add_argument(f"--{field}", required=True)
    ap.add_argument("--ask", action="append", default=[], help="a question; may be repeated")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9_-]+", args.name):
        ap.error("the name may only hold a-z, 0-9, _ and -")
    source = {k: getattr(args, k) for k in ("title", "author", "license", "license_url", "url")}
    out = SAMPLES / args.name
    try:
        report = export_sample(build_engine(), args.clip, out, source, args.ask)
    except ExportError as err:
        print(f"no sample written: {err}", file=sys.stderr)
        return 1
    print(f"{out}: {len(report['events'])} events, analysed in {report['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
