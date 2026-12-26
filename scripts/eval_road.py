"""Score road safety reports against the hand labels.

Usage: python scripts/eval_road.py REPORTS_DIR [--labels DIR] [--out summary.json]
REPORTS_DIR holds one report (frontend/API.md) per clip or window, named like its label:
a40.json, a40_0_6.json, ... Labels without a report are listed as not evaluated.
"""

import argparse
import json
from pathlib import Path

from discern.eval.road_metrics import Report, RoadLabel, summarise

LABELS = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "road_labels"


def _row(name: str, *values: float | None) -> None:
    cells = ["n/a" if v is None else f"{v:.2f}".removesuffix(".00") for v in values]
    print(f"| {name} | " + " | ".join(cells) + " |")


def _header(*names: str) -> None:
    print("\n| " + " | ".join(names) + " |\n|" + "-|" * len(names))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reports", type=Path)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    pairs, missing, windows = [], [], {}
    for path in sorted(args.labels.glob("*.json")):
        label = RoadLabel.model_validate_json(path.read_text(encoding="utf-8"))
        report_path = args.reports / path.name
        if not report_path.exists():
            missing.append(label.name)
            continue
        report = Report.model_validate_json(report_path.read_text(encoding="utf-8"))
        pairs.append((label, report))
        if label.counts:
            windows[label.name] = {
                cls: {"predicted": report.counts.get(cls, 0)} | c.model_dump()
                for cls, c in label.counts.items()
            }
    if not pairs:
        ap.error(f"no report in {args.reports} is named like a label in {args.labels}")
    summary = summarise(pairs) | {"not_evaluated": missing, "count_windows": windows}

    print(f"evaluated: {', '.join(summary['evaluated'])}")
    print(f"not evaluated (no report): {', '.join(missing) or 'none'}")
    _header("window", "class", "predicted", "label", "min", "max")
    for window, classes in windows.items():
        for cls, c in classes.items():
            if c["predicted"] or c["max"]:
                _row(f"{window} | {cls}", c["predicted"], c["count"], c["min"], c["max"])
    _header("counts", "windows", "exact", "mean abs error", "in range")
    for cls, s in summary["counts"].items():
        _row(cls, s["windows"], s["exact"], s["mae"], s["in_range"])
    _header("events", "labelled", "found", "recall", "flags scored", "precision", "false per min")
    for kind, s in summary["events"].items():
        _row(kind, s["labelled"], s["found"], s["recall"], s["predicted"], s["precision"],
             s["false_alarms_per_minute"])  # fmt: skip
    _header("other", "value")
    _row("camera_accuracy", summary["camera_accuracy"])
    for name, value in summary["riders"].items():
        _row(f"riders {name}", value)
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
