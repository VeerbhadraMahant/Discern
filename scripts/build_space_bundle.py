"""Assemble the Hugging Face Space bundle: src/discern, configs/ and the files in space/, in the
repository layout so config paths resolve unchanged.
Data, weights and caches are never copied, except the helmet weight, which is trained here and can
be downloaded from nowhere. Nothing is uploaded here; see deploy-space.yml.

Usage: uv run python scripts/build_space_bundle.py [--out build/space] [--clean]
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = ("__pycache__", ".mypy_cache", ".pytest_cache", "data", "weights", "mlruns")
EXCLUDED_SUFFIXES = (".pyc", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".bin")
# (source relative to the repository, destination relative to the bundle)
COPIES = (
    ("src/discern", "src/discern"),
    ("configs", "configs"),
)
HELMET_WEIGHT = "data/road/weights/helmet.pt"  # `model_id` of helmet-yolo in configs/models.yaml


def _ignore(directory: str, names: list[str]) -> set[str]:
    return {n for n in names if n in EXCLUDED_DIRS or n.endswith(EXCLUDED_SUFFIXES)}


def build_bundle(root: Path, out: Path) -> list[Path]:
    """Copy the bundle into `out` (which must not exist); returns the files written."""
    if out.exists():
        raise FileExistsError(f"{out} exists; pass --clean to replace it")
    for source, destination in COPIES:
        shutil.copytree(root / source, out / destination, ignore=_ignore)
    for item in sorted((root / "space").iterdir()):
        if item.is_file():
            shutil.copy2(item, out / item.name)
    if (root / HELMET_WEIGHT).is_file():
        (out / HELMET_WEIGHT).parent.mkdir(parents=True)
        shutil.copy2(root / HELMET_WEIGHT, out / HELMET_WEIGHT)
    return sorted(p for p in out.rglob("*") if p.is_file())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "space")
    ap.add_argument("--clean", action="store_true", help="delete --out first if it exists")
    args = ap.parse_args()
    out = args.out.resolve()
    if args.clean and out.exists():
        if (ROOT / "build") in out.parents:
            shutil.rmtree(out)
        else:
            print(f"refusing to delete {out}: it is not inside {ROOT / 'build'}", file=sys.stderr)
            return 1
    files = build_bundle(ROOT, out)
    print(f"wrote {len(files)} files to {out}")
    if out / HELMET_WEIGHT in files:
        print(f"included the helmet weight {HELMET_WEIGHT}")
    else:
        print(
            f"WARNING: {HELMET_WEIGHT} does not exist, so this bundle has no helmet model and the "
            "Space will report the helmet check as not run",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
