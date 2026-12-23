"""Restore the target images and masks from a local copy of 3CAD."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image


def write_png(source: Path, destination: Path, mode: str) -> None:
    with Image.open(source) as image:
        pixels = image.convert(mode)

    if destination.exists():
        with Image.open(destination) as image:
            if image.size == pixels.size and image.convert(mode).tobytes() == pixels.tobytes():
                return
        raise FileExistsError(f"Existing file differs from the 3CAD source: {destination}")

    with NamedTemporaryFile(dir=destination.parent, suffix=".png", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        pixels.save(temporary_path, format="PNG", compress_level=1)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--3cad-root", dest="source_root", type=Path, required=True,
                        help="Extracted English-label 3CAD directory containing the product folders")
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    dataset = args.dataset_root
    source_root = args.source_root.resolve()
    manifest = json.loads((dataset / "meta" / "3cad_sources.json").read_text(encoding="utf-8"))
    if not manifest:
        raise ValueError("The 3CAD source manifest is empty")
    jobs = []
    for target_id, record in sorted(manifest.items(), key=lambda entry: entry[1]["target_image"]):
        if not target_id.startswith("tgt_") or not target_id[4:].isdecimal():
            raise ValueError(f"Invalid target ID: {target_id}")
        for field, folder, mode in (("target_image", "images", "RGB"), ("target_mask", "masks", "L")):
            source = (source_root / record[field]).resolve()
            if not source.is_relative_to(source_root):
                raise ValueError(f"Path escapes the 3CAD directory: {record[field]}")
            if not source.is_file():
                raise FileNotFoundError(f"3CAD file missing for {target_id}: {source}")
            jobs.append((source, dataset / folder / f"{target_id}.png", mode))

    for folder in ("images", "masks"):
        (dataset / folder).mkdir(exist_ok=True)
    sources, destinations, modes = zip(*jobs)
    with ThreadPoolExecutor(max_workers=4) as workers:
        for _ in workers.map(write_png, sources, destinations, modes):
            pass

    print(f"Ready: {len(manifest):,} target images and {len(manifest):,} masks in {dataset}")


if __name__ == "__main__":
    main()
