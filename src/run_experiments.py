"""Generate and verify the nine Bonsai pruning experiments."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from pruning import METHODS, SEED, open_model, rank_vertices, write_pruned


KEEP_PERCENTS = (75, 50, 25)


def run_experiments(source, output_dir):
    model_dir = output_dir / "models"
    csv_path = output_dir / "pruning_results.csv"
    destinations = [
        model_dir / f"{method}_{percent}.ply"
        for method in METHODS for percent in KEEP_PERCENTS
    ] + [csv_path]
    for path in destinations:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"output already exists: {path}")

    header, vertices = open_model(source)
    model_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as directory:
        staging = Path(directory)
        rows = [{
            "method": "original",
            "target_keep_percent": 100,
            "actual_keep_percent": 100,
            "seed": "",
            "original_gaussians": len(vertices),
            "gaussians": len(vertices),
            "original_file_bytes": header.file_size,
            "file_bytes": header.file_size,
            "size_reduction_percent": 0,
            "rank_seconds": "",
            "write_verify_seconds": "",
            "numpy_version": np.__version__,
            "file": str(source),
        }]
        for method in METHODS:
            start = perf_counter()
            ranking = rank_vertices(header, vertices, method)
            rank_seconds = perf_counter() - start
            for percent in KEEP_PERCENTS:
                path = staging / f"{method}_{percent}.ply"
                start = perf_counter()
                result = write_pruned(header, vertices, ranking, percent, path)
                write_verify_seconds = perf_counter() - start
                count = result.elements["vertex"].count
                rows.append(dict(
                    rows[0],
                    method=method,
                    target_keep_percent=percent,
                    actual_keep_percent=f"{100 * count / len(vertices):.6f}",
                    seed=SEED if method == "random" else "",
                    gaussians=count,
                    file_bytes=result.file_size,
                    size_reduction_percent=f"{100 * (1 - result.file_size / header.file_size):.6f}",
                    rank_seconds=f"{rank_seconds:.6f}",
                    write_verify_seconds=f"{write_verify_seconds:.6f}",
                    file=(Path("models") / path.name).as_posix(),
                ))
                print(f"{path.name}: {count:,} Gaussians, {result.file_size:,} bytes (verified)")

        with (staging / csv_path.name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        # Publish the CSV last, once every model was written and verified.
        published = []
        try:
            for path in destinations:
                os.link(staging / path.name, path)
                published.append(path)
        except (OSError, KeyboardInterrupt):
            for path in reversed(published):
                path.unlink()
            raise
    return csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    try:
        csv_path = run_experiments(args.source, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Results: {csv_path}")


if __name__ == "__main__":
    main()
