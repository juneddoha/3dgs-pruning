"""Prune an OpenSplat-style PLY with logit opacity and log-scale."""

import argparse
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from inspect_ply import read_header


METHODS = ("random", "opacity", "importance")
SEED = 42
SCALES = ("scale_0", "scale_1", "scale_2")
REQUIRED_PROPERTIES = {
    "x", "y", "z", "opacity", *SCALES,
    "rot_0", "rot_1", "rot_2", "rot_3", "f_dc_0", "f_dc_1", "f_dc_2",
}
CHUNK_ROWS = 8192


def open_model(path):
    header = read_header(path)
    if header.format != "binary_little_endian" or set(header.elements) != {"vertex"}:
        raise ValueError("pruning requires binary_little_endian PLY with only a vertex element")
    vertex = header.elements["vertex"]
    if any(spec not in {("float",), ("float32",)} for spec in vertex.properties.values()):
        raise ValueError("pruning requires float32 vertex properties")
    missing = REQUIRED_PROPERTIES.difference(vertex.properties)
    if missing:
        raise ValueError(f"missing Gaussian properties: {', '.join(sorted(missing))}")
    if not vertex.count:
        raise ValueError("input PLY has no Gaussians")
    vertices = np.memmap(
        path, mode="r", dtype="<f4",
        offset=header.data_offset, shape=(vertex.count, len(vertex.properties)),
    )
    return header, vertices


def rank_vertices(header, vertices, method, seed=SEED):
    if method == "random":
        return np.random.default_rng(seed).permutation(len(vertices))
    if method not in METHODS:
        raise ValueError(f"unknown pruning method: {method}")

    columns = {name: index for index, name in enumerate(header.elements["vertex"].properties)}
    opacity = vertices[:, columns["opacity"]].astype(np.float64)
    if not np.isfinite(opacity).all():
        raise ValueError("opacity contains NaN or Inf")
    scores = opacity
    if method == "importance":
        log_scale_sum = np.zeros(len(vertices), dtype=np.float64)
        for name in SCALES:
            scale = vertices[:, columns[name]]
            if not np.isfinite(scale).all():
                raise ValueError(f"{name} contains NaN or Inf")
            log_scale_sum += scale
        log_alpha = -np.logaddexp(0.0, -opacity)
        scores = log_alpha + (2.0 / 3.0) * log_scale_sum

    # A stable descending sort gives the earlier source row priority on ties.
    return np.argsort(-scores, kind="stable")


def write_pruned(header, vertices, ranking, keep_percent, destination):
    if not 1 <= keep_percent <= 100:
        raise ValueError("keep percent must be from 1 to 100")
    keep_count = len(vertices) * keep_percent // 100
    selected = np.sort(ranking[:keep_count])
    lines = header.lines.copy()
    count_line = header.elements["vertex"].header_line
    lines[count_line] = re.sub(
        rb"(vertex\s+)[0-9]+", rb"\g<1>" + str(keep_count).encode("ascii"),
        lines[count_line], count=1,
    )

    destination = Path(destination)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as output:
            temporary_path = Path(output.name)
            output.writelines(lines)
            for start in range(0, keep_count, CHUNK_ROWS):
                rows = selected[start:start + CHUNK_ROWS]
                output.write(vertices[rows].tobytes())

        written = read_header(temporary_path)
        if written.lines != lines or written.elements["vertex"].count != keep_count:
            raise ValueError("written PLY header differs from the expected header")
        with temporary_path.open("rb") as output:
            output.seek(written.data_offset)
            for start in range(0, keep_count, CHUNK_ROWS):
                rows = selected[start:start + CHUNK_ROWS]
                expected = vertices[rows].tobytes()
                if output.read(len(expected)) != expected:
                    raise ValueError(f"written PLY records differ from the source at row {start}")

        # Publish the verified file atomically and fail if the path already exists.
        os.link(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink()
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--keep-percent", type=int, choices=range(1, 101), required=True,
                        metavar="1-100")
    args = parser.parse_args()
    try:
        header, vertices = open_model(args.source)
        ranking = rank_vertices(header, vertices, args.method)
        output = write_pruned(header, vertices, ranking, args.keep_percent, args.destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{args.destination}: {output.elements['vertex'].count:,} Gaussians, "
          f"{output.file_size:,} bytes (verified)")


if __name__ == "__main__":
    main()
