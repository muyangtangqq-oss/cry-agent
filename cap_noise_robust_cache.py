"""Deterministically cap segments per recording for one source family."""

import argparse
import os
from collections import defaultdict

import numpy as np


def evenly_spaced_indices(indices, limit):
    if len(indices) <= limit:
        return np.asarray(indices, dtype=int)
    selected = np.linspace(
        0,
        len(indices) - 1,
        num=limit,
        dtype=int,
    )
    return np.asarray(indices, dtype=int)[selected]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--max-per-recording", type=int, default=4)
    args = parser.parse_args()

    input_path = os.path.abspath(os.path.expanduser(args.input))
    output_path = os.path.abspath(os.path.expanduser(args.output))
    data = np.load(input_path, allow_pickle=True)
    sources = data["sources"].astype(str)
    files = data["files"].astype(str)
    rows_by_file = defaultdict(list)
    for index, (source, path) in enumerate(zip(sources, files)):
        if source == args.source:
            rows_by_file[path].append(index)

    keep = np.ones(len(files), dtype=bool)
    for indices in rows_by_file.values():
        selected = evenly_spaced_indices(
            indices, args.max_per_recording
        )
        dropped = np.setdiff1d(indices, selected, assume_unique=True)
        keep[dropped] = False

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(
        output_path,
        X=data["X"].astype(np.float32)[keep],
        y=data["y"].astype(str)[keep],
        sources=sources[keep],
        files=files[keep],
    )
    kept_source = keep & (sources == args.source)
    print(
        f"saved {output_path}: {int(keep.sum())} segments, "
        f"{args.source}={int(kept_source.sum())} from "
        f"{len(rows_by_file)} recordings "
        f"(max {args.max_per_recording}/recording)"
    )


if __name__ == "__main__":
    main()
