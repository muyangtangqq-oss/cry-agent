"""Append deduplicated InfantCry-DBL Tier-2 recordings to the clean cache.

Audio is read and featurized only. This script never opens an output device.
"""

import argparse
import hashlib
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np

from train_combined_v2 import DUNSTAN_MAP, SR, extract_features, segs

BASE_CACHE = os.path.expanduser("~/.cache/cry-agent/train8_peak.npz")
TIER2_DIR = os.path.expanduser(
    "~/cry-data/full/data/infantcry-dbl-v2/1214 Collected Data"
)
OUTPUT_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_tier2_v1.npz"
)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_one(args):
    path, label = args
    audio, _ = librosa.load(path, sr=SR, mono=True)
    rows = []
    for segment in segs(audio, SR):
        feature = extract_features(segment, SR, loudness="peak")
        if feature is not None:
            rows.append((feature, label, path))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=9)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if os.path.exists(OUTPUT_CACHE) and not args.rebuild:
        print(f"cache hit: {OUTPUT_CACHE}")
        return

    started = time.time()
    base = np.load(BASE_CACHE, allow_pickle=True)
    known_hashes = {
        file_sha256(path)
        for path in sorted(set(base["files"].astype(str)))
    }
    candidates = []
    duplicates = 0
    invalid_dirs = set()
    for class_name, mapped_label in DUNSTAN_MAP.items():
        class_dir = os.path.join(TIER2_DIR, class_name)
        if not os.path.isdir(class_dir):
            invalid_dirs.add(class_name)
            continue
        for name in sorted(os.listdir(class_dir)):
            path = os.path.join(class_dir, name)
            if not name.lower().endswith(".wav"):
                continue
            digest = file_sha256(path)
            if digest in known_hashes:
                duplicates += 1
                continue
            known_hashes.add(digest)
            candidates.append((path, mapped_label))
    if invalid_dirs:
        raise RuntimeError(f"missing Tier-2 class folders: {sorted(invalid_dirs)}")

    print(
        f"base={len(base['X'])} segments; "
        f"Tier-2 unique files={len(candidates)} duplicates={duplicates}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        extracted = []
        for index, rows in enumerate(
            pool.map(extract_one, candidates, chunksize=4), start=1
        ):
            extracted.extend(rows)
            if index % 100 == 0:
                print(
                    f"  featurized {index}/{len(candidates)} files "
                    f"({len(extracted)} segments)",
                    flush=True,
                )

    X = np.vstack([
        base["X"].astype(np.float32),
        np.asarray([row[0] for row in extracted], dtype=np.float32),
    ])
    y = np.concatenate([
        base["y"].astype(str),
        np.asarray([row[1] for row in extracted], dtype=str),
    ])
    sources = np.concatenate([
        base["sources"].astype(str),
        np.full(len(extracted), "dbl_tier2", dtype=object),
    ]).astype(str)
    files = np.concatenate([
        base["files"].astype(str),
        np.asarray([row[2] for row in extracted], dtype=str),
    ])
    os.makedirs(os.path.dirname(OUTPUT_CACHE), exist_ok=True)
    np.savez_compressed(
        OUTPUT_CACHE, X=X, y=y, sources=sources, files=files
    )
    print(
        f"saved {OUTPUT_CACHE}: {X.shape}; "
        f"classes={dict(sorted(Counter(y).items()))}; "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
