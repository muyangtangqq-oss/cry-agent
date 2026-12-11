"""Audit a CC BY-SA five-class cry archive and append non-generated audio.

The archive contains the upstream Donate-a-Cry corpus plus clipped and
augmented copies. Only undecorated raw WAV entries are considered. Byte and
decoded-PCM hashes remove files that are already present in the cache or
duplicated inside the archive. Audio is decoded for hashing and feature
extraction only; no output device is opened.
"""

import argparse
import hashlib
import io
import json
import os
import re
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf

from build_real_pain_cache import CLASS_MAP, extract_one, file_sha256, pcm_sha256

BASE_CACHE = os.path.expanduser(
    os.environ.get(
        "CRY_AGENT_FIVECLASS_BASE_CACHE",
        "~/.cache/cry-agent/train8_peak_pain_v2.npz",
    )
)
ARCHIVE = os.path.expanduser(
    "~/cry-data/fiveclass_cry_ccbysa.zip"
)
EXTRACT_DIR = os.path.expanduser(
    "~/cry-data/fiveclass_cry_ccbysa"
)
OUTPUT_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3.npz"
)
AUDIT_JSON = "reports/fiveclass_pain_source_data.json"
AUDIT_MD = "reports/fiveclass_pain_source_data.md"
SOURCE = "ccbysa4_fiveclass"

DERIVED_PATTERN = re.compile(
    r"(?:^|[_-])(?:part\d+|aug(?:mented)?[_-]?\d*)(?:$|[_-])",
    re.IGNORECASE,
)


def is_generated_or_copy(path):
    stem = PurePosixPath(path).stem.lower()
    return (
        stem.startswith("generated")
        or " - copy" in stem
        or "copy (" in stem
    )


def decoded_pcm_hash(data):
    audio, _ = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if np.asarray(audio).ndim > 1:
        audio = np.asarray(audio).mean(axis=1)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    return hashlib.sha256(audio.tobytes()).hexdigest()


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
    base_files = sorted(set(base["files"].astype(str)))
    known_bytes = set()
    known_pcm = set()
    missing_base_files = []
    for path in base_files:
        if not os.path.isfile(path):
            missing_base_files.append(path)
            continue
        known_bytes.add(file_sha256(path))
        if path.lower().endswith(".wav"):
            try:
                known_pcm.add(pcm_sha256(path))
            except Exception:
                pass

    archive_path = Path(ARCHIVE).expanduser()
    extract_root = Path(EXTRACT_DIR).expanduser()
    candidates = []
    rejected = Counter()
    rejected_examples = {}
    new_bytes = set()
    new_pcm = set()
    with zipfile.ZipFile(archive_path) as archive:
        for name in sorted(archive.namelist()):
            path = PurePosixPath(name)
            if name.endswith("/") or len(path.parts) < 3:
                continue
            if path.parts[0] != "dataset":
                continue
            if path.suffix.lower() != ".wav":
                rejected["non_wav"] += 1
                continue
            label = CLASS_MAP.get(path.parts[1].lower())
            if label is None:
                rejected["invalid_class"] += 1
                continue
            if is_generated_or_copy(name):
                rejected["generated_or_copy"] += 1
                continue
            if DERIVED_PATTERN.search(path.stem):
                rejected["clipped_or_augmented"] += 1
                continue

            data = archive.read(name)
            byte_hash = hashlib.sha256(data).hexdigest()
            try:
                waveform_hash = decoded_pcm_hash(data)
            except Exception as error:
                reason = f"decode_error:{type(error).__name__}"
                rejected[reason] += 1
                rejected_examples.setdefault(reason, [])
                if len(rejected_examples[reason]) < 10:
                    rejected_examples[reason].append(name)
                continue
            if byte_hash in known_bytes or byte_hash in new_bytes:
                rejected["duplicate_bytes"] += 1
                continue
            if waveform_hash in known_pcm or waveform_hash in new_pcm:
                rejected["duplicate_pcm"] += 1
                continue

            new_bytes.add(byte_hash)
            new_pcm.add(waveform_hash)
            output = extract_root.joinpath(*path.parts)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
            candidates.append((str(output), label))

    if not candidates:
        raise RuntimeError("no new source recordings passed deduplication")
    source_counts = Counter(label for _, label in candidates)
    print(
        f"base={len(base['X'])} segments from {len(base_files)} recordings; "
        f"new unique recordings={len(candidates)}; "
        f"classes={dict(sorted(source_counts.items()))}",
        flush=True,
    )
    print(f"rejected={dict(sorted(rejected.items()))}", flush=True)

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        extracted = []
        for index, rows in enumerate(
            pool.map(extract_one, candidates, chunksize=4), start=1
        ):
            extracted.extend(rows)
            if index % 50 == 0:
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
        np.full(len(extracted), SOURCE, dtype=object),
    ]).astype(str)
    files = np.concatenate([
        base["files"].astype(str),
        np.asarray([row[2] for row in extracted], dtype=str),
    ])
    os.makedirs(os.path.dirname(OUTPUT_CACHE), exist_ok=True)
    np.savez_compressed(
        OUTPUT_CACHE, X=X, y=y, sources=sources, files=files
    )

    added_segments = Counter(row[1] for row in extracted)
    audit = {
        "schema": "cry-agent-fiveclass-source-audit-v1",
        "playback": "none",
        "source": {
            "dataset": "rahult25/five-class-infant-cry-audio-datase",
            "license": "CC-BY-SA-4.0",
            "stated_labels": "uploader-provided infant-cry reason labels",
            "clinical_label_confirmation": False,
        },
        "base_cache": BASE_CACHE,
        "output_cache": OUTPUT_CACHE,
        "archive": str(archive_path),
        "base_segments": int(len(base["X"])),
        "base_recordings": len(base_files),
        "missing_base_recordings": missing_base_files,
        "added_recordings": int(len(candidates)),
        "added_files_by_class": dict(sorted(source_counts.items())),
        "added_segments_by_class": dict(sorted(added_segments.items())),
        "rejected": dict(sorted(rejected.items())),
        "rejection_examples": rejected_examples,
        "class_mapping": CLASS_MAP,
        "limitations": [
            "The pain label is an uploader-provided belly-pain label, not clinical confirmation.",
            "Only undecorated raw WAV entries are considered; clipped and augmented copies are excluded before feature extraction.",
            "Exact byte and decoded-PCM duplicates are removed against the full base cache and within the archive.",
            "The archive redistributes Donate-a-Cry recordings and other corpora; duplicates are not counted as new.",
        ],
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(AUDIT_JSON), exist_ok=True)
    with open(AUDIT_JSON, "w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    lines = [
        "# Five-class pain source audit",
        "",
        "No audio was played. The candidate source is",
        "`rahult25/five-class-infant-cry-audio-datase` (CC BY-SA 4.0).",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| Base recordings | {len(base_files):,} |",
        f"| New deduplicated raw recordings | {len(candidates):,} |",
    ]
    for label in sorted(source_counts):
        lines.append(
            f"| New {label} recordings | {source_counts[label]:,} |"
        )
    lines.extend([
        "",
        "Duplicate and generated-data controls:",
        "",
    ])
    for reason, count in sorted(rejected.items()):
        lines.append(f"- `{reason}`: {count:,}")
    lines.extend([
        "",
        "The `belly pain` class is an uploader-provided recording category,",
        "not a clinician-confirmed pain event. Derived clips and augmented",
        "copies are excluded so one raw recording is not counted repeatedly.",
        "Exact byte and decoded-PCM duplicates are removed against every",
        "recording already present in the training cache.",
        "",
    ])
    with open(AUDIT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(
        f"saved {OUTPUT_CACHE}: {X.shape}; "
        f"added={dict(sorted(added_segments.items()))}; "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )
    print(f"audit={AUDIT_MD}")


if __name__ == "__main__":
    main()
