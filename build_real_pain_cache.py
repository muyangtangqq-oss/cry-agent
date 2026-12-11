"""Audit and append externally labeled real infant cries to the clean cache.

The source package mixes several public corpora. Only WAV files whose decoded
waveforms are new relative to the current cache are retained. Generated copies,
``Copy`` files and 3GP duplicates are excluded explicitly. Audio is decoded for
content hashing and feature extraction only; no output device is opened.
"""

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from train_combined_v2 import SR, extract_features, segs

BASE_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_tier2_v1.npz"
)
SOURCE_DIR = os.path.expanduser(
    "~/cry-data/baby_cry_sense_ccbysa4/Baby Cry Dataset"
)
OUTPUT_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_auxpain_v1.npz"
)
AUDIT_JSON = "reports/real_pain_source_data.json"
AUDIT_MD = "reports/real_pain_source_data.md"

CLASS_MAP = {
    "belly pain": "pain",
    "burping": "burp",
    "cold_hot": "temperature",
    "discomfort": "discomfort",
    "hungry": "hungry",
    "lonely": "lonely",
    "scared": "startle",
    "tired": "sleepy",
}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pcm_sha256(path):
    """Return a byte-independent hash of the decoded audio samples."""
    audio, _ = sf.read(str(path), dtype="float32", always_2d=False)
    if np.asarray(audio).ndim > 1:
        audio = np.asarray(audio).mean(axis=1)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    return hashlib.sha256(audio.tobytes()).hexdigest()


def is_generated_or_copy(path):
    stem = Path(path).stem.lower()
    return (
        stem.startswith("generated")
        or " - copy" in stem
        or "copy (" in stem
    )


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

    source_root = Path(SOURCE_DIR).expanduser()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    candidates = []
    rejected = Counter()
    rejection_examples = {
        "duplicate_bytes": [],
        "duplicate_pcm": [],
        "generated_or_copy": [],
        "non_wav": [],
        "invalid_class": [],
    }
    new_bytes = set()
    new_pcm = set()
    for class_dir in sorted(source_root.iterdir()):
        if not class_dir.is_dir():
            continue
        label = CLASS_MAP.get(class_dir.name)
        for path in sorted(class_dir.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() != ".wav":
                rejected["non_wav"] += 1
                if len(rejection_examples["non_wav"]) < 20:
                    rejection_examples["non_wav"].append(str(path))
                continue
            if label is None:
                rejected["invalid_class"] += 1
                if len(rejection_examples["invalid_class"]) < 20:
                    rejection_examples["invalid_class"].append(str(path))
                continue
            if is_generated_or_copy(path):
                rejected["generated_or_copy"] += 1
                if len(rejection_examples["generated_or_copy"]) < 20:
                    rejection_examples["generated_or_copy"].append(str(path))
                continue
            try:
                byte_hash = file_sha256(path)
                waveform_hash = pcm_sha256(path)
            except Exception as error:
                rejected[f"decode_error:{type(error).__name__}"] += 1
                continue
            if byte_hash in known_bytes or byte_hash in new_bytes:
                rejected["duplicate_bytes"] += 1
                if len(rejection_examples["duplicate_bytes"]) < 20:
                    rejection_examples["duplicate_bytes"].append(str(path))
                continue
            if waveform_hash in known_pcm or waveform_hash in new_pcm:
                rejected["duplicate_pcm"] += 1
                if len(rejection_examples["duplicate_pcm"]) < 20:
                    rejection_examples["duplicate_pcm"].append(str(path))
                continue
            new_bytes.add(byte_hash)
            new_pcm.add(waveform_hash)
            candidates.append((str(path), label))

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
        np.full(len(extracted), "ccbysa4_aux", dtype=object),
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
    added_files = Counter()
    for _, label, _ in extracted:
        added_files[label] += 0
    for path, label in candidates:
        added_files[label] += 1
    audit = {
        "schema": "cry-agent-real-pain-source-audit-v1",
        "playback": "none",
        "source": {
            "dataset": "mennaahmed23/baby-cry-sense-dataset",
            "license": "CC-BY-SA-4.0",
            "stated_labels": "uploader-provided infant-cry reason labels",
            "clinical_label_confirmation": False,
        },
        "base_cache": BASE_CACHE,
        "output_cache": OUTPUT_CACHE,
        "base_segments": int(len(base["X"])),
        "base_recordings": len(base_files),
        "missing_base_recordings": missing_base_files,
        "source_wav_files": sum(
            len(list(path.iterdir()))
            for path in source_root.iterdir()
            if path.is_dir()
        ),
        "added_recordings": int(len(candidates)),
        "added_files_by_class": dict(sorted(added_files.items())),
        "added_segments_by_class": dict(sorted(added_segments.items())),
        "rejected": dict(sorted(rejected.items())),
        "rejection_examples": rejection_examples,
        "class_mapping": CLASS_MAP,
        "limitations": [
            "The pain label comes from the dataset uploader and is not clinical confirmation.",
            "Exact byte and decoded-PCM duplicates are removed against all current recordings.",
            "Files named generated*, Copy, and 3GP duplicates are excluded.",
            "The package also redistributes all 457 existing Donate-a-Cry files; those are not counted as new.",
        ],
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(AUDIT_JSON), exist_ok=True)
    with open(AUDIT_JSON, "w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    lines = [
        "# Real-pain source audit",
        "",
        "No audio was played. The candidate source is",
        "`mennaahmed23/baby-cry-sense-dataset` (CC BY-SA 4.0).",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| Base recordings | {len(base_files):,} |",
        f"| New deduplicated recordings | {len(candidates):,} |",
    ]
    for label in sorted(added_files):
        lines.append(
            f"| New {label} recordings | {added_files[label]:,} |"
        )
    lines.extend([
        "",
        "Duplicate controls:",
        "",
    ])
    for reason, count in sorted(rejected.items()):
        lines.append(f"- `{reason}`: {count:,}")
    lines.extend([
        "",
        "The source states that these are categorized real infant recordings",
        "and provides CC BY-SA 4.0 metadata. Its `belly pain` label is not a",
        "clinical pain confirmation. The package also contains the complete",
        "Donate-a-Cry corpus; all exact byte and decoded-PCM duplicates are",
        "removed before feature extraction. This data may be used in an",
        "auxiliary experiment, but must not be described as clinically",
        "verified pain or used as proof of diagnosis.",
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
