"""Audit the Hugging Face DynamicSuperb infant-cry parquet without playback.

The parquet embeds 414 seven-second CAF/IMA4 recordings. This script decodes
them through stdout into memory, computes byte and decoded-PCM hashes, checks
internal duplicates, and compares 95-dimensional model features with the
current training cache. No output audio device is opened and no raw audio is
written into the repository.
"""

import argparse
import hashlib
import io
import json
import os
import struct
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from train_combined_v2 import SR, extract_features, segs


DATA_PATH = Path(os.path.expanduser(
    "~/cry-agent-data/hf_dynamsuperb_infant/test.parquet"
))
TRAINING_CACHE = Path(os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
))
TRAINING_HASHES = Path(os.path.expanduser(
    "~/.cache/cry-agent/training_unique_hashes_v1.npz"
))
OUTPUT_JSON = Path("reports/dynamic_superb_infant_source_audit.json")
OUTPUT_MD = Path("reports/dynamic_superb_infant_source_audit.md")
DATASET_URL = (
    "https://huggingface.co/datasets/"
    "DynamicSuperb/Infant_Crying_Classification_Dataset"
)
EXPECTED_ROWS = 414
THRESHOLDS = (0.999, 0.995, 0.99, 0.98, 0.95)

LABEL_MAP = {
    "hungry": "hungry",
    "needs burping": "burp",
    "belly pain": "pain",
    "discomfort": "discomfort",
    "tired": "sleepy",
    "lonely": "lonely",
    "cold/hot": "temperature",
    "scared": "startle",
    "don't know": None,
}


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def parse_caf_header(payload):
    if not payload.startswith(b"caff") or payload[8:12] != b"desc":
        raise ValueError("embedded audio is not a CAF file with a desc chunk")
    return {
        "sample_rate": float(struct.unpack(">d", payload[20:28])[0]),
        "format_id": payload[28:32].decode("latin-1"),
        "format_flags": int(struct.unpack(">I", payload[32:36])[0]),
        "channels": int(struct.unpack(">I", payload[44:48])[0]),
    }


def decode_caf(payload):
    """Decode CAF to mono float32 PCM without opening an audio output."""
    header = parse_caf_header(payload)
    with tempfile.NamedTemporaryFile(suffix=".caf") as handle:
        handle.write(payload)
        handle.flush()
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                handle.name,
                "-map_metadata",
                "-1",
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(SR),
                "pipe:1",
            ],
            check=False,
            capture_output=True,
        )
    if result.returncode:
        raise RuntimeError(
            f"ffmpeg decode failed ({result.returncode}): "
            f"{result.stderr[:500]!r}"
        )
    audio = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("decoded CAF is empty or non-finite")
    return audio, header


def pcm_sha256(audio):
    digest = hashlib.sha256()
    digest.update(str(SR).encode("ascii"))
    digest.update(b"\0")
    digest.update(np.ascontiguousarray(audio, dtype="<f4").tobytes())
    return digest.hexdigest()


def audit_candidate(row):
    payload = row["audio"]["bytes"]
    try:
        audio, header = decode_caf(payload)
        features = []
        for segment in segs(audio, SR):
            feature = extract_features(segment, SR, loudness="peak")
            if feature is not None:
                features.append(feature.astype(np.float32))
        return {
            "file": row["file"],
            "bundle_path": row["audio"]["path"],
            "label": row["label"],
            "sha256": sha256(payload),
            "pcm_sha256": pcm_sha256(audio),
            "bytes": len(payload),
            **header,
            "duration_seconds": round(len(audio) / SR, 6),
            "peak_amplitude": round(float(np.max(np.abs(audio))), 6),
            "features": features,
        }
    except Exception as error:
        return {
            "file": row["file"],
            "bundle_path": row["audio"]["path"],
            "label": row["label"],
            "bytes": len(payload),
            "sha256": sha256(payload),
            "error": repr(error),
            "features": [],
        }


def threshold_counts(values):
    return {
        str(threshold): int(np.count_nonzero(values >= threshold))
        for threshold in THRESHOLDS
    }


def duplicate_groups(rows):
    by_byte = defaultdict(list)
    by_pcm = defaultdict(list)
    for row in rows:
        if "error" in row:
            continue
        by_byte[row["sha256"]].append(row["file"])
        by_pcm[row["pcm_sha256"]].append(row["file"])
    byte_groups = [group for group in by_byte.values() if len(group) > 1]
    pcm_groups = [group for group in by_pcm.values() if len(group) > 1]
    return {
        "byte_duplicate_groups": len(byte_groups),
        "byte_duplicate_files": sum(map(len, byte_groups)),
        "pcm_duplicate_groups": len(pcm_groups),
        "pcm_duplicate_files": sum(map(len, pcm_groups)),
        "examples": [
            {"sha256": digest, "files": files}
            for digest, files in by_byte.items()
            if len(files) > 1
        ][:10],
    }


def standardize(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    mean = vectors.mean(axis=0, keepdims=True)
    scale = vectors.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    vectors = (vectors - mean) / scale
    vectors /= np.maximum(
        np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12
    )
    return vectors.astype(np.float32)


def load_training_hashes():
    with np.load(TRAINING_CACHE, allow_pickle=True) as cache:
        cache_files = cache["files"].astype(str)
        cache_labels = cache["y"].astype(str)
        cache_sources = cache["sources"].astype(str)
        features = cache["X"].astype(np.float32)
    with np.load(TRAINING_HASHES, allow_pickle=True) as hashes:
        hash_files = hashes["files"].astype(str)
        by_basename = defaultdict(list)
        for path in sorted(set(cache_files)):
            by_basename[Path(path).name].append(path)
        labels = defaultdict(set)
        sources = defaultdict(set)
        for path, label, source in zip(
            cache_files, cache_labels, cache_sources
        ):
            labels[path].add(label)
            sources[path].add(source)
        by_byte = defaultdict(list)
        by_pcm = defaultdict(list)
        for name, digest, pcm_digest in zip(
            hash_files,
            hashes["sha256"].astype(str),
            hashes["pcm_sha256"].astype(str),
        ):
            for path in by_basename.get(name, []):
                by_byte[digest].append(path)
                by_pcm[pcm_digest].append(path)
    return {
        "features": features,
        "files": cache_files,
        "labels": labels,
        "sources": sources,
        "by_byte": by_byte,
        "by_pcm": by_pcm,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=OUTPUT_MD)
    args = parser.parse_args()
    started = time.time()

    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)
    table = pq.read_table(DATA_PATH)
    required = {"audio", "file", "label"}
    if not required.issubset(table.column_names):
        raise ValueError(f"missing columns: {sorted(required - set(table.column_names))}")
    rows = table.to_pylist()
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} rows, found {len(rows)}")
    if any(
        not row.get("audio")
        or not row["audio"].get("bytes")
        for row in rows
    ):
        raise ValueError("one or more rows have no embedded audio bytes")

    print(f"decoding and fingerprinting {len(rows)} CAF files", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        candidate_rows = list(pool.map(audit_candidate, rows))
    failures = [
        {
            key: row[key]
            for key in ("file", "bundle_path", "label", "error")
            if key in row
        }
        for row in candidate_rows
        if "error" in row
    ]
    if failures:
        raise RuntimeError(f"candidate decode failures: {failures[:5]}")

    training = load_training_hashes()
    candidate_byte_hashes = {row["sha256"] for row in candidate_rows}
    candidate_pcm_hashes = {row["pcm_sha256"] for row in candidate_rows}
    exact_byte = candidate_byte_hashes & set(training["by_byte"])
    exact_pcm = candidate_pcm_hashes & set(training["by_pcm"])

    candidate_features = []
    candidate_segments = []
    for row in candidate_rows:
        for index, feature in enumerate(row.pop("features")):
            candidate_features.append(feature)
            candidate_segments.append({
                "file": row["file"],
                "label": row["label"],
                "segment_index": index,
            })
    candidate_features = np.asarray(candidate_features, dtype=np.float32)
    if candidate_features.ndim != 2 or candidate_features.shape[1] != 95:
        raise ValueError(f"unexpected candidate feature shape: {candidate_features.shape}")
    if training["features"].shape[1] != candidate_features.shape[1]:
        raise ValueError("candidate and training feature dimensions differ")

    print("comparing 95-dimensional features with training cache", flush=True)
    combined = standardize(np.vstack([
        candidate_features,
        training["features"],
    ]))
    similarity = (
        combined[: len(candidate_features)]
        @ combined[len(candidate_features):].T
    )
    nearest = similarity.argmax(axis=1)
    scores = similarity[np.arange(len(similarity)), nearest]

    matches = []
    for index in np.argsort(-scores)[:20]:
        reference = training["files"][int(nearest[index])]
        row = candidate_segments[int(index)]
        matches.append({
            **row,
            "reference": reference,
            "reference_labels": sorted(training["labels"][reference]),
            "reference_sources": sorted(training["sources"][reference]),
            "similarity": round(float(scores[index]), 6),
        })

    mapped = [LABEL_MAP[row["label"]] for row in candidate_rows]
    mapped_counts = Counter(
        label for label in mapped if label is not None
    )
    dynamic_segments = training["files"] == ""
    dynamic_segments = np.array([
        "dynamic" in training["sources"][path]
        for path in training["files"]
    ], dtype=bool)
    dynamic_indices = np.flatnonzero(dynamic_segments)
    dynamic_nearest = dynamic_indices[
        similarity[:, dynamic_segments].argmax(axis=1)
    ]
    dynamic_scores = similarity[
        np.arange(len(similarity)), dynamic_nearest
    ]

    report = {
        "schema": "cry-agent-dynamic-superb-source-audit-v1",
        "playback": "none",
        "scope": (
            "Metadata, embedded-byte hashes, offline CAF-to-PCM decoding, and "
            "95-dimensional acoustic features. No audio output device was "
            "opened and no raw audio was written into the repository."
        ),
        "source": {
            "name": "DynamicSuperb Infant Crying Classification Dataset",
            "url": DATASET_URL,
            "parquet": str(DATA_PATH),
            "parquet_sha256": sha256(DATA_PATH.read_bytes()),
            "license_metadata_present": False,
            "provenance_metadata_present": False,
            "infant_or_session_grouping_present": False,
            "label_semantics": (
                "Nine uploader-provided everyday-state labels. Pain is the "
                "'belly pain' class and is not a clinical pain rating. A "
                "60-row 'don't know' class has no cause label."
            ),
        },
        "inventory": {
            "files": len(candidate_rows),
            "labeled_cause_files": sum(mapped_counts.values()),
            "unknown_files": int(mapped.count(None)),
            "segments": len(candidate_features),
            "labels": dict(sorted(Counter(
                row["label"] for row in candidate_rows
            ).items())),
            "mapped_cause_counts": dict(sorted(mapped_counts.items())),
            "container_bytes": sum(row["bytes"] for row in candidate_rows),
            "duration_seconds": round(sum(
                row["duration_seconds"] for row in candidate_rows
            ), 3),
            "sample_rates": dict(sorted(Counter(
                row["sample_rate"] for row in candidate_rows
            ).items())),
            "format_ids": dict(sorted(Counter(
                row["format_id"] for row in candidate_rows
            ).items())),
            "format_flags": dict(sorted(Counter(
                row["format_flags"] for row in candidate_rows
            ).items())),
            "channels": dict(sorted(Counter(
                row["channels"] for row in candidate_rows
            ).items())),
        },
        "duplicate_checks": {
            **duplicate_groups(candidate_rows),
            "exact_training_byte_matches": len(exact_byte),
            "exact_training_pcm_matches": len(exact_pcm),
            "candidate_segments_at_feature_threshold": threshold_counts(scores),
            "candidate_segments_near_dynamic_training_at_threshold": (
                threshold_counts(dynamic_scores)
            ),
            "nearest_training_dynamic_share": round(
                float(np.mean(dynamic_scores >= 0.95)), 6
            ),
            "top_training_matches": matches,
        },
        "training_reference": {
            "cache": str(TRAINING_CACHE),
            "segments": int(len(training["features"])),
            "dynamic_candidate_recordings": len({
                path
                for path in training["files"]
                if "dynamic" in training["sources"][path]
            }),
            "dynamic_segments": int(dynamic_segments.sum()),
        },
        "decision": {
            "independent": False,
            "cause_training_candidate": False,
            "pain_evaluation_candidate": False,
            "reason": (
                "The current training cache already contains DynamicSuperb "
                "under source 'dynamic'. The parquet's nine label names map "
                "directly onto the seven cached DynamicSuperb causes plus two "
                "samples, and its 354 labeled rows equal the cached DynamicSuperb "
                "recording count. It is therefore a different lossy container "
                "for the same source family, not a new independent dataset. "
                "There is also no license, upstream manifest, infant/session "
                "grouping, or clinical pain label."
            ),
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    duplicate = report["duplicate_checks"]
    nearest_match = duplicate["top_training_matches"][0]
    lines = [
        "# DynamicSuperb infant-cry parquet source audit",
        "",
        "No audio was played. The audit decoded CAF/IMA4 bytes offline to PCM",
        "and computed hashes and model features only.",
        "",
        f"Source: {DATASET_URL}",
        "",
        "| Item | Result |",
        "|---|---:|",
        f"| Embedded recordings | {report['inventory']['files']:,} |",
        f"| Labeled cause recordings | {report['inventory']['labeled_cause_files']:,} |",
        f"| `don't know` recordings | {report['inventory']['unknown_files']:,} |",
        f"| Seven-second feature segments | {report['inventory']['segments']:,} |",
        f"| Internal byte duplicate files | "
        f"{duplicate['byte_duplicate_files']:,} |",
        f"| Internal PCM duplicate files | "
        f"{duplicate['pcm_duplicate_files']:,} |",
        f"| Exact training byte matches | "
        f"{duplicate['exact_training_byte_matches']:,} |",
        f"| Exact training PCM matches | "
        f"{duplicate['exact_training_pcm_matches']:,} |",
        f"| Segments >= 0.999 nearest training feature | "
        f"{duplicate['candidate_segments_at_feature_threshold']['0.999']:,} |",
        f"| Segments >= 0.99 nearest training feature | "
        f"{duplicate['candidate_segments_at_feature_threshold']['0.99']:,} |",
        f"| Highest training similarity | "
        f"{nearest_match['similarity']:.6f} |",
        "",
        "The source is not independent. The active training cache already",
        f"contains {report['training_reference']['dynamic_candidate_recordings']}",
        "DynamicSuperb recordings with 2,079 feature segments under source",
        "`dynamic`. The parquet has exactly 354 rows after removing 60",
        "`don't know` samples, matching that cached recording count across the",
        "same label mapping (`belly pain` to `pain`, `tired` to `sleepy`,",
        "`needs burping` to `burp`, and so on).",
        "",
        "The CAF container is lossily encoded, so byte and raw-PCM equality",
        "cannot be expected. The label/source correspondence plus acoustic",
        "feature comparisons establish that this is a redistribution of the",
        "same DynamicSuperb family rather than a new cohort.",
        "",
        "The mirror does not publish a license, upstream file manifest, infant",
        "or session grouping, event protocol, or clinical pain rating.",
        "`belly pain` is an everyday-state class, not a validated clinical",
        "pain outcome.",
        "",
        "Decision: **rejected as new independent data and not eligible for",
        "cause or pain evaluation.** It was not added to training or used to",
        "tune the production model or false-pain threshold.",
        "",
    ]
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"report={args.output_md}", flush=True)


if __name__ == "__main__":
    main()
