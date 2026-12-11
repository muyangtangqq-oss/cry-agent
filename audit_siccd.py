"""Audit the SICCD three-class infant-cry archive without playback.

SICCD contains 2,248 four-second, normalized clips. Its metadata identifies
only class and split, with no infant, recording-session, upstream-source, or
source-hash fields. This script verifies the archive, checks internal and
cross-dataset overlap, and makes an explicit training/external-test decision.
"""

import argparse
import hashlib
import json
import os
import re
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import librosa
import numpy as np

from audit_fauchon_pain_cues import (
    audio_fingerprint,
    file_sha256,
    pcm_sha256,
)

SOURCE_ROOT = os.path.expanduser("~/cry-data/siccd")
LOCAL_AUDIO_ROOT = Path(os.path.expanduser("~/cry-data"))
BASE_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
)
OUTPUT_JSON = "reports/siccd_source_audit.json"
OUTPUT_MD = "reports/siccd_source_audit.md"
ARCHIVE_NAME = "Original_Split_80_10_10.rar"
EXPECTED_ARCHIVE_SIZE = 531_460_636
EXPECTED_ARCHIVE_MD5 = "4a3d5e682123f0cf32f3501959a45bf7"
AUDIO_SUFFIXES = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".m4a",
    ".3gp",
}
XML_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def file_md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def xlsx_rows(path):
    with zipfile.ZipFile(path) as archive:
        shared_root = ElementTree.fromstring(
            archive.read("xl/sharedStrings.xml")
        )
        shared = []
        for item in shared_root.findall(f"{XML_NS}si"):
            shared.append("".join(
                node.text or ""
                for node in item.iter(f"{XML_NS}t")
            ))
        sheet_root = ElementTree.fromstring(
            archive.read("xl/worksheets/sheet1.xml")
        )
    rows = []
    for row in sheet_root.iter(f"{XML_NS}row"):
        values = {}
        for cell in row.findall(f"{XML_NS}c"):
            reference = cell.attrib["r"]
            letters = re.match(r"[A-Z]+", reference).group(0)
            column = 0
            for letter in letters:
                column = column * 26 + ord(letter) - ord("A") + 1
            value_node = cell.find(f"{XML_NS}v")
            if value_node is None:
                inline = cell.find(f"{XML_NS}is")
                value = "".join(
                    node.text or ""
                    for node in inline.iter(f"{XML_NS}t")
                ) if inline is not None else ""
            else:
                value = value_node.text or ""
                if cell.attrib.get("t") == "s":
                    value = shared[int(value)]
            values[column] = value
        if values:
            rows.append([
                values.get(column, "")
                for column in range(1, max(values) + 1)
            ])
    headers = rows[0]
    return [
        {
            header: row[index] if index < len(row) else ""
            for index, header in enumerate(headers)
        }
        for row in rows[1:]
    ]


def file_and_pcm_hashes(path):
    try:
        return {
            "path": str(path),
            "sha256": file_sha256(path),
            "pcm_sha256": pcm_sha256(path),
        }
    except Exception as error:
        return {"path": str(path), "error": repr(error)}


def standardize_fingerprints(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    mean = vectors.mean(axis=0, keepdims=True)
    scale = vectors.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    vectors = (vectors - mean) / scale
    vectors /= np.maximum(
        np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12
    )
    return vectors.astype(np.float32)


def threshold_counts(values, thresholds=(0.999, 0.995, 0.99, 0.98, 0.95)):
    values = np.asarray(values)
    return {
        str(threshold): int(np.count_nonzero(values >= threshold))
        for threshold in thresholds
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--output-json", default=OUTPUT_JSON)
    parser.add_argument("--output-md", default=OUTPUT_MD)
    args = parser.parse_args()
    started = time.time()

    source_root = Path(SOURCE_ROOT).expanduser()
    archive_path = source_root / ARCHIVE_NAME
    metadata_path = source_root / "Metadata_Original.xlsx"
    package_root = (
        source_root / "extracted" / "Original_Split_80_10_10"
    )
    audio_root = package_root / "audio"
    for required in (
        archive_path,
        metadata_path,
        audio_root,
    ):
        if not required.exists():
            raise FileNotFoundError(required)

    archive_size = archive_path.stat().st_size
    archive_md5 = file_md5(archive_path)
    archive_sha256 = file_sha256(archive_path)
    if archive_size != EXPECTED_ARCHIVE_SIZE:
        raise ValueError(
            f"archive size {archive_size} != {EXPECTED_ARCHIVE_SIZE}"
        )
    if archive_md5 != EXPECTED_ARCHIVE_MD5:
        raise ValueError(
            f"archive md5 {archive_md5} != {EXPECTED_ARCHIVE_MD5}"
        )

    metadata = xlsx_rows(metadata_path)
    if len(metadata) != 2_248:
        raise ValueError(
            f"expected 2248 metadata rows, found {len(metadata)}"
        )
    file_names = [row["file_name"] for row in metadata]
    if len(file_names) != len(set(file_names)):
        raise ValueError("metadata contains duplicate file names")

    paths = [
        audio_root / row["split"] / row["class"] / row["file_name"]
        for row in metadata
    ]
    missing_paths = [
        str(path) for path in paths if not path.is_file()
    ]
    if missing_paths:
        raise ValueError(
            f"{len(missing_paths)} metadata files are missing; "
            f"examples={missing_paths[:5]}"
        )
    expected_file_names = set(file_names)
    unexpected_audio = sorted(
        str(path)
        for path in audio_root.rglob("*.wav")
        if path.name not in expected_file_names
    )

    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        hashes = list(pool.map(file_and_pcm_hashes, paths, chunksize=8))
    failed_hashes = [
        row for row in hashes if "error" in row
    ]
    if failed_hashes:
        raise ValueError(
            f"{len(failed_hashes)} SICCD files failed decoding; "
            f"examples={failed_hashes[:3]}"
        )

    byte_groups = defaultdict(list)
    pcm_groups = defaultdict(list)
    for row, hash_row in zip(metadata, hashes):
        byte_groups[hash_row["sha256"]].append(row)
        pcm_groups[hash_row["pcm_sha256"]].append(row)
    duplicate_byte_groups = [
        rows for rows in byte_groups.values() if len(rows) > 1
    ]
    duplicate_pcm_groups = [
        rows for rows in pcm_groups.values() if len(rows) > 1
    ]
    duplicate_byte_files = sum(len(rows) for rows in duplicate_byte_groups)
    duplicate_pcm_files = sum(len(rows) for rows in duplicate_pcm_groups)

    local_audio = [
        path
        for path in LOCAL_AUDIO_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    ]
    local_hashes = {
        file_sha256(path)
        for path in local_audio
        if not path.is_relative_to(source_root)
    }
    candidate_hashes = {row["sha256"] for row in hashes}
    exact_local_byte_matches = candidate_hashes & local_hashes

    cache = np.load(BASE_CACHE, allow_pickle=True)
    reference_paths = sorted(set(cache["files"].astype(str)))
    path_labels = defaultdict(set)
    path_sources = defaultdict(set)
    for path, label, source in zip(
        cache["files"].astype(str),
        cache["y"].astype(str),
        cache["sources"].astype(str),
    ):
        path_labels[path].add(label)
        path_sources[path].add(source)

    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        reference_hashes = list(
            pool.map(file_and_pcm_hashes, reference_paths, chunksize=8)
        )
    valid_reference_hashes = [
        row for row in reference_hashes if "error" not in row
    ]
    reference_byte_hashes = {
        row["sha256"] for row in valid_reference_hashes
    }
    reference_pcm_hashes = {
        row["pcm_sha256"] for row in valid_reference_hashes
    }
    exact_cache_byte_matches = candidate_hashes & reference_byte_hashes
    exact_cache_pcm_matches = {
        row["pcm_sha256"] for row in hashes
    } & reference_pcm_hashes

    all_fingerprint_paths = paths + reference_paths
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        fingerprints = list(pool.map(
            audio_fingerprint, all_fingerprint_paths, chunksize=8
        ))
    candidate_fingerprints = fingerprints[: len(paths)]
    reference_fingerprints = fingerprints[len(paths) :]
    valid_candidate_indices = [
        index
        for index, row in enumerate(candidate_fingerprints)
        if "fingerprint" in row
    ]
    valid_reference_indices = [
        index
        for index, row in enumerate(reference_fingerprints)
        if "fingerprint" in row
    ]
    candidate_vectors = np.stack([
        candidate_fingerprints[index]["fingerprint"]
        for index in valid_candidate_indices
    ])
    reference_vectors = np.stack([
        reference_fingerprints[index]["fingerprint"]
        for index in valid_reference_indices
    ])
    valid_candidate_metadata = [
        metadata[index] for index in valid_candidate_indices
    ]
    valid_candidate_paths = [
        paths[index] for index in valid_candidate_indices
    ]
    valid_reference_paths = [
        reference_paths[index] for index in valid_reference_indices
    ]

    combined = standardize_fingerprints(
        np.vstack([candidate_vectors, reference_vectors])
    )
    normalized_candidates = combined[: len(candidate_vectors)]
    normalized_references = combined[len(candidate_vectors) :]
    internal_similarity = (
        normalized_candidates @ normalized_candidates.T
    )
    np.fill_diagonal(internal_similarity, -1.0)
    internal_best = internal_similarity.argmax(axis=1)
    internal_scores = internal_similarity[
        np.arange(len(internal_similarity)), internal_best
    ]
    internal_same_class = sum(
        valid_candidate_metadata[index]["class"]
        == valid_candidate_metadata[neighbor]["class"]
        for index, neighbor in enumerate(internal_best)
    )
    internal_same_split = sum(
        valid_candidate_metadata[index]["split"]
        == valid_candidate_metadata[neighbor]["split"]
        for index, neighbor in enumerate(internal_best)
    )
    top_internal = []
    seen_pairs = set()
    for index in np.argsort(-internal_scores):
        neighbor = int(internal_best[index])
        pair = tuple(sorted((int(index), neighbor)))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        top_internal.append({
            "left": str(valid_candidate_paths[index]),
            "left_class": valid_candidate_metadata[index]["class"],
            "left_split": valid_candidate_metadata[index]["split"],
            "right": str(valid_candidate_paths[neighbor]),
            "right_class": valid_candidate_metadata[neighbor]["class"],
            "right_split": valid_candidate_metadata[neighbor]["split"],
            "similarity": round(float(internal_scores[index]), 6),
        })
        if len(top_internal) == 10:
            break

    cross_similarity = (
        normalized_candidates @ normalized_references.T
    )
    cross_best = cross_similarity.argmax(axis=1)
    cross_scores = cross_similarity[
        np.arange(len(cross_similarity)), cross_best
    ]
    top_cross_indices = np.argsort(-cross_scores)[:10]
    top_cross = []
    for index in top_cross_indices:
        reference = valid_reference_paths[int(cross_best[index])]
        top_cross.append({
            "candidate": str(valid_candidate_paths[index]),
            "candidate_class": valid_candidate_metadata[index]["class"],
            "candidate_split": valid_candidate_metadata[index]["split"],
            "reference": reference,
            "reference_labels": sorted(path_labels.get(reference, [])),
            "reference_sources": sorted(path_sources.get(reference, [])),
            "similarity": round(float(cross_scores[index]), 6),
        })

    metadata_fields = sorted(metadata[0])
    grouping_fields = {
        "infant_id",
        "baby_id",
        "recording_id",
        "session_id",
        "source_id",
        "source_hash",
        "upstream_file",
    }
    native_rates = Counter(
        row["native_sample_rate"] for row in metadata
    )
    report = {
        "schema": "cry-agent-siccd-source-audit-v1",
        "playback": "none",
        "source": {
            "dataset": "SICCD Original split 80/10/10",
            "doi": "10.5281/zenodo.24964265",
            "license": "CC-BY-4.0",
            "archive_size": archive_size,
            "archive_md5": archive_md5,
            "archive_sha256": archive_sha256,
            "metadata_sha256": file_sha256(metadata_path),
            "label_semantics": (
                "Uploader-provided Need Attention, Physical Pains, and "
                "Scared classes; no clinical pain confirmation."
            ),
        },
        "layout": {
            "recordings": len(metadata),
            "wav_files": len(list(audio_root.rglob("*.wav"))),
            "spectrogram_files": len(
                list(package_root.rglob("*.npy"))
            ),
            "missing_metadata_files": len(missing_paths),
            "unexpected_wav_files": len(unexpected_audio),
            "classes": dict(Counter(row["class"] for row in metadata)),
            "splits": dict(Counter(row["split"] for row in metadata)),
            "split_class_counts": {
                f"{split}/{label}": count
                for (split, label), count in sorted(Counter(
                    (row["split"], row["class"]) for row in metadata
                ).items())
            },
            "native_sample_rates": dict(sorted(native_rates.items())),
            "output_sample_rate": sorted({
                row["sample_rate"] for row in metadata
            }),
            "output_duration_seconds": sorted({
                row["duration_sec"] for row in metadata
            }),
            "metadata_fields": metadata_fields,
        },
        "grouping": {
            "available_fields": sorted(
                grouping_fields & set(metadata_fields)
            ),
            "missing_fields": sorted(
                grouping_fields - set(metadata_fields)
            ),
            "grouped_validation_possible": bool(
                grouping_fields & set(metadata_fields)
            ),
            "warning": (
                "The supplied train/validation/test split has no infant, "
                "session, upstream-source, or source-hash key."
            ),
        },
        "duplicate_checks": {
            "internal_byte_duplicate_groups": len(duplicate_byte_groups),
            "internal_byte_duplicate_files": duplicate_byte_files,
            "internal_pcm_duplicate_groups": len(duplicate_pcm_groups),
            "internal_pcm_duplicate_files": duplicate_pcm_files,
            "exact_local_byte_matches_outside_source": len(
                exact_local_byte_matches
            ),
            "exact_training_cache_byte_matches": len(
                exact_cache_byte_matches
            ),
            "exact_training_cache_pcm_matches": len(
                exact_cache_pcm_matches
            ),
            "reference_recordings": len(reference_paths),
            "valid_candidate_fingerprints": len(valid_candidate_indices),
            "valid_reference_fingerprints": len(valid_reference_indices),
            "internal_nearest_same_class": int(internal_same_class),
            "internal_nearest_same_split": int(internal_same_split),
            "internal_matches_at_threshold": threshold_counts(
                internal_scores
            ),
            "training_cache_matches_at_threshold": threshold_counts(
                cross_scores
            ),
            "top_internal_matches": top_internal,
            "top_training_cache_matches": top_cross,
        },
        "decision": {
            "external_test_candidate": True,
            "training_candidate": False,
            "reason": (
                "The archive lacks recording groups and source hashes. "
                "It can be deduplicated for an external pain-specificity "
                "test, but cannot safely supply grouped training folds or "
                "be treated as newly independent acoustic data."
            ),
        },
        "limitations": [
            "The metadata has no infant or recording-session identifier.",
            "The metadata has no upstream file name, corpus, or content hash.",
            "The archive states that it combines public cry sources and renamed the clips.",
            "The supplied validation and test splits may leak source recordings across splits.",
            "Physical Pains is an uploader class, not clinical pain confirmation.",
            "All clips were bandpass filtered, edge-trimmed, peak normalized, and cropped to four seconds.",
        ],
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        "# SICCD source audit",
        "",
        "No audio was played. This audit reads waveform samples and computes",
        "metadata, hashes, and acoustic fingerprints only.",
        "",
        "Source DOI: https://doi.org/10.5281/zenodo.24964265  ",
        "License: CC BY 4.0",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| Recordings | {len(metadata):,} |",
        f"| Need Attention | "
        f"{report['layout']['classes']['Need_Attention']:,} |",
        f"| Physical Pains | "
        f"{report['layout']['classes']['Physical_Pains']:,} |",
        f"| Scared | {report['layout']['classes']['Scared']:,} |",
        f"| Train | {report['layout']['splits']['train']:,} |",
        f"| Validation | {report['layout']['splits']['val']:,} |",
        f"| Test | {report['layout']['splits']['test']:,} |",
        f"| Exact internal byte duplicates | {duplicate_byte_files:,} |",
        f"| Exact internal PCM duplicates | {duplicate_pcm_files:,} |",
        f"| Exact training-cache byte matches | "
        f"{len(exact_cache_byte_matches):,} |",
        f"| Exact training-cache PCM matches | "
        f"{len(exact_cache_pcm_matches):,} |",
        "",
        "The metadata provides class, split, sample-rate, duration, SNR, and",
        "preprocessing fields. It does **not** provide infant ID, recording or",
        "session ID, upstream corpus, original filename, or content hash.",
        "",
        "## Duplicate controls",
        "",
        f"The candidate was compared with "
        f"{len(reference_paths):,} recordings in the current training cache.",
        "",
        "| Fingerprint similarity | Within SICCD | Against training cache |",
        "|---:|---:|---:|",
    ]
    for threshold in ("0.999", "0.995", "0.99", "0.98", "0.95"):
        lines.append(
            f"| at least {threshold} | "
            f"{report['duplicate_checks']['internal_matches_at_threshold'][threshold]:,} | "
            f"{report['duplicate_checks']['training_cache_matches_at_threshold'][threshold]:,} |"
        )
    lines.extend([
        "",
        "## Decision",
        "",
        "SICCD remains an external test candidate only. The supplied split",
        "cannot prove recording-level separation, and the package does not",
        "identify upstream recordings. It therefore cannot be used as grouped",
        "training data or as evidence that the pain source is independent.",
        "",
        "`Physical_Pains` is an uploader-provided class. It is not clinical",
        "pain confirmation, and the production false-pain gate remains",
        "unchanged.",
        "",
    ])
    os.makedirs(os.path.dirname(args.output_md), exist_ok=True)
    with open(args.output_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    print(
        f"recordings={len(metadata)} classes="
        f"{dict(Counter(row['class'] for row in metadata))} "
        f"internal_pcm_dup={duplicate_pcm_files} "
        f"exact_cache_byte={len(exact_cache_byte_matches)} "
        f"exact_cache_pcm={len(exact_cache_pcm_matches)}"
    )
    print(
        "within_max="
        f"{float(internal_scores.max()):.6f} "
        "training_max="
        f"{float(cross_scores.max()):.6f}"
    )
    print(f"report={args.output_md}")


if __name__ == "__main__":
    main()
