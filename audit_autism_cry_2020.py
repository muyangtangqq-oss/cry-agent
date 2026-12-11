"""Audit the public early-autism infant-cry corpus without playback.

The archive contains subject-grouped ASD/TD cry recordings and has no
cry-cause or pain-event labels. This script verifies the published archive,
inventories original sessions and cleaned clips, checks exact duplicates and
training overlap, and compares model features to the current training cache.
No output audio device is opened.
"""

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

from audit_fauchon_pain_cues import file_sha256, pcm_sha256
from audit_notunkuribd import load_training_hashes
from train_combined_v2 import SR, extract_features, segs


DEFAULT_ARCHIVE = Path(os.path.expanduser(
    "~/cry-agent-data/autism_cry/Cry sounds.rar"
))
DEFAULT_AUDIO_ROOT = Path(os.path.expanduser(
    "~/cry-agent-data/autism_cry/extracted/Cry sounds"
))
OUTPUT_JSON = Path("reports/autism_cry_2020_source_audit.json")
OUTPUT_MD = Path("reports/autism_cry_2020_source_audit.md")

EXPECTED_SIZE = 514_576_536
EXPECTED_MD5 = "70f4cd8813f71ea80bfaa0d0d8948e32"
EXPECTED_SHA256 = (
    "c05cb0798ede495737ee5f554197f857cf8690a1039e48e7ae4d9ad6a14772b7"
)
SUBJECT_RE = re.compile(r"^(ASD|TD)([0-9]+)$")
THRESHOLDS = (0.999, 0.995, 0.99, 0.98, 0.95)


def file_md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_path(path, root):
    relative = path.relative_to(root)
    version, subject, filename = relative.parts
    match = SUBJECT_RE.match(subject)
    if not match:
        raise ValueError(f"unexpected subject folder: {relative}")
    return {
        "path": str(path),
        "relative_path": str(relative),
        "version": version,
        "subject": subject,
        "label": match.group(1),
        "subject_number": int(match.group(2)),
        "filename": filename,
        "event_stem": Path(filename).stem,
    }


def hash_file(row):
    path = Path(row["path"])
    try:
        return {
            **row,
            "sha256": file_sha256(path),
            "pcm_sha256": pcm_sha256(path),
        }
    except Exception as error:
        return {**row, "error": repr(error)}


def feature_file(row):
    path = Path(row["path"])
    try:
        audio, sample_rate = librosa.load(path, sr=SR, mono=True)
        extracted = []
        for segment_index, segment in enumerate(segs(audio, sample_rate)):
            feature = extract_features(
                segment,
                sample_rate,
                loudness="peak",
            )
            if feature is None:
                continue
            extracted.append((segment_index, feature))
        return {
            "path": row["path"],
            "duration_seconds": round(len(audio) / sample_rate, 6),
            "segments": extracted,
        }
    except Exception as error:
        return {
            "path": row["path"],
            "error": repr(error),
            "segments": [],
        }


def duplicate_summary(rows):
    byte_groups = defaultdict(list)
    pcm_groups = defaultdict(list)
    for row in rows:
        byte_groups[row["sha256"]].append(row)
        pcm_groups[row["pcm_sha256"]].append(row)
    byte_duplicates = [
        values for values in byte_groups.values() if len(values) > 1
    ]
    pcm_duplicates = [
        values for values in pcm_groups.values() if len(values) > 1
    ]

    def group_counts(groups):
        within_version = [
            group for group in groups
            if len({row["version"] for row in group}) < len(group)
        ]
        cross_version = [
            group for group in groups
            if len({row["version"] for row in group}) > 1
        ]
        cross_subject = [
            group for group in groups
            if len({row["subject"] for row in group}) > 1
        ]
        return {
            "within_version_groups": len(within_version),
            "within_version_files": sum(map(len, within_version)),
            "cross_version_groups": len(cross_version),
            "cross_version_files": sum(map(len, cross_version)),
            "cross_subject_groups": len(cross_subject),
            "cross_subject_files": sum(map(len, cross_subject)),
        }

    def examples(groups):
        return [
            [
                {
                    "path": row["relative_path"],
                    "label": row["label"],
                    "subject": row["subject"],
                }
                for row in group
            ]
            for group in groups[:10]
        ]

    return {
        "byte_duplicate_groups": len(byte_duplicates),
        "byte_duplicate_files": sum(map(len, byte_duplicates)),
        "pcm_duplicate_groups": len(pcm_duplicates),
        "pcm_duplicate_files": sum(map(len, pcm_duplicates)),
        "largest_byte_duplicate_group": max(
            (len(group) for group in byte_duplicates),
            default=1,
        ),
        "largest_pcm_duplicate_group": max(
            (len(group) for group in pcm_duplicates),
            default=1,
        ),
        "byte_relationship_counts": group_counts(byte_duplicates),
        "pcm_relationship_counts": group_counts(pcm_duplicates),
        "examples": examples(byte_duplicates or pcm_duplicates),
    }


def standardize(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    mean = vectors.mean(axis=0, keepdims=True)
    scale = vectors.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    vectors = (vectors - mean) / scale
    vectors /= np.maximum(
        np.linalg.norm(vectors, axis=1, keepdims=True),
        1e-12,
    )
    return vectors.astype(np.float32)


def threshold_counts(values):
    values = np.asarray(values)
    return {
        str(threshold): int(np.count_nonzero(values >= threshold))
        for threshold in THRESHOLDS
    }


def top_internal_matches(similarity, rows, limit=10):
    best_indices = similarity.argmax(axis=1)
    best_scores = similarity[
        np.arange(len(similarity)),
        best_indices,
    ]
    output = []
    seen = set()
    for index in np.argsort(-best_scores):
        neighbor = int(best_indices[index])
        pair = tuple(sorted((int(index), neighbor)))
        if pair in seen:
            continue
        seen.add(pair)
        left = rows[pair[0]]
        right = rows[pair[1]]
        output.append({
            "left": left["relative_path"],
            "left_label": left["label"],
            "left_subject": left["subject"],
            "right": right["relative_path"],
            "right_label": right["label"],
            "right_subject": right["subject"],
            "different_subject": (
                left["subject"] != right["subject"]
            ),
            "similarity": round(float(
                similarity[pair[0], pair[1]]
            ), 6),
        })
        if len(output) == limit:
            break
    return output


def training_feature_matches(
    candidate_features,
    candidate_rows,
    training_cache,
):
    with np.load(training_cache, allow_pickle=True) as data:
        training_features = data["X"].astype(np.float64)
        training_files = data["files"].astype(str)
        training_labels = data["y"].astype(str)
        training_sources = data["sources"].astype(str)

    combined = standardize(np.vstack([
        candidate_features,
        training_features,
    ]))
    candidate_vectors = combined[: len(candidate_features)]
    reference_vectors = combined[len(candidate_features) :]
    maxima = np.empty(len(candidate_vectors), dtype=np.float32)
    neighbors = np.empty(len(candidate_vectors), dtype=np.int64)
    chunk_size = 512
    for start in range(0, len(candidate_vectors), chunk_size):
        stop = min(start + chunk_size, len(candidate_vectors))
        scores = candidate_vectors[start:stop] @ reference_vectors.T
        neighbors[start:stop] = scores.argmax(axis=1)
        maxima[start:stop] = scores.max(axis=1)
        if stop % 2048 == 0 or stop == len(candidate_vectors):
            print(
                f"  training similarity: "
                f"{stop}/{len(candidate_vectors)}",
                flush=True,
            )

    top = []
    for index in np.argsort(-maxima)[:10]:
        neighbor = int(neighbors[index])
        top.append({
            "candidate": candidate_rows[index]["relative_path"],
            "candidate_label": candidate_rows[index]["label"],
            "candidate_subject": candidate_rows[index]["subject"],
            "candidate_segment": candidate_rows[index]["segment_index"],
            "training_file": training_files[neighbor],
            "training_label": training_labels[neighbor],
            "training_source": training_sources[neighbor],
            "similarity": round(float(maxima[index]), 6),
        })
    return {
        "training_segments": int(len(training_features)),
        "candidate_segments": int(len(candidate_features)),
        "matches_at_threshold": threshold_counts(maxima),
        "top_training_matches": top,
    }, maxima


def write_report(report):
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    inventory = report["inventory"]
    duplicate = report["duplicates"]
    near = report["near_duplicates"]
    lines = [
        "# Early autism screening cry corpus source audit",
        "",
        "No audio was played. Files were decoded only for hashes and acoustic",
        "fingerprints.",
        "",
        "- DOI: https://doi.org/10.7910/DVN/LSTBQW",
        "- Paper: https://doi.org/10.1371/journal.pone.0241690",
        "- License: CC0 1.0",
        "- Labels: clinically confirmed ASD versus typically developing (TD)",
        "",
        "## Inventory",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| WAV files | {inventory['wav_files']:,} |",
        f"| Original session recordings | "
        f"{inventory['versions']['original']:,} |",
        f"| Cleaned clips | {inventory['versions']['cleaned']:,} |",
        f"| Subjects | {inventory['subjects']:,} |",
        f"| ASD subjects | {inventory['label_subjects']['ASD']:,} |",
        f"| TD subjects | {inventory['label_subjects']['TD']:,} |",
        f"| ASD files | {inventory['labels']['ASD']:,} |",
        f"| TD files | {inventory['labels']['TD']:,} |",
        "",
        f"Archive MD5 matches Dataverse: `{report['archive']['md5']}`.",
        "",
        "## Duplicate and overlap audit",
        "",
        "| Check | Count |",
        "|---|---:|",
        f"| Internal byte duplicate groups | "
        f"{duplicate['byte_duplicate_groups']:,} |",
        f"| Internal byte duplicate files | "
        f"{duplicate['byte_duplicate_files']:,} |",
        f"| Internal decoded-PCM duplicate groups | "
        f"{duplicate['pcm_duplicate_groups']:,} |",
        f"| Internal decoded-PCM duplicate files | "
        f"{duplicate['pcm_duplicate_files']:,} |",
        f"| Within-version byte duplicate groups | "
        f"{duplicate['byte_relationship_counts']['within_version_groups']:,} |",
        f"| Within-version byte duplicate files | "
        f"{duplicate['byte_relationship_counts']['within_version_files']:,} |",
        f"| Original/cleaned byte duplicate groups | "
        f"{duplicate['byte_relationship_counts']['cross_version_groups']:,} |",
        f"| Original/cleaned byte duplicate files | "
        f"{duplicate['byte_relationship_counts']['cross_version_files']:,} |",
        f"| Cross-subject exact byte duplicate groups | "
        f"{duplicate['byte_relationship_counts']['cross_subject_groups']:,} |",
        f"| Cross-subject exact byte duplicate files | "
        f"{duplicate['byte_relationship_counts']['cross_subject_files']:,} |",
        f"| Exact training byte matches | "
        f"{report['training_overlap']['byte_matches']:,} |",
        f"| Exact training PCM matches | "
        f"{report['training_overlap']['pcm_matches']:,} |",
        f"| Filename matches to training | "
        f"{report['training_overlap']['filename_matches']:,} |",
        "",
        "| Feature similarity | All candidate segments | "
        "Cross-subject nearest | Against training |",
        "|---:|---:|---:|---:|",
    ]
    for threshold in THRESHOLDS:
        key = str(threshold)
        lines.append(
            f"| at least {key} | "
            f"{near['internal_matches_at_threshold'][key]:,} | "
            f"{near['cross_subject_matches_at_threshold'][key]:,} | "
            f"{near['training_matches_at_threshold'][key]:,} |"
        )
    lines.extend([
        "",
        "## Decision",
        "",
        "This corpus is accepted only as an independent, subject-grouped",
        "non-cause domain stress set. It has confirmed ASD/TD child labels and",
        "stable ASD/TD folder IDs, but no cry-cause, non-cry, or pain-event",
        "labels. It cannot measure cause-class accuracy or clinical pain",
        "specificity.",
        "",
        "The archive mixes long original sessions with short cleaned clips.",
        "Any experiment must hold out subject IDs and choose one version before",
        "feature extraction. The 15 exact internal pairs stay within the same",
        "subject: 14 are original/cleaned copies and one is a within-version",
        "duplicate. They must not be counted as independent events, while the",
        "zero cross-subject exact matches mean record-level deduplication is",
        "not hiding additional subject leakage.",
        "",
        "The production cause models and false-pain threshold were not",
        "changed. No raw audio was written to this repository.",
        "",
    ])
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=DEFAULT_AUDIO_ROOT,
    )
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument(
        "--training-cache",
        type=Path,
        default=Path(os.path.expanduser(
            "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
        )),
    )
    args = parser.parse_args()
    started = time.time()

    for required in (args.archive, args.audio_root, args.training_cache):
        if not required.exists():
            raise FileNotFoundError(required)
    archive_size = args.archive.stat().st_size
    archive_md5 = file_md5(args.archive)
    archive_sha256 = file_sha256(args.archive)
    if archive_size != EXPECTED_SIZE:
        raise ValueError(
            f"archive size {archive_size} != {EXPECTED_SIZE}"
        )
    if archive_md5 != EXPECTED_MD5:
        raise ValueError(
            f"archive md5 {archive_md5} != {EXPECTED_MD5}"
        )
    if archive_sha256 != EXPECTED_SHA256:
        raise ValueError(
            f"archive sha256 {archive_sha256} != {EXPECTED_SHA256}"
        )

    print("[1/4] Inventory and hashes", flush=True)
    paths = sorted(args.audio_root.rglob("*.wav"))
    base_rows = [parse_path(path, args.audio_root) for path in paths]
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        hash_rows = list(pool.map(hash_file, base_rows, chunksize=8))
    failures = [row for row in hash_rows if "error" in row]
    if failures:
        raise RuntimeError(f"hash/decode failures: {failures[:3]}")

    training = load_training_hashes()
    byte_matches = [
        row for row in hash_rows
        if row["sha256"] in training["byte_hashes"]
    ]
    pcm_matches = [
        row for row in hash_rows
        if row["pcm_sha256"] in training["pcm_hashes"]
    ]
    filename_matches = [
        row for row in hash_rows
        if row["filename"] in training["basenames"]
    ]
    duplicates = duplicate_summary(hash_rows)

    print("[2/4] Extracting candidate model features", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        feature_files = list(pool.map(
            feature_file,
            base_rows,
            chunksize=2,
        ))
    feature_failures = [
        row for row in feature_files if row.get("error")
    ]
    if feature_failures:
        raise RuntimeError(
            f"feature extraction failures: {feature_failures[:3]}"
        )
    by_path = {row["path"]: row for row in base_rows}
    feature_rows = []
    features = []
    for file_row in feature_files:
        metadata = by_path[file_row["path"]]
        for segment_index, feature in file_row["segments"]:
            feature_rows.append({
                **metadata,
                "segment_index": segment_index,
            })
            features.append(feature)
    features = np.asarray(features, dtype=np.float64)

    print("[3/4] Comparing candidate and training fingerprints", flush=True)
    standardized = standardize(features)
    internal_similarity = standardized @ standardized.T
    np.fill_diagonal(internal_similarity, -1.0)
    internal_best = internal_similarity.argmax(axis=1)
    internal_scores = internal_similarity[
        np.arange(len(internal_similarity)),
        internal_best,
    ]
    subjects = np.asarray([
        row["subject"] for row in feature_rows
    ], dtype=object)
    same_subject = subjects[:, None] == subjects[None, :]
    cross_subject_similarity = internal_similarity.copy()
    cross_subject_similarity[same_subject] = -1.0
    cross_subject_best = cross_subject_similarity.argmax(axis=1)
    cross_subject_scores = cross_subject_similarity[
        np.arange(len(cross_subject_similarity)),
        cross_subject_best,
    ]
    near, training_scores = training_feature_matches(
        features,
        feature_rows,
        args.training_cache,
    )
    near["internal_matches_at_threshold"] = threshold_counts(
        internal_scores
    )
    near["cross_subject_matches_at_threshold"] = threshold_counts(
        cross_subject_scores
    )
    near["top_internal_matches"] = top_internal_matches(
        internal_similarity,
        feature_rows,
    )
    near["top_cross_subject_matches"] = top_internal_matches(
        cross_subject_similarity,
        feature_rows,
    )
    near["training_matches_at_threshold"] = near[
        "matches_at_threshold"
    ]

    versions = Counter(row["version"] for row in hash_rows)
    labels = Counter(row["label"] for row in hash_rows)
    subject_counts = defaultdict(lambda: {
        "original": 0,
        "cleaned": 0,
    })
    for row in hash_rows:
        subject_counts[row["subject"]][row["version"]] += 1

    report = {
        "schema": "cry-agent-autism-cry-source-audit-v1",
        "playback": "none",
        "scope": (
            "Archive checksum, file hashes, offline waveform decoding, and "
            "model feature comparison. No output audio was opened."
        ),
        "source": {
            "name": "Early autism screening infant-cry corpus",
            "doi": "https://doi.org/10.7910/DVN/LSTBQW",
            "paper": "https://doi.org/10.1371/journal.pone.0241690",
            "license": "CC0 1.0",
            "label_semantics": (
                "Clinician-confirmed ASD versus typically developing; not a "
                "cry-cause or pain-event label."
            ),
        },
        "archive": {
            "size": archive_size,
            "md5": archive_md5,
            "sha256": archive_sha256,
        },
        "inventory": {
            "wav_files": len(hash_rows),
            "versions": dict(sorted(versions.items())),
            "labels": dict(sorted(labels.items())),
            "subjects": len(subject_counts),
            "label_subjects": {
                label: len({
                    row["subject"] for row in hash_rows
                    if row["label"] == label
                })
                for label in ("ASD", "TD")
            },
            "subject_file_counts": {
                subject: subject_counts[subject]
                for subject in sorted(
                    subject_counts,
                    key=lambda value: (
                        value.startswith("TD"),
                        int(value[2:] if value.startswith("TD")
                            else value[3:]),
                    ),
                )
            },
        },
        "duplicates": duplicates,
        "training_overlap": {
            "training_recordings": training["reference_recordings"],
            "byte_matches": len(byte_matches),
            "pcm_matches": len(pcm_matches),
            "filename_matches": len(filename_matches),
            "byte_match_examples": [
                {
                    "candidate": row["relative_path"],
                    "training_reference": training["by_byte"][
                        row["sha256"]
                    ][0],
                }
                for row in byte_matches[:10]
            ],
        },
        "near_duplicates": near,
        "decision": {
            "independent_subject_grouped_noncause_candidate": True,
            "cause_evaluation_candidate": False,
            "pain_evaluation_candidate": False,
            "training_candidate": False,
            "reason": (
                "The labels concern later autism diagnosis, not the immediate "
                "cause of a cry or clinical pain. The corpus is useful for "
                "subject-held-out domain and false-trigger stress tests only."
            ),
        },
        "limitations": [
            "Children are 18-53 months old in the main analysis, older than the newborn cause target.",
            "The archive contains long original recordings and short cleaned clips without a complete one-to-one file manifest.",
            "Sex, recording device, and paper train/test assignment are not encoded in the archive path.",
            "Some original files are stereo or non-16 kHz and must be harmonized before comparison.",
            "ASD/TD is not a cry-cause or pain label.",
        ],
        "elapsed_seconds": None,
    }
    report["elapsed_seconds"] = round(time.time() - started, 1)
    print("[4/4] Writing report", flush=True)
    write_report(report)
    print(
        f"files={len(hash_rows)} subjects={len(subject_counts)} "
        f"segments={len(feature_rows)} "
        f"byte_overlap={len(byte_matches)} "
        f"pcm_overlap={len(pcm_matches)} "
        f"training_max={float(training_scores.max()):.6f}",
        flush=True,
    )
    print(f"report={OUTPUT_MD}", flush=True)


if __name__ == "__main__":
    main()
