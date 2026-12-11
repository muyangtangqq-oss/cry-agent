"""Audit the public Warlaumont home-vocalization slice without playback.

The Figshare package contains ten five-minute LENA audio sections, ELAN
annotation files, and tabular annotation exports for four anonymized
children. The labels cover infant vocalization types and adult utterance
direction, not cry causes or clinical pain. This script verifies the
archive, inventories annotations, checks top-level and model-feature
overlap, and writes a reproducible source-audit report.

No output audio device is opened anywhere in this script.
"""

import argparse
import csv
import json
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

from audit_fauchon_pain_cues import file_sha256, pcm_sha256
from audit_notunkuribd import load_training_hashes
from train_combined_v2 import SR, extract_features, segs


DEFAULT_ARCHIVE = Path(os.path.expanduser(
    "~/cry-agent-data/figshare_warlaumont/6108392.zip"
))
DEFAULT_AUDIO_ROOT = Path(os.path.expanduser(
    "~/cry-agent-data/figshare_warlaumont/extracted"
))
OUTPUT_JSON = Path("reports/warlaumont_vocalizations_source_audit.json")
OUTPUT_MD = Path("reports/warlaumont_vocalizations_source_audit.md")

EXPECTED_SIZE = 265_117_512
EXPECTED_SHA256 = (
    "be7e92bc9684cd3c280a75c4ed2f2468ded3ab0e934c12822d5987d152be4f21"
)
FILE_RE = re.compile(r"^(WW[0-9]+)_segment([0-9]+)$")
THRESHOLDS = (0.999, 0.995, 0.99, 0.98, 0.95)

INFANT_CODES = {
    "C": "canonical",
    "X": "non-canonical non-reflexive",
    "R": "reflexive",
    "V": "vegetative",
}
ADULT_CODES = {
    "T": "infant-directed",
    "N": "other-directed",
    "U": "unknown direction",
}


def parse_path(path):
    match = FILE_RE.match(path.stem)
    if not match:
        raise ValueError(f"unexpected filename: {path.name}")
    return {
        "path": str(path),
        "file": path.name,
        "subject": match.group(1),
        "segment": int(match.group(2)),
    }


def parse_annotations(path):
    root = ET.parse(path).getroot()
    time_slots = {
        node.attrib["TIME_SLOT_ID"]: int(node.attrib["TIME_VALUE"])
        for node in root.findall("./TIME_ORDER/TIME_SLOT")
    }
    events = []
    for tier in root.findall("./TIER"):
        tier_name = tier.attrib.get("TIER_ID", "").strip()
        if tier_name.startswith("Infant"):
            category = "infant"
        elif tier_name.startswith("Adult"):
            category = "adult"
        else:
            category = "other"
        for annotation in tier.findall(
            "./ANNOTATION/ALIGNABLE_ANNOTATION"
        ):
            begin_ms = time_slots[annotation.attrib["TIME_SLOT_REF1"]]
            end_ms = time_slots[annotation.attrib["TIME_SLOT_REF2"]]
            code = (
                annotation.findtext("ANNOTATION_VALUE") or ""
            ).strip()
            events.append({
                "tier": tier_name,
                "category": category,
                "begin_ms": begin_ms,
                "end_ms": end_ms,
                "duration_ms": end_ms - begin_ms,
                "code": code,
            })
    return events


def parse_text_export(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def file_inventory(path):
    row = parse_path(path)
    raw_events = parse_annotations(path.with_suffix(".eaf"))
    events = [event for event in raw_events if event["code"]]
    invalid_durations = [
        event for event in events if event["duration_ms"] <= 0
    ]
    valid_events = [
        event for event in events if event["duration_ms"] > 0
    ]
    text_rows = parse_text_export(path.with_suffix(".txt"))
    infant = [event for event in events if event["category"] == "infant"]
    adult = [event for event in events if event["category"] == "adult"]
    return {
        **row,
        "duration_seconds": None,
        "annotations": events,
        "annotation_counts": {
            "infant": len(infant),
            "adult": len(adult),
            "blank": len(raw_events) - len(events),
            "invalid_duration": len(invalid_durations),
            "text_export_rows": len(text_rows),
        },
        "infant_code_counts": dict(sorted(Counter(
            event["code"] for event in infant
        ).items())),
        "adult_code_counts": dict(sorted(Counter(
            event["code"] for event in adult
        ).items())),
        "infant_duration_seconds_by_code": {
            code: round(sum(
                event["duration_ms"]
                for event in valid_events
                if event["category"] == "infant"
                and event["code"] == code
            ) / 1000, 3)
            for code in INFANT_CODES
        },
        "adult_duration_seconds_by_code": {
            code: round(sum(
                event["duration_ms"]
                for event in valid_events
                if event["category"] == "adult"
                and event["code"] == code
            ) / 1000, 3)
            for code in ADULT_CODES
        },
        "unknown_infant_codes": sorted({
            event["code"]
            for event in infant
            if event["code"] not in INFANT_CODES
        }),
        "unknown_adult_codes": sorted({
            event["code"]
            for event in adult
            if event["code"] not in ADULT_CODES
        }),
        "invalid_duration_examples": [
            {
                "tier": event["tier"],
                "code": event["code"],
                "begin_ms": event["begin_ms"],
                "end_ms": event["end_ms"],
            }
            for event in invalid_durations[:10]
        ],
    }


def hash_file(row):
    path = Path(row["path"])
    try:
        return {
            "file": row["file"],
            "subject": row["subject"],
            "segment": row["segment"],
            "sha256": file_sha256(path),
            "pcm_sha256": pcm_sha256(path),
        }
    except Exception as error:
        return {
            "file": row["file"],
            "subject": row["subject"],
            "segment": row["segment"],
            "error": repr(error),
        }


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
            "file": row["file"],
            "subject": row["subject"],
            "segment": row["segment"],
            "duration_seconds": round(len(audio) / sample_rate, 6),
            "segments": extracted,
        }
    except Exception as error:
        return {
            "file": row["file"],
            "error": repr(error),
            "segments": [],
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
            "left": left["file"],
            "left_subject": left["subject"],
            "left_segment": left["segment_index"],
            "right": right["file"],
            "right_subject": right["subject"],
            "right_segment": right["segment_index"],
            "different_subject": left["subject"] != right["subject"],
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
        print(
            f"  training similarity: "
            f"{stop}/{len(candidate_vectors)}",
            flush=True,
        )

    top = []
    for index in np.argsort(-maxima)[:10]:
        neighbor = int(neighbors[index])
        top.append({
            "candidate": candidate_rows[index]["file"],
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
    overlap = report["training_overlap"]
    near = report["near_duplicates"]
    lines = [
        "# Warlaumont home vocalization source audit",
        "",
        "No audio was played. WAV files were decoded only for hashes and",
        "acoustic fingerprints.",
        "",
        "- Dataset: https://doi.org/10.6084/m9.figshare.6108392",
        "- License: CC BY 4.0",
        "- Labels: infant vocalization type and adult utterance direction",
        "",
        "## Inventory",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| Five-minute WAV sections | {inventory['wav_files']:,} |",
        f"| Anonymized subjects | {inventory['subjects']:,} |",
        f"| ELAN annotations | {inventory['eaf_files']:,} |",
        f"| Tabular annotation exports | {inventory['text_exports']:,} |",
        f"| Infant vocalization events | "
        f"{inventory['annotation_counts']['infant']:,} |",
        f"| Adult utterance events | "
        f"{inventory['annotation_counts']['adult']:,} |",
        f"| Blank ELAN annotations ignored | "
        f"{inventory['annotation_counts']['blank']:,} |",
        f"| Invalid event ranges excluded from durations | "
        f"{inventory['annotation_counts']['invalid_duration']:,} |",
        f"| Audio duration (hours) | "
        f"{inventory['audio_hours']:.3f} |",
        "",
        "Archive size matches the Figshare metadata, all ZIP CRCs pass, and",
        f"the downloaded SHA-256 is `{report['archive']['sha256']}`.",
        "",
        "### Infant vocalization labels",
        "",
        "| Code | Meaning | Events | Valid labeled seconds |",
        "|---|---|---:|---:|",
    ]
    for code, meaning in INFANT_CODES.items():
        lines.append(
            f"| {code} | {meaning} | "
            f"{inventory['infant_codes'].get(code, 0):,} | "
            f"{inventory['infant_seconds'].get(code, 0):,.3f} |"
        )
    lines.extend([
        "",
        "### Adult utterance labels",
        "",
        "| Code | Meaning | Events | Valid labeled seconds |",
        "|---|---|---:|---:|",
    ])
    for code, meaning in ADULT_CODES.items():
        lines.append(
            f"| {code} | {meaning} | "
            f"{inventory['adult_codes'].get(code, 0):,} | "
            f"{inventory['adult_seconds'].get(code, 0):,.3f} |"
        )
    lines.extend([
        "",
        "## Duplicate and overlap audit",
        "",
        "| Check | Count |",
        "|---|---:|",
        f"| Exact training byte matches | {overlap['byte_matches']:,} |",
        f"| Exact training PCM matches | {overlap['pcm_matches']:,} |",
        f"| Filename matches to training | "
        f"{overlap['filename_matches']:,} |",
        "",
        "| Feature similarity | All candidate segments | "
        "Cross-subject nearest | Against training |",
        "|---:|---:|---:|---:|",
    ])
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
        "This public slice is accepted only as an independent, subject-grouped",
        "non-cause stress set. It provides event-level labels for canonical,",
        "non-canonical, reflexive, and vegetative infant vocalizations, but it",
        "does not identify why an infant is crying or whether a cry indicates",
        "clinical pain. `R` is a reflexive-vocalization class; it must not be",
        "treated as a validated cry or pain label.",
        "",
        f"{inventory['annotation_counts']['invalid_duration']} event ranges "
        "have malformed non-positive durations. Their label codes",
        "remain in the event inventory, but their invalid durations are excluded",
        "from the valid-seconds columns.",
        "",
        "Any experiment must split by `WW` subject and select detached",
        "five-minute sections before feature extraction. The source cannot",
        "measure cause-class accuracy or clinical-pain specificity.",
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
    parser.add_argument("--jobs", type=int, default=4)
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
    archive_sha256 = file_sha256(args.archive)
    if archive_size != EXPECTED_SIZE:
        raise ValueError(
            f"archive size {archive_size} != {EXPECTED_SIZE}"
        )
    if archive_sha256 != EXPECTED_SHA256:
        raise ValueError(
            f"archive sha256 {archive_sha256} != {EXPECTED_SHA256}"
        )
    with zipfile.ZipFile(args.archive) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"bad ZIP member CRC: {bad_member}")

    print("[1/4] Inventory and annotations", flush=True)
    paths = sorted(args.audio_root.glob("*.wav"))
    base_rows = [parse_path(path) for path in paths]
    file_rows = [file_inventory(path) for path in paths]
    annotation_counts = Counter()
    unknown_infant = set()
    unknown_adult = set()
    for row in file_rows:
        annotation_counts.update(row["annotation_counts"])
        unknown_infant.update(row["unknown_infant_codes"])
        unknown_adult.update(row["unknown_adult_codes"])
    if unknown_infant or unknown_adult:
        raise ValueError(
            f"unknown annotation codes: "
            f"infant={sorted(unknown_infant)} "
            f"adult={sorted(unknown_adult)}"
        )
    if any(row["duration_seconds"] is not None for row in file_rows):
        raise AssertionError("duration should be populated after decoding")

    print("[2/4] Decoding, hashing, and candidate features", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        hash_rows = list(pool.map(hash_file, base_rows, chunksize=1))
        feature_files = list(pool.map(
            feature_file,
            base_rows,
            chunksize=1,
        ))
    failures = [
        row for row in hash_rows + feature_files if row.get("error")
    ]
    if failures:
        raise RuntimeError(f"decode/hash/feature failures: {failures[:3]}")
    duration_by_file = {
        row["file"]: row["duration_seconds"] for row in feature_files
    }
    for row in file_rows:
        row["duration_seconds"] = duration_by_file[row["file"]]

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
        if row["file"] in training["basenames"]
    ]

    by_file = {row["file"]: row for row in file_rows}
    feature_rows = []
    features = []
    for file_row in feature_files:
        metadata = by_file[file_row["file"]]
        for segment_index, feature in file_row["segments"]:
            feature_rows.append({
                "file": metadata["file"],
                "subject": metadata["subject"],
                "segment": metadata["segment"],
                "segment_index": segment_index,
            })
            features.append(feature)
    features = np.asarray(features, dtype=np.float64)

    print("[3/4] Comparing internal and training fingerprints", flush=True)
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

    infant_codes = Counter()
    adult_codes = Counter()
    infant_seconds = Counter()
    adult_seconds = Counter()
    for row in file_rows:
        infant_codes.update(row["infant_code_counts"])
        adult_codes.update(row["adult_code_counts"])
        for code, seconds in row[
            "infant_duration_seconds_by_code"
        ].items():
            infant_seconds[code] += seconds
        for code, seconds in row[
            "adult_duration_seconds_by_code"
        ].items():
            adult_seconds[code] += seconds

    report = {
        "schema": "cry-agent-warlaumont-vocalization-audit-v1",
        "playback": "none",
        "scope": (
            "Archive CRC, file hashes, offline annotation parsing, waveform "
            "decoding, and model-feature comparison. No output audio was "
            "opened."
        ),
        "source": {
            "name": "Infant and adult vocalizations in home audio recordings",
            "doi": "https://doi.org/10.6084/m9.figshare.6108392",
            "url": (
                "https://figshare.com/articles/dataset/"
                "Infant_and_adult_vocalizations_in_home_audio_recordings/"
                "6108392"
            ),
            "license": "CC BY 4.0",
            "label_semantics": (
                "Infant vocalization type and adult utterance direction; no "
                "cry-cause, non-cry event, or clinical-pain label."
            ),
        },
        "archive": {
            "size": archive_size,
            "sha256": archive_sha256,
            "zip_crc": "pass",
        },
        "inventory": {
            "wav_files": len(file_rows),
            "subjects": len({row["subject"] for row in file_rows}),
            "eaf_files": len(list(args.audio_root.glob("*.eaf"))),
            "text_exports": len(list(args.audio_root.glob("*.txt"))),
            "audio_hours": round(
                sum(row["duration_seconds"] for row in file_rows) / 3600,
                6,
            ),
            "annotation_counts": {
                "infant": annotation_counts["infant"],
                "adult": annotation_counts["adult"],
                "blank": annotation_counts["blank"],
                "invalid_duration": annotation_counts["invalid_duration"],
                "text_export_rows": annotation_counts["text_export_rows"],
            },
            "infant_codes": dict(sorted(infant_codes.items())),
            "adult_codes": dict(sorted(adult_codes.items())),
            "infant_seconds": {
                code: round(infant_seconds[code], 3)
                for code in INFANT_CODES
            },
            "adult_seconds": {
                code: round(adult_seconds[code], 3)
                for code in ADULT_CODES
            },
            "files": file_rows,
        },
        "training_overlap": {
            "training_recordings": training["reference_recordings"],
            "byte_matches": len(byte_matches),
            "pcm_matches": len(pcm_matches),
            "filename_matches": len(filename_matches),
        },
        "near_duplicates": near,
        "decision": {
            "independent_subject_grouped_noncause_candidate": True,
            "cause_evaluation_candidate": False,
            "pain_evaluation_candidate": False,
            "training_candidate": False,
            "reason": (
                "The public slice labels infant vocalization classes and "
                "adult utterance direction, not the cause of a cry or "
                "clinical pain. It is useful for subject-held-out domain and "
                "false-trigger stress testing only."
            ),
        },
        "limitations": [
            "The public Figshare slice contains four children rather than the full Warlaumont corpus.",
            "Infant vocalization codes are not cry-cause or clinical-pain diagnoses.",
            "Reflexive vocalizations are not equivalent to all cries and do not establish a cry event boundary.",
            "The full LENA recordings referenced by the dataset remain in an authenticated HomeBank corpus.",
            "The tabular export and ELAN tiers are not always one-to-one; the audit uses the ELAN event inventory.",
            "Blank ELAN annotation values are counted and excluded from label statistics.",
            (
                f"{annotation_counts['invalid_duration']} annotations have "
                "malformed time ranges and are excluded from duration "
                "statistics."
            ),
        ],
        "elapsed_seconds": None,
    }
    report["elapsed_seconds"] = round(time.time() - started, 1)
    print("[4/4] Writing report", flush=True)
    write_report(report)
    print(
        f"files={len(file_rows)} subjects={report['inventory']['subjects']} "
        f"segments={len(feature_rows)} "
        f"byte_overlap={len(byte_matches)} "
        f"pcm_overlap={len(pcm_matches)} "
        f"training_max={float(training_scores.max()):.6f}",
        flush=True,
    )
    print(f"report={OUTPUT_MD}", flush=True)


if __name__ == "__main__":
    main()
