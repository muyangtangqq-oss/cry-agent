"""Audit three public cry-cause candidates without playing any audio.

The candidates are:

* Baidu AI Studio dataset 84370 (Baby_Crying)
* DeepInfant's public repository data
* CryClass's public repository data

The audit checks archive integrity, label and grouping metadata, internal
duplication, exact overlap with the current training cache, and acoustic
fingerprint similarity. It reads waveform samples but never opens an output
audio device.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from audit_fauchon_pain_cues import (
    audio_fingerprint,
    file_sha256,
    pcm_sha256,
)

DATA_ROOT = Path(os.path.expanduser("~/cry-data"))
BASE_CACHE = Path(os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
))
OUTPUT_JSON = "reports/public_cry_candidates_audit.json"
OUTPUT_MD = "reports/public_cry_candidates_audit.md"

BAIDU_ARCHIVE = DATA_ROOT / "baidu_candidate" / "Baby Cry Classification.zip"
BAIDU_EXTRACTED = DATA_ROOT / "baidu_candidate" / "extracted"
DEEPINFANT_ROOT = DATA_ROOT / "deepinfant_candidate"
CRYCLASS_ROOT = DATA_ROOT / "cryclass_candidate"

DEEPINFANT_NAME = re.compile(
    r"^(?P<app_uuid>[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})-"
    r"(?P<timestamp>\d+)-(?P<app_version>[^-]+)-"
    r"(?P<gender>[mf])-(?P<age>\d{2})-(?P<reason>[a-z]+)\."
    r"(?:wav|3gp|m4a|caf)$"
)


def file_and_pcm_hashes(path):
    path = Path(path)
    try:
        return {
            "path": str(path),
            "sha256": file_sha256(path),
            "pcm_sha256": pcm_sha256(path),
        }
    except Exception as error:
        return {"path": str(path), "error": repr(error)}


def file_md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head(root):
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def threshold_counts(values, thresholds=(0.999, 0.995, 0.99, 0.98, 0.95)):
    return {
        str(threshold): int(np.count_nonzero(values >= threshold))
        for threshold in thresholds
    }


def parse_deepinfant_metadata(path):
    match = DEEPINFANT_NAME.match(path.name)
    if not match:
        return {}
    return {
        "app_instance_uuid": match["app_uuid"].lower(),
        "timestamp": match["timestamp"],
        "app_version": match["app_version"],
        "gender": match["gender"],
        "age_code": match["age"],
        "reason_code": match["reason"],
    }


def candidate_specs():
    baidu_paths = sorted(BAIDU_EXTRACTED.rglob("*.wav"))
    baidu_rows = []
    for path in baidu_paths:
        relative = path.relative_to(BAIDU_EXTRACTED)
        split = relative.parts[0] if relative.parts else ""
        label = (
            relative.parts[1]
            if split == "train" and len(relative.parts) >= 3
            else None
        )
        baidu_rows.append({
            "path": str(path),
            "split": split,
            "class": label,
            "filename": path.name,
        })

    deepinfant_paths = sorted(
        (DEEPINFANT_ROOT / "Data").rglob("*.wav")
    )
    deepinfant_rows = []
    for path in deepinfant_paths:
        parsed = parse_deepinfant_metadata(path)
        deepinfant_rows.append({
            "path": str(path),
            "split": "unspecified",
            "class": path.parent.name,
            "filename": path.name,
            **parsed,
        })

    cryclass_paths = sorted(
        (CRYCLASS_ROOT / "Model" / "Recordings").rglob("*.wav")
    )
    cryclass_rows = [
        {
            "path": str(path),
            "split": "unspecified",
            "class": path.parent.name,
            "filename": path.name,
        }
        for path in cryclass_paths
    ]

    return {
        "baidu_84370": {
            "rows": baidu_rows,
            "source": {
                "name": "Baidu AI Studio Baby_Crying dataset 84370",
                "url": "https://aistudio.baidu.com/datasetdetail/84370",
                "archive": str(BAIDU_ARCHIVE),
                "archive_sha256": file_sha256(BAIDU_ARCHIVE),
                "archive_md5": file_md5(BAIDU_ARCHIVE),
                "license": None,
                "license_evidence": (
                    "No license file, README, source list, or grouping "
                    "metadata was present in the downloaded archive; no "
                    "explicit reuse license was found in the public page "
                    "metadata inspected."
                ),
                "label_semantics": (
                    "Directory names on 918 train clips: awake, diaper, hug, "
                    "hungry, sleepy, uncomfortable. The 228 test clips have "
                    "no labels."
                ),
            },
            "decision": {
                "training_candidate": False,
                "external_test_candidate": False,
                "reason": (
                    "Reuse rights, upstream provenance, and infant/session "
                    "groups are unverified. The unlabeled test split also "
                    "cannot measure cause accuracy."
                ),
            },
            "limitations": [
                "The archive has no metadata file, README, or license.",
                "The test directory contains only generic test_N.wav names.",
                "The training names are class_N.wav and carry no source or session key.",
                "Public research reuse does not establish that redistribution rights were granted.",
            ],
            "grouping_fields": [],
            "grouping_notes": (
                "No infant, app instance, recording session, source, or "
                "content key is supplied."
            ),
        },
        "deepinfant": {
            "rows": deepinfant_rows,
            "source": {
                "name": "DeepInfant public repository Data directory",
                "url": "https://github.com/skytells-research/DeepInfant",
                "commit": git_head(DEEPINFANT_ROOT),
                "license": "Apache-2.0",
                "license_evidence": (
                    "The repository includes an Apache-2.0 LICENSE file. "
                    "The README separately says V2 combines private and "
                    "published datasets, so the repository license does not "
                    "establish that every bundled recording is independent."
                ),
                "label_semantics": (
                    "Directory cause labels plus filename tags for app "
                    "instance, timestamp, gender, age band, and reason. The "
                    "labels are contributor supplied rather than clinical."
                ),
            },
            "decision": {
                "training_candidate": False,
                "external_test_candidate": False,
                "reason": (
                    "The bundled data materially overlaps the current "
                    "training corpus by filename and audio content. It "
                    "cannot be treated as a newly independent population."
                ),
            },
            "limitations": [
                "The README states that V2 combines private and published datasets.",
                "Filename tags identify the app instance, not a verified infant identity.",
                "Cause labels are app-contributor supplied rather than clinically confirmed.",
                "The repository includes augmented or duplicated source recordings.",
            ],
            "grouping_fields": [
                "app_instance_uuid",
                "timestamp",
                "gender",
                "age_code",
                "reason_code",
            ],
            "grouping_notes": (
                "An app-instance UUID can group repeated submissions, but it "
                "is not necessarily a unique infant ID."
            ),
        },
        "cryclass": {
            "rows": cryclass_rows,
            "source": {
                "name": "CryClass public repository recordings",
                "url": "https://github.com/ThomasAbdAlKarim/CryClass",
                "commit": git_head(CRYCLASS_ROOT),
                "license": None,
                "license_evidence": (
                    "No license file was present in the repository. The "
                    "README lists donateacry-corpus, Chillanto, YouTube, and "
                    "personal recordings as sources."
                ),
                "label_semantics": (
                    "Three directory classes: Hungry, Pain, and "
                    "Uncomfortable. No clinical labeling protocol is given."
                ),
            },
            "decision": {
                "training_candidate": False,
                "external_test_candidate": False,
                "reason": (
                    "There is no license, no source-to-file mapping, and no "
                    "infant/session grouping. The documented sources also "
                    "overlap known training corpora."
                ),
            },
            "limitations": [
                "The repository has no license file.",
                "The README names four heterogeneous source channels without mapping files to them.",
                "YouTube recordings do not carry verified redistribution rights.",
                "The repository applies reverb augmentation to recordings without recording groups.",
            ],
            "grouping_fields": [],
            "grouping_notes": (
                "No infant, source, session, content hash, date, or upstream "
                "filename is supplied."
            ),
        },
    }


def duplicate_summary(rows, hashes):
    byte_groups = defaultdict(list)
    pcm_groups = defaultdict(list)
    for row, hash_row in zip(rows, hashes):
        if "error" in hash_row:
            continue
        byte_groups[hash_row["sha256"]].append(row)
        pcm_groups[hash_row["pcm_sha256"]].append(row)
    duplicate_byte_groups = [
        group for group in byte_groups.values() if len(group) > 1
    ]
    duplicate_pcm_groups = [
        group for group in pcm_groups.values() if len(group) > 1
    ]
    return {
        "internal_byte_duplicate_groups": len(duplicate_byte_groups),
        "internal_byte_duplicate_files": sum(
            len(group) for group in duplicate_byte_groups
        ),
        "internal_pcm_duplicate_groups": len(duplicate_pcm_groups),
        "internal_pcm_duplicate_files": sum(
            len(group) for group in duplicate_pcm_groups
        ),
        "largest_byte_duplicate_group": max(
            (len(group) for group in duplicate_byte_groups),
            default=1,
        ),
        "largest_pcm_duplicate_group": max(
            (len(group) for group in duplicate_pcm_groups),
            default=1,
        ),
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


def nearest_internal(vectors):
    normalized = standardize(vectors)
    similarity = normalized @ normalized.T
    np.fill_diagonal(similarity, -1.0)
    best = similarity.argmax(axis=1)
    scores = similarity[np.arange(len(similarity)), best]
    return best, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--output-json", default=OUTPUT_JSON)
    parser.add_argument("--output-md", default=OUTPUT_MD)
    args = parser.parse_args()
    started = time.time()

    specs = candidate_specs()
    for name, spec in specs.items():
        if not spec["rows"]:
            raise ValueError(f"{name} has no audio rows")

    if not BASE_CACHE.exists():
        raise FileNotFoundError(BASE_CACHE)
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

    cache_basenames = {Path(path).name for path in reference_paths}
    all_candidate_paths = []
    candidate_ranges = {}
    for name, spec in specs.items():
        start = len(all_candidate_paths)
        all_candidate_paths.extend(
            str(row["path"]) for row in spec["rows"]
        )
        candidate_ranges[name] = (start, len(all_candidate_paths))

    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        reference_hashes = list(
            pool.map(file_and_pcm_hashes, reference_paths, chunksize=16)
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

    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        candidate_hashes = list(
            pool.map(file_and_pcm_hashes, all_candidate_paths, chunksize=16)
        )

    print("extracting acoustic fingerprints", flush=True)
    all_fingerprint_paths = all_candidate_paths + reference_paths
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        fingerprints = list(pool.map(
            audio_fingerprint,
            all_fingerprint_paths,
            chunksize=8,
        ))
    candidate_fingerprints = fingerprints[: len(all_candidate_paths)]
    reference_fingerprints = fingerprints[len(all_candidate_paths) :]
    valid_reference_indices = [
        index
        for index, row in enumerate(reference_fingerprints)
        if "fingerprint" in row
    ]
    valid_reference_paths = [
        reference_paths[index] for index in valid_reference_indices
    ]
    reference_vectors = np.stack([
        reference_fingerprints[index]["fingerprint"]
        for index in valid_reference_indices
    ])

    combined = standardize(np.vstack([
        np.stack([
            row["fingerprint"]
            for row in candidate_fingerprints
            if "fingerprint" in row
        ]),
        reference_vectors,
    ]))
    valid_candidate_global_indices = [
        index
        for index, row in enumerate(candidate_fingerprints)
        if "fingerprint" in row
    ]
    candidate_global_position = {
        global_index: position
        for position, global_index in enumerate(
            valid_candidate_global_indices
        )
    }
    normalized_candidates = combined[: len(valid_candidate_global_indices)]
    normalized_references = combined[len(valid_candidate_global_indices) :]

    report = {
        "schema": "cry-agent-public-cry-candidates-audit-v1",
        "playback": "none",
        "scope": (
            "Metadata, byte hashes, decoded-PCM hashes, and acoustic "
            "fingerprints only. No output audio device was opened."
        ),
        "reference": {
            "cache": str(BASE_CACHE),
            "segments": int(len(cache["files"])),
            "unique_recordings": len(reference_paths),
            "valid_hash_recordings": len(valid_reference_hashes),
            "valid_fingerprints": len(valid_reference_indices),
        },
        "candidates": {},
        "elapsed_seconds": None,
    }

    for name, spec in specs.items():
        start, stop = candidate_ranges[name]
        rows = spec["rows"]
        hashes = candidate_hashes[start:stop]
        failed_hashes = [row for row in hashes if "error" in row]
        local_fingerprints = candidate_fingerprints[start:stop]
        valid_local_indices = [
            index
            for index, row in enumerate(local_fingerprints)
            if "fingerprint" in row
        ]
        valid_rows = [rows[index] for index in valid_local_indices]
        valid_paths = [rows[index]["path"] for index in valid_local_indices]
        valid_vectors = np.stack([
            local_fingerprints[index]["fingerprint"]
            for index in valid_local_indices
        ])
        internal_best, internal_scores = nearest_internal(valid_vectors)

        global_positions = [
            candidate_global_position[start + index]
            for index in valid_local_indices
        ]
        candidate_vectors = normalized_candidates[global_positions]
        cross_similarity = candidate_vectors @ normalized_references.T
        cross_best = cross_similarity.argmax(axis=1)
        cross_scores = cross_similarity[
            np.arange(len(cross_similarity)), cross_best
        ]

        top_cross = []
        for index in np.argsort(-cross_scores)[:10]:
            reference = valid_reference_paths[int(cross_best[index])]
            top_cross.append({
                "candidate": valid_paths[index],
                "candidate_class": valid_rows[index]["class"],
                "reference": reference,
                "reference_labels": sorted(path_labels.get(reference, [])),
                "reference_sources": sorted(path_sources.get(reference, [])),
                "similarity": round(float(cross_scores[index]), 6),
            })

        top_internal = []
        seen_pairs = set()
        for index in np.argsort(-internal_scores):
            neighbor = int(internal_best[index])
            pair = tuple(sorted((int(index), neighbor)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            top_internal.append({
                "left": valid_paths[index],
                "left_class": valid_rows[index]["class"],
                "right": valid_paths[neighbor],
                "right_class": valid_rows[neighbor]["class"],
                "similarity": round(float(internal_scores[index]), 6),
            })
            if len(top_internal) == 10:
                break

        candidate_byte_hashes = {
            row["sha256"] for row in hashes if "error" not in row
        }
        candidate_pcm_hashes = {
            row["pcm_sha256"] for row in hashes if "error" not in row
        }
        exact_cache_byte_hashes = (
            candidate_byte_hashes & reference_byte_hashes
        )
        exact_cache_pcm_hashes = (
            candidate_pcm_hashes & reference_pcm_hashes
        )
        exact_filename_matches = sum(
            row["filename"] in cache_basenames for row in rows
        )
        parsed_metadata = [
            row for row in rows
            if "app_instance_uuid" in row
        ]
        app_instances = {
            row["app_instance_uuid"] for row in parsed_metadata
        }
        duplicate_checks = duplicate_summary(rows, hashes)
        duplicate_checks.update({
            "exact_filename_matches_to_training_cache": (
                exact_filename_matches
            ),
            "exact_training_cache_byte_hashes": len(
                exact_cache_byte_hashes
            ),
            "exact_training_cache_pcm_hashes": len(
                exact_cache_pcm_hashes
            ),
            "candidate_files_at_fingerprint_threshold": threshold_counts(
                cross_scores
            ),
            "internal_files_at_fingerprint_threshold": threshold_counts(
                internal_scores
            ),
            "top_training_cache_matches": top_cross,
            "top_internal_matches": top_internal,
        })
        class_counts = Counter(
            row["class"] if row["class"] is not None else "<unlabeled>"
            for row in rows
        )
        split_counts = Counter(row["split"] for row in rows)
        report["candidates"][name] = {
            "source": spec["source"],
            "inventory": {
                "recordings": len(rows),
                "classes": dict(sorted(class_counts.items())),
                "splits": dict(sorted(split_counts.items())),
                "parsed_filename_metadata": len(parsed_metadata),
                "app_instance_groups": len(app_instances),
                "failed_hashes": len(failed_hashes),
                "failed_fingerprints": (
                    len(local_fingerprints) - len(valid_local_indices)
                ),
            },
            "grouping": {
                "available_fields": spec["grouping_fields"],
                "notes": spec["grouping_notes"],
            },
            "duplicate_checks": duplicate_checks,
            "decision": spec["decision"],
            "limitations": spec["limitations"],
        }

    report["elapsed_seconds"] = round(time.time() - started, 1)
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        "# Public cry-candidate audit",
        "",
        "No audio was played. This audit read waveform samples and computed",
        "metadata, hashes, and acoustic fingerprints only.",
        "",
    ]
    for name, candidate in report["candidates"].items():
        inventory = candidate["inventory"]
        duplicate = candidate["duplicate_checks"]
        lines.extend([
            f"## {candidate['source']['name']}",
            "",
            f"Source: {candidate['source']['url']}  ",
            f"License: {candidate['source']['license'] or 'not stated'}",
            "",
            "| Item | Count |",
            "|---|---:|",
            f"| Recordings | {inventory['recordings']:,} |",
        ])
        for label, count in inventory["classes"].items():
            lines.append(f"| Class: {label} | {count:,} |")
        lines.extend([
            f"| Internal byte duplicate files | "
            f"{duplicate['internal_byte_duplicate_files']:,} |",
            f"| Internal PCM duplicate files | "
            f"{duplicate['internal_pcm_duplicate_files']:,} |",
            f"| Exact filename matches to training cache | "
            f"{duplicate['exact_filename_matches_to_training_cache']:,} |",
            f"| Exact training-cache byte matches | "
            f"{duplicate['exact_training_cache_byte_hashes']:,} |",
            f"| Exact training-cache PCM matches | "
            f"{duplicate['exact_training_cache_pcm_hashes']:,} |",
        ])
        if duplicate["top_training_cache_matches"]:
            lines.append(
                f"| Highest training-cache fingerprint | "
                f"{duplicate['top_training_cache_matches'][0]['similarity']:.6f} |"
            )
        lines.extend([
            "",
            candidate["source"]["license_evidence"],
            "",
            candidate["grouping"]["notes"],
            "",
            f"Decision: **{candidate['decision']['reason']}**",
            "",
        ])

    lines.extend([
        "## Cross-candidate conclusion",
        "",
        "None of the three candidates is eligible for independent training.",
        "Baidu 84370 lacks license, provenance, and grouping metadata;",
        "DeepInfant materially reuses the current corpus; CryClass has no",
        "license and mixes several documented upstream sources without file",
        "or session mapping. Production model selection remains unchanged.",
        "",
    ])
    os.makedirs(os.path.dirname(args.output_md), exist_ok=True)
    with open(args.output_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    for name, candidate in report["candidates"].items():
        duplicate = candidate["duplicate_checks"]
        print(
            f"{name}: recordings={candidate['inventory']['recordings']} "
            f"filename_overlap="
            f"{duplicate['exact_filename_matches_to_training_cache']} "
            f"byte_overlap={duplicate['exact_training_cache_byte_hashes']} "
            f"pcm_overlap={duplicate['exact_training_cache_pcm_hashes']}"
        )
    print(f"report={args.output_md}")


if __name__ == "__main__":
    main()
