"""Audit the public GIVE infant-vocalization examples without playback.

The GIVE paper describes 360 naturalistic infant vocalizations and a validated
120-item core set. Its OSF project publishes metadata and 36 selected examples:
three Positive, three Neutral, and three Negative clips for each age band.

This audit verifies the OSF files, maps every public WAV to its speaker and
source-recording key, compares the examples with the training cache, and applies
the frozen cry and secondary non-cry gates. It does not request the gated full
database. No output audio device is opened and no raw audio is committed.
"""

import argparse
import csv
import json
import os
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from audit_fauchon_pain_cues import file_sha256, pcm_sha256
from audit_public_noise_archives import (
    decode_and_features,
    evaluate_file,
    load_gates,
    load_training,
    standardize,
    threshold_counts,
)


DATA_ROOT = Path(os.path.expanduser("~/cry-agent-data/osf_give_examples"))
MANIFEST_PATH = DATA_ROOT / "manifest.json"
README_PATH = DATA_ROOT / "README.txt"
SUMMARY_PATH = DATA_ROOT / "GIVE_subset_summary.csv"
AUDIO_ROOT = DATA_ROOT / "audio"
OUTPUT_JSON = Path("reports/give_examples_source_audit.json")
OUTPUT_MD = Path("reports/give_examples_source_audit.md")

PROJECT_URL = "https://osf.io/nd894/"
ARTICLE_DOI = "10.1111/desc.70304"
EXAMPLES_URL = (
    "https://api.osf.io/v2/nodes/nd894/files/osfstorage/"
    "69c3bb04444774c4ab1d2528/"
)
README_URL = "https://osf.io/download/pqaj2/"
README_SHA256 = (
    "58b3fb0f07aacd5b49e0017e07425059d795c76689af5685aed01f517f6c24aa"
)
SUMMARY_URL = "https://osf.io/download/5bsth/"
SUMMARY_SHA256 = (
    "e4329131eb6485ede048f8497a2d007df4e6faaf001076968ed8c1363b2fc5bb"
)
EXPECTED_AUDIO_FILES = 36
USER_AGENT = "cry-agent-source-audit/1.0"
THRESHOLDS = (0.999, 0.995, 0.99, 0.98, 0.95)


def run_curl(arguments, capture_output=False):
    command = [
        "curl",
        "--connect-timeout",
        "15",
        "--max-time",
        "120",
        "--retry",
        "5",
        "--retry-all-errors",
        "-A",
        USER_AGENT,
        *arguments,
    ]
    result = subprocess.run(
        command,
        check=False,
        capture_output=capture_output,
        text=capture_output,
    )
    if result.returncode:
        detail = result.stderr.strip() if capture_output else "curl failed"
        raise RuntimeError(f"{detail}; command={command}")
    return result.stdout if capture_output else None


def fetch_json(url):
    return json.loads(run_curl(["-fsSL", url], capture_output=True))


def list_examples(url=EXAMPLES_URL):
    rows = []
    while url:
        page = fetch_json(url)
        for item in page.get("data", []):
            attributes = item["attributes"]
            if attributes.get("kind") != "file":
                raise ValueError(f"unexpected folder in examples: {attributes}")
            if not attributes["name"].lower().endswith(".wav"):
                continue
            rows.append({
                "file": attributes["name"],
                "size": int(attributes["size"]),
                "sha256": attributes["extra"]["hashes"]["sha256"],
                "download_url": item["links"]["download"],
            })
        url = page.get("links", {}).get("next")
    rows.sort(key=lambda row: row["file"])
    if len(rows) != EXPECTED_AUDIO_FILES:
        raise ValueError(
            f"expected {EXPECTED_AUDIO_FILES} WAV files, found {len(rows)}"
        )
    if len({row["file"] for row in rows}) != len(rows):
        raise ValueError("duplicate GIVE example filenames")
    return rows


def ensure_remote_file(path, url, expected_sha256):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or file_sha256(path) != expected_sha256:
        temporary = path.with_suffix(path.suffix + ".part")
        run_curl(["-fsSL", "-o", str(temporary), url])
        actual = file_sha256(temporary)
        if actual != expected_sha256:
            temporary.unlink(missing_ok=True)
            raise ValueError(
                f"{path.name}: expected SHA-256 {expected_sha256}, got {actual}"
            )
        temporary.replace(path)
    return file_sha256(path)


def ensure_manifest(offline):
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if offline:
        if not MANIFEST_PATH.is_file():
            raise FileNotFoundError(MANIFEST_PATH)
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        manifest = {
            "schema": "cry-agent-give-public-examples-manifest-v1",
            "project_url": PROJECT_URL,
            "examples_url": EXAMPLES_URL,
            "files": list_examples(),
        }
        MANIFEST_PATH.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
    if len(manifest.get("files", [])) != EXPECTED_AUDIO_FILES:
        raise ValueError("GIVE manifest has an unexpected file count")
    return manifest


def download_audio(row):
    destination = AUDIO_ROOT / row["file"]
    status = "reused"
    if (
        not destination.is_file()
        or destination.stat().st_size != row["size"]
        or file_sha256(destination) != row["sha256"]
    ):
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".wav.part")
        run_curl([
            "-fsSL",
            "-o",
            str(temporary),
            row["download_url"],
        ])
        actual_size = temporary.stat().st_size
        actual_sha256 = file_sha256(temporary)
        if actual_size != row["size"] or actual_sha256 != row["sha256"]:
            temporary.unlink(missing_ok=True)
            raise ValueError(
                f"{row['file']}: expected {row['size']} bytes/{row['sha256']}, "
                f"got {actual_size} bytes/{actual_sha256}"
            )
        temporary.replace(destination)
        status = "downloaded"
    return status


def ensure_audio(files, download, jobs):
    missing = [
        row["file"] for row in files
        if not (AUDIO_ROOT / row["file"]).is_file()
    ]
    if missing and not download:
        raise FileNotFoundError(
            f"{len(missing)} audio files are missing; rerun with --download"
        )
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        statuses = list(pool.map(download_audio, files))
    return dict(Counter(statuses))


def load_metadata():
    with SUMMARY_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 120:
        raise ValueError(f"expected 120 core-set metadata rows, got {len(rows)}")
    by_file = {row["File"]: row for row in rows}
    if len(by_file) != 120:
        raise ValueError("duplicate core-set filenames")
    return by_file


def checked_rows(offline, download, jobs):
    manifest = ensure_manifest(offline)
    ensure_remote_file(README_PATH, README_URL, README_SHA256)
    ensure_remote_file(SUMMARY_PATH, SUMMARY_URL, SUMMARY_SHA256)
    statuses = ensure_audio(manifest["files"], download, jobs)
    metadata = load_metadata()
    rows = []
    for item in manifest["files"]:
        if item["file"] not in metadata:
            raise ValueError(f"missing metadata for {item['file']}")
        meta = metadata[item["file"]]
        path = AUDIO_ROOT / item["file"]
        actual_sha256 = file_sha256(path)
        if actual_sha256 != item["sha256"]:
            raise ValueError(f"{item['file']}: OSF checksum mismatch")
        rows.append({
            "file": item["file"],
            "path": str(path),
            "size": item["size"],
            "sha256": actual_sha256,
            "pcm_sha256": pcm_sha256(path),
            "age_range": meta["Age_Range"],
            "age_months": int(meta["Age"]),
            "sex": meta["Sex"],
            "context": meta["Context"],
            "corpus": meta["Corpus"],
            "speaker": meta["Speaker"],
            "source_recording": meta["Original_filename"],
            "valence": meta["Valence"],
            "type": meta["Type"],
            "label": "cry" if meta["Type"] == "cry" else "non_cry",
            "published_duration_seconds": float(meta["Duration"]),
            "positive_rating": float(meta["Positive"]),
            "negative_rating": float(meta["Negative"]),
            "neutral_rating": float(meta["Neutral"]),
            "cute_rating": float(meta["Cute"]),
            "aversive_rating": float(meta["Aversive"]),
        })
    return rows, statuses


def decode_row(row):
    try:
        decoded = decode_and_features(Path(row["path"]).read_bytes())
        return {
            **row,
            "sample_rate": decoded["sample_rate"],
            "duration_seconds": decoded["duration_seconds"],
            "features": decoded["features"],
        }
    except Exception as error:
        return {
            **row,
            "error": repr(error),
            "features": [],
        }


def feature_rows(decoded):
    rows = []
    features = []
    for row in decoded:
        for segment_index, feature in enumerate(row["features"]):
            rows.append({
                **{key: value for key, value in row.items() if key != "features"},
                "segment_index": segment_index,
            })
            features.append(feature)
    return rows, np.asarray(features, dtype=np.float32)


def internal_matches(rows, features, limit=20):
    vectors = standardize(features)
    file_keys = np.asarray([row["file"] for row in rows])
    best_scores = np.empty(len(vectors), dtype=np.float32)
    best_indices = np.empty(len(vectors), dtype=np.int64)
    for start in range(0, len(vectors), 512):
        stop = min(start + 512, len(vectors))
        scores = vectors[start:stop] @ vectors.T
        for offset in range(stop - start):
            index = start + offset
            scores[offset][file_keys == file_keys[index]] = -1.0
        best_indices[start:stop] = scores.argmax(axis=1)
        best_scores[start:stop] = scores.max(axis=1)
    top = []
    seen = set()
    for index in np.argsort(-best_scores):
        neighbor = int(best_indices[index])
        pair = tuple(sorted((rows[index]["file"], rows[neighbor]["file"])))
        if pair in seen:
            continue
        seen.add(pair)
        top.append({
            "left": rows[index]["file"],
            "left_speaker": rows[index]["speaker"],
            "left_type": rows[index]["type"],
            "right": rows[neighbor]["file"],
            "right_speaker": rows[neighbor]["speaker"],
            "right_type": rows[neighbor]["type"],
            "similarity": round(float(best_scores[index]), 6),
        })
        if len(top) == limit:
            break
    return best_scores, top


def training_matches(rows, features, training, limit=20):
    candidate_features = features.astype(np.float64)
    reference_features = training["features"].astype(np.float64)
    combined = standardize(np.vstack([candidate_features, reference_features]))
    candidates = combined[: len(candidate_features)]
    references = combined[len(candidate_features):]
    maxima = np.empty(len(candidates), dtype=np.float32)
    neighbors = np.empty(len(candidates), dtype=np.int64)
    for start in range(0, len(candidates), 512):
        stop = min(start + 512, len(candidates))
        scores = candidates[start:stop] @ references.T
        maxima[start:stop] = scores.max(axis=1)
        neighbors[start:stop] = scores.argmax(axis=1)
    top = []
    for index in np.argsort(-maxima)[:limit]:
        neighbor = int(neighbors[index])
        top.append({
            "candidate": rows[index]["file"],
            "speaker": rows[index]["speaker"],
            "type": rows[index]["type"],
            "training_file": training["files"][neighbor],
            "training_source": training["sources"][neighbor],
            "similarity": round(float(maxima[index]), 6),
        })
    return maxima, top


def aggregate_gate_metrics(evaluated, field):
    grouped = defaultdict(list)
    for row in evaluated:
        grouped[row[field]].append(row)
    output = {}
    for value, rows in sorted(grouped.items()):
        output[value] = {
            "files": len(rows),
            "accepted": sum(row["accepted"] for row in rows),
            "acceptance_rate": round(
                sum(row["accepted"] for row in rows) / len(rows),
                6,
            ),
            "primary_rejected": sum(
                row["primary_rejected"] for row in rows
            ),
            "secondary_rejected": sum(
                row["secondary_rejected"] for row in rows
            ),
            "mean_cry_probability": round(float(np.mean([
                row["cry_probability"] for row in rows
            ])), 6),
            "mean_non_cry_probability": round(float(np.mean([
                row["non_cry_probability"] for row in rows
            ])), 6),
        }
    return output


def write_report(report):
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    inventory = report["inventory"]
    overlap = report["training_overlap"]
    pressure = report["frozen_gate_pressure"]
    lines = [
        "# Public GIVE infant-vocalization examples audit",
        "",
        "No audio was played. The 36 public OSF WAVs were decoded only for "
        "checksums, acoustic features, duplicate checks, and frozen gate "
        "scoring.",
        "",
        "## Scope",
        "",
        "GIVE reports 360 naturalistic vocalizations from infants aged 0-12 "
        "months and a perceptually validated 120-item core set. Its OSF node "
        "publishes metadata plus 36 selected core-set examples and directs "
        "requests for the complete database to CISA. This audit covers those "
        "36 public examples only.",
        "",
        f"- Public WAV files: {inventory['files']}",
        f"- Speaker IDs: {inventory['speakers']}",
        f"- Source recordings: {inventory['source_recordings']}",
        f"- Candidate model segments: {inventory['segments']}",
        f"- Cry files: {inventory['labels']['cry']}",
        f"- Non-cry vocalization files: {inventory['labels']['non_cry']}",
        "- Audio license: no OSF project-level reuse license is declared; "
        "the article's CC BY 4.0 license does not by itself license the raw "
        "audio, and the full database remains gated.",
        "",
        "## Label distribution",
        "",
        "| Field | Values |",
        "|---|---|",
        f"| Valence | {json.dumps(inventory['valences'])} |",
        f"| Age range | {json.dumps(inventory['age_ranges'])} |",
        f"| Vocalization type | {json.dumps(inventory['types'])} |",
        "",
        "## Training overlap",
        "",
        "| Check | Count |",
        "|---|---:|",
        f"| Internal byte-duplicate files | "
        f"{overlap['internal_byte_duplicate_files']} |",
        f"| Internal PCM-duplicate files | "
        f"{overlap['internal_pcm_duplicate_files']} |",
        f"| Exact training byte matches | "
        f"{overlap['training_byte_matches']} |",
        f"| Exact training PCM matches | "
        f"{overlap['training_pcm_matches']} |",
        f"| Filename matches to training | "
        f"{overlap['training_filename_matches']} |",
        "",
        "| Feature similarity | Internal different-file matches | "
        "Training matches |",
        "|---:|---:|---:|",
    ]
    for threshold in THRESHOLDS:
        key = str(threshold)
        lines.append(
            f"| at least {key} | "
            f"{report['near_duplicates']['internal_matches_at_threshold'][key]} | "
            f"{report['near_duplicates']['training_matches_at_threshold'][key]} |"
        )
    lines.extend([
        "",
        f"Highest internal similarity: "
        f"{report['near_duplicates']['highest_internal_similarity']:.6f}. "
        f"Highest training similarity: "
        f"{report['near_duplicates']['highest_training_similarity']:.6f}.",
        "",
        "## Frozen gate pressure",
        "",
        f"Primary cry threshold: {pressure['primary_threshold']:.6f}. "
        f"Secondary non-cry threshold: {pressure['non_cry_threshold']:.6f}; "
        "its maximum primary-cry probability for veto: "
        f"{pressure['non_cry_primary_max']:.6f}.",
        "",
        "| Group | Files | Accepted as cry | Acceptance rate |",
        "|---|---:|---:|---:|",
    ])
    for group, metrics in pressure["by_type"].items():
        lines.append(
            f"| type={group} | {metrics['files']} | "
            f"{metrics['accepted']} | {metrics['acceptance_rate']:.2%} |"
        )
    for group, metrics in pressure["by_valence"].items():
        lines.append(
            f"| valence={group} | {metrics['files']} | "
            f"{metrics['accepted']} | {metrics['acceptance_rate']:.2%} |"
        )
    lines.extend([
        "",
        f"Non-cry vocalizations accepted as cry: "
        f"{pressure['non_cry_accepted']}/{pressure['non_cry_files']} "
        f"({pressure['non_cry_acceptance_rate']:.2%}). "
        f"Cry files accepted: {pressure['cry_accepted']}/"
        f"{pressure['cry_files']} "
        f"({pressure['cry_acceptance_rate']:.2%}).",
        "",
        "## Decision",
        "",
        "This is the first newly found public infant dataset in this pass with "
        "speaker IDs, source-recording IDs, and non-cry vocalization labels. "
        "The 36 clips are selected examples from a perceptually validated core "
        "set, not an independent population sample. The valence annotation is "
        "context-based and is not a cry cause or clinical-pain label. The "
        "audio reuse license is also unresolved.",
        "",
        "Use: **exploratory, speaker-aware false-trigger and vocal-type stress "
        "testing only**. It cannot be used for production training, formal "
        "cause accuracy, clinical pain validation, or a production threshold "
        "change. The full database was not requested.",
        "",
        "Production models and false-pain thresholds were not changed. No raw "
        "audio was written to this repository.",
        "",
    ])
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    started = time.time()

    print("[1/5] Verifying GIVE metadata and public WAV files", flush=True)
    rows, statuses = checked_rows(args.offline, args.download, args.jobs)

    print("[2/5] Decoding and extracting frozen model features", flush=True)
    decoded = [decode_row(row) for row in rows]
    failures = [row for row in decoded if row.get("error")]
    if failures:
        raise RuntimeError(f"decode/feature failures: {failures[:3]}")
    model_rows, features = feature_rows(decoded)
    if not len(features):
        raise ValueError("no model features extracted")

    training = load_training()
    byte_matches = [
        row for row in rows if row["sha256"] in training["by_byte"]
    ]
    pcm_matches = [
        row for row in rows if row["pcm_sha256"] in training["by_pcm"]
    ]
    filename_matches = [
        row for row in rows
        if row["file"] in {
            Path(path).name for path in training["files"]
        }
    ]

    byte_groups = defaultdict(list)
    pcm_groups = defaultdict(list)
    for row in rows:
        byte_groups[row["sha256"]].append(row["file"])
        pcm_groups[row["pcm_sha256"]].append(row["file"])
    byte_duplicates = [
        values for values in byte_groups.values() if len(values) > 1
    ]
    pcm_duplicates = [
        values for values in pcm_groups.values() if len(values) > 1
    ]

    print("[3/5] Comparing internal acoustic features", flush=True)
    internal_scores, top_internal = internal_matches(model_rows, features)
    print("[4/5] Comparing acoustic features with training", flush=True)
    training_scores, top_training = training_matches(
        model_rows,
        features,
        training,
    )

    gates = load_gates()
    evaluated = []
    for row in decoded:
        evaluated.append({
            **{key: value for key, value in row.items() if key != "features"},
            **evaluate_file({}, row["features"], gates),
        })
    by_type = aggregate_gate_metrics(evaluated, "type")
    by_valence = aggregate_gate_metrics(evaluated, "valence")
    by_age = aggregate_gate_metrics(evaluated, "age_range")
    cry_rows = [row for row in evaluated if row["label"] == "cry"]
    non_cry_rows = [row for row in evaluated if row["label"] == "non_cry"]
    pressure = {
        "primary_threshold": gates["cry_threshold"],
        "non_cry_threshold": gates["non_cry_threshold"],
        "non_cry_primary_max": gates["non_cry_primary_max"],
        "files": len(evaluated),
        "accepted": sum(row["accepted"] for row in evaluated),
        "cry_files": len(cry_rows),
        "cry_accepted": sum(row["accepted"] for row in cry_rows),
        "cry_acceptance_rate": round(
            sum(row["accepted"] for row in cry_rows) / len(cry_rows),
            6,
        ),
        "non_cry_files": len(non_cry_rows),
        "non_cry_accepted": sum(row["accepted"] for row in non_cry_rows),
        "non_cry_acceptance_rate": round(
            sum(row["accepted"] for row in non_cry_rows) / len(non_cry_rows),
            6,
        ),
        "by_type": by_type,
        "by_valence": by_valence,
        "by_age": by_age,
        "per_file": [
            {
                key: value
                for key, value in row.items()
                if key not in {"path"}
            }
            for row in evaluated
        ],
    }

    report = {
        "schema": "cry-agent-give-public-examples-audit-v1",
        "playback": "none",
        "scope": (
            "Offline OSF checksum validation, decoding, hashes, frozen "
            "acoustic-feature comparison, and frozen cry/non-cry gate scoring "
            "for the 36 public GIVE examples only. No output audio device was "
            "opened and no raw audio was written to this repository."
        ),
        "source": {
            "name": "Geneva Infant Vocalization of Emotion (GIVE)",
            "project_url": PROJECT_URL,
            "article_doi": ARTICLE_DOI,
            "article_license": "CC BY 4.0",
            "audio_license": (
                "No OSF project-level raw-audio reuse license is declared. "
                "The article license does not by itself license the audio."
            ),
            "full_database": (
                "120 perceptually validated core items in metadata; complete "
                "database requires an academic request to CISA"
            ),
            "full_database_requested": False,
        },
        "download": statuses,
        "inventory": {
            "files": len(rows),
            "bytes": sum(row["size"] for row in rows),
            "segments": len(model_rows),
            "speakers": len({row["speaker"] for row in rows}),
            "source_recordings": len({
                row["source_recording"] for row in rows
            }),
            "labels": dict(sorted(Counter(row["label"] for row in rows).items())),
            "valences": dict(sorted(Counter(
                row["valence"] for row in rows
            ).items())),
            "age_ranges": dict(sorted(Counter(
                row["age_range"] for row in rows
            ).items())),
            "types": dict(sorted(Counter(row["type"] for row in rows).items())),
            "corpora": dict(sorted(Counter(
                row["corpus"] for row in rows
            ).items())),
            "sample_rates": dict(sorted(Counter(
                row["sample_rate"] for row in decoded
            ).items())),
            "duration_seconds": round(sum(
                row["duration_seconds"] for row in decoded
            ), 6),
        },
        "training_overlap": {
            "training_recordings": len(set(training["files"])),
            "internal_byte_duplicate_groups": len(byte_duplicates),
            "internal_byte_duplicate_files": sum(
                map(len, byte_duplicates)
            ),
            "internal_pcm_duplicate_groups": len(pcm_duplicates),
            "internal_pcm_duplicate_files": sum(map(len, pcm_duplicates)),
            "training_byte_matches": len(byte_matches),
            "training_pcm_matches": len(pcm_matches),
            "training_filename_matches": len(filename_matches),
            "byte_match_examples": [row["file"] for row in byte_matches],
            "pcm_match_examples": [row["file"] for row in pcm_matches],
        },
        "near_duplicates": {
            "internal_matches_at_threshold": threshold_counts(internal_scores),
            "training_matches_at_threshold": threshold_counts(training_scores),
            "highest_internal_similarity": round(
                float(internal_scores.max()), 6
            ),
            "highest_training_similarity": round(
                float(training_scores.max()), 6
            ),
            "top_internal_matches": top_internal,
            "top_training_matches": top_training,
        },
        "frozen_gate_pressure": pressure,
        "decision": {
            "speaker_ids_available": True,
            "source_recording_ids_available": True,
            "cause_labels_available": False,
            "clinical_pain_labels_available": False,
            "public_examples_are_population_sample": False,
            "audio_reuse_license_verified": False,
            "production_training_candidate": False,
            "formal_external_evaluation_candidate": False,
            "exploratory_vocal_type_stress_only": True,
            "reason": (
                "The public files are 36 selected examples from a validated "
                "core set, not a population sample. They expose speaker and "
                "source-recording IDs plus Positive/Neutral/Negative and "
                "vocalization-type labels, but no cry cause or clinical-pain "
                "outcome. The raw-audio reuse license is unresolved."
            ),
        },
        "elapsed_seconds": None,
    }
    report["elapsed_seconds"] = round(time.time() - started, 1)

    print("[5/5] Writing report", flush=True)
    write_report(report)
    print(
        f"files={len(rows)} speakers={report['inventory']['speakers']} "
        f"segments={len(model_rows)} "
        f"training_max={float(training_scores.max()):.6f} "
        f"noncry_accept={pressure['non_cry_accepted']}/"
        f"{pressure['non_cry_files']}",
        flush=True,
    )
    print(f"report={OUTPUT_MD}", flush=True)


if __name__ == "__main__":
    main()
