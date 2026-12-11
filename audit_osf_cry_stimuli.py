"""Audit two public OSF infant-cry stimulus collections without playback.

The first collection contains 30 cry clips posted for a feedback-learning
experiment. The second contains five cry and five babble examples from
Freesound, assembled for a melodic-interval study. This program downloads
and checks the published OSF hashes, decodes audio only for hashes and model
features, and compares the recordings with the current training cache.

No output audio device is opened and no raw audio is written to the repository.
"""

import argparse
import json
import os
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import librosa
import numpy as np

from audit_fauchon_pain_cues import file_sha256, pcm_sha256
from audit_notunkuribd import load_training_hashes
from train_combined_v2 import SR, extract_features, segs


DATA_ROOT = Path(os.path.expanduser("~/cry-data/audit/osf_cry_stimuli"))
MANIFEST_PATH = DATA_ROOT / "manifest.json"
AUDIO_ROOT = DATA_ROOT / "audio"
OUTPUT_JSON = Path("reports/osf_cry_stimuli_source_audit.json")
OUTPUT_MD = Path("reports/osf_cry_stimuli_source_audit.md")
TRAINING_CACHE = Path(os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
))
THRESHOLDS = (0.999, 0.995, 0.99, 0.98, 0.95)
USER_AGENT = "cry-agent-source-audit/1.0"

PROJECTS = {
    "vfzh9": {
        "title": "Melodic intervals in human infant cry",
        "url": "https://osf.io/vfzh9/",
        "article_doi": "10.1177/20416695221092471",
        "expected_files": 10,
        "license": (
            "Mixed per-recording Freesound licenses: six CC0, one CC BY 3.0, "
            "one CC BY 4.0, and two CC BY-NC 4.0. The OSF node declares no "
            "separate project-level license."
        ),
        "labels": {
            "A211527": ("cry", "the_yura", "CC0"),
            "A395198": ("babble", "bvaudio", "CC0"),
            "B144473": ("cry", "panikko", "CC BY-NC 4.0"),
            "C152007": ("cry", "winsx87", "CC0"),
            "D391732": ("babble", "anendel", "CC BY-NC 4.0"),
            "E442655": ("cry", "josephvm", "CC0"),
            "F244237": ("babble", "Sauron974", "CC0"),
            "G471060": ("babble", "Islabonita", "CC0"),
            "H242119": ("cry", "renatofarabeuf", "CC BY 3.0"),
            "H271262": ("babble", "YleArkisto", "CC BY 4.0"),
        },
    },
    "kqzcm": {
        "title": (
            "The learning bias of infant cry is linked to neural activity "
            "related to feedback processing"
        ),
        "url": "https://osf.io/kqzcm/",
        "article_doi": None,
        "expected_files": 30,
        "license": "No project-level or per-file reuse license is stated.",
        "labels": {},
    },
}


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
    text = run_curl(["-fsSL", url], capture_output=True)
    return json.loads(text)


def list_osf_files(url):
    rows = []
    while url:
        page = fetch_json(url)
        for item in page.get("data", []):
            attributes = item["attributes"]
            if attributes.get("kind") == "folder":
                related = (
                    item.get("relationships", {})
                    .get("files", {})
                    .get("links", {})
                    .get("related", {})
                    .get("href")
                )
                if related:
                    rows.extend(list_osf_files(related))
                continue
            if not attributes["name"].lower().endswith(".wav"):
                continue
            rows.append({
                "file": attributes["name"],
                "size": int(attributes["size"]),
                "sha256": attributes["extra"]["hashes"]["sha256"],
                "download_url": item["links"]["download"],
            })
        url = page.get("links", {}).get("next")
    return rows


def build_manifest():
    files = []
    for project_id, project in PROJECTS.items():
        source_rows = list_osf_files(
            f"https://api.osf.io/v2/nodes/{project_id}/files/"
        )
        source_rows.sort(key=lambda row: row["file"])
        if len(source_rows) != project["expected_files"]:
            raise ValueError(
                f"{project_id}: expected {project['expected_files']} WAVs, "
                f"found {len(source_rows)}"
            )
        if len({row["file"] for row in source_rows}) != len(source_rows):
            raise ValueError(f"{project_id}: duplicate WAV filenames")
        for row in source_rows:
            stem = Path(row["file"]).stem
            if project_id == "vfzh9":
                if stem not in project["labels"]:
                    raise ValueError(f"missing Freesound metadata for {stem}")
                label, creator, file_license = project["labels"][stem]
            else:
                label, creator, file_license = "cry", None, None
            files.append({
                **row,
                "project_id": project_id,
                "project_title": project["title"],
                "project_url": project["url"],
                "article_doi": project["article_doi"],
                "project_license": project["license"],
                "label": label,
                "creator": creator,
                "file_license": file_license,
            })
    files.sort(key=lambda row: (row["project_id"], row["file"]))
    return {
        "schema": "cry-agent-osf-cry-stimuli-manifest-v1",
        "files": files,
    }


def load_manifest(offline):
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if offline:
        if not MANIFEST_PATH.is_file():
            raise FileNotFoundError(MANIFEST_PATH)
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        manifest = build_manifest()
        MANIFEST_PATH.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
    files = manifest.get("files", [])
    if len(files) != sum(
        project["expected_files"] for project in PROJECTS.values()
    ):
        raise ValueError(f"unexpected manifest file count: {len(files)}")
    return files


def download_file(row):
    destination = AUDIO_ROOT / row["project_id"] / row["file"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == row["size"]:
        status = "reused"
    else:
        temporary = destination.with_suffix(".wav.part")
        run_curl([
            "-fsSL",
            "-o",
            str(temporary),
            row["download_url"],
        ])
        if temporary.stat().st_size != row["size"]:
            actual = temporary.stat().st_size
            temporary.unlink(missing_ok=True)
            raise ValueError(
                f"{row['project_id']}/{row['file']}: expected "
                f"{row['size']} bytes, downloaded {actual}"
            )
        temporary.replace(destination)
        status = "downloaded"
    actual_sha256 = file_sha256(destination)
    if actual_sha256 != row["sha256"]:
        raise ValueError(
            f"{row['project_id']}/{row['file']}: OSF checksum mismatch"
        )
    return {
        "project_id": row["project_id"],
        "file": row["file"],
        "status": status,
    }


def ensure_audio(files, download, jobs):
    if not download:
        missing = [
            row for row in files
            if not (
                AUDIO_ROOT / row["project_id"] / row["file"]
            ).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} audio files are missing; rerun with --download"
            )
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        results = list(pool.map(download_file, files))
    return dict(Counter(row["status"] for row in results))


def hash_and_featurize(row):
    path = AUDIO_ROOT / row["project_id"] / row["file"]
    try:
        audio, sample_rate = librosa.load(path, sr=SR, mono=True)
        features = []
        for segment_index, segment in enumerate(segs(audio, sample_rate)):
            feature = extract_features(
                segment,
                sample_rate,
                loudness="peak",
            )
            if feature is not None:
                features.append((
                    segment_index,
                    feature.astype(np.float32),
                ))
        return {
            "project_id": row["project_id"],
            "file": row["file"],
            "sha256": file_sha256(path),
            "pcm_sha256": pcm_sha256(path),
            "original_sample_rate": int(librosa.get_samplerate(path)),
            "duration_seconds": round(len(audio) / sample_rate, 6),
            "peak_amplitude": round(float(np.max(np.abs(audio))), 6),
            "features": features,
        }
    except Exception as error:
        return {
            "project_id": row["project_id"],
            "file": row["file"],
            "error": repr(error),
            "features": [],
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


def training_feature_matches(features, rows):
    with np.load(TRAINING_CACHE, allow_pickle=True) as data:
        training_features = data["X"].astype(np.float64)
        training_files = data["files"].astype(str)
        training_labels = data["y"].astype(str)
        training_sources = data["sources"].astype(str)
    combined = standardize(np.vstack([features, training_features]))
    candidate_vectors = combined[: len(features)]
    reference_vectors = combined[len(features) :]
    maxima = np.empty(len(candidate_vectors), dtype=np.float32)
    neighbors = np.empty(len(candidate_vectors), dtype=np.int64)
    for start in range(0, len(candidate_vectors), 512):
        stop = min(start + 512, len(candidate_vectors))
        scores = candidate_vectors[start:stop] @ reference_vectors.T
        neighbors[start:stop] = scores.argmax(axis=1)
        maxima[start:stop] = scores.max(axis=1)
    top = []
    for index in np.argsort(-maxima)[:20]:
        neighbor = int(neighbors[index])
        top.append({
            "candidate": rows[index]["file"],
            "project_id": rows[index]["project_id"],
            "candidate_label": rows[index]["label"],
            "training_file": training_files[neighbor],
            "training_label": training_labels[neighbor],
            "training_source": training_sources[neighbor],
            "similarity": round(float(maxima[index]), 6),
        })
    return maxima, top


def internal_matches(features, rows, limit=20):
    vectors = standardize(features)
    file_keys = np.asarray([
        f"{row['project_id']}/{row['file']}" for row in rows
    ])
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
    seen_files = set()
    for index in np.argsort(-best_scores):
        neighbor = int(best_indices[index])
        file_pair = tuple(sorted((
            file_keys[int(index)],
            file_keys[neighbor],
        )))
        if file_pair in seen_files:
            continue
        seen_files.add(file_pair)
        top.append({
            "left": rows[index]["file"],
            "left_project": rows[index]["project_id"],
            "left_label": rows[index]["label"],
            "right": rows[neighbor]["file"],
            "right_project": rows[neighbor]["project_id"],
            "right_label": rows[neighbor]["label"],
            "similarity": round(float(best_scores[index]), 6),
        })
        if len(top) == limit:
            break
    return best_scores, top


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
        "# Public OSF infant-cry stimuli audit",
        "",
        "No audio was played. WAV files were downloaded and decoded only for",
        "metadata, hashes, and frozen acoustic-feature comparison.",
        "",
        "| Project | Files | Cry | Babble | Minutes | License |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for project_id, summary in inventory["projects"].items():
        lines.append(
            f"| {project_id} | {summary['file_count']:,} | "
            f"{summary['labels'].get('cry', 0):,} | "
            f"{summary['labels'].get('babble', 0):,} | "
            f"{summary['duration_seconds'] / 60:.2f} | "
            f"{PROJECTS[project_id]['license']} |"
        )
    lines.extend([
        "",
        "| Check | Count |",
        "|---|---:|",
        f"| WAV files | {inventory['files']:,} |",
        f"| Candidate 2-second segments | {inventory['segments']:,} |",
        f"| Internal byte-duplicate files | "
        f"{overlap['internal_byte_duplicate_files']:,} |",
        f"| Internal PCM-duplicate files | "
        f"{overlap['internal_pcm_duplicate_files']:,} |",
        f"| Exact training byte matches | "
        f"{overlap['training_byte_matches']:,} |",
        f"| Exact training PCM matches | "
        f"{overlap['training_pcm_matches']:,} |",
        f"| Filename matches to training | "
        f"{overlap['training_filename_matches']:,} |",
        "",
        "| Feature similarity | Different-file internal matches | "
        "Training matches |",
        "|---:|---:|---:|",
    ])
    for threshold in THRESHOLDS:
        key = str(threshold)
        lines.append(
            f"| at least {key} | "
            f"{near['internal_matches_at_threshold'][key]:,} | "
            f"{near['training_matches_at_threshold'][key]:,} |"
        )
    lines.extend([
        "",
        "Both projects expose public WAVs but neither publishes a child or",
        "session identifier. The `kqzcm` project supplies no raw-audio reuse",
        "license and no independent file-level labels beyond the folder title.",
        "The `vfzh9` examples mix individual CC0, attribution, and",
        "non-commercial Freesound licenses, while the OSF project itself does",
        "not declare a project-level reuse license. The cry/babble labels are",
        "source-title categories rather than cry causes or clinical pain.",
        "",
        "Decision: **not eligible for independent cause or pain evaluation,",
        "and not formal infant-grouped non-cry evaluation.** They remain",
        "useful only for exploratory duplicate and domain-stress analysis.",
        "",
        "Production models and false-pain thresholds were not changed. No raw",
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

    print("[1/5] Loading public OSF manifest", flush=True)
    files = load_manifest(args.offline)
    statuses = ensure_audio(files, args.download, args.jobs)

    print("[2/5] Decoding, hashing, and extracting features", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        decoded = list(pool.map(
            hash_and_featurize,
            files,
            chunksize=1,
        ))
    failures = [row for row in decoded if row.get("error")]
    if failures:
        raise RuntimeError(f"decode/hash/feature failures: {failures[:3]}")
    metadata = {
        (row["project_id"], row["file"]): row for row in files
    }
    feature_rows = []
    features = []
    for row in decoded:
        for segment_index, feature in row.pop("features"):
            feature_rows.append({
                **metadata[(row["project_id"], row["file"])],
                "segment_index": segment_index,
            })
            features.append(feature)
    features = np.asarray(features, dtype=np.float64)
    if not len(features):
        raise ValueError("no model features extracted")

    training = load_training_hashes()
    byte_matches = [
        row for row in decoded
        if row["sha256"] in training["byte_hashes"]
    ]
    pcm_matches = [
        row for row in decoded
        if row["pcm_sha256"] in training["pcm_hashes"]
    ]
    filename_matches = [
        row for row in decoded
        if row["file"] in training["basenames"]
    ]
    byte_groups = defaultdict(list)
    pcm_groups = defaultdict(list)
    for row in decoded:
        byte_groups[row["sha256"]].append(
            f"{row['project_id']}/{row['file']}"
        )
        pcm_groups[row["pcm_sha256"]].append(
            f"{row['project_id']}/{row['file']}"
        )
    byte_duplicates = [
        values for values in byte_groups.values() if len(values) > 1
    ]
    pcm_duplicates = [
        values for values in pcm_groups.values() if len(values) > 1
    ]

    print("[3/5] Comparing internal model-feature matches", flush=True)
    internal_scores, top_internal = internal_matches(
        features,
        feature_rows,
    )

    print("[4/5] Comparing model features with training cache", flush=True)
    training_scores, top_training = training_feature_matches(
        features,
        feature_rows,
    )

    projects = {}
    decoded_by_key = {
        (row["project_id"], row["file"]): row for row in decoded
    }
    for project_id, project in PROJECTS.items():
        project_files = [
            row for row in files if row["project_id"] == project_id
        ]
        project_decoded = [
            row for row in decoded if row["project_id"] == project_id
        ]
        projects[project_id] = {
            "title": project["title"],
            "url": project["url"],
            "article_doi": project["article_doi"],
            "file_count": len(project_files),
            "labels": dict(sorted(Counter(
                row["label"] for row in project_files
            ).items())),
            "duration_seconds": round(sum(
                row["duration_seconds"] for row in project_decoded
            ), 6),
            "sample_rates": dict(sorted(Counter(
                row["original_sample_rate"] for row in project_decoded
            ).items())),
            "files": [
                {
                    "file": row["file"],
                    "label": row["label"],
                    "creator": row["creator"],
                    "file_license": row["file_license"],
                    "size": row["size"],
                    "sha256": row["sha256"],
                    "duration_seconds": decoded_by_key[
                        (project_id, row["file"])
                    ]["duration_seconds"],
                    "original_sample_rate": decoded_by_key[
                        (project_id, row["file"])
                    ]["original_sample_rate"],
                }
                for row in project_files
            ],
        }

    report = {
        "schema": "cry-agent-osf-cry-stimuli-audit-v1",
        "playback": "none",
        "scope": (
            "Public OSF WAV downloads, checksum validation, offline decoding, "
            "hashes, and frozen acoustic-feature comparison. No output audio "
            "device was opened."
        ),
        "download": statuses,
        "inventory": {
            "files": len(files),
            "bytes": sum(row["size"] for row in files),
            "segments": len(feature_rows),
            "projects": projects,
        },
        "training_overlap": {
            "training_recordings": training["reference_recordings"],
            "internal_byte_duplicate_groups": len(byte_duplicates),
            "internal_byte_duplicate_files": sum(
                map(len, byte_duplicates)
            ),
            "internal_pcm_duplicate_groups": len(pcm_duplicates),
            "internal_pcm_duplicate_files": sum(
                map(len, pcm_duplicates)
            ),
            "training_byte_matches": len(byte_matches),
            "training_pcm_matches": len(pcm_matches),
            "training_filename_matches": len(filename_matches),
            "byte_match_examples": [
                f"{row['project_id']}/{row['file']}"
                for row in byte_matches[:20]
            ],
            "pcm_match_examples": [
                f"{row['project_id']}/{row['file']}"
                for row in pcm_matches[:20]
            ],
        },
        "near_duplicates": {
            "internal_matches_at_threshold": threshold_counts(
                internal_scores
            ),
            "training_matches_at_threshold": threshold_counts(
                training_scores
            ),
            "highest_internal_similarity": round(
                float(internal_scores.max()), 6
            ),
            "highest_training_similarity": round(
                float(training_scores.max()), 6
            ),
            "top_internal_matches": top_internal,
            "top_training_matches": top_training,
        },
        "decision": {
            "public_audio": True,
            "independent_grouping_available": False,
            "cause_labels_available": False,
            "clinical_pain_labels_available": False,
            "production_training_candidate": False,
            "formal_external_evaluation_candidate": False,
            "exploratory_domain_stress_only": True,
            "reason": (
                "Neither project publishes infant/session identifiers or "
                "cause/pain labels. kqzcm has no raw-audio license; vfzh9 "
                "uses mixed per-file Freesound licenses, including "
                "non-commercial files, without a separate OSF project license."
            ),
        },
        "elapsed_seconds": None,
    }
    report["elapsed_seconds"] = round(time.time() - started, 1)

    print("[5/5] Writing report", flush=True)
    write_report(report)
    print(
        f"files={len(files)} segments={len(feature_rows)} "
        f"byte_overlap={len(byte_matches)} pcm_overlap={len(pcm_matches)} "
        f"training_max={float(training_scores.max()):.6f}",
        flush=True,
    )
    print(f"report={OUTPUT_MD}", flush=True)


if __name__ == "__main__":
    main()
