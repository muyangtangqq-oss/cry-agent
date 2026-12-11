"""Audit the public listener-classification infant vocalization stimuli.

The Figshare download page is protected by an AWS WAF challenge, but its
public OAI-PMH METS record exposes the verified file identifiers. This script
uses that metadata endpoint to download the 237 WAV files, then performs
offline hashing, duplicate checks, acoustic fingerprinting, and overlap checks
against the current training cache.

No output audio device is opened anywhere in this script.
"""

import argparse
import json
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import librosa
import numpy as np

from audit_fauchon_pain_cues import file_sha256, pcm_sha256
from audit_notunkuribd import load_training_hashes
from train_combined_v2 import SR, extract_features, segs


DATA_ROOT = Path(os.path.expanduser(
    "~/cry-agent-data/figshare_listener_classification"
))
METADATA_PATH = DATA_ROOT / "oai_mets.xml"
MANIFEST_PATH = DATA_ROOT / "manifest.json"
AUDIO_ROOT = DATA_ROOT / "audio"
OUTPUT_JSON = Path("reports/listener_classification_source_audit.json")
OUTPUT_MD = Path("reports/listener_classification_source_audit.md")
TRAINING_CACHE = Path(os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
))

OAI_URL = "https://api.figshare.com/v2/oai"
ARTICLE_ID = "7461989"
DATASET_DOI = "10.6084/m9.figshare.7461989.v1"
DATASET_URL = (
    "https://figshare.com/articles/media/"
    "Listener_Classification_Stimuli/7461989"
)
METS_NS = "http://www.loc.gov/METS/"
XLINK_NS = "http://www.w3.org/1999/xlink"
DC_NS = "http://purl.org/dc/elements/1.1/"

EXPECTED_FILES = 237
EXPECTED_BYTES = 65_393_212
THRESHOLDS = (0.999, 0.995, 0.99, 0.98, 0.95)
LABEL_RE = re.compile(
    r"^(Vowel|Growl|Squeal|Raspberry|Whisper|Laugh|Cry)"
    r"([0-9]+)Month([0-9]+)\.wav$"
)
USER_AGENT = "cry-agent-source-audit/1.0"


def run_curl(arguments, capture_output=False):
    command = [
        "curl",
        "--connect-timeout",
        "15",
        "--max-time",
        "120",
        "--retry",
        "4",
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


def fetch_metadata(offline):
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if offline:
        if not METADATA_PATH.is_file():
            raise FileNotFoundError(METADATA_PATH)
        return
    run_curl(
        [
            "-fsSL",
            "--get",
            "--data-urlencode",
            "verb=GetRecord",
            "--data-urlencode",
            "metadataPrefix=mets",
            "--data-urlencode",
            f"identifier=oai:figshare.com:article/{ARTICLE_ID}",
            "-o",
            str(METADATA_PATH),
            OAI_URL,
        ]
    )
    if b"<mets:mets" not in METADATA_PATH.read_bytes():
        raise ValueError("Figshare OAI response did not contain METS metadata")


def parse_metadata():
    root = ET.parse(METADATA_PATH).getroot()
    entries = []
    for node in root.findall(f".//{{{METS_NS}}}file"):
        locator = node.find(f"{{{METS_NS}}}FLocat")
        if locator is None:
            raise ValueError(f"file {node.attrib} has no URL locator")
        entries.append({
            "file_id": node.attrib["ID"].removeprefix("file-"),
            "size": int(node.attrib["SIZE"]),
            "download_url": locator.attrib[f"{{{XLINK_NS}}}href"],
        })
    rights = [
        (node.text or "").strip()
        for node in root.findall(f".//{{{DC_NS}}}rights")
        if (node.text or "").strip()
    ]
    if len(entries) != EXPECTED_FILES:
        raise ValueError(
            f"expected {EXPECTED_FILES} WAV files, found {len(entries)}"
        )
    total_size = sum(entry["size"] for entry in entries)
    if total_size != EXPECTED_BYTES:
        raise ValueError(
            f"expected {EXPECTED_BYTES} bytes, found {total_size}"
        )
    if rights != ["CC BY 4.0"]:
        raise ValueError(f"unexpected rights metadata: {rights}")
    if len({entry["file_id"] for entry in entries}) != len(entries):
        raise ValueError("METS metadata contains duplicate file identifiers")
    return entries


def safe_remote_name(header):
    if not header:
        raise ValueError("download response did not expose a filename")
    match = re.search(r'filename="?([^";]+)"?', header)
    value = match.group(1) if match else header
    name = Path(value).name
    if not name.lower().endswith(".wav"):
        raise ValueError(f"unexpected remote filename: {name}")
    return name


def resolve_name(entry):
    headers = run_curl(
        [
            "-sS",
            "-I",
            "--max-redirs",
            "0",
            entry["download_url"],
        ],
        capture_output=True,
    )
    match = re.search(
        r"(?im)^x-filename:\s*(.+?)\s*$",
        headers,
    )
    filename = safe_remote_name(
        match.group(1)
        if match
        else next(
            (
                line.split(":", 1)[1].strip()
                for line in headers.splitlines()
                if line.lower().startswith("content-disposition:")
            ),
            "",
        )
    )
    return {
        **entry,
        "filename": filename,
    }


def resolve_names(entries, jobs):
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        rows = list(pool.map(resolve_name, entries))
    names = [row["filename"] for row in rows]
    if len(names) != len(set(names)):
        duplicates = sorted(
            name for name, count in Counter(names).items() if count > 1
        )
        raise ValueError(f"duplicate remote filenames: {duplicates[:10]}")
    return rows


def load_or_create_manifest(entries, jobs):
    if MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if (
            manifest.get("dataset_doi") == DATASET_DOI
            and len(manifest.get("files", [])) == EXPECTED_FILES
            and sum(row["size"] for row in manifest["files"])
            == EXPECTED_BYTES
        ):
            return manifest["files"]
    print("resolving 237 public WAV names from OAI metadata", flush=True)
    rows = resolve_names(entries, jobs)
    manifest = {
        "dataset_doi": DATASET_DOI,
        "metadata_url": OAI_URL,
        "files": rows,
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return rows


def download_file(row):
    destination = AUDIO_ROOT / row["filename"]
    if destination.is_file() and destination.stat().st_size == row["size"]:
        return {"file": row["filename"], "status": "reused"}
    temporary = destination.with_suffix(".wav.part")
    run_curl(
        [
            "-fsSL",
            "-o",
            str(temporary),
            row["download_url"],
        ]
    )
    written = temporary.stat().st_size
    if written != row["size"]:
        temporary.unlink(missing_ok=True)
        raise ValueError(
            f"{row['filename']}: expected {row['size']} bytes, "
            f"downloaded {written}"
        )
    temporary.replace(destination)
    return {"file": row["filename"], "status": "downloaded"}


def ensure_audio(manifest, jobs):
    AUDIO_ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        results = list(pool.map(download_file, manifest))
    failures = [row for row in results if row.get("error")]
    if failures:
        raise RuntimeError(f"WAV download failures: {failures[:3]}")
    return results


def parse_label(filename):
    match = LABEL_RE.match(filename)
    if not match:
        raise ValueError(f"unexpected stimulus filename: {filename}")
    label, instance, month = match.groups()
    return {
        "label": label,
        "instance": int(instance),
        "month": int(month),
    }


def hash_and_featurize(row):
    path = AUDIO_ROOT / row["filename"]
    try:
        audio, sample_rate = librosa.load(path, sr=SR, mono=True)
        original_rate = int(librosa.get_samplerate(path))
        extracted = []
        for segment_index, segment in enumerate(segs(audio, sample_rate)):
            feature = extract_features(
                segment,
                sample_rate,
                loudness="peak",
            )
            if feature is not None:
                extracted.append((segment_index, feature))
        return {
            "file": row["filename"],
            "sha256": file_sha256(path),
            "pcm_sha256": pcm_sha256(path),
            "duration_seconds": round(len(audio) / sample_rate, 6),
            "original_sample_rate": original_rate,
            "segments": extracted,
        }
    except Exception as error:
        return {
            "file": row["filename"],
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


def top_internal_matches(similarity, rows, limit=12):
    best_indices = similarity.argmax(axis=1)
    best_scores = similarity[np.arange(len(similarity)), best_indices]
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
            "left_label": left["label"],
            "right": right["file"],
            "right_label": right["label"],
            "same_label": left["label"] == right["label"],
            "similarity": round(float(similarity[pair]), 6),
        })
        if len(output) == limit:
            break
    return output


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
    chunk_size = 512
    for start in range(0, len(candidate_vectors), chunk_size):
        stop = min(start + chunk_size, len(candidate_vectors))
        scores = candidate_vectors[start:stop] @ reference_vectors.T
        neighbors[start:stop] = scores.argmax(axis=1)
        maxima[start:stop] = scores.max(axis=1)
    top = []
    for index in np.argsort(-maxima)[:12]:
        neighbor = int(neighbors[index])
        top.append({
            "candidate": rows[index]["file"],
            "candidate_label": rows[index]["label"],
            "training_file": training_files[neighbor],
            "training_label": training_labels[neighbor],
            "training_source": training_sources[neighbor],
            "similarity": round(float(maxima[index]), 6),
        })
    return maxima, top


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
        "# Listener Classification Stimuli source audit",
        "",
        "No audio was played. WAV files were downloaded and decoded only for",
        "metadata, hashes, and acoustic fingerprints.",
        "",
        f"- Dataset: {DATASET_URL}",
        f"- DOI: https://doi.org/{DATASET_DOI}",
        "- License: CC BY 4.0",
        "- Labels: infant vocal type, including cry",
        "",
        "## Inventory",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| WAV files | {inventory['wav_files']:,} |",
        f"| Total bytes | {inventory['total_bytes']:,} |",
        f"| Cry files | {inventory['label_counts'].get('Cry', 0):,} |",
        f"| Non-cry vocal-type files | {inventory['noncry_files']:,} |",
        f"| Audio duration (hours) | "
        f"{inventory['audio_hours']:.4f} |",
        f"| Candidate 2-second segments | "
        f"{inventory['candidate_segments']:,} |",
        f"| Distinct age months | {len(inventory['months']):,} |",
        "",
        "### Label inventory",
        "",
        "| Label | Files |",
        "|---|---:|",
    ]
    for label, count in inventory["label_counts"].items():
        lines.append(f"| {label} | {count:,} |")
    lines.extend([
        "",
        "### Source-rate inventory",
        "",
        "| Source sample rate | Files |",
        "|---|---:|",
    ])
    for rate, count in inventory["sample_rates"].items():
        lines.append(f"| {rate:,} Hz | {count:,} |")
    lines.extend([
        "",
        "## Duplicate and overlap audit",
        "",
        "| Check | Count |",
        "|---|---:|",
        f"| Internal exact byte-duplicate files | "
        f"{overlap['internal_byte_duplicate_files']:,} |",
        f"| Internal exact PCM-duplicate files | "
        f"{overlap['internal_pcm_duplicate_files']:,} |",
        f"| Exact training byte matches | "
        f"{overlap['training_byte_matches']:,} |",
        f"| Exact training PCM matches | "
        f"{overlap['training_pcm_matches']:,} |",
        f"| Filename matches to training | "
        f"{overlap['training_filename_matches']:,} |",
        "",
        "| Feature similarity | Candidate segments | Against training |",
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
        "## Decision",
        "",
        "The archive is independently sourced and licensed, but the public",
        "filenames do not contain an infant or session identifier. The",
        "description reports ten participating infants without publishing a",
        "file-to-infant manifest. It therefore cannot support a defensible",
        "infant-grouped cause, pain, or formal non-cry evaluation.",
        "",
        "The `Cry` label is an adult listener's perceptual judgment of",
        "uncontrollable crying, not a clinical-pain label or a cry-cause",
        "diagnosis. This set is useful only as an exploratory vocal-type and",
        "false-trigger stress source after exact and near-duplicate filtering.",
        "",
        "The production cause models and false-pain threshold were not",
        "changed. No raw audio was written to this repository.",
        "",
    ])
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    started = time.time()

    print("[1/5] Fetching and validating OAI metadata", flush=True)
    fetch_metadata(args.offline)
    entries = parse_metadata()
    manifest = load_or_create_manifest(entries, args.jobs)

    print("[2/5] Downloading 237 public WAV files", flush=True)
    download_rows = ensure_audio(manifest, args.jobs)
    status_counts = Counter(row["status"] for row in download_rows)
    files = sorted(path for path in AUDIO_ROOT.glob("*.wav"))
    if len(files) != EXPECTED_FILES:
        raise ValueError(f"expected {EXPECTED_FILES} WAVs, found {len(files)}")

    base_rows = []
    for path in files:
        base_rows.append({
            "file": path.name,
            "path": str(path),
            **parse_label(path.name),
        })

    print("[3/5] Decoding, hashing, and extracting features", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        decoded = list(pool.map(
            hash_and_featurize,
            base_rows,
            chunksize=1,
        ))
    failures = [row for row in decoded if row.get("error")]
    if failures:
        raise RuntimeError(f"decode/hash/feature failures: {failures[:3]}")

    by_file = {row["file"]: row for row in base_rows}
    feature_rows = []
    features = []
    for row in decoded:
        metadata = by_file[row["file"]]
        for segment_index, feature in row["segments"]:
            feature_rows.append({
                **metadata,
                "segment_index": segment_index,
            })
            features.append(feature)
    features = np.asarray(features, dtype=np.float64)
    if len(features) == 0:
        raise ValueError("no candidate model features extracted")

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
        byte_groups[row["sha256"]].append(row["file"])
        pcm_groups[row["pcm_sha256"]].append(row["file"])
    byte_duplicate_groups = [
        values for values in byte_groups.values() if len(values) > 1
    ]
    pcm_duplicate_groups = [
        values for values in pcm_groups.values() if len(values) > 1
    ]

    print("[4/5] Comparing internal and training fingerprints", flush=True)
    similarity = standardize(features) @ standardize(features).T
    np.fill_diagonal(similarity, -1.0)
    internal_scores = similarity.max(axis=1)
    training_scores, top_training = training_feature_matches(
        features,
        feature_rows,
    )
    near = {
        "internal_matches_at_threshold": threshold_counts(internal_scores),
        "training_matches_at_threshold": threshold_counts(training_scores),
        "top_internal_matches": top_internal_matches(
            similarity,
            feature_rows,
        ),
        "top_training_matches": top_training,
    }

    label_counts = Counter(row["label"] for row in base_rows)
    months = Counter(row["month"] for row in base_rows)
    sample_rates = Counter(
        row["original_sample_rate"] for row in decoded
    )
    report = {
        "schema": "cry-agent-listener-classification-audit-v1",
        "playback": "none",
        "scope": (
            "Official OAI-PMH metadata, public WAV downloads, offline "
            "decoding, hashes, and model-feature comparison. No output audio "
            "device was opened."
        ),
        "source": {
            "name": "Listener Classification Stimuli",
            "doi": f"https://doi.org/{DATASET_DOI}",
            "url": DATASET_URL,
            "metadata_url": OAI_URL,
            "license": "CC BY 4.0",
            "label_semantics": (
                "Adult listener-assigned infant vocal type: vowel, growl, "
                "squeal, raspberry, whisper, laugh, or cry."
            ),
        },
        "download": {
            "oai_metadata_sha256": file_sha256(METADATA_PATH),
            "downloaded": status_counts["downloaded"],
            "reused": status_counts["reused"],
            "verified_bytes": sum(row["size"] for row in manifest),
        },
        "inventory": {
            "wav_files": len(base_rows),
            "total_bytes": sum(row["size"] for row in manifest),
            "noncry_files": len(base_rows) - label_counts["Cry"],
            "label_counts": dict(sorted(label_counts.items())),
            "months": sorted(months),
            "files_by_month": {
                str(month): count for month, count in sorted(months.items())
            },
            "sample_rates": {
                str(rate): count
                for rate, count in sorted(sample_rates.items())
            },
            "candidate_segments": len(feature_rows),
            "audio_hours": round(
                sum(row["duration_seconds"] for row in decoded) / 3600,
                6,
            ),
            "files": base_rows,
        },
        "training_overlap": {
            "training_recordings": training["reference_recordings"],
            "internal_byte_duplicate_groups": len(byte_duplicate_groups),
            "internal_byte_duplicate_files": sum(
                map(len, byte_duplicate_groups)
            ),
            "internal_pcm_duplicate_groups": len(pcm_duplicate_groups),
            "internal_pcm_duplicate_files": sum(
                map(len, pcm_duplicate_groups)
            ),
            "training_byte_matches": len(byte_matches),
            "training_pcm_matches": len(pcm_matches),
            "training_filename_matches": len(filename_matches),
            "byte_match_examples": [
                row["file"] for row in byte_matches[:12]
            ],
            "pcm_match_examples": [
                row["file"] for row in pcm_matches[:12]
            ],
        },
        "near_duplicates": near,
        "decision": {
            "independent_source": True,
            "public_audio": True,
            "reuse_license_declared": True,
            "infant_grouping_available": False,
            "formal_grouped_evaluation_candidate": False,
            "cause_training_candidate": False,
            "pain_evaluation_candidate": False,
            "exploratory_vocal_type_stress_candidate": True,
            "reason": (
                "Labels are adult-perceived vocal types, not cry causes or "
                "clinical pain. Ten participating infants are reported, but "
                "no public file-to-infant or session mapping is available."
            ),
        },
        "limitations": [
            "The public filenames encode vocal type, instance, and age month, but not infant identity.",
            "The audit cannot verify whether the ten reported infants are balanced across labels.",
            "Repeated vocalizations from one infant cannot be grouped for leakage-safe evaluation.",
            "Adult listener labels are perceptual judgments rather than clinical assessments or physiological causes.",
            "The source is restricted to exploratory vocal-type and false-trigger stress use.",
        ],
        "elapsed_seconds": None,
    }
    report["elapsed_seconds"] = round(time.time() - started, 1)
    print("[5/5] Writing report", flush=True)
    write_report(report)
    print(
        f"files={len(base_rows)} segments={len(feature_rows)} "
        f"byte_overlap={len(byte_matches)} pcm_overlap={len(pcm_matches)} "
        f"training_max={float(training_scores.max()):.6f}",
        flush=True,
    )
    print(f"report={OUTPUT_MD}", flush=True)


if __name__ == "__main__":
    main()
