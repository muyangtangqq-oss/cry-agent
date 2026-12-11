"""Audit public household-sound archives as cry false-trigger stress sets.

The script reads WAV/FLAC/OGG entries directly from ZIP archives, computes
byte and decoded-PCM hashes, checks overlap with the training cache, extracts
95-dimensional model features, and applies the existing frozen primary and
secondary gates. Audio is decoded in memory; no output device is opened and no
raw archive content is copied into the repository.
"""

import argparse
import hashlib
import io
import json
import os
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import librosa
import numpy as np
import soundfile as sf

from train_combined_v2 import SR, extract_features, segs


ROOT = Path(os.path.expanduser("~/cry-agent-data/source_audits"))
TRAINING_CACHE = Path(os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
))
TRAINING_HASHES = Path(os.path.expanduser(
    "~/.cache/cry-agent/training_unique_hashes_v1.npz"
))
CRY_GATE_MODEL = Path(os.path.expanduser(
    "~/.config/cry-agent/models/cry_gate.joblib"
))
CRY_GATE_METADATA = Path(os.path.expanduser(
    "~/.config/cry-agent/models/cry_gate.json"
))
NON_CRY_GATE_MODEL = Path(os.path.expanduser(
    "~/.config/cry-agent/models/non_cry_gate.joblib"
))
NON_CRY_GATE_METADATA = Path(os.path.expanduser(
    "~/.config/cry-agent/models/non_cry_gate.json"
))
OUTPUT_JSON = Path("reports/public_false_trigger_source_audit.json")
OUTPUT_MD = Path("reports/public_false_trigger_source_audit.md")
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg"}
THRESHOLDS = (0.999, 0.995, 0.99, 0.98, 0.95)

SOURCES = {
    "tut_development": {
        "path": (
            ROOT
            / "tut_rare_sound_2017"
            / "development.source_data_events.zip"
        ),
        "expected_size": 639_119_477,
        "expected_md5": "dc4b7eb77078b4cf1b670c6362679473",
        "url": "https://doi.org/10.5281/zenodo.401395",
        "license": "non-commercial terms; source includes Freesound events",
        "labels": (
            "Event-level baby cry, female scream, glass, gunshot, alarm, and "
            "other rare-sound classes"
        ),
    },
    "tut_evaluation": {
        "path": (
            ROOT
            / "tut_rare_sound_2017"
            / "evaluation.source_data_events.zip"
        ),
        "expected_size": 139_074_956,
        "expected_md5": "5c037df9c1012411a1f2c1325fe20163",
        "url": "https://doi.org/10.5281/zenodo.1160455",
        "license": "non-commercial terms; source includes Freesound events",
        "labels": (
            "Event-level baby cry, female scream, glass, gunshot, alarm, and "
            "other rare-sound classes"
        ),
    },
    "csibe": {
        "path": ROOT / "csibe" / "csibe_raw_20180508.zip",
        "expected_size": 333_234_151,
        "expected_md5": "a625fa505e87e547f647c8c0cbf1c41f",
        "url": "https://doi.org/10.5281/zenodo.1243714",
        "license": "CC BY 4.0",
        "labels": (
            "Bedroom and household sound classes including baby cry; no cause, "
            "clinical-pain, infant, or session labels"
        ),
    },
}


def file_md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def audio_entries(archive):
    return [
        info
        for info in archive.infolist()
        if not info.is_dir()
        and Path(info.filename).suffix.casefold() in AUDIO_SUFFIXES
    ]


def source_class(filename):
    parents = [
        part.casefold()
        for part in Path(filename).parts[:-1]
        if part not in ("", ".", "..")
    ]
    for part in reversed(parents):
        if part not in ("audio", "wav", "data", "events", "source_data"):
            return part
    return Path(filename).stem.casefold()


def decode_and_features(payload, max_segments=20):
    audio, sample_rate = sf.read(
        io.BytesIO(payload),
        dtype="float32",
        always_2d=False,
    )
    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("empty or non-finite audio")
    canonical = np.ascontiguousarray(audio, dtype="<f4")
    digest = hashlib.sha256()
    digest.update(str(int(sample_rate)).encode("ascii"))
    digest.update(b"\0")
    digest.update(canonical.tobytes())
    duration_seconds = len(audio) / sample_rate
    if sample_rate != SR:
        audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=SR,
            res_type="soxr_hq",
        )
    features = []
    for segment in segs(audio, SR)[:max_segments]:
        feature = extract_features(segment, SR, loudness="peak")
        if feature is not None:
            features.append(feature.astype(np.float32))
    return {
        "pcm_sha256": digest.hexdigest(),
        "sample_rate": int(sample_rate),
        "duration_seconds": round(duration_seconds, 6),
        "features": features,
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


def threshold_counts(values):
    return {
        str(threshold): int(np.count_nonzero(values >= threshold))
        for threshold in THRESHOLDS
    }


def probability_for_class(model, features, label):
    probabilities = model.predict_proba(np.asarray(features))
    classes = [int(value) for value in model.classes_]
    return probabilities[:, classes.index(label)]


def load_training():
    with np.load(TRAINING_CACHE, allow_pickle=True) as cache:
        features = cache["X"].astype(np.float32)
        files = cache["files"].astype(str)
        sources = cache["sources"].astype(str)
    by_basename = defaultdict(list)
    for path in sorted(set(files)):
        by_basename[Path(path).name].append(path)
    with np.load(TRAINING_HASHES, allow_pickle=True) as hashes:
        by_byte = defaultdict(list)
        by_pcm = defaultdict(list)
        for name, byte_hash, pcm_hash in zip(
            hashes["files"].astype(str),
            hashes["sha256"].astype(str),
            hashes["pcm_sha256"].astype(str),
        ):
            for path in by_basename.get(name, []):
                by_byte[byte_hash].append(path)
                by_pcm[pcm_hash].append(path)
    return {
        "features": features,
        "files": files,
        "sources": sources,
        "by_byte": by_byte,
        "by_pcm": by_pcm,
    }


def load_gates():
    cry_model = joblib.load(CRY_GATE_MODEL)
    non_cry_model = joblib.load(NON_CRY_GATE_MODEL)
    with open(CRY_GATE_METADATA, encoding="utf-8") as handle:
        cry_meta = json.load(handle)
    with open(NON_CRY_GATE_METADATA, encoding="utf-8") as handle:
        non_cry_meta = json.load(handle)
    return {
        "cry_model": cry_model,
        "non_cry_model": non_cry_model,
        "cry_threshold": float(
            (cry_meta.get("cv") or {}).get(
                "threshold", cry_meta["threshold"]
            )
        ),
        "non_cry_threshold": float(non_cry_meta["threshold"]),
        "non_cry_primary_max": float(
            non_cry_meta["primary_max_cry_probability"]
        ),
    }


def evaluate_file(row, features, gates):
    cry_probability = probability_for_class(
        gates["cry_model"], features, 1
    )
    non_cry_probability = probability_for_class(
        gates["non_cry_model"], features, 0
    )
    cry_score = float(np.mean(cry_probability))
    non_cry_score = float(np.mean(non_cry_probability))
    primary_rejected = cry_score < gates["cry_threshold"]
    secondary_rejected = (
        non_cry_score >= gates["non_cry_threshold"]
        and cry_score < gates["non_cry_primary_max"]
    )
    return {
        **row,
        "segments": len(features),
        "cry_probability": round(cry_score, 6),
        "non_cry_probability": round(non_cry_score, 6),
        "primary_rejected": bool(primary_rejected),
        "secondary_rejected": bool(secondary_rejected),
        "accepted": bool(not primary_rejected and not secondary_rejected),
    }


def audit_source(key, config, training, gates, max_files):
    path = Path(config["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    md5 = file_md5(path)
    if size != config["expected_size"]:
        raise ValueError(f"{key} size {size} != {config['expected_size']}")
    if md5 != config["expected_md5"]:
        raise ValueError(f"{key} md5 {md5} != {config['expected_md5']}")

    raw_hashes = {}
    entries = []
    with zipfile.ZipFile(path) as archive:
        infos = audio_entries(archive)
        by_class = defaultdict(list)
        for info in infos:
            payload = archive.read(info)
            digest = sha256(payload)
            raw_hashes[info.filename] = digest
            by_class[source_class(info.filename)].append(info)
        sampled_infos = []
        for label, items in sorted(by_class.items()):
            items = sorted(items, key=lambda item: item.filename)
            if max_files and len(items) > max_files:
                indices = np.linspace(
                    0, len(items) - 1, max_files, dtype=int
                )
                items = [items[index] for index in indices]
            sampled_infos.extend(items)

        rows = []
        feature_rows = []
        failures = []
        for index, info in enumerate(sampled_infos, start=1):
            try:
                payload = archive.read(info)
                decoded = decode_and_features(payload)
                row = {
                    "file": info.filename,
                    "class": source_class(info.filename),
                    "sha256": sha256(payload),
                    "pcm_sha256": decoded["pcm_sha256"],
                    "sample_rate": decoded["sample_rate"],
                    "duration_seconds": decoded["duration_seconds"],
                    "features": decoded["features"],
                }
                if row["features"]:
                    rows.append(row)
                    feature_rows.extend(row["features"])
            except Exception as error:
                failures.append({
                    "file": info.filename,
                    "error": repr(error),
                })
            if index % 250 == 0:
                print(f"{key}: decoded {index}/{len(sampled_infos)}", flush=True)

    candidate_bytes = set(raw_hashes.values())
    candidate_pcm = {row["pcm_sha256"] for row in rows}
    evaluable = []
    for row in rows:
        evaluable.append(evaluate_file(
            {key: value for key, value in row.items() if key != "features"},
            row["features"],
            gates,
        ))
    candidate_features = np.asarray(feature_rows, dtype=np.float32)
    reference_features = training["features"]
    combined = standardize(np.vstack([
        candidate_features,
        reference_features,
    ]))
    similarity = (
        combined[: len(candidate_features)]
        @ combined[len(candidate_features):].T
    )
    nearest = similarity.argmax(axis=1)
    nearest_scores = similarity[np.arange(len(similarity)), nearest]

    by_class = defaultdict(list)
    for row in evaluable:
        by_class[row["class"]].append(row)
    class_metrics = {}
    for label, values in sorted(by_class.items()):
        class_metrics[label] = {
            "files": len(values),
            "primary_rejected": sum(
                row["primary_rejected"] for row in values
            ),
            "secondary_rejected": sum(
                row["secondary_rejected"] for row in values
            ),
            "accepted": sum(row["accepted"] for row in values),
            "acceptance_rate": round(
                sum(row["accepted"] for row in values) / len(values), 6
            ),
        }
    non_cry_labels = {
        label: values
        for label, values in by_class.items()
        if "cry" not in label
    }
    non_cry_values = [
        row for values in non_cry_labels.values() for row in values
    ]
    return {
        "inventory": {
            "archive_bytes": size,
            "archive_md5": md5,
            "audio_files": len(infos),
            "decoded_and_feature_audited_files": len(evaluable),
            "feature_segments": len(candidate_features),
            "classes": dict(sorted(Counter(
                source_class(info.filename) for info in infos
            ).items())),
        },
        "overlap": {
            "internal_byte_duplicate_files": (
                len(raw_hashes) != len(set(raw_hashes.values()))
                and len(raw_hashes) - len(set(raw_hashes.values()))
            ),
            "exact_training_byte_files": len(
                candidate_bytes & set(training["by_byte"])
            ),
            "exact_training_pcm_files": len(
                candidate_pcm & set(training["by_pcm"])
            ),
            "feature_segments_at_threshold": threshold_counts(
                nearest_scores
            ),
        },
        "frozen_gate_pressure": {
            "files": len(evaluable),
            "accepted": sum(row["accepted"] for row in evaluable),
            "accepted_rate": round(
                sum(row["accepted"] for row in evaluable)
                / max(1, len(evaluable)),
                6,
            ),
            "non_cry_files": len(non_cry_values),
            "non_cry_accepted": sum(
                row["accepted"] for row in non_cry_values
            ),
            "non_cry_acceptance_rate": round(
                sum(row["accepted"] for row in non_cry_values)
                / max(1, len(non_cry_values)),
                6,
            ),
            "by_class": class_metrics,
        },
        "decode_failures": failures[:20],
        "decode_failure_count": len(failures),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-files-per-class",
        type=int,
        default=500,
        help="deterministic cap; use 0 for every event file",
    )
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=OUTPUT_MD)
    args = parser.parse_args()
    started = time.time()

    training = load_training()
    gates = load_gates()
    report = {
        "schema": "cry-agent-public-false-trigger-audit-v1",
        "playback": "none",
        "scope": (
            "Offline archive decoding, hashes, 95-dimensional features, and "
            "frozen primary/secondary gate scores. No output audio device was "
            "opened and no raw audio was written into the repository."
        ),
        "gate": {
            "primary_model": str(CRY_GATE_MODEL),
            "primary_threshold": gates["cry_threshold"],
            "secondary_model": str(NON_CRY_GATE_MODEL),
            "secondary_threshold": gates["non_cry_threshold"],
            "secondary_primary_max": gates["non_cry_primary_max"],
        },
        "sources": {},
    }
    for key, config in SOURCES.items():
        print(f"auditing {key}", flush=True)
        report["sources"][key] = {
            **{
                field: config[field]
                for field in ("url", "license", "labels")
            },
            **audit_source(
                key,
                config,
                training,
                gates,
                args.max_files_per_class,
            ),
        }
    report["elapsed_seconds"] = round(time.time() - started, 1)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Public false-trigger source audit",
        "",
        "No audio was played. ZIP entries were decoded in memory for hashes and",
        "frozen model scoring only.",
        "",
        "| Source | Audio files | Audited | Exact training PCM overlap | "
        "Accepted as cry | Non-cry accepted |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, source in report["sources"].items():
        inventory = source["inventory"]
        gates_report = source["frozen_gate_pressure"]
        lines.append(
            f"| {key} | {inventory['audio_files']:,} | "
            f"{inventory['decoded_and_feature_audited_files']:,} | "
            f"{source['overlap']['exact_training_pcm_files']:,} | "
            f"{gates_report['accepted_rate']:.2%} | "
            f"{gates_report['non_cry_acceptance_rate']:.2%} |"
        )
    lines.extend([
        "",
        "These sources provide household and event-detection labels, not",
        "event-level cry causes, clinical pain grades, infant IDs, or sessions.",
        "They are suitable only for false-trigger pressure testing. Model and",
        "production thresholds were not changed.",
        "",
    ])
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"report={args.output_md}", flush=True)


if __name__ == "__main__":
    main()
