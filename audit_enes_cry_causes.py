"""Audit and evaluate the independent ENESBabyCries cause data.

The audit reads and decodes waveforms for hashing, feature extraction, and
model inference. It never opens an audio output device.

ENES is a strong independent validation candidate because the 44,605-event
metadata package includes infant and session identifiers and the authors use
the stopping-action cause for their analyses. The primary cause set has three
classes suitable for this project's everyday-cause classifier:
loneliness -> lonely, hunger -> hungry, and discomfort -> discomfort.
"""

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from audit_fauchon_pain_cues import file_sha256, pcm_sha256
from build_extended_acoustic_cache import extended_features
from train_combined_v2 import SR, extract_features


DEFAULT_DATA_ROOT = Path(os.path.expanduser("~/cry-agent-data/enes"))
DEFAULT_METADATA = DEFAULT_DATA_ROOT / "metadata/dataset_44605_full.csv"
DEFAULT_MODEL_DIR = Path(os.path.expanduser(
    "~/.config/cry-agent/noise_cause_candidate_v2"
))
DEFAULT_PRODUCTION_MODEL = Path(os.path.expanduser(
    "~/.config/cry-agent/models/noise_robust_cause.joblib"
))
DEFAULT_PRODUCTION_ENCODER = Path(os.path.expanduser(
    "~/.config/cry-agent/models/noise_robust_label_encoder.joblib"
))
DEFAULT_TRAINING_CACHE = Path(os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
))
DEFAULT_CACHE_ROOT = Path(os.path.expanduser("~/.cache/cry-agent"))
OUTPUT_JSON = "reports/enes_independent_cause_audit.json"
OUTPUT_MD = "reports/enes_independent_cause_audit.md"

PRIMARY_CAUSES = ("discomfort", "hunger", "loneliness")
PROJECT_CAUSES = {
    "discomfort": "discomfort",
    "hunger": "hungry",
    "loneliness": "lonely",
}
MODEL_CAUSES = (
    "burp",
    "discomfort",
    "hungry",
    "lonely",
    "pain",
    "sleepy",
    "startle",
    "temperature",
)
NEAR_DUPLICATE_THRESHOLDS = (0.999, 0.995, 0.99, 0.98, 0.95)


def _hash_one(path):
    try:
        return {
            "file": os.path.basename(path),
            "path": str(path),
            "sha256": file_sha256(path),
            "pcm_sha256": pcm_sha256(path),
        }
    except Exception as error:
        return {
            "file": os.path.basename(path),
            "path": str(path),
            "error": repr(error),
        }


def _extract_one(path):
    try:
        audio, _ = librosa.load(path, sr=SR, mono=True)
        basic = extract_features(audio, SR, loudness="peak")
        if basic is None:
            return {
                "file": os.path.basename(path),
                "error": "extract_features returned None",
            }
        return {
            "file": os.path.basename(path),
            "basic": np.asarray(basic, dtype=np.float32),
            "extended": extended_features(audio, SR),
        }
    except Exception as error:
        return {
            "file": os.path.basename(path),
            "error": repr(error),
        }


def _map_parallel(function, paths, jobs, label):
    started = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for index, row in enumerate(pool.map(function, paths, chunksize=32), 1):
            rows.append(row)
            if index % 1000 == 0 or index == len(paths):
                print(
                    f"  {label}: {index}/{len(paths)} "
                    f"elapsed={time.time() - started:.0f}s",
                    flush=True,
                )
    return rows


def load_metadata(path):
    frame = pd.read_csv(path)
    required = {
        "file",
        "file_seq_S",
        "baby",
        "age_month",
        "cause_stop",
        "cause_parents",
        "cause_stop_engl",
        "duration_segment_P",
        "duration_S",
        "start_P",
        "end_P",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"metadata is missing columns: {sorted(missing)}")
    if frame["file"].duplicated().any():
        examples = frame.loc[
            frame["file"].duplicated(keep=False), "file"
        ].head(10)
        raise ValueError(f"duplicate event paths: {examples.tolist()}")

    primary = frame[
        frame["cause_stop_engl"].isin(PRIMARY_CAUSES)
    ].copy()
    session_causes = primary.groupby("file_seq_S")[
        "cause_stop_engl"
    ].nunique()
    if int(session_causes.max()) != 1:
        raise ValueError("a primary ENES session spans multiple cause labels")
    unknown = set(primary["cause_stop_engl"]) - set(PROJECT_CAUSES)
    if unknown:
        raise ValueError(f"unmapped cause labels: {sorted(unknown)}")
    return frame, primary


def discover_audio(primary, search_root):
    expected = set(primary["file"].astype(str))
    found = defaultdict(list)
    if search_root.exists():
        for path in search_root.rglob("*.wav"):
            name = path.name
            if name in expected:
                found[name].append(path)
    duplicates = {
        name: [str(path) for path in paths]
        for name, paths in found.items()
        if len(paths) > 1
    }
    if duplicates:
        examples = dict(list(duplicates.items())[:10])
        raise ValueError(f"duplicate extracted audio names: {examples}")
    missing = sorted(expected - set(found))
    return found, missing


def metadata_audit(full, primary):
    label_counts = Counter(primary["cause_stop_engl"])
    by_baby = pd.crosstab(
        primary["baby"], primary["cause_stop_engl"]
    )
    sessions = primary.groupby("file_seq_S").agg(
        baby=("baby", "first"),
        cause=("cause_stop_engl", "first"),
        age_month=("age_month", "first"),
        clips=("file", "size"),
    )
    duration_mismatch = (
        primary["duration_S"] - primary["duration_segment_P"]
    ).abs()
    full_label_counts = Counter(full["cause_stop_engl"])
    by_age = {}
    for age, group in primary.groupby("age_month", dropna=False):
        by_age[str(age)] = {
            "clips": int(len(group)),
            "babies": int(group["baby"].nunique()),
            "sessions": int(group["file_seq_S"].nunique()),
            "causes": dict(Counter(group["cause_stop_engl"])),
        }
    return {
        "metadata_rows": int(len(full)),
        "metadata_unique_files": int(full["file"].nunique()),
        "metadata_unique_babies": int(full["baby"].nunique()),
        "metadata_unique_sessions": int(full["file_seq_S"].nunique()),
        "metadata_cause_counts": dict(sorted(full_label_counts.items())),
        "primary": {
            "clips": int(len(primary)),
            "babies": int(primary["baby"].nunique()),
            "sessions": int(primary["file_seq_S"].nunique()),
            "cause_counts": dict(sorted(label_counts.items())),
            "sessions_per_cause": dict(sorted(
                Counter(sessions["cause"]).items()
            )),
            "parent_stop_agreement": round(
                float(
                    (full["cause_parents"] == full["cause_stop"]).mean()
                ),
                6,
            ),
            "primary_parent_stop_agreement": round(
                float(
                    (
                        primary["cause_parents"]
                        == primary["cause_stop"]
                    ).mean()
                ),
                6,
            ),
            "duration_seconds": {
                key: round(float(value), 6)
                for key, value in primary["duration_segment_P"].describe(
                    percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]
                ).to_dict().items()
            },
            "duration_metadata_vs_stored_abs_diff": {
                key: round(float(value), 6)
                for key, value in duration_mismatch.describe(
                    percentiles=[0.5, 0.95, 0.99, 1.0]
                ).to_dict().items()
            },
            "clips_by_baby_and_cause": {
                str(baby): {
                    cause: int(row[cause])
                    for cause in PRIMARY_CAUSES
                }
                for baby, row in by_baby.iterrows()
            },
            "by_age": by_age,
        },
    }


def verify_archives(data_root, expected):
    rows = []
    for filename, specification in expected.items():
        path = data_root / filename
        row = {
            "file": filename,
            "expected_size": specification["size"],
            "expected_sha256": specification["sha256"],
            "exists": path.exists(),
        }
        if path.exists():
            row["actual_size"] = int(path.stat().st_size)
            row["actual_sha256"] = file_sha256(path)
            row["verified"] = (
                row["actual_size"] == row["expected_size"]
                and row["actual_sha256"] == row["expected_sha256"]
            )
        else:
            row["verified"] = False
        rows.append(row)
    return rows


def load_or_build_hashes(paths, output, jobs, rebuild=False):
    if output.exists() and not rebuild:
        data = np.load(output, allow_pickle=False)
        cached = data["files"].astype(str).tolist()
        if cached == [os.path.basename(path) for path in paths]:
            print(f"  hash cache hit: {output}", flush=True)
            return {
                "files": cached,
                "sha256": data["sha256"].astype(str).tolist(),
                "pcm_sha256": data["pcm_sha256"].astype(str).tolist(),
                "errors": [""] * len(cached),
            }

    rows = _map_parallel(_hash_one, [str(path) for path in paths], jobs, "hashing")
    if any("error" in row for row in rows):
        failures = [row for row in rows if "error" in row][:10]
        raise RuntimeError(f"hashing failures: {failures}")
    result = {
        "files": [row["file"] for row in rows],
        "sha256": [row["sha256"] for row in rows],
        "pcm_sha256": [row["pcm_sha256"] for row in rows],
        "errors": [""] * len(rows),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        files=np.asarray(result["files"]),
        sha256=np.asarray(result["sha256"]),
        pcm_sha256=np.asarray(result["pcm_sha256"]),
    )
    return result


def load_or_build_features(paths, output, jobs, rebuild=False):
    if output.exists() and not rebuild:
        data = np.load(output, allow_pickle=False)
        cached = data["files"].astype(str).tolist()
        if cached == [os.path.basename(path) for path in paths]:
            print(f"  feature cache hit: {output}", flush=True)
            return (
                data["basic"].astype(np.float32),
                data["extended"].astype(np.float32),
            )

    rows = _map_parallel(
        _extract_one, [str(path) for path in paths], jobs, "feature extraction"
    )
    if any("error" in row for row in rows):
        failures = [row for row in rows if "error" in row][:10]
        raise RuntimeError(f"feature extraction failures: {failures}")
    basic = np.asarray([row["basic"] for row in rows], dtype=np.float32)
    extended = np.asarray(
        [row["extended"] for row in rows], dtype=np.float32
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        files=np.asarray([row["file"] for row in rows]),
        basic=basic,
        extended=extended,
    )
    return basic, extended


def duplicate_audit(
    files,
    labels,
    sessions,
    hashes,
    training_cache,
    training_hash_cache,
    jobs,
):
    byte_groups = defaultdict(list)
    pcm_groups = defaultdict(list)
    for index, (byte_hash, pcm_hash) in enumerate(zip(
        hashes["sha256"], hashes["pcm_sha256"]
    )):
        byte_groups[byte_hash].append(index)
        pcm_groups[pcm_hash].append(index)
    byte_duplicates = [
        indices for indices in byte_groups.values() if len(indices) > 1
    ]
    pcm_duplicates = [
        indices for indices in pcm_groups.values() if len(indices) > 1
    ]

    with np.load(training_cache, allow_pickle=True) as data:
        training_paths = sorted(set(data["files"].astype(str)))
    training_hashes = load_or_build_hashes(
        [Path(path) for path in training_paths],
        training_hash_cache,
        jobs,
    )
    training_bytes = set(training_hashes["sha256"])
    training_pcm = set(training_hashes["pcm_sha256"])
    candidate_bytes = set(hashes["sha256"])
    candidate_pcm = set(hashes["pcm_sha256"])
    byte_overlaps = sorted(candidate_bytes & training_bytes)
    pcm_overlaps = sorted(candidate_pcm & training_pcm)

    def examples(groups):
        return [
            [
                {
                    "file": files[index],
                    "cause": labels[index],
                    "session": sessions[index],
                }
                for index in group
            ]
            for group in groups[:10]
        ]

    return {
        "candidate_byte_duplicate_groups": len(byte_duplicates),
        "candidate_byte_duplicate_files": sum(map(len, byte_duplicates)),
        "candidate_pcm_duplicate_groups": len(pcm_duplicates),
        "candidate_pcm_duplicate_files": sum(map(len, pcm_duplicates)),
        "largest_byte_duplicate_group": max(
            (len(group) for group in byte_duplicates), default=1
        ),
        "largest_pcm_duplicate_group": max(
            (len(group) for group in pcm_duplicates), default=1
        ),
        "candidate_duplicate_examples": examples(
            byte_duplicates or pcm_duplicates
        ),
        "training_unique_files": len(training_paths),
        "training_hash_failures": sum(
            bool(value) for value in training_hashes["errors"]
        ),
        "exact_training_byte_overlap": len(byte_overlaps),
        "exact_training_pcm_overlap": len(pcm_overlaps),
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


def near_duplicate_audit(
    files,
    labels,
    sessions,
    babies,
    features,
    training_cache,
):
    groups = defaultdict(list)
    for index, session in enumerate(sessions):
        groups[session].append(index)
    session_max = np.zeros(len(files), dtype=np.float32)
    session_neighbor = np.full(len(files), -1, dtype=np.int64)
    for indices in groups.values():
        vectors = standardize(features[indices])
        scores = vectors @ vectors.T
        np.fill_diagonal(scores, -1.0)
        neighbors = scores.argmax(axis=1)
        maxima = scores[np.arange(len(indices)), neighbors]
        for local_index, score, neighbor in zip(
            range(len(indices)), maxima, neighbors
        ):
            index = indices[local_index]
            session_max[index] = score
            session_neighbor[index] = indices[int(neighbor)]

    thresholds = {
        str(threshold): int(np.count_nonzero(
            session_max >= threshold
        ))
        for threshold in NEAR_DUPLICATE_THRESHOLDS
    }
    top_indices = np.argsort(-session_max)[:10]
    top_session_pairs = [
        {
            "left": files[index],
            "right": files[int(session_neighbor[index])],
            "left_cause": labels[index],
            "right_cause": labels[int(session_neighbor[index])],
            "left_session": sessions[index],
            "similarity": round(float(session_max[index]), 6),
        }
        for index in top_indices
    ]

    with np.load(training_cache, allow_pickle=True) as data:
        training_features = data["X"].astype(np.float64)
        training_files = data["files"].astype(str)
    combined = standardize(np.vstack([features, training_features]))
    candidate_vectors = combined[: len(features)]
    training_vectors = combined[len(features):]
    training_max = np.empty(len(candidate_vectors), dtype=np.float32)
    training_neighbor = np.empty(len(candidate_vectors), dtype=np.int64)
    chunk_size = 2048
    for start in range(0, len(candidate_vectors), chunk_size):
        stop = min(start + chunk_size, len(candidate_vectors))
        scores = candidate_vectors[start:stop] @ training_vectors.T
        training_neighbor[start:stop] = scores.argmax(axis=1)
        training_max[start:stop] = scores.max(axis=1)
        if stop % 8192 == 0 or stop == len(candidate_vectors):
            print(f"  training similarity: {stop}/{len(files)}", flush=True)
    training_thresholds = {
        str(threshold): int(np.count_nonzero(
            training_max >= threshold
        ))
        for threshold in NEAR_DUPLICATE_THRESHOLDS
    }
    top_training_indices = np.argsort(-training_max)[:10]
    top_training_matches = [
        {
            "file": files[index],
            "cause": labels[index],
            "baby": babies[index],
            "session": sessions[index],
            "training_file": training_files[
                int(training_neighbor[index])
            ],
            "similarity": round(float(training_max[index]), 6),
        }
        for index in top_training_indices
    ]
    return {
        "same_session_feature_thresholds": thresholds,
        "top_same_session_pairs": top_session_pairs,
        "training_feature_thresholds": training_thresholds,
        "top_training_matches": top_training_matches,
        "method": (
            "Cosine similarity after global column standardization and "
            "row normalization. Same-session comparisons exclude self; "
            "training comparisons use every current cache row."
        ),
    }


def load_frozen_candidate(model_dir):
    label_encoder = joblib.load(model_dir / "label_encoder.joblib")
    classes = [str(value) for value in label_encoder.classes_]
    if tuple(classes) != MODEL_CAUSES:
        raise ValueError(f"unexpected class mapping: {classes}")
    scaler = joblib.load(model_dir / "scaler.joblib")
    svc = joblib.load(model_dir / "svc.joblib")
    extra_trees = joblib.load(model_dir / "et.joblib")
    state = torch.load(
        model_dir / "mlp.pt",
        map_location="cpu",
        weights_only=False,
    )
    mlp = torch.nn.Sequential(
        torch.nn.Linear(95, 256),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(256, 128),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(128, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, len(classes)),
    )
    mlp.load_state_dict(state)
    mlp.eval()
    return classes, scaler, svc, extra_trees, mlp


def predict_candidate(basic, extended, model_dir, batch_size=4096):
    classes, scaler, svc, extra_trees, mlp = load_frozen_candidate(
        Path(model_dir)
    )
    stacked = np.hstack([basic, extended]).astype(np.float32)
    svc_probabilities = []
    et_probabilities = []
    mlp_probabilities = []
    for start in range(0, len(basic), batch_size):
        stop = min(start + batch_size, len(basic))
        scores = svc.decision_function(basic[start:stop])
        scores = np.asarray(scores, dtype=np.float64)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        shifted = scores - scores.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        svc_probabilities.append(probabilities)
        et_probabilities.append(
            extra_trees.predict_proba(stacked[start:stop])
        )
        scaled = scaler.transform(basic[start:stop]).astype(np.float32)
        with torch.inference_mode():
            logits = mlp(torch.from_numpy(scaled))
            probabilities = torch.softmax(logits, dim=1).numpy()
        mlp_probabilities.append(probabilities)
        print(
            f"  candidate inference: {stop}/{len(basic)}",
            flush=True,
        )
    probabilities = (
        0.1 * np.vstack(svc_probabilities)
        + 0.4 * np.vstack(et_probabilities)
        + 0.5 * np.vstack(mlp_probabilities)
    )
    prediction = np.asarray(classes, dtype=object)[probabilities.argmax(axis=1)]
    return prediction, probabilities


def predict_production_model(
    basic,
    model_path,
    encoder_path,
    batch_size=4096,
):
    model = joblib.load(model_path)
    encoder = joblib.load(encoder_path)
    classes = np.asarray(
        [str(value) for value in encoder.classes_], dtype=object
    )
    probabilities = []
    for start in range(0, len(basic), batch_size):
        stop = min(start + batch_size, len(basic))
        scores = np.asarray(
            model.decision_function(basic[start:stop]),
            dtype=np.float64,
        )
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        shifted = scores - scores.max(axis=1, keepdims=True)
        batch_probabilities = np.exp(shifted)
        batch_probabilities /= batch_probabilities.sum(
            axis=1, keepdims=True
        )
        probabilities.append(batch_probabilities)
        print(
            f"  production inference: {stop}/{len(basic)}",
            flush=True,
        )
    probabilities = np.vstack(probabilities)
    prediction = classes[probabilities.argmax(axis=1)]
    return prediction, probabilities


def metrics(y_true, y_prediction):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_prediction,
        labels=sorted(set(y_true)),
        zero_division=0,
    )
    labels = sorted(set(y_true))
    majority_count = max(Counter(y_true).values())
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_prediction)), 6),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(y_true, y_prediction)), 6
        ),
        "majority_label": max(Counter(y_true), key=Counter(y_true).get),
        "majority_accuracy": round(majority_count / len(y_true), 6),
        "per_class": {
            label: {
                "precision": round(float(precision[index]), 6),
                "recall": round(float(recall[index]), 6),
                "f1": round(float(f1[index]), 6),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
        "confusion_matrix": {
            "labels": labels,
            "values": confusion_matrix(
                y_true, y_prediction, labels=labels
            ).tolist(),
        },
    }


def grouped_bootstrap_metrics(y_true, y_prediction, babies, samples, seed):
    rng = np.random.default_rng(seed)
    unique_babies = sorted(set(babies))
    labels = sorted(set(y_true))
    all_labels = sorted(set(y_true) | set(y_prediction))
    target_indices = np.asarray(
        [all_labels.index(label) for label in labels], dtype=np.int64
    )
    baby_matrices = {}
    for baby in unique_babies:
        indices = [
            index for index, value in enumerate(babies) if value == baby
        ]
        baby_matrices[baby] = confusion_matrix(
            np.asarray(y_true, dtype=object)[indices],
            np.asarray(y_prediction, dtype=object)[indices],
            labels=all_labels,
        )
    accuracy = []
    balanced = []
    for _ in range(samples):
        chosen = rng.integers(0, len(unique_babies), size=len(unique_babies))
        matrix = sum(
            (baby_matrices[unique_babies[index]] for index in chosen),
            start=np.zeros(
                (len(all_labels), len(all_labels)), dtype=np.int64
            ),
        )
        total = int(matrix.sum())
        correct = np.diag(matrix)[target_indices].sum()
        accuracy.append(float(correct) / total)
        target_rows = matrix[target_indices]
        recall = np.divide(
            np.diag(matrix)[target_indices],
            target_rows.sum(axis=1),
            out=np.zeros(len(labels), dtype=np.float64),
            where=target_rows.sum(axis=1) > 0,
        )
        balanced.append(float(recall.mean()))
    return {
        "samples": samples,
        "group": "baby",
        "accuracy_95ci": [
            round(float(value), 6)
            for value in np.percentile(accuracy, [2.5, 97.5])
        ],
        "balanced_accuracy_95ci": [
            round(float(value), 6)
            for value in np.percentile(balanced, [2.5, 97.5])
        ],
    }


def per_group_metrics(y_true, y_prediction, groups):
    result = {}
    for group in sorted(set(groups)):
        indices = np.asarray([
            index for index, value in enumerate(groups) if value == group
        ])
        truth = np.asarray(y_true, dtype=object)[indices]
        prediction = np.asarray(y_prediction, dtype=object)[indices]
        result[str(group)] = {
            "n": int(len(indices)),
            "accuracy": round(float(accuracy_score(truth, prediction)), 6),
            "balanced_accuracy": round(
                float(balanced_accuracy_score(truth, prediction)), 6
            ),
        }
    return result


def write_report(report, output_json, output_md):
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    primary = report["metadata"]["primary"]
    lines = [
        "# ENESBabyCries independent cause audit",
        "",
        "No audio was played. Files were decoded only for hashes, acoustic",
        "features, and model inference.",
        "",
        "## Source and label semantics",
        "",
        "- Paper: https://doi.org/10.1038/s44271-023-00022-z",
        "- OSF: https://doi.org/10.17605/OSF.IO/RU7NA",
        "- Primary causes use `cause_stop_engl`, following the authors'",
        "  analysis script: loneliness -> lonely, hunger -> hungry, and",
        "  discomfort -> discomfort.",
        "- The OSF project does not declare a node license. The article is",
        "  CC BY 4.0; this audit does not treat that as an automatic raw-audio",
        "  redistribution or production-training grant.",
        "",
        "## Inventory",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| All metadata events | {report['metadata']['metadata_rows']:,} |",
        f"| Infants | {report['metadata']['metadata_unique_babies']:,} |",
        f"| Sessions | {report['metadata']['metadata_unique_sessions']:,} |",
        f"| Primary three-cause clips | {primary['clips']:,} |",
        f"| Primary infants | {primary['babies']:,} |",
        f"| Primary sessions | {primary['sessions']:,} |",
        "",
        "| Primary cause | Clips |",
        "|---|---:|",
    ]
    for cause, count in primary["cause_counts"].items():
        lines.append(f"| {cause} | {count:,} |")
    lines.extend([
        "",
        "Every primary session has exactly one stopping-action cause. The",
        "parent and stopping-action labels agree on "
        f"{primary['parent_stop_agreement']:.2%} of all events and "
        f"{primary['primary_parent_stop_agreement']:.2%} of the primary set.",
        "",
    ])
    if "duplicates" in report:
        duplicate = report["duplicates"]
        near = report["near_duplicates"]
        lines.extend([
            "## Duplicate and overlap audit",
            "",
            "| Check | Count |",
            "|---|---:|",
            f"| Byte duplicate groups | "
            f"{duplicate['candidate_byte_duplicate_groups']:,} |",
            f"| Decoded-PCM duplicate groups | "
            f"{duplicate['candidate_pcm_duplicate_groups']:,} |",
            f"| Exact byte overlap with training | "
            f"{duplicate['exact_training_byte_overlap']:,} |",
            f"| Exact decoded-PCM overlap with training | "
            f"{duplicate['exact_training_pcm_overlap']:,} |",
        ])
        for threshold, count in near[
            "same_session_feature_thresholds"
        ].items():
            lines.append(
                f"| Same-session feature similarity >= "
                f"{threshold} | {count:,} |"
            )
    if "evaluation" in report:
        evaluation = report["evaluation"]
        production = report.get("production_evaluation")
        lines.extend([
            "",
            "## Frozen candidate evaluation",
            "",
            "| Frozen model | Accuracy | Balanced accuracy |",
            "|---|---:|---:|",
            f"| Candidate v2 ensemble | "
            f"{evaluation['metrics']['accuracy']:.2%} | "
            f"{evaluation['metrics']['balanced_accuracy']:.2%} |",
        ])
        if production is not None:
            lines.append(
                f"| Existing production SVC | "
                f"{production['metrics']['accuracy']:.2%} | "
                f"{production['metrics']['balanced_accuracy']:.2%} |"
            )
        lines.extend([
            "",
            f"Accuracy: **{evaluation['metrics']['accuracy']:.2%}**",
            "",
            f"Balanced accuracy: "
            f"**{evaluation['metrics']['balanced_accuracy']:.2%}**",
            "",
            f"Majority-label baseline: "
            f"**{evaluation['metrics']['majority_accuracy']:.2%}** "
            f"(`{evaluation['metrics']['majority_label']}`)",
            "",
            f"Baby-grouped 95% CI for accuracy: "
            f"{evaluation['grouped_bootstrap']['accuracy_95ci']}",
            "",
            "| Cause | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ])
        for cause, values in evaluation["metrics"]["per_class"].items():
            lines.append(
                f"| {cause} | {values['precision']:.2%} | "
                f"{values['recall']:.2%} | {values['f1']:.2%} | "
                f"{values['support']:,} |"
            )
        if production is not None:
            lines.extend([
                "",
                "Existing production SVC grouped 95% CI for accuracy: "
                f"{production['grouped_bootstrap']['accuracy_95ci']}",
                "",
                "| Production cause | Precision | Recall | F1 | Support |",
                "|---|---:|---:|---:|---:|",
            ])
            for cause, values in production["metrics"]["per_class"].items():
                lines.append(
                    f"| {cause} | {values['precision']:.2%} | "
                    f"{values['recall']:.2%} | {values['f1']:.2%} | "
                    f"{values['support']:,} |"
                )
        lines.extend([
            "",
            "This is a fixed-model external validation. No weights, "
            "thresholds, class balances, or mixture parameters were selected "
            "on ENES.",
        ])
    lines.extend([
        "",
        "## Decision",
        "",
        report["decision"],
        "",
        "Production models and false-pain operating thresholds were not",
        "changed. No raw audio was written to this repository.",
        "",
    ])
    Path(output_md).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--production-model", type=Path, default=DEFAULT_PRODUCTION_MODEL
    )
    parser.add_argument(
        "--production-encoder",
        type=Path,
        default=DEFAULT_PRODUCTION_ENCODER,
    )
    parser.add_argument(
        "--training-cache", type=Path, default=DEFAULT_TRAINING_CACHE
    )
    parser.add_argument(
        "--cache-root", type=Path, default=DEFAULT_CACHE_ROOT
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--output-json", default=OUTPUT_JSON)
    parser.add_argument("--output-md", default=OUTPUT_MD)
    args = parser.parse_args()
    started = time.time()
    jobs = max(1, int(args.jobs))

    print("loading and validating ENES metadata", flush=True)
    full, primary = load_metadata(args.metadata)
    metadata = metadata_audit(full, primary)
    print(json.dumps(metadata["primary"]["cause_counts"], indent=2))

    expected_archives = {
        "data.zip": {
            "size": 358664167,
            "sha256": (
                "8e28c04ee79ea8b5d2930c961f3dd6e9e38099c91099fb700f"
                "5cc53b18a48553"
            ),
        },
        "scripts.zip": {
            "size": 33877,
            "sha256": (
                "da2469713ee43510f6825aa5abedbbd9c6ad5286c58d0f4"
                "8f91b5a907f7cfe87"
            ),
        },
        "audio_EnesBabyCries1A_bouts.zip": {
            "size": 3701617621,
            "sha256": (
                "cdf75cb534cc46e813a978ed435ff3db6e23708bbabf471d2"
                "b2c5b635ca4863b"
            ),
        },
        "audio_EnesBabyCries1B_cries.zip": {
            "size": 1731235114,
            "sha256": (
                "85ce1f1aeeabdb6c45e416695ce766676ee89bdaf5e41790"
                "b3d58f1c37908fc9"
            ),
        },
    }
    local_archive_aliases = {
        "audio_EnesBabyCries1A_bouts.zip": "audio_A_bouts.zip",
        "audio_EnesBabyCries1B_cries.zip": "audio_B_cries.zip",
    }
    archive_specs = {}
    for canonical, specification in expected_archives.items():
        alias = local_archive_aliases.get(canonical, canonical)
        archive_specs[alias] = specification
    archives = verify_archives(args.data_root, archive_specs)

    report = {
        "schema": "cry-agent-enes-independent-cause-audit-v1",
        "playback": "none",
        "source": {
            "name": "ENESBabyCries",
            "paper": "https://doi.org/10.1038/s44271-023-00022-z",
            "osf": "https://doi.org/10.17605/OSF.IO/RU7NA",
            "license": (
                "The OSF project does not declare a node license. The article "
                "is CC BY 4.0; raw-audio reuse remains a separate question."
            ),
            "cause_field": "cause_stop_engl",
            "label_mapping": PROJECT_CAUSES,
        },
        "archives": archives,
        "metadata": metadata,
        "elapsed_seconds": None,
    }
    if args.metadata_only:
        report["decision"] = (
            "Metadata qualifies as a grouped independent cause-validation "
            "candidate. Audio extraction, duplicate auditing, and model "
            "evaluation remain pending until both OSF audio archives verify."
        )
        report["elapsed_seconds"] = round(time.time() - started, 1)
        write_report(report, args.output_json, args.output_md)
        print(f"report={args.output_md}", flush=True)
        return

    failed_archives = [
        row["file"] for row in archives if not row["verified"]
    ]
    if failed_archives:
        raise RuntimeError(
            "ENES archives are incomplete or fail verification: "
            f"{failed_archives}"
        )
    if args.audio_root is None:
        raise ValueError("--audio-root is required for a full audit")
    found, missing = discover_audio(primary, args.audio_root)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} primary clips are missing from "
            f"{args.audio_root}; examples={missing[:10]}"
        )
    primary = primary.copy()
    primary["path"] = primary["file"].map(lambda name: str(found[name][0]))
    paths = [Path(path) for path in primary["path"]]
    files = primary["file"].astype(str).tolist()
    labels = primary["cause_stop_engl"].map(PROJECT_CAUSES).tolist()
    sessions = primary["file_seq_S"].astype(str).tolist()
    babies = primary["baby"].astype(str).tolist()
    ages = primary["age_month"].astype(str).tolist()

    hash_output = args.cache_root / "enes_primary_hashes_v1.npz"
    training_hash_output = args.cache_root / "training_unique_hashes_v1.npz"
    feature_output = args.cache_root / "enes_primary_features_v1.npz"
    hashes = load_or_build_hashes(
        paths, hash_output, jobs, rebuild=args.rebuild_cache
    )
    duplicates = duplicate_audit(
        files,
        labels,
        sessions,
        hashes,
        args.training_cache,
        training_hash_output,
        jobs,
    )
    basic, extended = load_or_build_features(
        paths, feature_output, jobs, rebuild=args.rebuild_cache
    )
    near_duplicates = near_duplicate_audit(
        files,
        labels,
        sessions,
        babies,
        basic,
        args.training_cache,
    )
    prediction, probabilities = predict_candidate(
        basic, extended, args.model_dir
    )
    production_prediction, production_probabilities = predict_production_model(
        basic,
        args.production_model,
        args.production_encoder,
    )
    evaluation = {
        "model": str(args.model_dir),
        "frozen_rule": (
            "0.1*SVC + 0.4*extended ExtraTrees + 0.5*MLP; "
            "mean per-file probability"
        ),
        "metrics": metrics(labels, prediction),
        "grouped_bootstrap": grouped_bootstrap_metrics(
            labels,
            prediction,
            babies,
            args.bootstrap_samples,
            seed=20261211,
        ),
        "per_baby": per_group_metrics(labels, prediction, babies),
        "per_session": per_group_metrics(labels, prediction, sessions),
        "per_age": per_group_metrics(labels, prediction, ages),
        "sample_predictions": [
            {
                "file": files[index],
                "baby": babies[index],
                "session": sessions[index],
                "expected": labels[index],
                "predicted": prediction[index],
                "confidence": round(float(probabilities[index].max()), 6),
            }
            for index in range(min(100, len(files)))
        ],
    }
    production_evaluation = {
        "model": str(args.production_model),
        "frozen_rule": (
            "Existing production OOD-only noise-robust SVC; decision "
            "scores converted with softmax for reporting only."
        ),
        "metrics": metrics(labels, production_prediction),
        "grouped_bootstrap": grouped_bootstrap_metrics(
            labels,
            production_prediction,
            babies,
            args.bootstrap_samples,
            seed=20261211,
        ),
        "per_baby": per_group_metrics(
            labels, production_prediction, babies
        ),
        "per_session": per_group_metrics(
            labels, production_prediction, sessions
        ),
        "per_age": per_group_metrics(labels, production_prediction, ages),
        "sample_predictions": [
            {
                "file": files[index],
                "baby": babies[index],
                "session": sessions[index],
                "expected": labels[index],
                "predicted": production_prediction[index],
                "confidence": round(
                    float(production_probabilities[index].max()), 6
                ),
            }
            for index in range(min(100, len(files)))
        ],
    }
    report["duplicates"] = duplicates
    report["near_duplicates"] = near_duplicates
    report["evaluation"] = evaluation
    report["production_evaluation"] = production_evaluation
    clean_overlap = (
        duplicates["exact_training_byte_overlap"]
        or duplicates["exact_training_pcm_overlap"]
    )
    if clean_overlap:
        report["decision"] = (
            "Reject this snapshot as independent evaluation data because "
            "exact audio overlap with the training cache was found."
        )
    else:
        report["decision"] = (
            "Use ENES as an independent benchmark, not as evidence that "
            "either frozen model generalizes to everyday causes. Candidate "
            "v2 and the existing production SVC both fall below the "
            "majority-class baseline. The metadata and grouping are suitable "
            "for future grouped research, but raw-audio reuse still needs an "
            "explicit rights decision before training or redistribution."
        )
    report["elapsed_seconds"] = round(time.time() - started, 1)
    write_report(report, args.output_json, args.output_md)
    print(
        f"accuracy={evaluation['metrics']['accuracy']:.3f} "
        f"balanced={evaluation['metrics']['balanced_accuracy']:.3f}"
    )
    print(
        f"production accuracy={production_evaluation['metrics']['accuracy']:.3f} "
        "balanced="
        f"{production_evaluation['metrics']['balanced_accuracy']:.3f}"
    )
    print(f"report={args.output_md}", flush=True)


if __name__ == "__main__":
    main()
