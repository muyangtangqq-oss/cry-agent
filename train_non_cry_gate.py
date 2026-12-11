"""Train an independent high-specificity non-cry classifier.

The primary cry gate is tuned for high recall. This second model is deliberately
different (ExtraTrees) and is used only to veto likely household sounds before a
cause classifier can make a confident false prediction.

Training data:
  - cached real cry segments from three public corpora
  - cached ESC-50 non-cry segments, excluding crying_baby
  - optional hard negatives recorded through the configured microphone

Validation is grouped by source recording. Exact real-cry files used by the
external environment challenge are excluded from training.
"""
import argparse
import glob
import json
import os
import time
from collections import defaultdict

import joblib
import librosa
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from external_challenges import (
    challenge_source_files,
    environment_regression_background_files,
    environment_regression_background_names,
    is_reserved_training_source,
    validate_challenge_paths,
)
from train_combined_v2 import extract_features, segs

POS_CACHE = os.path.expanduser("~/.cache/cry-agent/train8_peak.npz")
NEG_CACHE = os.path.expanduser("~/.cache/cry-agent/cry_gate_neg.npz")
MIC_DIR = os.path.expanduser("~/.cache/cry-agent/gate_mic")
MODEL_DIR = os.path.expanduser(os.environ.get(
    "CRY_AGENT_MODEL_DIR",
    "~/.config/cry-agent/models",
))
CHALLENGE_MANIFEST = "manifests/environment_challenge_sources.json"


def make_model(seed=42, trees=260):
    return ExtraTreesClassifier(
        n_estimators=trees,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )


def non_cry_probability(model, features):
    probabilities = model.predict_proba(np.asarray(features))
    classes = [int(value) for value in model.classes_]
    return probabilities[:, classes.index(0)]


def challenge_exclusions(manifest_path):
    return challenge_source_files(manifest_path)


def load_public_data(excluded_positive_files):
    positive = np.load(POS_CACHE, allow_pickle=True)
    negative = np.load(NEG_CACHE, allow_pickle=True)
    files = positive["files"].astype(str)
    validate_challenge_paths(files)
    keep_positive = np.asarray([
        os.path.basename(path) not in excluded_positive_files
        for path in files
    ])
    excluded_backgrounds = environment_regression_background_names()
    keep_negative = np.asarray([
        os.path.basename(str(value)) not in excluded_backgrounds
        for value in negative["clip"].astype(str)
    ])
    X = np.vstack([
        positive["X"][keep_positive].astype(np.float32),
        negative["X"][keep_negative].astype(np.float32),
    ])
    y = np.r_[
        np.ones(int(keep_positive.sum()), dtype=int),
        np.zeros(int(keep_negative.sum()), dtype=int),
    ]
    groups = np.r_[
        np.char.add("cry:", files[keep_positive]),
        np.char.add("neg:", negative["clip"].astype(str)[keep_negative]),
    ]
    categories = np.r_[
        np.full(int(keep_positive.sum()), "cry", dtype=object),
        negative["category"].astype(str).astype(object)[keep_negative],
    ]
    sources = np.r_[
        positive["sources"][keep_positive].astype(str),
        np.full(int(keep_negative.sum()), "esc50", dtype=str),
    ]
    weights = np.ones(len(y), dtype=np.float64)
    return X, y, groups, categories, sources, weights


def load_mic_data(mic_dir, weight, excluded=None):
    excluded = set(excluded or ())
    meta_path = os.path.join(mic_dir, "meta.json")
    if not os.path.exists(meta_path):
        return (
            np.empty((0, 95), dtype=np.float32),
            np.empty(0, dtype=int),
            np.empty(0, dtype=str),
            np.empty(0, dtype=object),
            np.empty(0, dtype=str),
            np.empty(0, dtype=np.float64),
        )

    with open(meta_path, encoding="utf-8") as handle:
        metadata = json.load(handle)
    features, labels, groups, categories, sources = [], [], [], [], []
    for row in metadata:
        if is_reserved_training_source(row["file"], excluded):
            continue
        path = os.path.join(mic_dir, row["file"])
        if not os.path.exists(path):
            continue
        audio, _ = librosa.load(path, sr=16000, mono=True)
        for segment in segs(audio, 16000):
            feature = extract_features(segment, 16000, loudness="peak")
            if feature is None:
                continue
            features.append(feature)
            labels.append(1 if row["label"] == "cry" else 0)
            groups.append("mic:" + row["file"])
            categories.append(
                "cry" if row["label"] == "cry" else "mic_" + row["label"]
            )
            sources.append("real_mic")
    X = np.asarray(features, dtype=np.float32)
    return (
        X,
        np.asarray(labels, dtype=int),
        np.asarray(groups, dtype=str),
        np.asarray(categories, dtype=object),
        np.asarray(sources, dtype=str),
        np.full(len(labels), float(weight), dtype=np.float64),
    )


def metrics_at(y, probability_non_cry, threshold):
    reject = probability_non_cry >= threshold
    cry_reject_rate = float(reject[y == 1].mean()) if np.any(y == 1) else 0.0
    non_cry_recall = (
        float(reject[y == 0].mean()) if np.any(y == 0) else 0.0
    )
    return {
        "threshold": round(float(threshold), 4),
        "cry_reject_rate": round(cry_reject_rate, 4),
        "non_cry_recall": round(non_cry_recall, 4),
        "balanced_accuracy": round(
            ((1.0 - cry_reject_rate) + non_cry_recall) / 2.0, 4
        ),
    }


def choose_threshold(y, probability_non_cry, max_cry_reject=0.01):
    candidates = [
        metrics_at(y, probability_non_cry, threshold)
        for threshold in np.linspace(0.01, 0.99, 197)
    ]
    eligible = [
        result for result in candidates
        if result["cry_reject_rate"] <= max_cry_reject
    ]
    if eligible:
        return max(
            eligible,
            key=lambda result: (
                result["non_cry_recall"],
                -result["cry_reject_rate"],
                result["threshold"],
            ),
        )
    return max(
        candidates,
        key=lambda result: (
            result["balanced_accuracy"],
            -result["cry_reject_rate"],
        ),
    )


def grouped_oof(X, y, groups, folds, trees, seed):
    splitter = StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=seed
    )
    probabilities = np.zeros(len(y), dtype=np.float64)
    started = time.time()
    for fold, (train_index, test_index) in enumerate(
        splitter.split(X, y, groups), start=1
    ):
        model = make_model(seed=seed, trees=trees)
        model.fit(X[train_index], y[train_index])
        probabilities[test_index] = non_cry_probability(
            model, X[test_index]
        )
        print(
            f"fold {fold}/{folds} complete "
            f"({time.time() - started:.1f}s)",
            flush=True,
        )
    return probabilities


def cross_corpus_validation(X, y, sources, threshold):
    negative_cache = np.load(NEG_CACHE, allow_pickle=True)
    folds = negative_cache["fold"].astype(int)
    test_fold = int(folds.max())
    esc_indices = np.flatnonzero(sources == "esc50")
    if len(esc_indices) != len(folds):
        return None

    train_mask = np.zeros(len(y), dtype=bool)
    train_mask[(y == 1) & (sources != "dynamic")] = True
    train_mask[esc_indices[folds != test_fold]] = True
    test_mask = np.zeros(len(y), dtype=bool)
    test_mask[(y == 1) & (sources == "dynamic")] = True
    test_mask[esc_indices[folds == test_fold]] = True
    if not train_mask.any() or not test_mask.any():
        return None

    model = make_model()
    model.fit(X[train_mask], y[train_mask])
    probability = non_cry_probability(model, X[test_mask])
    y_test = y[test_mask]
    return {
        "held_out_esc_fold": test_fold,
        "auc_non_cry": round(
            float(roc_auc_score(1 - y_test, probability)), 6
        ),
        **metrics_at(y_test, probability, threshold),
    }


def category_metrics(y, probability, categories, threshold):
    result = {}
    reject = probability >= threshold
    for category in sorted(set(str(value) for value in categories)):
        if category == "cry":
            continue
        mask = np.asarray([str(value) == category for value in categories])
        if mask.any():
            result[category] = {
                "samples": int(mask.sum()),
                "recall": round(float(reject[mask].mean()), 4),
            }
    return result


def write_markdown(path, metadata):
    household = (
        "vacuum_cleaner",
        "washing_machine",
        "rain",
        "clock_tick",
        "keyboard_typing",
        "door_wood_creaks",
        "footsteps",
        "laughing",
        "mic_noise",
        "mic_speech",
        "mic_ambient",
    )
    lines = [
        "# Independent non-cry gate",
        "",
        f"Generated: {metadata['generated_at']}",
        "",
        "The second-stage classifier uses ExtraTrees, independently from the "
        "primary SVM cry gate. Validation is grouped by source recording.",
        "",
        "## Grouped out-of-fold results",
        "",
        f"- Samples: {metadata['samples']['total']} "
        f"({metadata['samples']['cry']} cry, "
        f"{metadata['samples']['non_cry']} non-cry)",
        f"- Non-cry AUC: {metadata['validation']['auc_non_cry']:.4f}",
        f"- Threshold: {metadata['threshold']:.3f}",
        f"- Cry rejection rate: "
        f"{metadata['validation']['cry_reject_rate']:.2%}",
        f"- Non-cry recall: "
        f"{metadata['validation']['non_cry_recall']:.2%}",
        f"- Maximum primary cry probability for a secondary veto: "
        f"{metadata['primary_max_cry_probability']:.2f}",
        "",
        "## Household hard-negative recall",
        "",
        "| Category | Samples | Recall |",
        "|---|---:|---:|",
    ]
    for category in household:
        row = metadata["per_category"].get(category)
        if row:
            lines.append(
                f"| `{category}` | {row['samples']} | {row['recall']:.1%} |"
            )
    lines.extend([
        "",
        "## Notes",
        "",
        "The secondary gate only vetoes when its own non-cry probability is "
        "high and the primary cry-gate probability remains below the configured "
        "upper bound. This preserves high-certainty cries.",
        "",
        "The five external cry sources and the eight ESC-50 background "
        "recordings in the environment regression suite are excluded from "
        "training, threshold selection, and the final fit. The challenge is "
        "evaluated separately by `test_environment_audio.py`.",
        "",
    ])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(
        MODEL_DIR, "non_cry_gate.joblib"
    ))
    parser.add_argument("--report", default="reports/non_cry_gate.json")
    parser.add_argument("--challenge-manifest", default=CHALLENGE_MANIFEST)
    parser.add_argument("--mic-dir", default=MIC_DIR)
    parser.add_argument("--mic-weight", type=float, default=4.0)
    parser.add_argument("--max-cry-reject", type=float, default=0.01)
    parser.add_argument("--primary-max-cry-probability", type=float,
                        default=0.60)
    parser.add_argument("--trees", type=int, default=260)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-mic", action="store_true")
    args = parser.parse_args()

    excluded = challenge_exclusions(args.challenge_manifest)
    X, y, groups, categories, sources, weights = load_public_data(excluded)
    if not args.no_mic:
        mic = load_mic_data(
            args.mic_dir, args.mic_weight, excluded=excluded
        )
        if len(mic[1]):
            X = np.vstack([X, mic[0]])
            y = np.r_[y, mic[1]]
            groups = np.r_[groups, mic[2]]
            categories = np.r_[categories, mic[3]]
            sources = np.r_[sources, mic[4]]
            weights = np.r_[weights, mic[5]]

    print(
        f"samples={len(y)} cry={int((y == 1).sum())} "
        f"non_cry={int((y == 0).sum())} features={X.shape[1]}",
        flush=True,
    )
    oof = grouped_oof(
        X, y, groups, args.folds, args.trees, args.seed
    )
    auc = float(roc_auc_score(1 - y, oof))
    chosen = choose_threshold(
        y, oof, max_cry_reject=args.max_cry_reject
    )
    if chosen["cry_reject_rate"] > args.max_cry_reject + 1e-9:
        print(
            "warning: no threshold met the requested maximum cry rejection; "
            "using the best balanced operating point",
            file=os.sys.stderr,
        )

    cross_validation = cross_corpus_validation(
        X, y, sources, chosen["threshold"]
    )
    per_category = category_metrics(
        y, oof, categories, chosen["threshold"]
    )

    model = make_model(seed=args.seed, trees=args.trees)
    model.fit(X, y, sample_weight=weights)
    model_path = os.path.abspath(os.path.expanduser(args.out))
    report_path = os.path.abspath(os.path.expanduser(args.report))
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    metadata = {
        "schema": "cry-agent-non-cry-gate-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": model_path,
        "algorithm": "ExtraTreesClassifier",
        "features": int(X.shape[1]),
        "samples": {
            "total": int(len(y)),
            "cry": int((y == 1).sum()),
            "non_cry": int((y == 0).sum()),
        },
        "excluded_challenge_positive_files": sorted(excluded),
        "excluded_environment_background_files": sorted(
            environment_regression_background_files()
        ),
        "validation": {
            "method": "StratifiedGroupKFold by source recording",
            "folds": args.folds,
            "auc_non_cry": round(auc, 6),
            **chosen,
        },
        "threshold": float(chosen["threshold"]),
        "primary_max_cry_probability": float(
            args.primary_max_cry_probability
        ),
        "per_category": per_category,
        "cross_corpus": cross_validation,
        "mic_weight": args.mic_weight if not args.no_mic else 0.0,
        "input_sources": {
            "cry": "Donate-a-Cry, InfantCry-DBL, DynamicSuperb",
            "non_cry": (
                "ESC-50 excluding crying_baby and the exact environment "
                "regression backgrounds"
            ),
            "hard_negatives": "device-recorded noise, speech and ambient clips",
        },
    }

    temporary_model = model_path + ".tmp"
    joblib.dump(model, temporary_model)
    os.replace(temporary_model, model_path)
    metadata_path = os.path.join(
        os.path.dirname(model_path), "non_cry_gate.json"
    )
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    write_markdown(path=os.path.splitext(report_path)[0] + ".md",
                   metadata=metadata)

    print(f"model={model_path}")
    print(f"metadata={metadata_path}")
    print(f"report={report_path}")
    print(
        f"AUC_non_cry={auc:.4f} threshold={chosen['threshold']:.3f} "
        f"cry_reject={chosen['cry_reject_rate']:.2%} "
        f"non_cry_recall={chosen['non_cry_recall']:.2%}"
    )
    for category in (
        "door_wood_creaks", "mic_noise", "mic_speech", "mic_ambient"
    ):
        if category in per_category:
            print(
                f"{category}={per_category[category]['recall']:.1%} "
                f"({per_category[category]['samples']} samples)"
            )


if __name__ == "__main__":
    main()
