"""Evaluate perceived pain expression on Fauchon stimuli without playback.

This is deliberately an external, non-clinical stress test. The package has
two pitch-resynthesized stimuli for each of 40 infant-context groups, so all
metrics are first aggregated by ``baby_id + bath/vaccine`` rather than counting
the 80 files or 6,400 adult responses as independent recordings.
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from scipy.stats import pearsonr, spearmanr

os.environ["CRY_AGENT_CRY_GATE"] = "0"
os.environ["CRY_AGENT_NON_CRY_GATE"] = "0"
os.environ["CRY_AGENT_NOISE_ROBUST_CAUSE"] = "1"

from audit_fauchon_pain_cues import SOURCE_ROOT, parse_stimulus
from audio_inference import CryAudioClassifier

OUTPUT_JSON = "reports/fauchon_pain_cues_eval.json"
OUTPUT_MD = "reports/fauchon_pain_cues_eval.md"
DEFAULT_MODEL_DIRS = [
    os.path.expanduser("~/.config/cry-agent/models"),
    os.path.expanduser(
        "~/.config/cry-agent/"
        "models_noise_robust_pain_v3_capped4_painanchor100_pain5x_wash5x"
    ),
]


def binary_metrics(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    prediction = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        labels, prediction, labels=[0, 1]
    ).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(labels, prediction)), 4
        ),
        "accuracy": round(float(np.mean(labels == prediction)), 4),
        "precision": round(
            float(precision_score(labels, prediction, zero_division=0)), 4
        ),
        "recall": round(
            float(recall_score(labels, prediction, zero_division=0)), 4
        ),
        "f1": round(
            float(f1_score(labels, prediction, zero_division=0)), 4
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def graded_score_summary(labels, scores):
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    return {
        "pearson": round(float(pearsonr(labels, scores).statistic), 4),
        "spearman": round(float(spearmanr(labels, scores).statistic), 4),
    }


def load_stimuli():
    package = (
        Path(SOURCE_ROOT).expanduser()
        / "extracted"
        / "Fauchon_BabyCriesIRMpain"
    )
    audio_root = package / "BabyCries"
    metadata_path = package / "OpenData" / "behavioral_data.csv"
    frame = pd.read_csv(metadata_path, sep=";", skipinitialspace=True)
    frame.columns = [column.strip() for column in frame.columns]
    group_ratings = (
        frame.groupby(
            ["baby_id", "cry_context", "pitch"], as_index=False
        )
        .rating.agg(["count", "mean", "median", "std"])
        .reset_index()
    )
    rating_lookup = {
        (int(row.baby_id), str(row.cry_context), int(row.pitch)): {
            "response_count": int(row["count"]),
            "mean": float(row["mean"]),
            "median": float(row["median"]),
            "std": float(row["std"]),
        }
        for _, row in group_ratings.iterrows()
    }
    stimuli = []
    for path in sorted(audio_root.glob("*.wav")):
        stimulus = parse_stimulus(path)
        if stimulus is None:
            continue
        stimulus["adult_pain_rating"] = rating_lookup[
            (
                stimulus["baby_id"],
                stimulus["cry_context"],
                stimulus["pitch"],
            )
        ]
        stimuli.append(stimulus)
    if len(stimuli) != 80:
        raise ValueError(f"expected 80 stimuli, found {len(stimuli)}")
    return stimuli


def predict_without_thresholds(classifier, path):
    classifier.reset_session()
    audio, sample_rate = librosa.load(path, sr=None)
    raw_features = []
    for segment in classifier._segments(audio, sample_rate):
        feature = classifier._extract_features(segment, sample_rate)
        if feature is not None:
            raw_features.append(feature)
    if not raw_features:
        raise ValueError(f"no usable segments: {path}")
    normalized, _ = classifier._normalize_features(raw_features)
    primary = np.mean([
        classifier._model_probabilities(
            classifier.pipeline, np.asarray([feature])
        )[0]
        for feature in normalized
    ], axis=0)
    primary_index = int(np.argmax(primary))
    result = {
        "primary_cause": classifier.classes[primary_index],
        "primary_confidence": round(float(primary[primary_index]), 6),
        "primary_pain_probability": (
            round(float(primary[classifier.classes.index("pain")]), 6)
            if "pain" in classifier.classes else None
        ),
        "noise_robust_cause": None,
        "noise_robust_confidence": None,
        "noise_robust_pain_probability": None,
    }
    if classifier.noise_robust_cause is not None:
        noise_classes = [
            str(label) for label in classifier.noise_robust_encoder.classes_
        ]
        noise = np.mean([
            classifier._model_probabilities(
                classifier.noise_robust_cause, np.asarray([feature])
            )[0]
            for feature in raw_features
        ], axis=0)
        noise_index = int(np.argmax(noise))
        result.update({
            "noise_robust_cause": noise_classes[noise_index],
            "noise_robust_confidence": round(float(noise[noise_index]), 6),
            "noise_robust_pain_probability": (
                round(float(noise[noise_classes.index("pain")]), 6)
                if "pain" in noise_classes else None
            ),
        })
    return result


def evaluate_model(model_dir, stimuli):
    model_dir = Path(model_dir).expanduser()
    classifier = CryAudioClassifier(
        model_path=model_dir / "cry_classifier.joblib",
        label_encoder_path=model_dir / "label_encoder.joblib",
        ood_enabled=False,
    )
    rows = []
    for index, stimulus in enumerate(stimuli, start=1):
        result = predict_without_thresholds(
            classifier, stimulus["path"]
        )
        rows.append({
            **stimulus,
            **result,
        })
        if index % 10 == 0:
            print(
                f"  {model_dir.name}: {index}/{len(stimuli)}",
                flush=True,
            )

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row)
    if len(grouped) != 40 or any(len(items) != 2 for items in grouped.values()):
        raise ValueError("expected 40 groups with two pitch versions")

    summary_rows = []
    available_model_names = ["primary"]
    if all(
        row["noise_robust_pain_probability"] is not None
        for row in rows
    ):
        available_model_names.append("noise_robust")
    for group, items in sorted(grouped.items()):
        first = items[0]
        adult_rating = float(np.mean([
            item["adult_pain_rating"]["mean"] for item in items
        ]))
        primary = float(np.mean([
            item["primary_pain_probability"] for item in items
        ]))
        summary_row = {
            "group": group,
            "baby_id": first["baby_id"],
            "cry_context": first["cry_context"],
            "adult_pain_rating_mean": adult_rating,
            "primary_pain_probability": primary,
            "primary_pitch_delta": abs(
                items[0]["primary_pain_probability"]
                - items[1]["primary_pain_probability"]
            ),
            "primary_pain_votes": sum(
                item["primary_cause"] == "pain" for item in items
            ),
        }
        if "noise_robust" in available_model_names:
            summary_row.update({
                "noise_robust_pain_probability": float(np.mean([
                    item["noise_robust_pain_probability"]
                    for item in items
                ])),
                "noise_robust_pitch_delta": abs(
                    items[0]["noise_robust_pain_probability"]
                    - items[1]["noise_robust_pain_probability"]
                ),
                "noise_robust_pain_votes": sum(
                    item["noise_robust_cause"] == "pain"
                    for item in items
                ),
            })
        summary_rows.append(summary_row)

    vaccine_context = np.asarray([
        row["cry_context"] == "vaccine" for row in summary_rows
    ], dtype=int)
    moderate_pain = np.asarray([
        row["adult_pain_rating_mean"] >= 2.0 for row in summary_rows
    ], dtype=int)
    adult_ratings = np.asarray([
        row["adult_pain_rating_mean"] for row in summary_rows
    ], dtype=float)
    metrics = {}
    for model_name in available_model_names:
        scores = np.asarray([
            row[f"{model_name}_pain_probability"]
            for row in summary_rows
        ], dtype=float)
        metrics[model_name] = {
            "vaccine_vs_bath": binary_metrics(vaccine_context, scores),
            "adult_moderate_or_extreme": binary_metrics(
                moderate_pain, scores
            ),
            "continuous_adult_rating": graded_score_summary(
                adult_ratings, scores
            ),
            "bath_false_pain_rate": round(
                float(np.mean(scores[vaccine_context == 0] >= 0.5)), 4
            ),
            "vaccine_context_pain_rate": round(
                float(np.mean(scores[vaccine_context == 1] >= 0.5)), 4
            ),
            "mean_absolute_pitch_delta": round(
                float(np.mean([
                    row[f"{model_name}_pitch_delta"]
                    for row in summary_rows
                ])),
                4,
            ),
        }

    return {
        "model_dir": str(model_dir.resolve()),
        "model_files": sorted(
            path.name for path in model_dir.glob("*.joblib")
        ),
        "stimulus_rows": rows,
        "grouped_rows": summary_rows,
        "metrics": metrics,
        "available_paths": available_model_names,
        "label_counts": {
            "groups": len(summary_rows),
            "bath_groups": int(np.sum(vaccine_context == 0)),
            "vaccine_groups": int(np.sum(vaccine_context == 1)),
            "adult_rating_below_2": int(np.sum(moderate_pain == 0)),
            "adult_rating_at_least_2": int(np.sum(moderate_pain == 1)),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        action="append",
        dest="model_dirs",
        help="Model directory; repeat to evaluate multiple candidates.",
    )
    parser.add_argument("--output-json", default=OUTPUT_JSON)
    parser.add_argument("--output-md", default=OUTPUT_MD)
    args = parser.parse_args()
    started = time.time()
    model_dirs = args.model_dirs or DEFAULT_MODEL_DIRS
    stimuli = load_stimuli()
    results = [
        evaluate_model(model_dir, stimuli)
        for model_dir in model_dirs
    ]
    report = {
        "schema": "cry-agent-fauchon-pain-cues-eval-v1",
        "playback": "none",
        "source_doi": "10.5281/zenodo.12517397",
        "paper_doi": "10.1097/j.pain.0000000000003914",
        "label_semantics": (
            "Adult perceptual ratings of pain expression, not clinical "
            "pain diagnosis."
        ),
        "evaluation_unit": "baby_id + bath/vaccine group",
        "grouped_samples": 40,
        "stimuli": 80,
        "models": results,
        "limitations": [
            "The two pitch-resynthesized files per group are averaged and never counted as independent samples.",
            "Vaccine versus bath is a context proxy, not a clinical pain label.",
            "Adult rating 2 or 3 is perceived pain expression, not verified nociception.",
            "The upstream recordings behind the resynthesis are not publicly identified by hash.",
            "These metrics cannot replace grouped clinical pain validation.",
        ],
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        "# Fauchon perceived-pain stress test",
        "",
        "No audio was played. The classifier reads waveform samples only.",
        "",
        "This is not clinical validation. Fauchon provides adult judgments of",
        "pain expression for pitch-resynthesized cries. The 80 stimuli are",
        "aggregated into 40 infant-context groups before scoring.",
        "",
        "| Model | Evaluation | AUC | Balanced accuracy | Precision | Recall |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for result in results:
        model_name = Path(result["model_dir"]).name
        for path_name, label in (
            ("vaccine_vs_bath", "Vaccine vs bath context"),
            (
                "adult_moderate_or_extreme",
                "Adult rating >= 2 vs < 2",
            ),
        ):
            metric = result["metrics"]["primary"][path_name]
            lines.append(
                f"| {model_name} primary | {label} | "
                f"{metric['roc_auc']:.2f} | "
                f"{metric['balanced_accuracy']:.1%} | "
                f"{metric['precision']:.1%} | {metric['recall']:.1%} |"
            )
            if "noise_robust" in result["available_paths"]:
                metric = result["metrics"]["noise_robust"][path_name]
                lines.append(
                    f"| {model_name} noise robust | {label} | "
                    f"{metric['roc_auc']:.2f} | "
                    f"{metric['balanced_accuracy']:.1%} | "
                    f"{metric['precision']:.1%} | {metric['recall']:.1%} |"
                )
    lines.extend([
        "",
        "| Model | Path | Bath false-pain | Vaccine pain | Rating Spearman | Pitch delta |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for result in results:
        model_name = Path(result["model_dir"]).name
        for path_name in result["available_paths"]:
            label = path_name.replace("_", " ")
            metric = result["metrics"][path_name]
            lines.append(
                f"| {model_name} | {label} | "
                f"{metric['bath_false_pain_rate']:.1%} | "
                f"{metric['vaccine_context_pain_rate']:.1%} | "
                f"{metric['continuous_adult_rating']['spearman']:.3f} | "
                f"{metric['mean_absolute_pitch_delta']:.3f} |"
            )
    lines.extend([
        "",
        "The dataset can diagnose domain sensitivity and pitch stability.",
        "It cannot establish clinical pain accuracy and must not be used as",
        "a production promotion gate or as 80 independent labeled samples.",
        "",
    ])
    os.makedirs(os.path.dirname(args.output_md), exist_ok=True)
    with open(args.output_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    for result in results:
        primary = result["metrics"]["primary"]["vaccine_vs_bath"]
        message = (
            f"{Path(result['model_dir']).name}: "
            f"primary AUC={primary['roc_auc']:.3f}"
        )
        if "noise_robust" in result["available_paths"]:
            noise = result["metrics"]["noise_robust"]["vaccine_vs_bath"]
            message += f" noise AUC={noise['roc_auc']:.3f}"
        print(message)
    print(f"report={args.output_md}")


if __name__ == "__main__":
    main()
