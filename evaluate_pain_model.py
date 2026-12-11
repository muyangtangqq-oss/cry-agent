"""Describe a cause model on pain-focused clean and mixed-audio suites.

The external 12-file household-noise suite is evaluation-only. Clean and
background-held-out metrics are descriptive because a final model may already
have seen their source recordings. Use ``test_clinical_pain.py`` for the
case-disjoint generalization decision. Audio is decoded for features only;
nothing is played.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from test_low_snr_pain import PAIN_CACHE as LOW_SNR_PAIN_CACHE
from train_noise_robust_cause import ENV_DIR, ENV_MANIFEST, predict_file


def resolve_model(model_dir):
    names = (
        (
            "noise_robust_cause.joblib",
            "noise_robust_label_encoder.joblib",
        ),
        ("cry_classifier.joblib", "label_encoder.joblib"),
    )
    for model_name, encoder_name in names:
        model_path = Path(model_dir) / model_name
        encoder_path = Path(model_dir) / encoder_name
        if model_path.is_file() and encoder_path.is_file():
            return joblib.load(model_path), joblib.load(encoder_path)
    raise FileNotFoundError(f"no complete model pair in {model_dir}")


def segment_metrics(
    model,
    x,
    text_labels,
    classes,
    use_probability=True,
):
    if use_probability:
        probabilities = model.predict_proba(x)
    else:
        scores = np.asarray(model.decision_function(x))
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        scores = scores - scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
    prediction_indices = probabilities.argmax(axis=1)
    label_to_index = {
        str(label): index for index, label in enumerate(classes)
    }
    truth = np.asarray([
        label_to_index[str(label)] for label in text_labels
    ])
    pain_index = label_to_index["pain"]
    non_pain = truth != pain_index
    return probabilities, {
        "samples": int(len(truth)),
        "accuracy": round(float(
            accuracy_score(truth, prediction_indices)
        ), 4),
        "balanced_accuracy": round(float(
            balanced_accuracy_score(truth, prediction_indices)
        ), 4),
        "pain_recall": round(float(np.mean(
            prediction_indices[~non_pain] == pain_index
        )), 4),
        "false_pain_rate": (
            round(float(np.mean(
                prediction_indices[non_pain] == pain_index
            )), 4)
            if np.any(non_pain)
            else None
        ),
        "predictions": dict(Counter(
            str(classes[index]) for index in prediction_indices
        )),
    }


def recording_metrics(probabilities, files, classes):
    by_file = defaultdict(list)
    for index, path in enumerate(files):
        by_file[path].append(index)
    pain_index = list(classes).index("pain")
    rows = []
    for path, indices in sorted(by_file.items()):
        probability = probabilities[indices].mean(axis=0)
        rows.append({
            "file": Path(path).name,
            "predicted": str(classes[int(probability.argmax())]),
            "pain_probability": round(float(probability[pain_index]), 4),
        })
    return {
        "recordings": len(rows),
        "pain_recall": round(float(np.mean([
            row["predicted"] == "pain" for row in rows
        ])), 4),
        "mean_pain_probability": round(float(np.mean([
            row["pain_probability"] for row in rows
        ])), 4),
        "predictions": dict(Counter(row["predicted"] for row in rows)),
        "rows": rows,
    }


def clean_cache_metrics(model, classes, path, use_probability=True):
    data = np.load(path, allow_pickle=True)
    x = data["X"].astype(np.float32)
    y = data["y"].astype(str)
    sources = data["sources"].astype(str)
    files = data["files"].astype(str)
    probabilities, overall = segment_metrics(
        model,
        x,
        y,
        classes,
        use_probability=use_probability,
    )
    by_source = {}
    for source in sorted(set(sources)):
        index = sources == source
        source_probability = probabilities[index]
        source_text = y[index]
        source_y = np.asarray([
            list(classes).index(label) for label in source_text
        ])
        predicted = source_probability.argmax(axis=1)
        pain_index = list(classes).index("pain")
        non_pain = source_y != pain_index
        source_result = {
            "samples": int(index.sum()),
            "recordings": int(len(set(files[index]))),
            "accuracy": round(float(
                accuracy_score(source_y, predicted)
            ), 4),
            "pain_recall": None,
            "false_pain_rate": (
                round(float(np.mean(
                    predicted[non_pain] == pain_index
                )), 4)
                if np.any(non_pain)
                else None
            ),
            "predictions": dict(Counter(
                str(classes[value]) for value in predicted
            )),
        }
        if np.any(~non_pain):
            source_result["pain_recall"] = round(float(np.mean(
                predicted[~non_pain] == pain_index
            )), 4)
        if source in {"ifpalvd", "ccbysa4_aux", "ccbysa4_fiveclass"}:
            pain_segments = source_text == "pain"
            source_result["recording_pain"] = recording_metrics(
                source_probability[pain_segments],
                files[index][pain_segments].tolist(),
                classes,
            )
        by_source[source] = source_result
    return {
        "cache": os.path.abspath(os.path.expanduser(path)),
        "segments": overall,
        "sources": by_source,
        "source_recordings_seen_by_model": True,
    }


def noise_cache_metrics(model, classes, path, use_probability=True):
    if not os.path.isfile(os.path.expanduser(path)):
        return {"available": False, "cache": str(path)}
    data = np.load(os.path.expanduser(path), allow_pickle=True)
    x = data["validation_x"].astype(np.float32)
    metadata = data["validation_meta"].tolist()
    y = [row["label"] for row in metadata]
    _, metrics = segment_metrics(
        model,
        x,
        y,
        classes,
        use_probability=use_probability,
    )
    return {
        "available": True,
        "cache": os.path.abspath(os.path.expanduser(path)),
        "background_split": "fold 3",
        "source_recordings_seen_by_final_model": True,
        **metrics,
    }


def low_snr_metrics(model, classes, path, use_probability=True):
    if not os.path.isfile(os.path.expanduser(path)):
        return {"available": False, "cache": str(path)}
    data = np.load(os.path.expanduser(path), allow_pickle=True)
    x = data["X"].astype(np.float32)
    metadata = data["meta"].tolist()
    _, metrics = segment_metrics(
        model,
        x,
        ["pain"] * len(metadata),
        classes,
        use_probability=use_probability,
    )
    by_snr = {}
    for snr in sorted(set(float(row["snr_db"]) for row in metadata)):
        index = np.asarray([
            float(row["snr_db"]) == snr for row in metadata
        ])
        _, result = segment_metrics(
            model,
            x[index],
            ["pain"] * int(index.sum()),
            classes,
            use_probability=use_probability,
        )
        by_snr[str(snr)] = result
    return {
        "available": True,
        "cache": os.path.abspath(os.path.expanduser(path)),
        "source_recordings_seen_by_final_model": True,
        **metrics,
        "by_snr": by_snr,
    }


def external_metrics(model, classes, use_probability=True):
    with open(ENV_MANIFEST, encoding="utf-8") as handle:
        items = [
            row for row in json.load(handle)["files"]
            if row["kind"] == "cry_mix"
        ]
    rows = []
    for item in items:
        predicted, confidence, probabilities = predict_file(
            model,
            list(classes),
            os.path.join(ENV_DIR, item["file"]),
            use_probability=use_probability,
        )
        rows.append({
            "file": item["file"],
            "expected": item["expected_cause"],
            "predicted": predicted,
            "correct": predicted == item["expected_cause"],
            "confidence": round(float(confidence), 4),
            "pain_probability": round(
                float(probabilities.get("pain", 0.0)), 4
            ),
        })
    pain_rows = [row for row in rows if row["expected"] == "pain"]
    return {
        "direct_correct": sum(row["correct"] for row in rows),
        "direct_total": len(rows),
        "pain_correct": sum(row["correct"] for row in pain_rows),
        "pain_total": len(pain_rows),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument(
        "--cache",
        default=os.path.expanduser(
            "~/.cache/cry-agent/train8_peak_pain_v3.npz"
        ),
    )
    parser.add_argument(
        "--noise-cache",
        default=os.path.expanduser(
            "~/.cache/cry-agent/noise_robust_cause_pain_v2.npz"
        ),
    )
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--report-md", required=True)
    args = parser.parse_args()

    model, encoder = resolve_model(
        os.path.abspath(os.path.expanduser(args.model_dir))
    )
    classes = list(encoder.classes_)
    use_probability = hasattr(model, "predict_proba")
    report = {
        "schema": "cry-agent-pain-model-evaluation-v1",
        "playback": "none",
        "model_dir": os.path.abspath(os.path.expanduser(args.model_dir)),
        "probability_calibration": use_probability,
        "classes": [str(label) for label in classes],
        "clean": clean_cache_metrics(
            model,
            classes,
            args.cache,
            use_probability=use_probability,
        ),
        "background_holdout": noise_cache_metrics(
            model,
            classes,
            args.noise_cache,
            use_probability=use_probability,
        ),
        "low_snr_descriptive": low_snr_metrics(
            model,
            classes,
            LOW_SNR_PAIN_CACHE,
            use_probability=use_probability,
        ),
        "external_household_mixtures": external_metrics(
            model,
            classes,
            use_probability=use_probability,
        ),
    }
    os.makedirs(os.path.dirname(args.report_json), exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    external = report["external_household_mixtures"]
    clean_ifpalvd = report["clean"]["sources"].get("ifpalvd", {})
    lines = [
        "# Pain-focused model evaluation",
        "",
        "No audio was played. Clean and low-SNR final-model metrics are",
        "descriptive because the final model has seen their source files.",
        "",
        "Probability calibration: "
        f"{'enabled' if use_probability else 'disabled (research ranking scores)'}.",
        "",
        "| Suite | Result |",
        "|---|---:|",
        f"| External household mixtures | {external['direct_correct']}/{external['direct_total']} |",
        f"| External pain mixtures | {external['pain_correct']}/{external['pain_total']} |",
        f"| External pain mean probability | "
        f"{np.mean([row['pain_probability'] for row in external['rows'] if row['expected'] == 'pain']):.1%} |",
    ]
    if clean_ifpalvd:
        lines.extend([
            f"| IFPaLVD pain recording recall | "
            f"{clean_ifpalvd['recording_pain']['pain_recall']:.1%} |",
            f"| IFPaLVD pain segment recall | "
            f"{clean_ifpalvd['pain_recall']:.1%} |",
        ])
    low_snr = report["low_snr_descriptive"]
    if low_snr.get("available"):
        lines.append(
            f"| Low-SNR pain descriptive recall | "
            f"{low_snr['pain_recall']:.1%} |"
        )
    lines.extend([
        "",
        "| External mixture | Expected | Predicted | Pain probability |",
        "|---|---|---|---:|",
    ])
    for row in external["rows"]:
        lines.append(
            f"| `{row['file']}` | {row['expected']} | "
            f"{row['predicted']} | {row['pain_probability']:.1%} |"
        )
    lines.append("")
    with open(args.report_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(json.dumps({
        "external": {
            "direct": f"{external['direct_correct']}/{external['direct_total']}",
            "pain": f"{external['pain_correct']}/{external['pain_total']}",
        },
        "ifpalvd": clean_ifpalvd.get("recording_pain", {}).get(
            "pain_recall"
        ),
        "report": args.report_md,
    }, indent=2))


if __name__ == "__main__":
    main()
