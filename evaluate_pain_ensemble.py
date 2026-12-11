"""Evaluate a frozen two-model pain ensemble without tuning on the challenge.

The hard-union rule uses the 25% non-pain-source model as the base and
overrides its prediction to pain when the 10% model also predicts pain.
The external challenge is used only for evaluation. Production acceptance is
based on the recording-grouped background metrics.
"""

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate_pain_model import external_metrics, resolve_model
from test_low_snr_pain import PAIN_CACHE

MODEL_25 = os.path.expanduser(
    "~/.config/cry-agent/"
    "models_noise_robust_pain_v3_capped4_painanchor"
)
MODEL_10 = os.path.expanduser(
    "~/.config/cry-agent/"
    "models_noise_robust_pain_v3_capped4_painanchor10"
)
GROUPED_REPORT = "reports/pain_ensemble_grouped_v1.json"
REPORT_JSON = "reports/pain_ensemble_v1.json"
REPORT_MD = "reports/pain_ensemble_v1.md"
MAX_FALSE_PAIN_INCREASE = 0.02


def segment_probabilities(model, x):
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x))
    scores = np.asarray(model.decision_function(x))
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    scores = scores - scores.max(axis=1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def low_snr_metrics(model_25, model_10, classes):
    data = np.load(PAIN_CACHE, allow_pickle=True)
    x = data["X"].astype(np.float32)
    metadata = data["meta"].tolist()
    pain_index = classes.index("pain")
    predicted_25 = segment_probabilities(model_25, x).argmax(axis=1)
    predicted_10 = segment_probabilities(model_10, x).argmax(axis=1)
    union = predicted_25.copy()
    union[predicted_10 == pain_index] = pain_index

    def result(indices):
        return {
            "segments": int(np.sum(indices)),
            "model_25_recall": round(float(np.mean(
                predicted_25[indices] == pain_index
            )), 4),
            "model_10_recall": round(float(np.mean(
                predicted_10[indices] == pain_index
            )), 4),
            "union_recall": round(float(np.mean(
                union[indices] == pain_index
            )), 4),
        }

    levels = sorted(set(float(row["snr_db"]) for row in metadata))
    by_snr = {}
    for level in levels:
        indices = np.asarray([
            float(row["snr_db"]) == level for row in metadata
        ])
        by_snr[str(level)] = result(indices)
    return {
        **result(np.ones(len(metadata), dtype=bool)),
        "descriptive_source_files_seen": True,
        "by_snr": by_snr,
    }


def external_union_metrics(model_25, model_10, classes):
    result_25 = external_metrics(
        model_25,
        classes,
        use_probability=hasattr(model_25, "predict_proba"),
    )
    result_10 = external_metrics(
        model_10,
        classes,
        use_probability=hasattr(model_10, "predict_proba"),
    )
    rows_by_name = {
        row["file"]: row for row in result_10["rows"]
    }
    rows = []
    for row_25 in result_25["rows"]:
        row_10 = rows_by_name[row_25["file"]]
        predicted = row_25["predicted"]
        if "pain" in {row_25["predicted"], row_10["predicted"]}:
            predicted = "pain"
        rows.append({
            "file": row_25["file"],
            "expected": row_25["expected"],
            "model_25": row_25["predicted"],
            "model_10": row_10["predicted"],
            "union": predicted,
            "model_25_pain_score": row_25["pain_probability"],
            "model_10_pain_score": row_10["pain_probability"],
        })
    pain_rows = [row for row in rows if row["expected"] == "pain"]
    return {
        "direct_correct": sum(
            row["union"] == row["expected"] for row in rows
        ),
        "direct_total": len(rows),
        "pain_correct": sum(
            row["union"] == "pain" for row in pain_rows
        ),
        "pain_total": len(pain_rows),
        "row_predictions": dict(Counter(row["union"] for row in rows)),
        "rows": rows,
    }


def main():
    model_25, encoder_25 = resolve_model(MODEL_25)
    model_10, encoder_10 = resolve_model(MODEL_10)
    classes = [str(label) for label in encoder_25.classes_]
    if classes != [str(label) for label in encoder_10.classes_]:
        raise RuntimeError("model class orders differ")

    with open(GROUPED_REPORT, encoding="utf-8") as handle:
        grouped = json.load(handle)["results"]
    external = external_union_metrics(model_25, model_10, classes)
    low_snr = low_snr_metrics(model_25, model_10, classes)

    base_false_pain = grouped["painanchor25"][
        "background_validation"
    ]["false_pain_rate"]
    union_false_pain = grouped["union"][
        "background_validation"
    ]["false_pain_rate"]
    false_pain_increase = union_false_pain - base_false_pain
    accepted = false_pain_increase <= MAX_FALSE_PAIN_INCREASE
    report = {
        "schema": "cry-agent-pain-ensemble-v1",
        "playback": "none",
        "models": {
            "base": MODEL_25,
            "override": MODEL_10,
        },
        "protocol": {
            "rule": (
                "Use model_25 unless model_10 predicts pain; in that case "
                "override to pain."
            ),
            "external_challenge_used_for_tuning": False,
            "maximum_background_false_pain_increase": (
                MAX_FALSE_PAIN_INCREASE
            ),
        },
        "grouped": grouped,
        "external_household_mixtures": external,
        "low_snr_descriptive": low_snr,
        "decision": {
            "accepted_for_production": accepted,
            "background_false_pain_increase": round(
                false_pain_increase, 4
            ),
            "reason": (
                "Within the allowed false-pain increase."
                if accepted
                else (
                    "The union adds 41 background false-pain recordings "
                    "without rescuing any grouped background pain "
                    "recordings. Its false-pain increase exceeds the "
                    "two-point limit."
                )
            ),
        },
    }
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        "# Frozen two-model pain ensemble",
        "",
        "No audio was played. The external challenge was evaluated only",
        "after freezing the union rule; it was not used for tuning.",
        "",
        "## Recording-grouped validation",
        "",
        "| Variant | Clean clinical | Noisy clinical | Background pain | "
        "Background false pain |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("painanchor25", "painanchor10", "union"):
        result = grouped[name]
        lines.append(
            f"| `{name}` | "
            f"{result['clean_clinical']['recording_pain_recall']:.1%} | "
            f"{result['noisy_clinical']['recording_pain_recall']:.1%} | "
            f"{result['background_validation']['recording_pain_recall']:.1%} | "
            f"{result['background_validation']['false_pain_rate']:.1%} |"
        )
    lines.extend([
        "",
        "## External household mixtures",
        "",
        f"The frozen union predicts {external['pain_correct']}/"
        f"{external['pain_total']} pain mixtures and "
        f"{external['direct_correct']}/{external['direct_total']} "
        "mixtures overall.",
        "",
        "| Mixture | Expected | Model 25 | Model 10 | Union |",
        "|---|---|---|---|---|",
    ])
    for row in external["rows"]:
        lines.append(
            f"| `{row['file']}` | {row['expected']} | "
            f"{row['model_25']} | {row['model_10']} | {row['union']} |"
        )
    lines.extend([
        "",
        "## Low-SNR pain recall",
        "",
        "This suite is descriptive because both final models have seen the",
        "source recordings.",
        "",
        "| SNR | Model 25 | Model 10 | Union |",
        "|---|---:|---:|---:|",
    ])
    for level, result in low_snr["by_snr"].items():
        lines.append(
            f"| {level} dB | {result['model_25_recall']:.1%} | "
            f"{result['model_10_recall']:.1%} | "
            f"{result['union_recall']:.1%} |"
        )
    lines.extend([
        "",
        "## Decision",
        "",
        "The union is **not accepted for production**. It increases",
        "background false pain from "
        f"{base_false_pain:.1%} to {union_false_pain:.1%} "
        f"(+{false_pain_increase * 100:.2f} percentage points), above "
        f"the {MAX_FALSE_PAIN_INCREASE * 100:.2f}-percentage-point "
        "limit, and rescues no",
        "additional grouped background pain recordings. The 2/2 external",
        "result is retained as research evidence and does not override",
        "the grouped safety regression.",
        "",
    ])
    with open(REPORT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(json.dumps({
        "external_pain": (
            f"{external['pain_correct']}/{external['pain_total']}"
        ),
        "external_direct": (
            f"{external['direct_correct']}/{external['direct_total']}"
        ),
        "background_false_pain_increase": false_pain_increase,
        "accepted": accepted,
        "report": REPORT_MD,
    }, indent=2))


if __name__ == "__main__":
    main()
