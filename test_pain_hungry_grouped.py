"""Evaluate a recording-grouped pain-versus-hungry specialist."""

import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from test_pain_specialist_grouped import (
    CLINICAL_NOISE_CACHE,
    CLEAN_CACHE,
    NOISE_CACHE,
    make_model,
    positive_scores,
    recording_group,
    recording_rows,
    select_threshold,
    threshold_metrics,
)
from train_noise_robust_cause import ENV_DIR, ENV_MANIFEST, predict_file

REPORT_JSON = "reports/pain_hungry_grouped_v2.json"
REPORT_MD = "reports/pain_hungry_grouped_v2.md"
FOLDS = 5
SPECIFICITY_TARGET = 0.95


def main():
    started = time.time()
    clean = np.load(CLEAN_CACHE, allow_pickle=True)
    clean_x = clean["X"].astype(np.float32)
    clean_text = clean["y"].astype(str)
    clean_files = clean["files"].astype(str)
    clean_sources = clean["sources"].astype(str)
    source_by_file = dict(zip(clean_files, clean_sources))

    noise = np.load(NOISE_CACHE, allow_pickle=True)
    train_meta = noise["train_meta"].tolist()
    validation_meta = noise["validation_meta"].tolist()
    clinical = np.load(CLINICAL_NOISE_CACHE, allow_pickle=True)
    clinical_meta = clinical["meta"].tolist()

    datasets = [
        (
            "clean",
            clean_x,
            clean_files.tolist(),
            clean_text.tolist(),
        ),
        (
            "noise_train",
            noise["train_x"].astype(np.float32),
            [row["file"] for row in train_meta],
            [row["label"] for row in train_meta],
        ),
        (
            "noise_validation",
            noise["validation_x"].astype(np.float32),
            [row["file"] for row in validation_meta],
            [row["label"] for row in validation_meta],
        ),
        (
            "clinical_noise",
            clinical["x"].astype(np.float32),
            [row["file"] for row in clinical_meta],
            ["pain"] * len(clinical_meta),
        ),
    ]
    offsets = {}
    cursor = 0
    x_parts = []
    file_parts = []
    text_parts = []
    for name, values, files, labels in datasets:
        offsets[name] = (cursor, cursor + len(values))
        cursor += len(values)
        x_parts.append(values)
        file_parts.extend(files)
        text_parts.extend(labels)
    X = np.vstack(x_parts)
    files = np.asarray(file_parts, dtype=object)
    text_labels = np.asarray(text_parts, dtype=str)
    binary = (text_labels == "pain").astype(int)
    sources = np.asarray([
        source_by_file.get(str(path), "unknown") for path in files
    ])
    groups = np.asarray([
        recording_group(str(source), str(path))
        for source, path in zip(sources, files)
    ])
    splits = list(StratifiedGroupKFold(
        n_splits=FOLDS,
        shuffle=True,
        random_state=42,
    ).split(X, binary, groups))

    methods = {
        "pair_svc_0.5": ("svc_0.5", 0.5),
        "pair_svc_1": ("svc_1", 1.0),
        "pair_svc_2": ("svc_2", 2.0),
        "pair_hist": ("hist", None),
    }
    scores = {
        name: np.full(len(binary), np.nan, dtype=float)
        for name in methods
    }

    def evaluate_fold(fold, train_index, test_index):
        local = {}
        train_text = text_labels[train_index]
        eligible = np.isin(train_text, ["pain", "hungry"])
        for name, (model_name, _) in methods.items():
            model = make_model(model_name)
            model.fit(X[train_index[eligible]], binary[train_index[eligible]])
            local[name] = positive_scores(model, X[test_index])
        return fold, test_index, local

    completed = 0
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(evaluate_fold, fold, train_index, test_index)
            for fold, (train_index, test_index)
            in enumerate(splits, start=1)
        ]
        for future in as_completed(futures):
            fold, test_index, local = future.result()
            for name, values in local.items():
                scores[name][test_index] = values
            completed += 1
            print(
                f"fold {fold}/{FOLDS} complete ({completed}/{FOLDS})",
                flush=True,
            )

    validation_mask = np.zeros(len(binary), dtype=bool)
    start, stop = offsets["noise_validation"]
    validation_mask[start:stop] = (
        sources[start:stop] != "ifpalvd"
    )
    validation_mask &= np.isin(text_labels, ["pain", "hungry"])
    clinical_clean_mask = np.zeros(len(binary), dtype=bool)
    start, stop = offsets["clean"]
    clinical_clean_mask[start:stop] = sources[start:stop] == "ifpalvd"
    clinical_noise_mask = np.zeros(len(binary), dtype=bool)
    start, stop = offsets["clinical_noise"]
    clinical_noise_mask[start:stop] = True

    results = {}
    for name in methods:
        validation_rows = recording_rows(
            files[validation_mask],
            binary[validation_mask],
            scores[name][validation_mask],
        )
        recall, specificity, threshold = select_threshold(
            validation_rows,
            SPECIFICITY_TARGET,
        )
        validation_truth = np.asarray([
            row["truth"] for row in validation_rows
        ])
        validation_scores = np.asarray([
            row["score"] for row in validation_rows
        ])
        clean_rows = recording_rows(
            files[clinical_clean_mask],
            binary[clinical_clean_mask],
            scores[name][clinical_clean_mask],
        )
        noisy_rows = recording_rows(
            files[clinical_noise_mask],
            binary[clinical_noise_mask],
            scores[name][clinical_noise_mask],
        )
        clean_result = threshold_metrics(clean_rows, threshold)
        noisy_result = threshold_metrics(noisy_rows, threshold)
        results[name] = {
            "validation_auc": round(float(roc_auc_score(
                validation_truth,
                validation_scores,
            )), 4),
            "validation_average_precision": round(float(
                average_precision_score(
                    validation_truth,
                    validation_scores,
                )
            ), 4),
            "threshold": round(threshold, 6),
            "validation_pain_recall": round(recall, 4),
            "validation_hungry_specificity": round(specificity, 4),
            "clean_clinical": clean_result,
            "noisy_clinical": noisy_result,
            "combined_clinical_recall": round(float(
                (
                    clean_result["pain_correct"]
                    + noisy_result["pain_correct"]
                ) / (
                    clean_result["pain_recordings"]
                    + noisy_result["pain_recordings"]
                )
            ), 4),
        }

    eligible = [
        (
            result["validation_auc"],
            result["validation_hungry_specificity"],
            result["combined_clinical_recall"],
            name,
        )
        for name, result in results.items()
        if result["validation_hungry_specificity"] >= SPECIFICITY_TARGET
    ]
    selected_name = max(eligible)[3]
    selected = results[selected_name]

    model_name = methods[selected_name][0]
    final_train = np.isin(text_labels, ["pain", "hungry"])
    final_model = make_model(model_name)
    final_model.fit(X[final_train], binary[final_train])
    external = []
    with open(ENV_MANIFEST, encoding="utf-8") as handle:
        manifest = json.load(handle)
    for row in manifest["files"]:
        if row["kind"] != "cry_mix":
            continue
        _, _, probabilities = predict_file(
            final_model,
            ["hungry", "pain"],
            os.path.join(ENV_DIR, row["file"]),
            use_probability=hasattr(final_model, "predict_proba"),
        )
        score = float(probabilities["pain"])
        external.append({
            "file": row["file"],
            "expected": row["expected_cause"],
            "pain_score": round(score, 4),
            "would_override_to_pain": score >= selected["threshold"],
            "correct_override": (
                (row["expected_cause"] == "pain")
                == (score >= selected["threshold"])
            ),
        })

    external_pain = [
        row for row in external if row["expected"] == "pain"
    ]
    external_hungry = [
        row for row in external if row["expected"] == "hungry"
    ]
    report = {
        "schema": "cry-agent-pain-hungry-grouped-v2",
        "playback": "none",
        "protocol": {
            "folds": FOLDS,
            "training_labels": ["pain", "hungry"],
            "groups": (
                "Full recording files; IFPaLVD files are grouped by infant case."
            ),
            "threshold_selection": (
                "Maximum pain recall on non-IFPaLVD fold-3 "
                f"pain/hungry recordings at specificity >= "
                f"{SPECIFICITY_TARGET:.0%}."
            ),
            "external_challenge_used_for_selection": False,
        },
        "data": {
            "clean_cache": CLEAN_CACHE,
            "noise_cache": NOISE_CACHE,
            "clinical_noise_cache": CLINICAL_NOISE_CACHE,
            "pain_hungry_rows": int(final_train.sum()),
            "groups": int(len(set(groups))),
            "sources": dict(sorted(Counter(sources).items())),
        },
        "selected": selected_name,
        "results": results,
        "external": external,
        "external_summary": {
            "pain_override": sum(
                row["would_override_to_pain"] for row in external_pain
            ),
            "pain_total": len(external_pain),
            "hungry_false_override": sum(
                row["would_override_to_pain"] for row in external_hungry
            ),
            "hungry_total": len(external_hungry),
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        "# Grouped pain-versus-hungry specialist",
        "",
        "No audio was played. Every training fold holds out full recording",
        "groups, with IFPaLVD recordings grouped by infant case. The model",
        "is limited to pain and hungry rows because hungry is the dominant",
        "production confusion. The external challenge is evaluation-only.",
        "",
        "| Model | Validation AUC | Validation recall | Hungry specificity | "
        "Clean clinical | Noisy clinical | Combined clinical |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        lines.append(
            f"| `{name}` | {result['validation_auc']:.3f} | "
            f"{result['validation_pain_recall']:.1%} | "
            f"{result['validation_hungry_specificity']:.1%} | "
            f"{result['clean_clinical']['pain_correct']}/"
            f"{result['clean_clinical']['pain_recordings']} | "
            f"{result['noisy_clinical']['pain_correct']}/"
            f"{result['noisy_clinical']['pain_recordings']} | "
            f"{result['combined_clinical_recall']:.1%} |"
        )
    lines.extend([
        "",
        f"Selected: `{selected_name}` at threshold "
        f"`{selected['threshold']:.6f}`.",
        "",
        "| External mixture | Expected | Pain score | Override |",
        "|---|---|---:|---|",
    ])
    for row in external:
        lines.append(
            f"| `{row['file']}` | {row['expected']} | "
            f"{row['pain_score']:.3f} | "
            f"{row['would_override_to_pain']} |"
        )
    lines.append("")
    with open(REPORT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(json.dumps({
        "selected": selected_name,
        "threshold": selected["threshold"],
        "clinical": {
            "clean": selected["clean_clinical"]["pain_recall"],
            "noisy": selected["noisy_clinical"]["pain_recall"],
            "combined": selected["combined_clinical_recall"],
        },
        "external": report["external_summary"],
        "report": REPORT_MD,
    }, indent=2))


if __name__ == "__main__":
    main()
