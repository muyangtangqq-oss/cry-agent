"""Evaluate real-pain additions with whole-case IFPaLVD holdouts.

Models are trained and selected on source-disjoint folds. The external
household-noise challenge is evaluated only after selecting a variant. Audio
files are read as features; nothing is played.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score

from train_augmented import make_pipeline
from train_noise_robust_cause import challenge_exclusions

PAIN_CACHE = os.path.expanduser(os.environ.get(
    "CRY_AGENT_CLINICAL_PAIN_CACHE",
    "~/.cache/cry-agent/train8_peak_pain_v2.npz",
))
NOISE_CACHE = os.path.expanduser(os.environ.get(
    "CRY_AGENT_CLINICAL_NOISE_CACHE",
    "~/.cache/cry-agent/noise_robust_cause_pain_v2.npz",
))
CLINICAL_NOISE_CACHE = os.path.expanduser(os.environ.get(
    "CRY_AGENT_CLINICAL_NOISE_BANK",
    "~/.cache/cry-agent/ifpalvd_noise_validation_v1.npz",
))
REPORT_JSON = os.environ.get(
    "CRY_AGENT_CLINICAL_REPORT_JSON",
    "reports/clinical_pain_generalization.json",
)
REPORT_MD = os.environ.get(
    "CRY_AGENT_CLINICAL_REPORT_MD",
    "reports/clinical_pain_generalization.md",
)
FOLDS = 5
CORE_PAIN_MULTIPLIER = 2


def load_cache(path):
    data = np.load(path, allow_pickle=True)
    excluded = challenge_exclusions()
    keep = np.asarray([
        Path(path).name not in excluded
        for path in data["files"].astype(str)
    ])
    return {
        "X": data["X"].astype(np.float32)[keep],
        "y": data["y"].astype(str)[keep],
        "sources": data["sources"].astype(str)[keep],
        "files": data["files"].astype(str)[keep],
    }


def group_for(source, path):
    name = Path(path).name
    if source == "ifpalvd":
        case = name.split("_", 1)[0].replace("kasus ", "").strip()
        return f"ifpalvd:case:{case}"
    if source == "donate" or source.startswith("ccbysa4_"):
        stem = Path(path).stem
        if len(stem) >= 36 and stem.count("-") >= 4:
            return f"{source}:upload:{stem[:36].lower()}"
    return f"{source}:{path}"


def stratified_case_folds(cases, labels, n_splits, seed=42):
    by_label = defaultdict(list)
    for case, label in zip(cases, labels):
        by_label[label].append(case)
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(n_splits)]
    for label in sorted(by_label):
        items = sorted(by_label[label])
        rng.shuffle(items)
        for index, case in enumerate(items):
            folds[index % n_splits].append(case)
    return folds


def predict_scores(model, x):
    scores = np.asarray(model.decision_function(x))
    if scores.ndim == 1:
        return np.column_stack([-scores, scores])
    return scores


def fold_metrics(truth, probabilities, files, classes):
    predictions = probabilities.argmax(axis=1)
    by_file = defaultdict(list)
    for index, path in enumerate(files):
        by_file[path].append(index)
    recording_truth = []
    recording_predictions = []
    pain_index = classes.index("pain")
    recording_pain_probability = []
    for path, indices in sorted(by_file.items()):
        probability = probabilities[indices].mean(axis=0)
        recording_truth.append(truth[indices[0]])
        recording_predictions.append(int(probability.argmax()))
        recording_pain_probability.append(float(probability[pain_index]))
    recording_truth = np.asarray(recording_truth)
    recording_predictions = np.asarray(recording_predictions)
    return {
        "segments": int(len(truth)),
        "recordings": int(len(recording_truth)),
        "segment_correct": int(np.sum(predictions == truth)),
        "segment_pain_correct": int(np.sum(
            predictions[truth == pain_index] == pain_index
        )),
        "segment_accuracy": round(float(
            accuracy_score(truth, predictions)
        ), 4),
        "segment_pain_recall": round(float(recall_score(
            truth,
            predictions,
            labels=[pain_index],
            average=None,
            zero_division=0,
        )[0]), 4),
        "recording_accuracy": round(float(
            accuracy_score(recording_truth, recording_predictions)
        ), 4),
        "recording_pain_recall": round(float(recall_score(
            recording_truth,
            recording_predictions,
            labels=[pain_index],
            average=None,
            zero_division=0,
        )[0]), 4),
        "mean_recording_pain_score": round(float(
            np.mean(recording_pain_probability)
        ), 4),
        "recording_predictions": dict(Counter(
            classes[index] for index in recording_predictions
        )),
        "rows": [
            {
                "file": Path(path).name,
                "expected": "pain",
                "predicted": classes[index],
                "pain_score": round(probability, 4),
            }
            for path, index, probability in zip(
                by_file,
                [int(probabilities[indices].mean(axis=0).argmax())
                 for indices in by_file.values()],
                recording_pain_probability,
            )
        ],
    }


def aggregate_fold_results(fold_results):
    rows = []
    for result in fold_results:
        rows.extend(result["rows"])
    recording_pain_correct = sum(
        row["predicted"] == "pain" for row in rows
    )
    segments = sum(result["segments"] for result in fold_results)
    segment_correct = sum(
        result["segment_correct"] for result in fold_results
    )
    segment_pain_correct = sum(
        result["segment_pain_correct"] for result in fold_results
    )
    return {
        "segments": segments,
        "recordings": sum(result["recordings"] for result in fold_results),
        "segment_accuracy": round(float(
            segment_correct / segments
        ), 4),
        "segment_pain_recall": round(float(
            segment_pain_correct / segments
        ), 4),
        "recording_accuracy": round(float(
            recording_pain_correct / len(rows)
        ), 4),
        "recording_pain_recall": round(float(
            recording_pain_correct / len(rows)
        ), 4),
        "mean_recording_pain_score": round(float(np.mean([
            row["pain_score"] for row in rows
        ])), 4),
        "recording_predictions": dict(Counter(
            row["predicted"] for row in rows
        )),
        "rows": sorted(rows, key=lambda row: row["file"]),
    }


def safe_metrics(model, x, y, classes):
    predictions = model.predict(x)
    pain_index = classes.index("pain")
    non_pain = y != pain_index
    return {
        "samples": int(len(y)),
        "accuracy": round(float(accuracy_score(y, predictions)), 4),
        "balanced_accuracy": round(float(
            balanced_accuracy_score(y, predictions)
        ), 4),
        "false_pain_rate": round(float(np.mean(
            predictions[non_pain] == pain_index
        )), 4),
        "pain_recall": round(float(np.mean(
            predictions[~non_pain] == pain_index
        )), 4),
    }


def fit_variant(x, y, sources, name, pain_index):
    parts = [x]
    labels = [y]
    train_sources = np.asarray(sources)
    if name == "clinical_2x":
        clinical_train = train_sources == "ifpalvd"
        parts.append(x[clinical_train])
        labels.append(y[clinical_train])

    core_pain = (
        (train_sources != "dbl_tier2")
        & (y == pain_index)
    )
    for _ in range(CORE_PAIN_MULTIPLIER - 1):
        parts.append(x[core_pain])
        labels.append(y[core_pain])

    model = make_pipeline(
        np.concatenate(labels),
        probability=False,
    )
    model.fit(np.vstack(parts), np.concatenate(labels))
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    expanded = load_cache(PAIN_CACHE)
    noise_bank = np.load(NOISE_CACHE, allow_pickle=True)
    noise_x = noise_bank["train_x"].astype(np.float32)
    noise_meta = noise_bank["train_meta"].tolist()
    validation_x = noise_bank["validation_x"].astype(np.float32)
    validation_meta = noise_bank["validation_meta"].tolist()
    if os.path.isfile(CLINICAL_NOISE_CACHE):
        clinical_noise = np.load(CLINICAL_NOISE_CACHE, allow_pickle=True)
        validation_x = np.vstack([
            validation_x,
            clinical_noise["x"].astype(np.float32),
        ])
        validation_meta.extend(clinical_noise["meta"].tolist())

    source_by_file = dict(zip(expanded["files"], expanded["sources"]))
    clean_groups = np.asarray([
        group_for(source, path)
        for source, path in zip(expanded["sources"], expanded["files"])
    ])
    noise_groups = np.asarray([
        group_for(source_by_file.get(row["file"], "unknown"), row["file"])
        for row in noise_meta
    ])
    validation_groups = np.asarray([
        group_for(source_by_file.get(row["file"], "unknown"), row["file"])
        for row in validation_meta
    ])
    safety_mask = np.asarray([
        not group.startswith("ifpalvd:case:")
        for group in validation_groups
    ])
    clinical_noisy_segments = int(sum(
        group.startswith("ifpalvd:case:")
        for group in validation_groups
    ))
    safety_x = validation_x[safety_mask]
    classes = sorted(set(expanded["y"]))
    class_to_index = {label: index for index, label in enumerate(classes)}
    y = np.asarray([
        class_to_index[label] for label in expanded["y"]
    ])
    noise_y = np.asarray([
        class_to_index[row["label"]] for row in noise_meta
    ])
    validation_y = np.asarray([
        class_to_index[row["label"]] for row in validation_meta
    ])
    safety_y = validation_y[safety_mask]
    pain_index = classes.index("pain")

    clinical = np.asarray([
        source == "ifpalvd" for source in expanded["sources"]
    ])
    clinical_files = sorted(set(expanded["files"][clinical]))
    case_labels = {}
    for path in clinical_files:
        case = Path(path).stem.split("_", 1)[0].replace("kasus ", "").strip()
        case_labels[case] = "pain"
    cases = sorted(case_labels)
    case_folds = stratified_case_folds(
        cases,
        [case_labels[case] for case in cases],
        FOLDS,
    )

    variant_names = ("base", "aux", "clinical", "clinical_2x")
    fold_results = {
        name: [] for name in variant_names
    }
    safety_results = {
        name: [] for name in variant_names
    }
    clean_results = {
        name: [] for name in variant_names
    }
    noisy_results = {
        name: [] for name in variant_names
    }
    source_masks = {
        "base": ~np.isin(
            expanded["sources"],
            ["ccbysa4_aux", "ccbysa4_fiveclass", "ifpalvd"],
        ),
        "aux": expanded["sources"] != "ifpalvd",
        "clinical": np.ones(len(expanded["sources"]), dtype=bool),
        "clinical_2x": np.ones(len(expanded["sources"]), dtype=bool),
    }
    noise_source_masks = {
        "base": np.asarray([
            source_by_file.get(row["file"], "unknown")
            not in {"ccbysa4_aux", "ccbysa4_fiveclass", "ifpalvd"}
            for row in noise_meta
        ]),
        "aux": np.asarray([
            source_by_file.get(row["file"], "unknown") != "ifpalvd"
            for row in noise_meta
        ]),
        "clinical": np.ones(len(noise_meta), dtype=bool),
        "clinical_2x": np.ones(len(noise_meta), dtype=bool),
    }
    fold_masks = {}
    for fold, heldout_cases in enumerate(case_folds, start=1):
        heldout_groups = {
            f"ifpalvd:case:{case}" for case in heldout_cases
        }
        fold_masks[fold] = {
            "clean_train": ~np.isin(
                clean_groups, list(heldout_groups)
            ),
            "noise_train": ~np.isin(
                noise_groups, list(heldout_groups)
            ),
            "clean_test": np.isin(
                clean_groups, list(heldout_groups)
            ),
            "noise_test": np.isin(
                validation_groups, list(heldout_groups)
            ),
        }

    def evaluate_variant(fold, name):
        masks = fold_masks[fold]
        train_index = np.flatnonzero(
            masks["clean_train"] & source_masks[name]
        )
        train_noise_index = np.flatnonzero(
            masks["noise_train"] & noise_source_masks[name]
        )
        parts = [
            expanded["X"][train_index],
            noise_x[train_noise_index],
            expanded["X"][train_index],
        ]
        labels = [
            y[train_index],
            noise_y[train_noise_index],
            y[train_index],
        ]
        train_x = np.vstack(parts)
        train_y = np.concatenate(labels)
        train_sources = np.concatenate([
            expanded["sources"][train_index],
            np.asarray([
                source_by_file.get(row["file"], "unknown")
                for row in np.asarray(
                    noise_meta, dtype=object
                )[train_noise_index]
            ]),
            expanded["sources"][train_index],
        ])
        model = fit_variant(
            train_x,
            train_y,
            train_sources,
            name,
            pain_index,
        )
        test_index = np.flatnonzero(masks["clean_test"])
        test_noise_index = np.flatnonzero(masks["noise_test"])
        clean_probabilities = predict_scores(
            model, expanded["X"][test_index]
        )
        clean_truth = y[test_index]
        clean_files = expanded["files"][test_index].tolist()
        clean_result = fold_metrics(
            clean_truth,
            clean_probabilities,
            clean_files,
            classes,
        )
        if len(test_noise_index):
            noisy_probabilities = predict_scores(
                model, validation_x[test_noise_index]
            )
            noisy_truth = validation_y[test_noise_index]
            noisy_files = [
                row["file"] for row in np.asarray(
                    validation_meta, dtype=object
                )[test_noise_index]
            ]
            noisy_result = fold_metrics(
                noisy_truth,
                noisy_probabilities,
                noisy_files,
                classes,
            )
            probabilities = np.vstack([
                clean_probabilities,
                noisy_probabilities,
            ])
            truth = np.concatenate([
                clean_truth,
                noisy_truth,
            ])
            files = clean_files + noisy_files
        else:
            noisy_result = None
            probabilities = clean_probabilities
            truth = clean_truth
            files = clean_files
        return (
            fold,
            name,
            fold_metrics(truth, probabilities, files, classes),
            safe_metrics(model, safety_x, safety_y, classes),
            clean_result,
            noisy_result,
        )

    completed = {}
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
        futures = {
            executor.submit(evaluate_variant, fold, name): (fold, name)
            for fold in range(1, FOLDS + 1)
            for name in variant_names
        }
        for future in as_completed(futures):
            (
                fold,
                name,
                result,
                safety,
                clean_result,
                noisy_result,
            ) = future.result()
            completed[(fold, name)] = (
                result,
                safety,
                clean_result,
                noisy_result,
            )
            completed_in_fold = sum(
                key[0] == fold for key in completed
            )
            print(
                f"fold {fold}/{FOLDS}: {name} complete "
                f"({completed_in_fold}/{len(variant_names)})",
                flush=True,
            )

    for fold in range(1, FOLDS + 1):
        for name in variant_names:
            result, safety, clean_result, noisy_result = completed[
                (fold, name)
            ]
            fold_results[name].append(result)
            safety_results[name].append(safety)
            clean_results[name].append(clean_result)
            if noisy_result is not None:
                noisy_results[name].append(noisy_result)

    results = {
        name: aggregate_fold_results(fold_results[name])
        for name in variant_names
    }
    clean_generalization = {
        name: aggregate_fold_results(clean_results[name])
        for name in variant_names
    }
    noisy_generalization = {
        name: (
            aggregate_fold_results(noisy_results[name])
            if noisy_results[name]
            else None
        )
        for name in variant_names
    }
    safety = {
        name: {
            key: round(float(np.mean([
                result[key] for result in safety_results[name]
            ])), 4)
            for key in (
                "accuracy",
                "balanced_accuracy",
                "false_pain_rate",
                "pain_recall",
            )
        }
        for name in variant_names
    }
    baseline = results["base"]
    eligible = []
    for name in ("aux", "clinical", "clinical_2x"):
        if (
            safety[name]["false_pain_rate"]
            <= safety["base"]["false_pain_rate"] + 0.02
            and safety[name]["balanced_accuracy"]
            >= safety["base"]["balanced_accuracy"] - 0.01
        ):
            eligible.append((
                results[name]["recording_pain_recall"],
                results[name]["segment_pain_recall"],
                name,
            ))
    selected = max(eligible)[2] if eligible else "base"
    report = {
        "schema": "cry-agent-clinical-pain-generalization-v2",
        "playback": "none",
        "selection": {
            "protocol": (
                "Whole IFPaLVD case holdouts; noise_aug_clean2 mode and "
                "core pain 2x in every variant."
            ),
            "estimator_output": (
                "Uncalibrated SVC class scores for ranking-only validation."
            ),
            "selected_variant": selected,
            "external_challenge_used_for_selection": False,
            "maximum_false_pain_increase": 0.02,
            "maximum_balanced_accuracy_drop": 0.01,
            "safety_validation_excludes_ifpalvd": True,
            "safety_validation_scope": (
                "ESC-50 fold-3 background holdout; source-recording "
                "disjointness is not claimed for non-IFPaLVD rows."
            ),
        },
        "source": {
            "name": "IFPaLVD",
            "label_scope": "Moderate or Severe Pain and Cry",
            "recordings": len(clinical_files),
            "cases": len(cases),
            "noisy_validation_segments": clinical_noisy_segments,
            "license": "not declared in original Figshare metadata",
        },
        "variants": results,
        "clean_case_holdout": clean_generalization,
        "noisy_case_holdout": noisy_generalization,
        "heldout_validation_safety": safety,
        "baseline_recording_pain_recall": baseline[
            "recording_pain_recall"
        ],
    }
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    lines = [
        "# Clinical pain generalization",
        "",
        "No audio was played. IFPaLVD recordings labeled Moderate/Severe",
        "Pain and Cry are evaluated with whole-infant case holdouts.",
        "Every variant uses the production `noise_aug_clean2` training mode.",
        "Cross-validation uses uncalibrated SVC class scores for ranking.",
        "The safety bank holds out noise backgrounds but is not claimed to",
        "be source-recording-disjoint outside IFPaLVD.",
        "The external household challenge was not used to choose a model.",
        "",
        "| Variant | Clean recording recall | Noisy recording recall | "
        "Combined recording recall | False pain | Validation balanced |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in variant_names:
        result = results[name]
        noisy = noisy_generalization[name]
        noisy_recall = (
            f"{noisy['recording_pain_recall']:.1%}"
            if noisy is not None
            else "n/a"
        )
        lines.append(
            f"| `{name}` | "
            f"{clean_generalization[name]['recording_pain_recall']:.1%} | "
            f"{noisy_recall} | "
            f"{result['recording_pain_recall']:.1%} | "
            f"{safety[name]['false_pain_rate']:.1%} | "
            f"{safety[name]['balanced_accuracy']:.1%} |"
        )
    lines.extend([
        "",
        f"Selected variant: `{selected}`.",
        "",
        "The selection constraint allows at most a two-point increase in",
        "non-pain-to-pain predictions and a one-point drop in held-out noisy",
        "balanced accuracy. These data can validate acoustic generalization",
        "but do not diagnose the reason for an individual cry.",
        "",
    ])
    with open(REPORT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(json.dumps({
        "selected": selected,
        "clinical": results[selected],
        "safety": safety[selected],
    }, indent=2))
    print(f"report={REPORT_MD}")


if __name__ == "__main__":
    main()
