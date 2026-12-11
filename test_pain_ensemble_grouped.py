"""Recording-grouped validation of a two-model pain-focused ensemble."""

import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from train_augmented import make_pipeline
from train_noise_robust_cause import subsample_row

CLEAN_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
)
NOISE_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/noise_robust_cause_pain_v3.npz"
)
CLINICAL_NOISE_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/ifpalvd_noise_validation_v1.npz"
)
REPORT_JSON = "reports/pain_ensemble_grouped_v1.json"
REPORT_MD = "reports/pain_ensemble_grouped_v1.md"
PREDICTIONS_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/pain_ensemble_grouped_v1_predictions.npz"
)
FOLDS = 5
CORE_PAIN_MULTIPLIER = 2
UNION_BASE = "painanchor25"
UNION_OVERRIDE = "painanchor10"

CORE_PAIN_MULTIPLIERS = {
    "painanchor100_pain3x": 3,
    "painanchor100_pain5x": 5,
    "painanchor100_pain5x_wash5x": 5,
}

BACKGROUND_PAIN_MULTIPLIERS = {
    "painanchor100_pain5x_wash5x": {
        "washing_machine": 5,
    },
}

VARIANTS = {
    "painanchor100_pain5x_wash5x": {
        ("ccbysa4_fiveclass", "*"): 1.0,
        ("ccbysa4_fiveclass", "pain"): 1.0,
    },
    "painanchor100_pain5x": {
        ("ccbysa4_fiveclass", "*"): 1.0,
        ("ccbysa4_fiveclass", "pain"): 1.0,
    },
    "painanchor100_pain3x": {
        ("ccbysa4_fiveclass", "*"): 1.0,
        ("ccbysa4_fiveclass", "pain"): 1.0,
    },
    "painanchor100": {
        ("ccbysa4_fiveclass", "*"): 1.0,
        ("ccbysa4_fiveclass", "pain"): 1.0,
    },
    "painanchor75": {
        ("ccbysa4_fiveclass", "*"): 0.75,
        ("ccbysa4_fiveclass", "pain"): 1.0,
    },
    "painanchor50": {
        ("ccbysa4_fiveclass", "*"): 0.50,
        ("ccbysa4_fiveclass", "pain"): 1.0,
    },
    "painanchor25": {
        ("ccbysa4_fiveclass", "*"): 0.25,
        ("ccbysa4_fiveclass", "pain"): 1.0,
    },
    "painanchor10": {
        ("ccbysa4_fiveclass", "*"): 0.10,
        ("ccbysa4_fiveclass", "pain"): 1.0,
    },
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


def fit_model(
    x,
    y,
    sources,
    pain_index,
    core_pain_multiplier=CORE_PAIN_MULTIPLIER,
    backgrounds=None,
    background_pain_multipliers=None,
):
    core_pain = (sources != "dbl_tier2") & (y == pain_index)
    parts = [x]
    labels = [y]
    for _ in range(core_pain_multiplier - 1):
        parts.append(x[core_pain])
        labels.append(y[core_pain])
    if backgrounds is not None:
        for category, multiplier in (
            background_pain_multipliers or {}
        ).items():
            selected = (backgrounds == category) & (y == pain_index)
            for _ in range(multiplier - 1):
                parts.append(x[selected])
                labels.append(y[selected])
    model = make_pipeline(
        np.concatenate(labels),
        probability=False,
    )
    model.fit(np.vstack(parts), np.concatenate(labels))
    return model


def predict_scores(model, x):
    scores = np.asarray(model.decision_function(x))
    return scores


def main():
    started = time.time()
    clean = np.load(CLEAN_CACHE, allow_pickle=True)
    clean_x = clean["X"].astype(np.float32)
    clean_text = clean["y"].astype(str)
    clean_sources = clean["sources"].astype(str)
    clean_files = clean["files"].astype(str)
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
            clean_sources.tolist(),
        ),
        (
            "noise_train",
            noise["train_x"].astype(np.float32),
            [row["file"] for row in train_meta],
            [row["label"] for row in train_meta],
            [
                source_by_file.get(row["file"], "unknown")
                for row in train_meta
            ],
        ),
        (
            "noise_validation",
            noise["validation_x"].astype(np.float32),
            [row["file"] for row in validation_meta],
            [row["label"] for row in validation_meta],
            [
                source_by_file.get(row["file"], "unknown")
                for row in validation_meta
            ],
        ),
        (
            "clinical_noise",
            clinical["x"].astype(np.float32),
            [row["file"] for row in clinical_meta],
            ["pain"] * len(clinical_meta),
            [
                source_by_file.get(row["file"], "unknown")
                for row in clinical_meta
            ],
        ),
    ]
    offsets = {}
    cursor = 0
    x_parts = []
    file_parts = []
    text_parts = []
    source_parts = []
    identities = []
    backgrounds_parts = []
    for name, values, files, labels, sources in datasets:
        offsets[name] = (cursor, cursor + len(values))
        cursor += len(values)
        x_parts.append(values)
        file_parts.extend(files)
        text_parts.extend(labels)
        source_parts.extend(sources)
        identities.extend(range(len(values)))
        if name == "noise_train":
            backgrounds_parts.extend(
                row.get("background_category", "")
                for row in train_meta
            )
        elif name == "noise_validation":
            backgrounds_parts.extend(
                row.get("background_category", "")
                for row in validation_meta
            )
        else:
            backgrounds_parts.extend([""] * len(values))
    X = np.vstack(x_parts)
    files = np.asarray(file_parts, dtype=object)
    text_labels = np.asarray(text_parts, dtype=str)
    sources = np.asarray(source_parts, dtype=str)
    backgrounds = np.asarray(backgrounds_parts, dtype=str)
    identities = np.asarray(identities, dtype=int)
    classes = sorted(set(text_labels))
    class_index = {label: index for index, label in enumerate(classes)}
    y = np.asarray([class_index[label] for label in text_labels])
    pain_index = class_index["pain"]
    groups = np.asarray([
        group_for(str(source), str(path))
        for source, path in zip(sources, files)
    ])
    splits = list(StratifiedGroupKFold(
        n_splits=FOLDS,
        shuffle=True,
        random_state=42,
    ).split(X, y, groups))

    clean_start, clean_stop = offsets["clean"]
    train_noise_start, train_noise_stop = offsets["noise_train"]
    validation_start, validation_stop = offsets["noise_validation"]
    clinical_start, clinical_stop = offsets["clinical_noise"]

    def prepare_fit_mask(test_groups, rules):
        keep = np.asarray([
            subsample_row(
                str(source),
                str(label),
                str(path),
                identity,
                rules,
            )
            for source, label, path, identity
            in zip(sources, text_labels, files, identities)
        ])
        train = keep & ~np.isin(groups, test_groups)
        base = np.zeros(len(y), dtype=bool)
        base[clean_start:clean_stop] = True
        base[train_noise_start:train_noise_stop] = True
        base[validation_start:validation_stop] = True
        return base & keep & train

    def evaluate_fold(fold, train_index, test_index, variant_names):
        test_groups = set(groups[test_index])
        local = {}
        for name in variant_names:
            rules = VARIANTS[name]
            train_mask = prepare_fit_mask(test_groups, rules)
            train_x = X[train_mask]
            train_y = y[train_mask]
            train_sources = sources[train_mask]
            model = fit_model(
                train_x,
                train_y,
                train_sources,
                pain_index,
                CORE_PAIN_MULTIPLIERS.get(
                    name,
                    CORE_PAIN_MULTIPLIER,
                ),
                backgrounds=backgrounds[train_mask],
                background_pain_multipliers=(
                    BACKGROUND_PAIN_MULTIPLIERS.get(name)
                ),
            )
            local[name] = predict_scores(model, X[test_index])
        return fold, test_index, local

    predictions = {}
    if os.path.isfile(PREDICTIONS_CACHE):
        cached = np.load(PREDICTIONS_CACHE, allow_pickle=False)
        for name in VARIANTS:
            if (
                name in cached.files
                and cached[name].shape == (len(y), len(classes))
            ):
                predictions[name] = cached[name].astype(np.float32)
        if predictions:
            print(
                "reused predictions: "
                f"{', '.join(sorted(predictions))}",
                flush=True,
            )

    missing_variants = [
        name for name in VARIANTS if name not in predictions
    ]
    if missing_variants:
        completed = 0
        for name in missing_variants:
            predictions[name] = np.full(
                (len(y), len(classes)), np.nan, dtype=np.float32
            )
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [
                executor.submit(
                    evaluate_fold,
                    fold,
                    train_index,
                    test_index,
                    missing_variants,
                )
                for fold, (train_index, test_index)
                in enumerate(splits, start=1)
            ]
            for future in as_completed(futures):
                fold, test_index, local = future.result()
                for name, values in local.items():
                    predictions[name][test_index] = values
                completed += 1
                print(
                    f"fold {fold}/{FOLDS} complete ({completed}/{FOLDS})",
                    flush=True,
                )

    if not all(np.all(np.isfinite(values)) for values in predictions.values()):
        raise RuntimeError("incomplete grouped predictions")
    os.makedirs(os.path.dirname(PREDICTIONS_CACHE), exist_ok=True)
    np.savez_compressed(PREDICTIONS_CACHE, **predictions)

    clinical_clean_mask = np.zeros(len(y), dtype=bool)
    clinical_clean_mask[clean_start:clean_stop] = (
        sources[clean_start:clean_stop] == "ifpalvd"
    )
    clinical_noise_mask = np.zeros(len(y), dtype=bool)
    clinical_noise_mask[clinical_start:clinical_stop] = True
    validation_mask = np.zeros(len(y), dtype=bool)
    validation_mask[validation_start:validation_stop] = True
    validation_mask &= ~np.isin(
        sources,
        ["ifpalvd"],
    )

    def metrics(mask, score):
        rows = []
        for path in sorted(set(files[mask])):
            indices = np.flatnonzero(mask & (files == path))
            recording_score = score[indices].mean(axis=0)
            rows.append({
                "file": Path(path).name,
                "expected": classes[int(y[indices[0]])],
                "predicted": classes[int(recording_score.argmax())],
                "pain_score": float(recording_score[pain_index]),
            })
        truth = np.asarray([
            class_index[row["expected"]] for row in rows
        ])
        predicted = np.asarray([
            class_index[row["predicted"]] for row in rows
        ])
        pain_recordings = truth == pain_index
        non_pain_recordings = ~pain_recordings
        segment_predictions = score[mask].argmax(axis=1)
        segment_truth = y[mask]
        segment_pain = segment_truth == pain_index
        return {
            "segments": int(mask.sum()),
            "recordings": len(rows),
            "segment_accuracy": round(float(np.mean(
                segment_predictions == segment_truth
            )), 4),
            "segment_pain_recall": round(float(np.mean(
                segment_predictions[segment_pain] == pain_index
            )) if np.any(segment_pain) else 0.0, 4),
            "recording_accuracy": round(float(np.mean(
                predicted == truth
            )), 4),
            "recording_pain_recall": round(float(np.mean(
                predicted[pain_recordings] == pain_index
            )) if np.any(pain_recordings) else 0.0, 4),
            "false_pain_rate": (
                round(float(np.mean(
                    predicted[non_pain_recordings] == pain_index
                )), 4)
                if np.any(non_pain_recordings)
                else None
            ),
            "balanced_accuracy": round(float(balanced_accuracy_score(
                truth,
                predicted,
            )), 4),
            "recording_predictions": {
                label: sum(row["predicted"] == label for row in rows)
                for label in classes
            },
            "rows": rows,
        }

    results = {}
    for name, values in predictions.items():
        results[name] = {
            "clean_clinical": metrics(clinical_clean_mask, values),
            "noisy_clinical": metrics(clinical_noise_mask, values),
            "background_validation": metrics(validation_mask, values),
        }

    union_clean = []
    union_noisy = []
    union_validation = []
    def recording_predictions(mask, values):
        predictions_by_path = {}
        for path in sorted(set(files[mask])):
            indices = np.flatnonzero(mask & (files == path))
            score = values[indices].mean(axis=0)
            predictions_by_path[path] = classes[int(score.argmax())]
        return predictions_by_path

    for mask, target in (
        (clinical_clean_mask, union_clean),
        (clinical_noise_mask, union_noisy),
        (validation_mask, union_validation),
    ):
        by_model = {
            name: recording_predictions(mask, values)
            for name, values in predictions.items()
            if name in {UNION_BASE, UNION_OVERRIDE}
        }
        for path in sorted(by_model[UNION_BASE]):
            truth_index = int(y[np.flatnonzero(files == path)[0]])
            predicted = "pain" if any(
                by_model[name][path] == "pain"
                for name in by_model
            ) else by_model[UNION_OVERRIDE][path]
            target.append({
                "file": Path(path).name,
                "expected": classes[truth_index],
                "predicted": predicted,
            })

    def simple_record_metrics(rows):
        pain = [row for row in rows if row["expected"] == "pain"]
        nonpain = [row for row in rows if row["expected"] != "pain"]
        predicted_indices = [
            class_index[row["predicted"]] for row in rows
        ]
        truth_indices = [class_index[row["expected"]] for row in rows]
        return {
            "recordings": len(rows),
            "recording_pain_recall": round(float(sum(
                row["predicted"] == "pain" for row in pain
            ) / max(1, len(pain))), 4),
            "false_pain_rate": round(float(sum(
                row["predicted"] == "pain" for row in nonpain
            ) / max(1, len(nonpain))), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(
                truth_indices,
                predicted_indices,
            )), 4),
        }

    results["union"] = {
        "clean_clinical": simple_record_metrics(union_clean),
        "noisy_clinical": simple_record_metrics(union_noisy),
        "background_validation": simple_record_metrics(union_validation),
    }
    report = {
        "schema": "cry-agent-pain-ensemble-grouped-v1",
        "playback": "none",
        "protocol": {
            "folds": FOLDS,
            "groups": (
                "Full recording files; IFPaLVD recordings are grouped by "
                "infant case."
            ),
            "mode": "noise_aug_clean2",
            "core_pain_multiplier": CORE_PAIN_MULTIPLIER,
            "variant_core_pain_multipliers": CORE_PAIN_MULTIPLIERS,
            "variant_background_pain_multipliers": (
                BACKGROUND_PAIN_MULTIPLIERS
            ),
            "external_challenge_used_for_selection": False,
            "ensemble_rule": (
                "Override to pain when either source-balanced model "
                "predicts pain."
            ),
        },
        "rows": int(len(y)),
        "recordings": int(len(set(files))),
        "groups": int(len(set(groups))),
        "results": results,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        "# Recording-grouped pain ensemble",
        "",
        "No audio was played. Every fold holds out full recording files;",
        "IFPaLVD recordings are grouped by infant case. Fold-3 noise is",
        "evaluated only on files absent from that fold's training set.",
        "",
        "| Variant | Clean clinical | Noisy clinical | Background pain | "
        "Background false pain | Background balanced |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        clean_result = result["clean_clinical"]
        noisy_result = result["noisy_clinical"]
        background = result["background_validation"]
        lines.append(
            f"| `{name}` | "
            f"{clean_result['recording_pain_recall']:.1%} | "
            f"{noisy_result['recording_pain_recall']:.1%} | "
            f"{background['recording_pain_recall']:.1%} | "
            f"{background['false_pain_rate']:.1%} | "
            f"{background['balanced_accuracy']:.1%} |"
        )
    lines.append("")
    with open(REPORT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(json.dumps({
        name: {
            "clean": result["clean_clinical"][
                "recording_pain_recall"
            ],
            "noisy": result["noisy_clinical"][
                "recording_pain_recall"
            ],
            "background_pain": result[
                "background_validation"
            ]["recording_pain_recall"],
            "background_false_pain": result[
                "background_validation"
            ]["false_pain_rate"],
        }
        for name, result in results.items()
    }, indent=2))
    print(f"report={REPORT_MD}")


if __name__ == "__main__":
    main()
