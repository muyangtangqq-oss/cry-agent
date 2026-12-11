"""Tune multiclass SVM regularization for low-SNR pain without playback."""

import json
import os
import time

import librosa
import numpy as np
from imblearn.over_sampling import SVMSMOTE
from imblearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from train_combined_v2 import SR, extract_features, segs
from train_noise_robust_cause import ENV_DIR, ENV_MANIFEST

CLEAN_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_tier2_v1.npz"
)
NOISE_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/noise_robust_cause_tier2_v1.npz"
)
PAIN_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/low_snr_pain_fold3_v1.npz"
)
REPORT_JSON = "reports/pain_svm_tuning.json"
REPORT_MD = "reports/pain_svm_tuning.md"
C_VALUES = (0.25, 0.5, 1.0, 2.0)


def pipeline(labels, c_value):
    minimum = int(np.bincount(labels).min())
    neighbors = max(1, min(3, minimum - 1))
    return Pipeline([
        ("scale", StandardScaler()),
        ("smote", SVMSMOTE(random_state=42, k_neighbors=neighbors)),
        ("clf", SVC(
            C=c_value,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=False,
            random_state=42,
        )),
    ])


def main():
    started = time.time()
    clean = np.load(CLEAN_CACHE, allow_pickle=True)
    clean_x = clean["X"].astype(np.float32)
    clean_text = clean["y"].astype(str)
    clean_files = clean["files"].astype(str)
    clean_source = clean["sources"].astype(str)
    encoder = LabelEncoder().fit(clean_text)
    clean_y = encoder.transform(clean_text)
    pain = int(encoder.transform(["pain"])[0])

    bank = np.load(NOISE_CACHE, allow_pickle=True)
    train_x = bank["train_x"].astype(np.float32)
    train_meta = bank["train_meta"].tolist()
    validation_x = bank["validation_x"].astype(np.float32)
    validation_meta = bank["validation_meta"].tolist()
    train_y = encoder.transform(np.asarray([
        row["label"] for row in train_meta
    ]))
    validation_y = encoder.transform(np.asarray([
        row["label"] for row in validation_meta
    ]))
    train_files = np.asarray([row["file"] for row in train_meta])
    validation_files = np.asarray([
        row["file"] for row in validation_meta
    ])
    source_by_file = dict(zip(clean_files, clean_source))

    pain_bank = np.load(PAIN_CACHE, allow_pickle=True)
    pain_x = pain_bank["X"].astype(np.float32)
    pain_meta = pain_bank["meta"].tolist()
    pain_files = np.asarray([row["file"] for row in pain_meta])

    all_x = np.vstack([clean_x, train_x])
    all_y = np.concatenate([clean_y, train_y])
    all_groups = np.concatenate([clean_files, train_files])
    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42
    )
    predictions = {
        c_value: {
            "validation": np.full(len(validation_y), -1, dtype=int),
            "pain": np.full(len(pain_meta), -1, dtype=int),
        }
        for c_value in C_VALUES
    }
    for fold, (train_index, test_index) in enumerate(
        splitter.split(all_x, all_y, all_groups), start=1
    ):
        test_groups = set(all_groups[test_index])
        train_source = np.asarray([
            source_by_file.get(all_groups[index], "unknown")
            for index in train_index
        ])
        core_pain = train_index[
            (all_y[train_index] == pain) & (train_source != "dbl_tier2")
        ]
        fit_indices = np.concatenate([train_index, core_pain])
        validation_heldout = np.asarray([
            index
            for index, file in enumerate(validation_files)
            if file in test_groups
        ], dtype=int)
        pain_heldout = np.asarray([
            index
            for index, file in enumerate(pain_files)
            if file in test_groups
        ], dtype=int)
        for c_value in C_VALUES:
            model = pipeline(all_y[fit_indices], c_value)
            model.fit(all_x[fit_indices], all_y[fit_indices])
            predictions[c_value]["validation"][validation_heldout] = (
                model.predict(validation_x[validation_heldout])
            )
            predictions[c_value]["pain"][pain_heldout] = model.predict(
                pain_x[pain_heldout]
            )
        print(
            f"fold {fold}/5 elapsed={time.time() - started:.0f}s",
            flush=True,
        )

    results = {}
    for c_value, values in predictions.items():
        validation_pred = values["validation"]
        pain_pred = values["pain"]
        nonpain = validation_y != pain
        by_snr = {}
        for snr in (3.0, 5.0, 8.0, 10.0):
            indices = np.asarray([
                index
                for index, row in enumerate(pain_meta)
                if float(row["snr_db"]) == snr
            ])
            by_snr[str(snr)] = round(float(np.mean(
                pain_pred[indices] == pain
            )), 4)
        results[str(c_value)] = {
            "validation_accuracy": round(float(accuracy_score(
                validation_y, validation_pred
            )), 4),
            "validation_balanced_accuracy": round(float(
                balanced_accuracy_score(validation_y, validation_pred)
            ), 4),
            "validation_pain_recall": round(float(np.mean(
                validation_pred[validation_y == pain] == pain
            )), 4),
            "false_pain_rate": round(float(np.mean(
                validation_pred[nonpain] == pain
            )), 4),
            "low_snr_pain_accuracy": round(float(np.mean(
                pain_pred == pain
            )), 4),
            "low_snr_by_snr": by_snr,
        }

    baseline = results["1.0"]
    eligible = [
        (row["low_snr_pain_accuracy"], row["validation_balanced_accuracy"],
         float(name))
        for name, row in results.items()
        if (
            row["validation_balanced_accuracy"]
            >= baseline["validation_balanced_accuracy"] - 0.01
            and row["false_pain_rate"] <= baseline["false_pain_rate"] + 0.01
        )
    ]
    selected_c = max(eligible)[2]
    selected = results[str(selected_c)]

    # Fit once after selection. The external suite is evaluation-only.
    core_pain = np.arange(len(all_y))[
        (all_y == pain)
        & (np.asarray([
            source_by_file.get(file, "unknown")
            for file in all_groups
        ]) != "dbl_tier2")
    ]
    fit_indices = np.concatenate([np.arange(len(all_y)), core_pain])
    final = pipeline(all_y[fit_indices], selected_c)
    final.fit(all_x[fit_indices], all_y[fit_indices])
    external = []
    for row in json.load(open(ENV_MANIFEST, encoding="utf-8"))["files"]:
        if row["kind"] != "cry_mix":
            continue
        audio, _ = librosa.load(
            os.path.join(ENV_DIR, row["file"]), sr=SR, mono=True
        )
        features = []
        for segment in segs(audio, SR):
            feature = extract_features(segment, SR, loudness="peak")
            if feature is not None:
                features.append(feature)
        predicted = final.predict(np.asarray(features))
        external.append({
            "file": row["file"],
            "expected": row["expected_cause"],
            "predicted_counts": {
                encoder.classes_[index]: int(count)
                for index, count in enumerate(np.bincount(
                    predicted, minlength=len(encoder.classes_)
                ))
                if count
            },
            "correct": bool(
                np.bincount(predicted).argmax()
                == encoder.transform([row["expected_cause"]])[0]
            ),
        })

    report = {
        "schema": "cry-agent-pain-svm-tuning-v1",
        "playback": "none",
        "selection_rule": (
            "highest low-SNR pain accuracy among models within 1 point of "
            "baseline balanced accuracy and false-pain rate"
        ),
        "selected_c": selected_c,
        "results": results,
        "external": external,
        "external_correct": int(sum(row["correct"] for row in external)),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    lines = [
        "# Pain SVM regularization tuning",
        "",
        "No audio was played. Model selection uses grouped fold-3 "
        "validation and the dedicated low-SNR pain bank only.",
        "",
        "| C | 3 dB | 5 dB | 8 dB | 10 dB | Low-SNR | "
        "Validation pain | False pain | Validation balanced |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in results.items():
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{row['low_snr_by_snr'][str(snr)]:.1%}"
                for snr in (3.0, 5.0, 8.0, 10.0)
            )
            + f" | {row['low_snr_pain_accuracy']:.1%}"
            + f" | {row['validation_pain_recall']:.1%}"
            + f" | {row['false_pain_rate']:.1%}"
            + f" | {row['validation_balanced_accuracy']:.1%} |"
        )
    lines.extend([
        "",
        f"Selected C: `{selected_c}`. External direct-cause accuracy: "
        f"{report['external_correct']}/12.",
        "",
    ])
    with open(REPORT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
