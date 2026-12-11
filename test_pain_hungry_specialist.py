"""Evaluate a Donate-source pain/hungry consistency specialist.

The external challenge is not used for model or threshold selection. It is
evaluated only after the threshold is fixed on grouped fold-3 mixtures.
No audio is played.
"""

import json
import os
import time

import librosa
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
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
REPORT_JSON = "reports/pain_hungry_specialist.json"
REPORT_MD = "reports/pain_hungry_specialist.md"


def fit_model(kind):
    if kind == "hist":
        return HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.08,
            l2_regularization=1,
            class_weight="balanced",
            random_state=42,
        )
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", SVC(
            C=float(kind),
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        )),
    ])


def select_threshold(probabilities, truth, specificity_target=0.95):
    eligible = []
    for threshold in np.unique(probabilities):
        predicted = probabilities >= threshold
        negatives = truth == 0
        positives = truth == 1
        specificity = np.mean(~predicted[negatives])
        recall = np.mean(predicted[positives])
        if specificity >= specificity_target:
            eligible.append((recall, specificity, float(threshold)))
    return max(eligible)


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
    hungry = int(encoder.transform(["hungry"])[0])

    bank = np.load(NOISE_CACHE, allow_pickle=True)
    train_x = bank["train_x"].astype(np.float32)
    train_meta = bank["train_meta"].tolist()
    validation_x = bank["validation_x"].astype(np.float32)
    validation_meta = bank["validation_meta"].tolist()
    train_text = np.asarray([row["label"] for row in train_meta])
    validation_text = np.asarray([
        row["label"] for row in validation_meta
    ])
    train_y = encoder.transform(train_text)
    validation_y = encoder.transform(validation_text)
    train_files = np.asarray([row["file"] for row in train_meta])
    validation_files = np.asarray([
        row["file"] for row in validation_meta
    ])
    source_by_file = dict(zip(clean_files, clean_source))

    clean_donate = np.where(clean_source == "donate")[0]
    train_donate = np.asarray([
        index
        for index, file in enumerate(train_files)
        if source_by_file.get(file) == "donate"
    ])
    validation_donate = np.asarray([
        index
        for index, file in enumerate(validation_files)
        if source_by_file.get(file) == "donate"
    ])
    train_features = np.vstack([
        clean_x[clean_donate],
        train_x[train_donate],
    ])
    train_labels = np.concatenate([
        clean_y[clean_donate],
        train_y[train_donate],
    ])
    train_groups = np.concatenate([
        clean_files[clean_donate],
        train_files[train_donate],
    ])
    splits = list(StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42
    ).split(train_features, train_labels, train_groups))

    methods = {
        "all_rest_C0.5": ("0.5", False),
        "all_rest_C2": ("2", False),
        "all_rest_hist": ("hist", False),
        "pain_hungry_C0.5": ("0.5", True),
        "pain_hungry_C2": ("2", True),
        "pain_hungry_hist": ("hist", True),
    }
    probabilities = {
        name: np.full(len(validation_donate), np.nan)
        for name in methods
    }
    for fold, (train_index, test_index) in enumerate(splits, start=1):
        test_groups = set(train_groups[test_index])
        heldout = np.asarray([
            index
            for index, file in enumerate(validation_files[validation_donate])
            if file in test_groups
        ], dtype=int)
        for name, (kind, pair_only) in methods.items():
            selected = train_index
            if pair_only:
                selected = train_index[
                    np.isin(train_labels[train_index], [pain, hungry])
                ]
            truth = (train_labels[selected] == pain).astype(int)
            if len(np.unique(truth)) != 2:
                raise ValueError(f"{name} fold has one training class")
            model = fit_model(kind)
            model.fit(train_features[selected], truth)
            probabilities[name][heldout] = model.predict_proba(
                validation_x[validation_donate[heldout]]
            )[:, 1]
        print(
            f"fold {fold}/5 heldout={len(heldout)} "
            f"elapsed={time.time() - started:.0f}s",
            flush=True,
        )

    assert all(np.all(np.isfinite(values)) for values in probabilities.values())
    validation_truth = validation_y[validation_donate]
    results = {}
    for name, (_, pair_only) in methods.items():
        valid = (
            np.isin(validation_truth, [pain, hungry])
            if pair_only
            else np.ones(len(validation_truth), dtype=bool)
        )
        truth = (validation_truth[valid] == pain).astype(int)
        values = probabilities[name][valid]
        recall, specificity, threshold = select_threshold(values, truth)
        results[name] = {
            "samples": int(len(truth)),
            "pain_support": int(truth.sum()),
            "roc_auc": round(float(roc_auc_score(truth, values)), 4),
            "average_precision": round(float(
                average_precision_score(truth, values)
            ), 4),
            "threshold": round(float(threshold), 6),
            "pain_recall": round(float(recall), 4),
            "specificity": round(float(specificity), 4),
        }

    eligible = [
        (row["pain_recall"], row["roc_auc"], name)
        for name, row in results.items()
        if row["specificity"] >= 0.95
    ]
    selected_name = max(eligible)[2]
    selected = results[selected_name]
    kind, pair_only = methods[selected_name]

    final_train = np.arange(len(train_labels))
    if pair_only:
        final_train = final_train[
            np.isin(train_labels, [pain, hungry])
        ]
    final_truth = (train_labels[final_train] == pain).astype(int)
    final_model = fit_model(kind)
    final_model.fit(train_features[final_train], final_truth)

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
        pain_probability = float(final_model.predict_proba(
            np.asarray(features)
        )[:, 1].mean())
        external.append({
            "file": row["file"],
            "expected": row["expected_cause"],
            "pain_probability": round(pain_probability, 4),
            "would_override_to_pain": (
                pain_probability >= selected["threshold"]
            ),
        })

    report = {
        "schema": "cry-agent-pain-hungry-specialist-v1",
        "playback": "none",
        "selection": "highest recall at >=95% specificity on fold 3",
        "selected": selected_name,
        "selected_threshold": selected["threshold"],
        "validation": results,
        "external": external,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    lines = [
        "# Pain versus hungry consistency specialist",
        "",
        "No audio was played. Threshold selection uses grouped fold-3 "
        "Donate mixtures only; the external challenge is evaluated once "
        "after selection.",
        "",
        "| Model | Validation classes | AUC | AP | Recall | Specificity |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        scope = "pain/hungry" if methods[name][1] else "all Donate"
        lines.append(
            f"| `{name}` | {scope} | {result['roc_auc']:.4f} | "
            f"{result['average_precision']:.4f} | "
            f"{result['pain_recall']:.1%} | "
            f"{result['specificity']:.1%} |"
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
            f"{row['pain_probability']:.3f} | "
            f"{row['would_override_to_pain']} |"
        )
    lines.extend([
        "",
        "The specialist is connected to production only if both external "
        "pain mixtures are detected without unsafe non-pain overrides.",
        "",
    ])
    with open(REPORT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
