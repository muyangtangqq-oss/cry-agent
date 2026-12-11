"""Compare base and Tier-2-expanded models on held-out low-SNR pain audio.

The final model must not be used for validation because it has already seen
the fold-3 source recordings. This script recreates grouped cross-validation
models and evaluates the same held-out pain recordings at 3, 5, 8 and 10 dB.
No audio is played.
"""

import json
import os
import time
from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

from train_augmented import make_pipeline
from train_noise_robust_cause import (
    background_sets,
    build_noise_bank,
    challenge_exclusions,
)

BASE_CACHE = os.path.expanduser("~/.cache/cry-agent/train8_peak.npz")
EXPANDED_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_tier2_v1.npz"
)
NOISE_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/noise_robust_cause_tier2_v1.npz"
)
PAIN_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/low_snr_pain_fold3_v1.npz"
)
REPORT_JSON = "reports/low_snr_pain.json"
REPORT_MD = "reports/low_snr_pain.md"
LOW_SNRS = (3.0, 5.0, 8.0, 10.0)


def load_clean(path):
    data = np.load(path, allow_pickle=True)
    excluded = challenge_exclusions()
    keep = np.asarray([
        os.path.basename(file) not in excluded
        for file in data["files"].astype(str)
    ])
    return (
        data["X"].astype(np.float32)[keep],
        data["y"].astype(str)[keep],
        data["sources"].astype(str)[keep],
        data["files"].astype(str)[keep],
    )


def load_pain_bank(jobs=9):
    if os.path.exists(PAIN_CACHE):
        data = np.load(PAIN_CACHE, allow_pickle=True)
        return data["X"].astype(np.float32), data["meta"].tolist()
    backgrounds = background_sets()["validation"]
    X, metadata = build_noise_bank(
        backgrounds,
        segment_offset=0,
        max_per_file=len(LOW_SNRS),
        snrs=LOW_SNRS,
        prefix="low-pain",
        jobs=jobs,
        label_filter={"pain"},
        all_snrs=True,
    )
    np.savez_compressed(
        PAIN_CACHE, X=X, meta=np.asarray(metadata, dtype=object)
    )
    return X, metadata


def evaluate(truth, predictions, metadata, classes):
    result = {
        "n": int(len(truth)),
        "accuracy": round(float(accuracy_score(truth, predictions)), 4),
        "predicted": dict(Counter(
            classes[int(index)] for index in predictions
        )),
        "by_snr": {},
    }
    for snr in LOW_SNRS:
        indices = np.asarray([
            index
            for index, row in enumerate(metadata)
            if float(row["snr_db"]) == snr
        ])
        result["by_snr"][str(snr)] = {
            "n": int(len(indices)),
            "accuracy": round(float(accuracy_score(
                truth[indices], predictions[indices]
            )), 4),
        }
    return result


def main():
    started = time.time()
    base_x, base_text, base_source, base_files = load_clean(BASE_CACHE)
    expanded_x, expanded_text, expanded_source, expanded_files = (
        load_clean(EXPANDED_CACHE)
    )
    encoder = LabelEncoder().fit(expanded_text)
    base_y = encoder.transform(base_text)
    expanded_y = encoder.transform(expanded_text)
    bank = np.load(NOISE_CACHE, allow_pickle=True)
    noise_x = bank["train_x"].astype(np.float32)
    noise_meta = bank["train_meta"].tolist()
    noise_text = np.asarray([row["label"] for row in noise_meta])
    noise_y = encoder.transform(noise_text)
    noise_files = np.asarray([row["file"] for row in noise_meta])

    pain_x, pain_meta = load_pain_bank()
    pain_truth = np.full(
        len(pain_meta), int(encoder.transform(["pain"])[0]), dtype=int
    )
    pain_files = np.asarray([row["file"] for row in pain_meta])
    expanded_source_by_file = dict(zip(expanded_files, expanded_source))
    noise_source_by_file = {
        row["file"]: expanded_source_by_file.get(row["file"], "unknown")
        for row in noise_meta
    }
    old_files = set(base_files)

    split_x = np.vstack([expanded_x, noise_x])
    split_y = np.concatenate([expanded_y, noise_y])
    split_groups = np.concatenate([expanded_files, noise_files])
    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42
    )
    variant_names = (
        "expanded",
        "without_tier2_pain",
        "core_pain_2x",
        "dynamic_pain_2x",
    )
    predictions = {
        name: np.full(len(pain_meta), -1, dtype=int)
        for name in ("base", *variant_names)
    }
    pain_index = int(encoder.transform(["pain"])[0])
    all_x = np.vstack([expanded_x, noise_x])
    all_y = np.concatenate([expanded_y, noise_y])
    all_source = np.concatenate([
        expanded_source,
        np.asarray([
            noise_source_by_file.get(file, "unknown")
            for file in noise_files
        ]),
    ])
    for fold, (train_index, test_index) in enumerate(
        splitter.split(split_x, split_y, split_groups), start=1
    ):
        test_groups = set(split_groups[test_index])
        expanded_clean_train = train_index[train_index < len(expanded_x)]
        expanded_noise_train = (
            train_index[train_index >= len(expanded_x)] - len(expanded_x)
        )
        all_train_rows = np.concatenate([
            expanded_clean_train,
            expanded_noise_train + len(expanded_x),
        ])
        core_pain = all_train_rows[
            (all_y[all_train_rows] == pain_index)
            & (all_source[all_train_rows] != "dbl_tier2")
        ]
        dynamic_pain = all_train_rows[
            (all_y[all_train_rows] == pain_index)
            & (all_source[all_train_rows] == "dynamic")
        ]
        tier2_pain = all_train_rows[
            (all_y[all_train_rows] == pain_index)
            & (all_source[all_train_rows] == "dbl_tier2")
        ]
        variant_rows = {
            "expanded": all_train_rows,
            "without_tier2_pain": all_train_rows[
                ~np.isin(all_train_rows, tier2_pain)
            ],
            "core_pain_2x": np.concatenate([
                all_train_rows, core_pain
            ]),
            "dynamic_pain_2x": np.concatenate([
                all_train_rows, dynamic_pain
            ]),
        }
        candidates = {}
        for name, rows in variant_rows.items():
            candidate = make_pipeline(all_y[rows], probability=False)
            candidate.fit(all_x[rows], all_y[rows])
            candidates[name] = candidate

        base_clean_train = np.asarray([
            index
            for index, file in enumerate(base_files)
            if file not in test_groups
        ], dtype=int)
        base_noise_train = np.asarray([
            index
            for index, file in enumerate(noise_files)
            if file in old_files and file not in test_groups
        ], dtype=int)
        baseline = make_pipeline(
            np.concatenate([
                base_y[base_clean_train],
                noise_y[base_noise_train],
            ]),
            probability=False,
        )
        baseline.fit(
            np.vstack([
                base_x[base_clean_train],
                noise_x[base_noise_train],
            ]),
            np.concatenate([
                base_y[base_clean_train],
                noise_y[base_noise_train],
            ]),
        )

        heldout = np.asarray([
            index
            for index, file in enumerate(pain_files)
            if file in test_groups
        ], dtype=int)
        predictions["base"][heldout] = baseline.predict(pain_x[heldout])
        for name, candidate in candidates.items():
            predictions[name][heldout] = candidate.predict(
                pain_x[heldout]
            )
        print(
            f"fold {fold}/5 heldout pain={len(heldout)} "
            f"elapsed={time.time() - started:.0f}s",
            flush=True,
        )

    assert all(np.all(pred >= 0) for pred in predictions.values())
    classes = list(encoder.classes_)
    results = {
        name: evaluate(pain_truth, pred, pain_meta, classes)
        for name, pred in predictions.items()
    }
    source_groups = {}
    for source_name in ("donate", "dbl", "dynamic", "dbl_tier2"):
        indices = np.asarray([
            index
            for index, file in enumerate(pain_files)
            if expanded_source_by_file.get(file) == source_name
        ])
        if not len(indices):
            continue
        source_groups[source_name] = {
            "n": int(len(indices)),
            "accuracy": {
                name: round(float(accuracy_score(
                    pain_truth[indices], pred[indices]
                )), 4)
                for name, pred in predictions.items()
            },
        }

    report = {
        "schema": "cry-agent-low-snr-pain-v1",
        "playback": "none",
        "samples": int(len(pain_meta)),
        "snrs_db": list(LOW_SNRS),
        "base_training": "core corpora only",
        "expanded_training": (
            "core corpora plus deduplicated InfantCry-DBL Tier-2"
        ),
        "results": results,
        "by_source": source_groups,
        "expanded_classification_report": classification_report(
            pain_truth,
            predictions["expanded"],
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0,
            output_dict=True,
        ),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    assert results["core_pain_2x"]["accuracy"] >= 0.40
    assert (
        results["core_pain_2x"]["by_snr"]["3.0"]["accuracy"]
        > results["base"]["by_snr"]["3.0"]["accuracy"]
    )
    for source_name in ("donate", "dynamic"):
        assert (
            source_groups[source_name]["accuracy"]["core_pain_2x"]
            >= source_groups[source_name]["accuracy"]["base"]
        )
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    lines = [
        "# Low-SNR pain validation",
        "",
        "No audio was played. Models are retrained in five grouped folds; "
        "source recordings used for validation are excluded from each fold.",
        "",
        "| Model | 3 dB | 5 dB | 8 dB | 10 dB | Overall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{result['by_snr'][str(snr)]['accuracy']:.1%}"
                for snr in LOW_SNRS
            )
            + f" | {result['accuracy']:.1%} |"
        )
    lines.extend([
        "",
        "Tier-2 labels are unconfirmed auxiliary data. They are used to "
        "improve acoustic coverage, not treated as verified causes.",
        "",
    ])
    with open(REPORT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
