"""Fast whole-case IFPaLVD validation for source-balancing variants."""

import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from test_clinical_pain import (
    aggregate_fold_results,
    fold_metrics,
    predict_scores,
)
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
REPORT_JSON = "reports/clinical_pain_fast_v1.json"
REPORT_MD = "reports/clinical_pain_fast_v1.md"
FOLDS = 5
CORE_PAIN_MULTIPLIER = 2


def case_group(path):
    case = Path(path).name.split("_", 1)[0]
    case = case.replace("kasus ", "").strip()
    return f"ifpalvd:case:{case}"


def fit_model(x, y, sources, pain_index):
    core_pain = (sources != "dbl_tier2") & (y == pain_index)
    parts = [x]
    labels = [y]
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
    started = time.time()
    variants = {
        "painanchor25": {
            ("ccbysa4_fiveclass", "*"): 0.25,
            ("ccbysa4_fiveclass", "pain"): 1.0,
        },
        "painanchor10": {
            ("ccbysa4_fiveclass", "*"): 0.10,
            ("ccbysa4_fiveclass", "pain"): 1.0,
        },
    }
    data = np.load(CLEAN_CACHE, allow_pickle=True)
    clean_x = data["X"].astype(np.float32)
    clean_text = data["y"].astype(str)
    clean_sources = data["sources"].astype(str)
    clean_files = data["files"].astype(str)
    source_by_file = dict(zip(clean_files, clean_sources))

    bank = np.load(NOISE_CACHE, allow_pickle=True)
    train_x = bank["train_x"].astype(np.float32)
    validation_x = bank["validation_x"].astype(np.float32)
    train_meta = bank["train_meta"].tolist()
    validation_meta = bank["validation_meta"].tolist()
    clinical = np.load(CLINICAL_NOISE_CACHE, allow_pickle=True)
    clinical_x = clinical["x"].astype(np.float32)
    clinical_meta = clinical["meta"].tolist()

    classes = sorted(set(clean_text))
    class_index = {label: index for index, label in enumerate(classes)}
    pain_index = class_index["pain"]
    clinical_cases = sorted({
        case_group(path)
        for path, source in zip(clean_files, clean_sources)
        if source == "ifpalvd"
    })
    rng = np.random.RandomState(42)
    rng.shuffle(clinical_cases)
    folds = [
        set(clinical_cases[index::FOLDS])
        for index in range(FOLDS)
    ]

    jobs = []
    for variant_name, rules in variants.items():
        for fold_index, heldout in enumerate(folds, start=1):
            jobs.append((variant_name, rules, fold_index, heldout))

    def evaluate(job):
        variant_name, rules, fold_index, heldout = job
        clean_keep = np.asarray([
            subsample_row(
                source,
                label,
                path,
                index,
                rules,
            )
            for index, (source, label, path)
            in enumerate(zip(clean_sources, clean_text, clean_files))
        ])
        clean_groups = np.asarray([
            case_group(path) if source == "ifpalvd" else f"{source}:{path}"
            for source, path in zip(clean_sources, clean_files)
        ])
        clean_train = clean_keep & ~np.isin(clean_groups, list(heldout))
        clean_test = np.isin(clean_groups, list(heldout))

        train_keep = np.asarray([
            subsample_row(
                source_by_file.get(row["file"], "unknown"),
                row["label"],
                row["file"],
                (
                    row.get("source_segment"),
                    row.get("snr_db"),
                    row.get("background"),
                ),
                rules,
            )
            for row in train_meta
        ])
        validation_keep = np.asarray([
            subsample_row(
                source_by_file.get(row["file"], "unknown"),
                row["label"],
                row["file"],
                (
                    row.get("source_segment"),
                    row.get("snr_db"),
                    row.get("background"),
                ),
                rules,
            )
            for row in validation_meta
        ])
        train_groups = np.asarray([
            (
                case_group(row["file"])
                if source_by_file.get(row["file"]) == "ifpalvd"
                else f"{source_by_file.get(row['file'], 'unknown')}:"
                f"{row['file']}"
            )
            for row in train_meta
        ])
        validation_groups = np.asarray([
            (
                case_group(row["file"])
                if source_by_file.get(row["file"]) == "ifpalvd"
                else f"{source_by_file.get(row['file'], 'unknown')}:"
                f"{row['file']}"
            )
            for row in validation_meta
        ])
        train_keep &= ~np.isin(train_groups, list(heldout))
        validation_keep &= ~np.isin(
            validation_groups,
            list(heldout),
        )

        clean_train_y = np.asarray([
            class_index[label] for label in clean_text[clean_train]
        ])
        noise_train_y = np.asarray([
            class_index[row["label"]]
            for row, keep in zip(train_meta, train_keep)
            if keep
        ])
        validation_train_y = np.asarray([
            class_index[row["label"]]
            for row, keep in zip(validation_meta, validation_keep)
            if keep
        ])
        clean_train_x = clean_x[clean_train]
        noise_train_x = train_x[train_keep]
        validation_train_x = validation_x[validation_keep]
        train_x_all = np.vstack([
            clean_train_x,
            noise_train_x,
            validation_train_x,
            clean_train_x,
        ])
        train_y_all = np.concatenate([
            clean_train_y,
            noise_train_y,
            validation_train_y,
            clean_train_y,
        ])
        train_sources = np.concatenate([
            clean_sources[clean_train],
            np.asarray([
                source_by_file.get(row["file"], "unknown")
                for row, keep in zip(train_meta, train_keep)
                if keep
            ]),
            np.asarray([
                source_by_file.get(row["file"], "unknown")
                for row, keep in zip(validation_meta, validation_keep)
                if keep
            ]),
            clean_sources[clean_train],
        ])
        model = fit_model(
            train_x_all,
            train_y_all,
            train_sources,
            pain_index,
        )

        clean_test_text = clean_text[clean_test]
        clean_test_y = np.asarray([
            class_index[label] for label in clean_test_text
        ])
        clean_scores = predict_scores(model, clean_x[clean_test])
        clean_result = fold_metrics(
            clean_test_y,
            clean_scores,
            clean_files[clean_test].tolist(),
            classes,
        )

        clinical_groups = np.asarray([
            case_group(row["file"]) for row in clinical_meta
        ])
        noisy_test = np.isin(clinical_groups, list(heldout))
        noisy_y = np.full(int(noisy_test.sum()), pain_index, dtype=int)
        noisy_scores = predict_scores(model, clinical_x[noisy_test])
        noisy_result = fold_metrics(
            noisy_y,
            noisy_scores,
            [
                row["file"]
                for row, keep in zip(clinical_meta, noisy_test)
                if keep
            ],
            classes,
        )
        return (
            variant_name,
            fold_index,
            clean_result,
            noisy_result,
        )

    results = defaultdict(list)
    noisy_results = defaultdict(list)
    completed = 0
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(evaluate, job) for job in jobs]
        for future in as_completed(futures):
            variant_name, fold, clean_result, noisy_result = future.result()
            results[variant_name].append(clean_result)
            noisy_results[variant_name].append(noisy_result)
            completed += 1
            print(
                f"complete {completed}/{len(jobs)}: "
                f"{variant_name} fold {fold}",
                flush=True,
            )

    summary = {}
    for variant_name in variants:
        clean = aggregate_fold_results(results[variant_name])
        noisy = aggregate_fold_results(noisy_results[variant_name])
        summary[variant_name] = {
            "clean": clean,
            "noisy": noisy,
            "combined_recording_pain_recall": round(float(
                (
                    clean["recording_accuracy"] * clean["recordings"]
                    + noisy["recording_accuracy"] * noisy["recordings"]
                ) / (clean["recordings"] + noisy["recordings"])
            ), 4),
        }

    report = {
        "schema": "cry-agent-clinical-pain-fast-v1",
        "playback": "none",
        "protocol": {
            "folds": FOLDS,
            "case_disjoint_ifpalvd": True,
            "mode": "noise_aug_clean2",
            "core_pain_multiplier": CORE_PAIN_MULTIPLIER,
            "estimator_output": "Uncalibrated SVC class scores.",
        },
        "variants": summary,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    lines = [
        "# Fast clinical pain validation",
        "",
        "No audio was played. IFPaLVD recordings are held out by complete",
        "infant case. The external household challenge is not involved.",
        "",
        "| Variant | Clean recall | Noisy recall | Combined recall |",
        "|---|---:|---:|---:|",
    ]
    for name, result in summary.items():
        lines.append(
            f"| `{name}` | "
            f"{result['clean']['recording_pain_recall']:.1%} | "
            f"{result['noisy']['recording_pain_recall']:.1%} | "
            f"{result['combined_recording_pain_recall']:.1%} |"
        )
    lines.append("")
    with open(REPORT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(json.dumps({
        name: {
            "clean": result["clean"]["recording_pain_recall"],
            "noisy": result["noisy"]["recording_pain_recall"],
            "combined": result["combined_recording_pain_recall"],
        }
        for name, result in summary.items()
    }, indent=2))
    print(f"report={REPORT_MD}")


if __name__ == "__main__":
    main()
