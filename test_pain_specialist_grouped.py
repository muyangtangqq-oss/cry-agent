"""Evaluate a recording-grouped independent pain-versus-rest specialist.

The external household mixtures are used only after model and threshold
selection. Audio is decoded for feature extraction only; nothing is played.
"""

import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train_noise_robust_cause import ENV_DIR, ENV_MANIFEST, predict_file

CLEAN_CACHE = os.path.expanduser(os.environ.get(
    "CRY_AGENT_PAIN_SPECIALIST_CLEAN_CACHE",
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz",
))
NOISE_CACHE = os.path.expanduser(os.environ.get(
    "CRY_AGENT_PAIN_SPECIALIST_NOISE_CACHE",
    "~/.cache/cry-agent/noise_robust_cause_pain_v3.npz",
))
CLINICAL_NOISE_CACHE = os.path.expanduser(os.environ.get(
    "CRY_AGENT_PAIN_SPECIALIST_CLINICAL_NOISE_CACHE",
    "~/.cache/cry-agent/ifpalvd_noise_validation_v1.npz",
))
REPORT_JSON = "reports/pain_specialist_grouped_v1.json"
REPORT_MD = "reports/pain_specialist_grouped_v1.md"
FOLDS = 5
SPECIFICITY_TARGET = 0.97


def recording_group(source, path):
    name = Path(path).name
    if source == "ifpalvd":
        case = name.split("_", 1)[0].replace("kasus ", "").strip()
        return f"ifpalvd:case:{case}"
    if source == "donate" or source.startswith("ccbysa4_"):
        stem = Path(path).stem
        if len(stem) >= 36 and stem.count("-") >= 4:
            return f"{source}:upload:{stem[:36].lower()}"
    return f"{source}:{path}"


def make_model(name):
    if name.startswith("svc_"):
        c_value = float(name.split("_", 1)[1])
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", SVC(
                C=c_value,
                kernel="rbf",
                gamma="scale",
                class_weight="balanced",
                probability=False,
                random_state=42,
            )),
        ])
    if name == "hist":
        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            l2_regularization=1,
            class_weight="balanced",
            random_state=42,
        )
    raise ValueError(name)


def positive_scores(model, x):
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x))[:, 1]
    scores = np.asarray(model.decision_function(x)).reshape(-1)
    return 1.0 / (1.0 + np.exp(-scores))


def recording_rows(files, truth, scores):
    grouped = defaultdict(list)
    for index, path in enumerate(files):
        grouped[path].append(index)
    rows = []
    for path, indices in sorted(grouped.items()):
        index = np.asarray(indices)
        rows.append({
            "file": Path(path).name,
            "truth": int(truth[index[0]]),
            "score": float(np.mean(scores[index])),
        })
    return rows


def select_threshold(rows, specificity_target=SPECIFICITY_TARGET):
    truth = np.asarray([row["truth"] for row in rows])
    scores = np.asarray([row["score"] for row in rows])
    negatives = truth == 0
    positives = truth == 1
    candidates = []
    for threshold in np.unique(scores):
        predicted = scores >= threshold
        specificity = float(np.mean(~predicted[negatives]))
        recall = float(np.mean(predicted[positives]))
        if specificity >= specificity_target:
            candidates.append((recall, specificity, float(threshold)))
    if not candidates:
        raise RuntimeError("no threshold satisfies specificity target")
    return max(candidates)


def threshold_metrics(rows, threshold, expected_positive_total=None):
    predicted = np.asarray([
        row["score"] >= threshold for row in rows
    ])
    truth = np.asarray([row["truth"] for row in rows])
    positives = truth == 1
    negatives = truth == 0
    positive_correct = int(np.sum(predicted[positives]))
    negative_correct = int(np.sum(~predicted[negatives]))
    return {
        "recordings": int(len(rows)),
        "pain_recordings": int(positives.sum()),
        "pain_correct": positive_correct,
        "pain_recall": round(float(
            positive_correct / max(1, int(positives.sum()))
        ), 4),
        "nonpain_recordings": int(negatives.sum()),
        "nonpain_correct": negative_correct,
        "specificity": round(float(
            negative_correct / max(1, int(negatives.sum()))
        ), 4),
        "rows": rows,
    }


def main():
    started = time.time()
    clean = np.load(CLEAN_CACHE, allow_pickle=True)
    clean_x = clean["X"].astype(np.float32)
    clean_text = clean["y"].astype(str)
    clean_files = clean["files"].astype(str)
    clean_sources = clean["sources"].astype(str)
    source_by_file = dict(zip(clean_files, clean_sources))
    clean_binary = (clean_text == "pain").astype(int)

    noise = np.load(NOISE_CACHE, allow_pickle=True)
    train_x = noise["train_x"].astype(np.float32)
    validation_x = noise["validation_x"].astype(np.float32)
    train_meta = noise["train_meta"].tolist()
    validation_meta = noise["validation_meta"].tolist()

    clinical = np.load(CLINICAL_NOISE_CACHE, allow_pickle=True)
    clinical_x = clinical["x"].astype(np.float32)
    clinical_meta = clinical["meta"].tolist()

    datasets = [
        ("clean", clean_x, clean_files.tolist(), clean_binary),
        (
            "noise_train",
            train_x,
            [row["file"] for row in train_meta],
            np.asarray([row["label"] == "pain" for row in train_meta], dtype=int),
        ),
        (
            "noise_validation",
            validation_x,
            [row["file"] for row in validation_meta],
            np.asarray([
                row["label"] == "pain" for row in validation_meta
            ], dtype=int),
        ),
        (
            "clinical_noise",
            clinical_x,
            [row["file"] for row in clinical_meta],
            np.ones(len(clinical_meta), dtype=int),
        ),
    ]
    offsets = {}
    cursor = 0
    x_parts = []
    y_parts = []
    file_parts = []
    for name, values, files, labels in datasets:
        offsets[name] = (cursor, cursor + len(values))
        cursor += len(values)
        x_parts.append(values)
        y_parts.append(labels)
        file_parts.extend(files)
    X = np.vstack(x_parts)
    y = np.concatenate(y_parts)
    files = np.asarray(file_parts, dtype=object)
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
    ).split(X, y, groups))

    methods = ("svc_0.5", "svc_1", "svc_2", "hist")
    scores = {
        name: np.full(len(y), np.nan, dtype=float)
        for name in methods
    }

    def evaluate_fold(fold_index, train_index, test_index):
        local = {}
        for name in methods:
            model = make_model(name)
            model.fit(X[train_index], y[train_index])
            local[name] = positive_scores(model, X[test_index])
        return fold_index, test_index, local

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
            print(f"fold {fold}/{FOLDS} complete ({completed}/{FOLDS})", flush=True)

    if not all(np.all(np.isfinite(values)) for values in scores.values()):
        raise RuntimeError("incomplete out-of-fold specialist scores")

    nonclinical_mask = np.zeros(len(y), dtype=bool)
    start, stop = offsets["noise_validation"]
    nonclinical_mask[start:stop] = sources[start:stop] != "ifpalvd"
    clinical_clean_mask = np.zeros(len(y), dtype=bool)
    start, stop = offsets["clean"]
    clinical_clean_mask[start:stop] = sources[start:stop] == "ifpalvd"
    clinical_noise_mask = np.zeros(len(y), dtype=bool)
    start, stop = offsets["clinical_noise"]
    clinical_noise_mask[start:stop] = True

    results = {}
    for name in methods:
        validation_rows = recording_rows(
            files[nonclinical_mask],
            y[nonclinical_mask],
            scores[name][nonclinical_mask],
        )
        recall, specificity, threshold = select_threshold(validation_rows)
        clean_rows = recording_rows(
            files[clinical_clean_mask],
            y[clinical_clean_mask],
            scores[name][clinical_clean_mask],
        )
        noisy_rows = recording_rows(
            files[clinical_noise_mask],
            y[clinical_noise_mask],
            scores[name][clinical_noise_mask],
        )
        validation_values = np.asarray([
            row["score"] for row in validation_rows
        ])
        validation_truth = np.asarray([
            row["truth"] for row in validation_rows
        ])
        results[name] = {
            "validation_auc": round(float(roc_auc_score(
                validation_truth, validation_values
            )), 4),
            "validation_average_precision": round(float(
                average_precision_score(
                    validation_truth, validation_values
                )
            ), 4),
            "threshold": round(threshold, 6),
            "validation_pain_recall": round(recall, 4),
            "validation_specificity": round(specificity, 4),
            "clean_clinical": threshold_metrics(clean_rows, threshold),
            "noisy_clinical": threshold_metrics(noisy_rows, threshold),
        }

    eligible = []
    for name, result in results.items():
        combined_recall = (
            result["clean_clinical"]["pain_correct"]
            + result["noisy_clinical"]["pain_correct"]
        )
        clinical_total = (
            result["clean_clinical"]["pain_recordings"]
            + result["noisy_clinical"]["pain_recordings"]
        )
        result["combined_clinical_recall"] = round(float(
            combined_recall / clinical_total
        ), 4)
        eligible.append((
            result["combined_clinical_recall"],
            result["validation_pain_recall"],
            result["validation_auc"],
            name,
        ))
    selected_name = max(eligible)[3]
    selected = results[selected_name]

    final_model = make_model(selected_name)
    final_model.fit(X, y)
    external = []
    with open(ENV_MANIFEST, encoding="utf-8") as handle:
        manifest = json.load(handle)
    for row in manifest["files"]:
        if row["kind"] != "cry_mix":
            continue
        _, _, probabilities = predict_file(
            final_model,
            ["nonpain", "pain"],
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

    report = {
        "schema": "cry-agent-pain-specialist-grouped-v1",
        "playback": "none",
        "protocol": {
            "folds": FOLDS,
            "groups": (
                "Full recording files; IFPaLVD files are grouped by infant case."
            ),
            "threshold_selection": (
                "Maximum pain recall on non-IFPaLVD fold-3 recording rows "
                f"at specificity >= {SPECIFICITY_TARGET:.0%}."
            ),
            "external_challenge_used_for_selection": False,
        },
        "data": {
            "clean_cache": CLEAN_CACHE,
            "noise_cache": NOISE_CACHE,
            "clinical_noise_cache": CLINICAL_NOISE_CACHE,
            "rows": int(len(y)),
            "recordings": int(len(set(files))),
            "groups": int(len(set(groups))),
            "pain_rows": int(y.sum()),
            "sources": dict(sorted(Counter(sources).items())),
        },
        "selected": selected_name,
        "results": results,
        "external": external,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        "# Grouped independent pain specialist",
        "",
        "No audio was played. Whole recording files are held out from each",
        "training fold, and IFPaLVD recordings are grouped by infant case.",
        "The threshold uses non-IFPaLVD fold-3 recordings only. External",
        "household mixtures are evaluated after selection.",
        "",
        "| Model | Validation AUC | Validation recall | Specificity | "
        "Clean clinical | Noisy clinical | Combined clinical |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        lines.append(
            f"| `{name}` | {result['validation_auc']:.3f} | "
            f"{result['validation_pain_recall']:.1%} | "
            f"{result['validation_specificity']:.1%} | "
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
    lines.extend([
        "",
        "The specialist is suitable for production only if it catches the",
        "external pain mixtures without unsafe non-pain overrides and retains",
        "clinical case-holdout performance.",
        "",
    ])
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
        "external": {
            "pain": sum(
                row["would_override_to_pain"]
                for row in external
                if row["expected"] == "pain"
            ),
            "false_pain": sum(
                row["would_override_to_pain"]
                for row in external
                if row["expected"] != "pain"
            ),
        },
        "report": REPORT_MD,
    }, indent=2))


if __name__ == "__main__":
    main()
