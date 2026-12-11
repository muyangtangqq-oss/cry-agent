"""Experiment with a noise-robust secondary cause classifier.

This script trains a cause classifier on clean cry segments plus deterministic
real/synthetic household-noise mixtures. ESC-50 fold 2 provides training
backgrounds, fold 3 provides held-out validation backgrounds, and fold 1 is
reserved for the external household environment regression suite.

Audio files are only read and analyzed. Nothing is played.
"""
import argparse
import hashlib
import io
import json
import os
import time
from collections import Counter, defaultdict

import joblib
import librosa
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

from test_environment_audio import (
    ENVIRONMENT_SCENARIOS,
    _fit_or_tile,
    _mix_at_snr,
    synthesize_environment,
)
from train_augmented import featurize, make_pipeline
from train_combined_v2 import SR, extract_features, segs
from external_challenges import (
    ENVIRONMENT_REGRESSION_FOLDS,
    challenge_source_files,
    environment_regression_background_names,
    validate_challenge_paths,
)

CLEAN_CACHE = os.path.expanduser(os.environ.get(
    "CRY_AGENT_CLEAN_CACHE",
    "~/.cache/cry-agent/train8_peak.npz",
))
NOISE_CACHE = os.path.expanduser(os.environ.get(
    "CRY_AGENT_NOISE_CACHE",
    "~/.cache/cry-agent/noise_robust_cause_v2.npz",
))
OLD_NOISE_CACHE = os.path.expanduser(os.environ.get(
    "CRY_AGENT_OLD_NOISE_CACHE",
    "~/.cache/cry-agent/noise_robust_cause_v1.npz",
))
ESC50_PARQUET = os.path.expanduser("~/cry-data/esc50/esc50-0.parquet")
ENV_MANIFEST = "test_audio/environment/manifest.json"
ENV_DIR = "test_audio/environment"
CHALLENGE_MANIFEST = "manifests/environment_challenge_sources.json"
REPORT_JSON = os.environ.get(
    "CRY_AGENT_NOISE_REPORT_JSON", "reports/noise_robust_cause.json"
)
REPORT_MD = os.environ.get(
    "CRY_AGENT_NOISE_REPORT_MD", "reports/noise_robust_cause.md"
)
PRIMARY_MODEL_DIR = os.path.expanduser(os.environ.get(
    "CRY_AGENT_MODEL_DIR",
    "~/.config/cry-agent/models",
))


def default_noise_model_dir(primary_model_dir=None):
    """Resolve the nested noise contract under the deployed model tree."""
    primary = primary_model_dir or os.path.expanduser(os.environ.get(
        "CRY_AGENT_MODEL_DIR",
        "~/.config/cry-agent/models",
    ))
    return os.path.expanduser(os.environ.get(
        "CRY_AGENT_NOISE_MODEL_DIR",
        os.path.join(primary, "noise_robust_cause"),
    ))


MODEL_DIR = default_noise_model_dir(PRIMARY_MODEL_DIR)
MODEL_FILENAME = "noise_robust_cause.joblib"
ENCODER_FILENAME = "noise_robust_label_encoder.joblib"
CONFIG_FILENAME = "model_config.json"
REPORT_FILENAME = "noise_robust_cause.json"
ARTIFACT_REPORT_FILENAME = "noise_robust_cause_report.json"

BACKGROUND_CATEGORIES = (
    "vacuum_cleaner",
    "washing_machine",
    "rain",
    "clock_tick",
    "keyboard_typing",
    "door_wood_creaks",
    "footsteps",
    "laughing",
    "breathing",
    "snoring",
    "insects",
    "crickets",
)
MODES = ("baseline", "noise_aug", "noise_aug_clean2")


def challenge_exclusions(manifest_path=CHALLENGE_MANIFEST):
    return challenge_source_files(manifest_path)


def load_clean():
    data = np.load(CLEAN_CACHE, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(str)
    source = data["sources"].astype(str)
    files = data["files"].astype(str)
    validate_challenge_paths(files)
    excluded = challenge_exclusions()
    keep = np.asarray([
        os.path.basename(path) not in excluded for path in files
    ])
    return (
        X[keep],
        y[keep],
        source[keep],
        files[keep],
        excluded,
    )


def load_esc_backgrounds(categories, folds, per_category):
    metadata = pq.read_table(
        ESC50_PARQUET,
        columns=["filename", "fold", "category"],
    ).to_pydict()
    selected = []
    for category in categories:
        rows = [
            filename
            for filename, fold, row_category in zip(
                metadata["filename"],
                metadata["fold"],
                metadata["category"],
            )
            if row_category == category and int(fold) in folds
        ]
        selected.extend(sorted(rows)[:per_category])
    if not selected:
        return []

    table = pq.read_table(
        ESC50_PARQUET,
        filters=[("filename", "in", selected)],
        columns=["filename", "fold", "category", "audio"],
    ).to_pylist()
    table.sort(key=lambda row: row["filename"])
    backgrounds = []
    for row in table:
        audio, _ = librosa.load(
            io.BytesIO(row["audio"]["bytes"]), sr=SR, mono=True
        )
        backgrounds.append({
            "audio": np.asarray(audio, dtype=np.float32),
            "category": row["category"],
            "fold": int(row["fold"]),
            "name": row["filename"],
            "kind": "esc50",
        })
    return backgrounds


def synthetic_backgrounds(seed):
    return [
        {
            "audio": synthesize_environment(kind, seed=seed + index),
            "category": kind,
            "fold": None,
            "name": f"synthetic:{kind}:{seed + index}",
            "kind": "synthetic",
        }
        for index, kind in enumerate(ENVIRONMENT_SCENARIOS)
    ]


def background_sets():
    return {
        "train": (
            load_esc_backgrounds(
                BACKGROUND_CATEGORIES, {2}, per_category=4
            )
            + synthetic_backgrounds(seed=8100)
        ),
        "validation": (
            load_esc_backgrounds(
                BACKGROUND_CATEGORIES, {3}, per_category=3
            )
            + synthetic_backgrounds(seed=8900)
        ),
    }


def _file_offset(path):
    digest = hashlib.sha256(path.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def build_noise_bank(
    backgrounds,
    segment_offset,
    max_per_file,
    snrs,
    prefix,
    jobs,
    label_filter=None,
    source_filter=None,
    all_snrs=False,
):
    data = np.load(CLEAN_CACHE, allow_pickle=True)
    y = data["y"].astype(str)
    sources = data["sources"].astype(str)
    files = data["files"].astype(str)
    excluded = challenge_exclusions()

    row_by_file = defaultdict(list)
    for index, path in enumerate(files):
        row_by_file[path].append(index)

    mixed_audio = []
    metadata = []
    for path in sorted(row_by_file):
        if os.path.basename(path) in excluded:
            continue
        rows = row_by_file[path]
        label = y[rows[0]]
        if label_filter is not None and label not in label_filter:
            continue
        source = sources[rows[0]]
        if source_filter is not None and source not in source_filter:
            continue
        audio, _ = librosa.load(path, sr=SR, mono=True)
        source_segments = segs(audio, SR)
        if not source_segments:
            continue
        variant_count = (
            max_per_file
            if all_snrs
            else min(max_per_file, len(source_segments))
        )
        for variant_index in range(variant_count):
            source_index = (
                segment_offset
                + (
                    variant_index // len(snrs)
                    if all_snrs
                    else variant_index
                )
            ) % len(source_segments)
            source = source_segments[source_index]
            offset_key = _file_offset(
                f"{path}:{prefix}:{variant_index}"
            )
            background = backgrounds[offset_key % len(backgrounds)]
            snr = float(
                snrs[variant_index % len(snrs)]
                if all_snrs
                else snrs[offset_key % len(snrs)]
            )
            background_audio = _fit_or_tile(
                background["audio"], len(source)
            )
            mixed = _mix_at_snr(source, background_audio, snr)
            mixed_audio.append(mixed)
            metadata.append({
                "label": label,
                "file": path,
                "source_segment": source_index,
                "snr_db": snr,
                "background": background["name"],
                "background_category": background["category"],
                "background_kind": background["kind"],
                "background_fold": background["fold"],
            })

    print(
        f"  extracting {prefix}: {len(mixed_audio)} segments with {jobs} workers",
        flush=True,
    )
    started = time.time()
    features = featurize(mixed_audio, jobs)
    valid = [feature is not None for feature in features]
    X = np.asarray(
        [feature for feature in features if feature is not None],
        dtype=np.float32,
    )
    metadata = [row for row, keep in zip(metadata, valid) if keep]
    print(
        f"    {X.shape} in {time.time() - started:.0f}s",
        flush=True,
    )
    return X, metadata


def _cache_keep_mask(metadata):
    excluded = challenge_exclusions()
    backgrounds = environment_regression_background_names()
    keep = []
    for row in metadata:
        source = os.path.basename(str(row.get("file", "")))
        background = os.path.basename(str(row.get("background", "")))
        fold = row.get("background_fold")
        if source in excluded:
            keep.append(False)
        elif background in backgrounds:
            keep.append(False)
        elif (
            fold is not None
            and int(fold) in ENVIRONMENT_REGRESSION_FOLDS
        ):
            keep.append(False)
        else:
            keep.append(True)
    return np.asarray(keep, dtype=bool)


def filter_cached_bank(X, metadata):
    """Apply the current challenge contract to cached cache rows."""
    metadata = list(metadata)
    keep = _cache_keep_mask(metadata)
    dropped = len(metadata) - int(keep.sum())
    if dropped:
        print(
            f"  filtered {dropped}/{len(metadata)} cached rows that match "
            "the current external-challenge exclusions",
            flush=True,
        )
    return X[keep], [row for row, flag in zip(metadata, keep) if flag]


def build_cache(jobs, rebuild=False):
    if os.path.exists(NOISE_CACHE) and not rebuild:
        data = np.load(NOISE_CACHE, allow_pickle=True)
        print(f"  cache hit: {NOISE_CACHE}")
        train_x, train_meta = filter_cached_bank(
            data["train_x"].astype(np.float32),
            data["train_meta"].tolist(),
        )
        validation_x, validation_meta = filter_cached_bank(
            data["validation_x"].astype(np.float32),
            data["validation_meta"].tolist(),
        )
        return {
            "train_x": train_x,
            "train_meta": np.asarray(train_meta, dtype=object),
            "validation_x": validation_x,
            "validation_meta": np.asarray(validation_meta, dtype=object),
        }

    backgrounds = background_sets()
    print(
        f"  backgrounds: train={len(backgrounds['train'])} "
        f"validation={len(backgrounds['validation'])}"
    )
    train_x, train_meta = build_noise_bank(
        backgrounds["train"],
        segment_offset=1,
        max_per_file=4,
        snrs=(3.0, 5.0, 8.0, 10.0, 12.0, 15.0),
        prefix="train",
        jobs=jobs,
    )
    if os.path.exists(OLD_NOISE_CACHE):
        old = np.load(OLD_NOISE_CACHE, allow_pickle=True)
        validation_x = old["validation_x"].astype(np.float32)
        validation_meta = old["validation_meta"].tolist()
        validation_x, validation_meta = filter_cached_bank(
            validation_x, validation_meta
        )
        print("  reused independent validation bank from v1")
    else:
        validation_x, validation_meta = build_noise_bank(
            backgrounds["validation"],
            segment_offset=0,
            max_per_file=1,
            snrs=(3.0, 5.0, 8.0, 10.0, 12.0),
            prefix="validation",
            jobs=jobs,
        )
    train_x, train_meta = filter_cached_bank(train_x, train_meta)
    validation_x, validation_meta = filter_cached_bank(
        validation_x, validation_meta
    )
    os.makedirs(os.path.dirname(NOISE_CACHE), exist_ok=True)
    np.savez_compressed(
        NOISE_CACHE,
        train_x=train_x,
        train_meta=np.asarray(train_meta, dtype=object),
        validation_x=validation_x,
        validation_meta=np.asarray(validation_meta, dtype=object),
    )
    print(f"  cached: {NOISE_CACHE}")
    return {
        "train_x": train_x,
        "train_meta": np.asarray(train_meta, dtype=object),
        "validation_x": validation_x,
        "validation_meta": np.asarray(validation_meta, dtype=object),
    }


def meta_array(metadata, key):
    return np.asarray([row[key] for row in metadata], dtype=object)


def metrics(y_true, prediction):
    labels = list(range(len(set(y_true))))
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, prediction)), 4),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(y_true, prediction)), 4
        ),
        "recall": [
            round(float(value), 4)
            for value in recall_score(
                y_true,
                prediction,
                labels=labels,
                average=None,
                zero_division=0,
            )
        ],
    }


def evaluate_mode(
    mode,
    clean_x,
    clean_y,
    clean_groups,
    noise_x,
    noise_y,
    noise_groups,
    validation_x,
    validation_y,
    validation_groups,
    encoder,
    folds,
):
    combined_x = np.vstack([clean_x, noise_x])
    combined_y = np.concatenate([clean_y, noise_y])
    combined_groups = np.concatenate([clean_groups, noise_groups])
    splitter = StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=42
    )
    clean_pred = np.empty(len(clean_y), dtype=int)
    noise_pred = None
    validation_pred = np.empty(len(validation_y), dtype=int)

    for fold, (train_index, test_index) in enumerate(
        splitter.split(combined_x, combined_y, combined_groups), start=1
    ):
        test_groups = set(combined_groups[test_index])
        clean_train = train_index[train_index < len(clean_y)]
        noise_train = noise_index_from_combined(
            train_index, len(clean_y)
        )

        train_parts = [clean_x[clean_train]]
        train_labels = [clean_y[clean_train]]
        if mode in ("noise_aug", "noise_aug_clean2"):
            train_parts.append(noise_x[noise_train])
            train_labels.append(noise_y[noise_train])
        if mode == "noise_aug_clean2":
            train_parts.append(clean_x[clean_train])
            train_labels.append(clean_y[clean_train])
        X_train = np.vstack(train_parts)
        y_train = np.concatenate(train_labels)
        model = make_pipeline(y_train, probability=False)
        model.fit(X_train, y_train)

        clean_test = test_index[test_index < len(clean_y)]
        clean_pred[clean_test] = model.predict(clean_x[clean_test])

        if noise_pred is None:
            noise_pred = np.full(len(noise_y), -1, dtype=int)
        noise_test_combined = noise_index_from_combined(
            test_index, len(clean_y)
        )
        if len(noise_test_combined):
            noise_pred[noise_test_combined] = model.predict(
                noise_x[noise_test_combined]
            )

        validation_test = np.asarray([
            index
            for index, group in enumerate(validation_groups)
            if group in test_groups
        ], dtype=int)
        if len(validation_test):
            validation_pred[validation_test] = model.predict(
                validation_x[validation_test]
            )
        print(f"  {mode}: fold {fold}/{folds} complete", flush=True)

    assert np.all(noise_pred >= 0)
    return {
        "clean": metrics(clean_y, clean_pred),
        "noise": metrics(noise_y, noise_pred),
        "validation_noise": metrics(validation_y, validation_pred),
    }


def noise_index_from_combined(index, clean_count):
    return index[index >= clean_count] - clean_count


def choose_mode(runs):
    baseline = runs["baseline"]
    eligible = []
    for mode in ("noise_aug", "noise_aug_clean2"):
        result = runs[mode]
        clean_drop = (
            baseline["clean"]["balanced_accuracy"]
            - result["clean"]["balanced_accuracy"]
        )
        if clean_drop <= 0.03:
            eligible.append((
                result["validation_noise"]["accuracy"],
                result["validation_noise"]["balanced_accuracy"],
                mode,
            ))
    if not eligible:
        return "baseline"
    return max(eligible)[2]


def fit_final(
    mode,
    clean_x,
    clean_y,
    noise_x,
    noise_y,
    validation_x,
    validation_y,
    clean_sources=None,
    clean_files=None,
    noise_files=None,
    validation_files=None,
    noise_backgrounds=None,
    validation_backgrounds=None,
    core_pain_multiplier=1,
    background_pain_multipliers=None,
    pain_index=None,
    probability=True,
):
    train_parts = [clean_x]
    train_labels = [clean_y]
    sources_by_file = (
        dict(zip(clean_files, clean_sources))
        if clean_files is not None and clean_sources is not None
        else {}
    )
    source_parts = [clean_sources]
    background_parts = [
        np.full(len(clean_x), "", dtype=object)
    ]
    if mode in ("noise_aug", "noise_aug_clean2"):
        train_parts.append(noise_x)
        train_labels.append(noise_y)
        source_parts.append(np.asarray([
            sources_by_file.get(path, "unknown")
            for path in noise_files
        ]))
        background_parts.append(
            np.asarray(noise_backgrounds, dtype=object)
            if noise_backgrounds is not None
            else np.full(len(noise_x), "", dtype=object)
        )
        # Background fold 3 was used to select the mode. Once selection is
        # complete, use both background folds for the final fit. Fold 1
        # remains the external regression set.
        train_parts.append(validation_x)
        train_labels.append(validation_y)
        source_parts.append(np.asarray([
            sources_by_file.get(path, "unknown")
            for path in validation_files
        ]))
        background_parts.append(
            np.asarray(validation_backgrounds, dtype=object)
            if validation_backgrounds is not None
            else np.full(len(validation_x), "", dtype=object)
        )
    if mode == "noise_aug_clean2":
        train_parts.append(clean_x)
        train_labels.append(clean_y)
        source_parts.append(clean_sources)
        background_parts.append(np.full(
            len(clean_x),
            "",
            dtype=object,
        ))
    X = np.vstack(train_parts)
    y = np.concatenate(train_labels)
    sources = np.concatenate(source_parts)
    backgrounds = np.concatenate(background_parts)
    if (
        background_pain_multipliers
        and pain_index is not None
    ):
        for category, multiplier in (
            background_pain_multipliers.items()
        ):
            selected = (
                (backgrounds == category)
                & (y == pain_index)
            )
            selected_x = X[selected]
            selected_y = y[selected]
            selected_sources = sources[selected]
            for _ in range(multiplier - 1):
                X = np.vstack([X, selected_x])
                y = np.concatenate([y, selected_y])
                sources = np.concatenate([
                    sources,
                    selected_sources,
                ])
    if (
        core_pain_multiplier > 1
        and clean_sources is not None
        and pain_index is not None
    ):
        core_pain = (sources != "dbl_tier2") & (y == pain_index)
        extra = core_pain_multiplier - 1
        X = np.vstack([X] + [X[core_pain]] * extra)
        y = np.concatenate([y] + [y[core_pain]] * extra)
    model = make_pipeline(y, probability=probability)
    model.fit(X, y)
    return model


def stable_fraction(*parts):
    value = "\0".join(str(part) for part in parts)
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2 ** 64)


def subsample_row(source, label, path, identity, rules):
    for rule_label in (label, "*"):
        rate = rules.get((source, rule_label))
        if rate is not None:
            return (
                stable_fraction(source, label, path, identity)
                < rate
            )
    return True


def predict_file(model, classes, path, use_probability=True):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    features = []
    for segment in segs(audio, SR):
        feature = extract_features(segment, SR, loudness="peak")
        if feature is not None:
            features.append(feature)
    if use_probability:
        probabilities = np.asarray([
            model.predict_proba(np.asarray([feature]))[0]
            for feature in features
        ]).mean(axis=0)
    else:
        scores = np.asarray([
            np.asarray(model.decision_function(
                np.asarray([feature])
            )).reshape(-1)
            for feature in features
        ]).mean(axis=0)
        if len(classes) == 2 and len(scores) == 1:
            scores = np.asarray([-scores[0], scores[0]])
        scores = scores - scores.max()
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum()
    best = int(np.argmax(probabilities))
    return classes[best], float(probabilities[best]), {
        classes[index]: round(float(probability), 4)
        for index, probability in enumerate(probabilities)
    }


def evaluate_environment(model, classes, use_probability=True):
    with open(ENV_MANIFEST, encoding="utf-8") as handle:
        manifest = json.load(handle)
    rows = []
    for item in manifest["files"]:
        if item["kind"] != "cry_mix":
            continue
        cause, confidence, probabilities = predict_file(
            model,
            classes,
            os.path.join(ENV_DIR, item["file"]),
            use_probability=use_probability,
        )
        rows.append({
            "file": item["file"],
            "expected": item["expected_cause"],
            "predicted": cause,
            "confidence": round(confidence, 4),
            "correct": cause == item["expected_cause"],
            "probabilities": probabilities,
        })
    return rows


def write_report(path_json, path_md, report):
    os.makedirs(os.path.dirname(path_json), exist_ok=True)
    with open(path_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    lines = [
        "# Noise-robust cause classifier experiment",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "No audio was played. ESC-50 fold 2 provides training backgrounds,",
        "fold 3 provides held-out noisy validation, and fold 1 is reserved for",
        "the existing household environment regression suite.",
        "",
        "| Mode | Clean acc / bal | Noisy CV acc / bal | Held-out noisy acc / bal |",
        "|---|---:|---:|---:|",
    ]
    for mode in MODES:
        result = report["runs"][mode]
        clean = result["clean"]
        noise = result["noise"]
        validation = result["validation_noise"]
        lines.append(
            f"| `{mode}` | {clean['accuracy']:.1%} / "
            f"{clean['balanced_accuracy']:.1%} | "
            f"{noise['accuracy']:.1%} / {noise['balanced_accuracy']:.1%} | "
            f"{validation['accuracy']:.1%} / "
            f"{validation['balanced_accuracy']:.1%} |"
        )
    external = report["external_environment"]
    correct = sum(row["correct"] for row in external)
    lines.extend([
        "",
        f"Selected mode: `{report['selected_mode']}`.",
        f"Noise-model direct accuracy on reserved fold-1 mixtures: "
        f"{correct}/{len(external)}.",
        "",
        "| Mixture | Expected | Predicted | Confidence |",
        "|---|---|---|---:|",
    ])
    for row in external:
        lines.append(
            f"| `{row['file']}` | {row['expected']} | "
            f"{row['predicted']} | {row['confidence']:.3f} |"
        )
    lines.extend([
        "",
        "This is the noise model alone, not the end-to-end stack; the primary "
        "classifier and gates have their own source-disjoint environment "
        "report. A noisy secondary model is only useful if it also preserves "
        "clean recording-level performance.",
        "",
    ])
    with open(path_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def write_artifacts(output_dir, model, encoder, config, report):
    """Write the complete runtime-loadable noise-model artifact contract."""
    output_dir = os.path.abspath(os.path.expanduser(output_dir))
    os.makedirs(output_dir, exist_ok=True)
    paths = {
        "model": os.path.join(output_dir, MODEL_FILENAME),
        "label_encoder": os.path.join(output_dir, ENCODER_FILENAME),
        "config": os.path.join(output_dir, CONFIG_FILENAME),
        "report": os.path.join(output_dir, ARTIFACT_REPORT_FILENAME),
    }
    joblib.dump(model, paths["model"])
    joblib.dump(encoder, paths["label_encoder"])
    with open(paths["config"], "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    with open(paths["report"], "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--mode", choices=MODES, default=None)
    parser.add_argument(
        "--skip-cv",
        action="store_true",
        help="reuse the existing selection report and only fit/evaluate",
    )
    parser.add_argument(
        "--no-probability",
        action="store_true",
        help=(
            "fit an uncalibrated research model and derive ranking "
            "probabilities from decision_function softmax"
        ),
    )
    parser.add_argument(
        "--core-pain-multiplier",
        type=int,
        default=1,
        help="repeat pain rows from non-Tier-2 sources in the final fit",
    )
    parser.add_argument(
        "--background-pain-multiplier",
        action="append",
        default=[],
        metavar="CATEGORY=COUNT",
        help=(
            "repeat pain rows on a background category in the final fit"
        ),
    )
    parser.add_argument(
        "--source-label-subsample",
        action="append",
        default=[],
        metavar="SOURCE:LABEL=RATE",
        help=(
            "deterministically retain a fraction of clean and noisy rows "
            "for one source and label; use * for all labels"
        ),
    )
    parser.add_argument("--output-dir", default=MODEL_DIR)
    parser.add_argument("--report-json", default=REPORT_JSON)
    parser.add_argument("--report-md", default=REPORT_MD)
    args = parser.parse_args()

    jobs = args.jobs or max(1, (os.cpu_count() or 2) - 1)
    started = time.time()
    subsample_rules = {}
    for item in args.source_label_subsample:
        key, value = item.rsplit("=", 1)
        source_name, label = key.rsplit(":", 1)
        rate = float(value)
        if not 0.0 <= rate <= 1.0:
            raise ValueError("source-label subsample rate must be 0..1")
        subsample_rules[(source_name, label)] = rate
    background_pain_multipliers = {}
    for item in args.background_pain_multiplier:
        category, value = item.rsplit("=", 1)
        multiplier = int(value)
        if multiplier < 1:
            raise ValueError(
                "background pain multiplier must be at least 1"
            )
        background_pain_multipliers[category] = multiplier
    print("=" * 72)
    print("NOISE-ROBUST CAUSE CLASSIFIER")
    print("=" * 72)
    print("[1/4] Loading clean data...")
    clean_x, clean_y_text, clean_sources, clean_files, excluded = load_clean()
    source_by_file_full = dict(zip(clean_files, clean_sources))
    if subsample_rules:
        keep_clean = np.asarray([
            subsample_row(
                str(source),
                str(label),
                str(path),
                index,
                subsample_rules,
            )
            for index, (source, label, path)
            in enumerate(zip(clean_sources, clean_y_text, clean_files))
        ])
        clean_x = clean_x[keep_clean]
        clean_y_text = clean_y_text[keep_clean]
        clean_sources = clean_sources[keep_clean]
        clean_files = clean_files[keep_clean]
    encoder = LabelEncoder().fit(clean_y_text)
    clean_y = encoder.transform(clean_y_text)
    print(
        f"  {len(clean_y)} segments, {len(set(clean_files))} recordings; "
        f"excluded {len(excluded)} challenge cry sources"
    )

    print("\n[2/4] Building background-noise banks...")
    bank = build_cache(jobs, rebuild=args.rebuild_cache)
    train_meta = bank["train_meta"].tolist()
    validation_meta = bank["validation_meta"].tolist()
    noise_x = bank["train_x"].astype(np.float32)
    validation_x = bank["validation_x"].astype(np.float32)
    if subsample_rules:
        train_keep = np.asarray([
            subsample_row(
                source_by_file_full.get(row["file"], "unknown"),
                row["label"],
                row["file"],
                (
                    row.get("source_segment"),
                    row.get("snr_db"),
                    row.get("background"),
                ),
                subsample_rules,
            )
            for row in train_meta
        ])
        validation_keep = np.asarray([
            subsample_row(
                source_by_file_full.get(row["file"], "unknown"),
                row["label"],
                row["file"],
                (
                    row.get("source_segment"),
                    row.get("snr_db"),
                    row.get("background"),
                ),
                subsample_rules,
            )
            for row in validation_meta
        ])
        noise_x = noise_x[train_keep]
        train_meta = [
            row for row, keep in zip(train_meta, train_keep) if keep
        ]
        validation_x = validation_x[validation_keep]
        validation_meta = [
            row
            for row, keep in zip(validation_meta, validation_keep)
            if keep
        ]
    noise_files = meta_array(train_meta, "file").astype(str)
    validation_files = meta_array(validation_meta, "file").astype(str)
    noise_backgrounds = meta_array(
        train_meta,
        "background_category",
    ).astype(str)
    validation_backgrounds = meta_array(
        validation_meta,
        "background_category",
    ).astype(str)
    noise_y = encoder.transform(meta_array(train_meta, "label").astype(str))
    validation_y = encoder.transform(
        meta_array(validation_meta, "label").astype(str)
    )

    print("\n[3/4] Selecting noise strategy...")
    if args.skip_cv:
        if not os.path.exists(args.report_json):
            raise FileNotFoundError(
                f"cannot skip CV without existing report: {args.report_json}"
            )
        with open(args.report_json, encoding="utf-8") as handle:
            existing = json.load(handle)
        runs = existing["runs"]
        selected_mode = args.mode or existing["selected_mode"]
        print(f"  reused existing cross-validation from {args.report_json}")
    else:
        runs = {}
        for mode in MODES:
            runs[mode] = evaluate_mode(
                mode,
                clean_x,
                clean_y,
                clean_files,
                noise_x,
                noise_y,
                noise_files,
                validation_x,
                validation_y,
                validation_files,
                encoder,
                args.folds,
            )
        selected_mode = args.mode or choose_mode(runs)
    print(f"  selected mode: {selected_mode}")

    print("\n[4/4] Fitting final model and external regression...")
    final = fit_final(
        selected_mode,
        clean_x,
        clean_y,
        noise_x,
        noise_y,
        validation_x,
        validation_y,
        clean_sources=clean_sources,
        clean_files=clean_files,
        noise_files=noise_files,
        validation_files=validation_files,
        noise_backgrounds=noise_backgrounds,
        validation_backgrounds=validation_backgrounds,
        core_pain_multiplier=args.core_pain_multiplier,
        background_pain_multipliers=background_pain_multipliers,
        pain_index=list(encoder.classes_).index("pain"),
        probability=not args.no_probability,
    )
    classes = list(encoder.classes_)
    external = evaluate_environment(
        final,
        classes,
        use_probability=not args.no_probability,
    )
    external_correct = sum(row["correct"] for row in external)
    print(f"  external mixture accuracy: {external_correct}/{len(external)}")

    report = {
        "schema": "cry-agent-noise-robust-cause-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "playback": "none",
        "clean_cache": CLEAN_CACHE,
        "clean_segments": int(len(clean_y)),
        "recordings": int(len(set(clean_files))),
        "core_pain_multiplier": int(args.core_pain_multiplier),
        "background_pain_multipliers": (
            background_pain_multipliers
        ),
        "probability_calibration": not args.no_probability,
        "source_label_subsample": {
            f"{source_name}:{label}": rate
            for (source_name, label), rate
            in sorted(subsample_rules.items())
        },
        "excluded_challenge_source_files": sorted(excluded),
        "train_noise_segments": int(len(noise_y)),
        "validation_noise_segments": int(len(validation_y)),
        "final_training_noise_segments": int(
            len(noise_y)
            + (
                len(validation_y)
                if selected_mode != "baseline"
                else 0
            )
        ),
        "clean_distribution": dict(sorted(Counter(clean_y_text).items())),
        "runs": runs,
        "selected_mode": selected_mode,
        "apply_policy": "secondary cause path only when audio is OOD",
        "external_environment": external,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    config = {
        "schema": "cry-agent-noise-robust-cause-config-v1",
        "training": "clean + real/synthetic household background augmentation",
        "noise_robust_cause": True,
        "selected_mode": selected_mode,
        "n_features": int(clean_x.shape[1]),
        "classes": classes,
        "feature_loudness": "peak",
        "file_cmvn": False,
        "session_norm": False,
        "core_pain_multiplier": int(args.core_pain_multiplier),
        "background_pain_multipliers": (
            background_pain_multipliers
        ),
        "probability_calibration": not args.no_probability,
        "source_label_subsample": {
            f"{source_name}:{label}": rate
            for (source_name, label), rate
            in sorted(subsample_rules.items())
        },
    }
    artifact_paths = write_artifacts(
        args.output_dir,
        final,
        encoder,
        config,
        report,
    )
    write_report(args.report_json, args.report_md, report)
    print(f"  model={os.path.dirname(artifact_paths['model'])}")
    print(f"  report={args.report_md}")
    print(f"  elapsed={report['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
