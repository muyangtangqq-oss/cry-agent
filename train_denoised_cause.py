"""Train and evaluate a frozen noise-denoising cause candidate.

The denoiser maps the existing 95-dimensional MFCC features plus 410
time-frequency features from a noisy segment back to the 95-dimensional clean
features expected by the production pain-anchored cause classifier.

This research script only reads audio into memory. It never starts a player or
opens an audio output device.
"""
import argparse
import hashlib
import json
import os
import shutil
import time
from collections import Counter, defaultdict

import joblib
import librosa
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn

from build_extended_acoustic_cache import extended_features
from train_combined_v2 import SR, extract_features, segs

CACHE_DIR = os.path.expanduser("~/.cache/cry-agent")
CLEAN_CACHE = os.path.join(
    CACHE_DIR,
    "train8_peak_pain_v3_capped4.npz",
)
NOISE_CACHE = os.path.join(
    CACHE_DIR,
    "noise_robust_cause_pain_v3.npz",
)
EXTENDED_NOISE_TRAIN = os.path.join(
    CACHE_DIR,
    "extended_noise_train_v1.npz",
)
EXTENDED_NOISE_VALIDATION = os.path.join(
    CACHE_DIR,
    "extended_noise_validation_v1.npz",
)
DENOISED_OOF = os.path.join(
    CACHE_DIR,
    "denoised_cause_oof_v1.npz",
)
CLASSIFIER_SOURCE = os.path.expanduser(
    "~/.config/cry-agent/"
    "models_noise_robust_pain_v3_capped4_painanchor100_pain5x/"
    "cry_classifier.joblib"
)
ENCODER_SOURCE = os.path.expanduser(
    "~/.config/cry-agent/"
    "models_noise_robust_pain_v3_capped4_painanchor100_pain5x/"
    "label_encoder.joblib"
)
OUTPUT_DIR = os.path.expanduser(
    "~/.config/cry-agent/denoised_cause_candidate_v1"
)
OOF_REPORT = "reports/denoised_cause_oof_v1.json"
OOF_REPORT_MD = "reports/denoised_cause_oof_v1.md"
ENV_MANIFEST = "test_audio/environment/manifest.json"
ENV_DIR = "test_audio/environment"

BASE_FEATURE_COUNT = 95
EXTENDED_FEATURE_COUNT = 410
INPUT_FEATURE_COUNT = BASE_FEATURE_COUNT + EXTENDED_FEATURE_COUNT
PAIN_BIAS = 0.9
CURRENT_EXTERNAL_ACCURACY = 4
MIN_FALSE_PAIN_SAFETY = 0.02


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(INPUT_FEATURE_COUNT, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, BASE_FEATURE_COUNT),
        )

    def forward(self, values):
        return self.network(values)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encoder_class_indices(classes, labels):
    lookup = {label: index for index, label in enumerate(classes)}
    return np.asarray([lookup[label] for label in labels], dtype=np.int64)


def paired_training_data():
    clean = np.load(CLEAN_CACHE, allow_pickle=True)
    noise = np.load(NOISE_CACHE, allow_pickle=True)
    base_noise = noise["train_x"].astype(np.float32)
    extended_noise = np.load(EXTENDED_NOISE_TRAIN)["X"].astype(np.float32)
    metadata = noise["train_meta"].tolist()
    if not (
        len(base_noise)
        == len(extended_noise)
        == len(metadata)
    ):
        raise RuntimeError("training noise arrays and metadata are misaligned")

    clean_files = clean["files"].astype(str)
    rows_by_file = defaultdict(list)
    for index, path in enumerate(clean_files):
        rows_by_file[path].append(index)

    keep = np.asarray([
        row["file"] in rows_by_file
        and int(row["source_segment"]) < len(rows_by_file[row["file"]])
        for row in metadata
    ])
    kept_meta = [
        row for row, selected in zip(metadata, keep) if selected
    ]
    target_indices = np.asarray([
        rows_by_file[row["file"]][int(row["source_segment"])]
        for row in kept_meta
    ])
    inputs = np.concatenate(
        [base_noise[keep], extended_noise[keep]],
        axis=1,
    ).astype(np.float32)
    targets = clean["X"][target_indices].astype(np.float32)
    labels = np.asarray([row["label"] for row in kept_meta])
    files = np.asarray([row["file"] for row in kept_meta])
    backgrounds = np.asarray([
        row["background_category"] for row in kept_meta
    ])
    if inputs.shape[1] != INPUT_FEATURE_COUNT:
        raise RuntimeError(
            f"unexpected denoiser input width {inputs.shape[1]}"
        )
    return {
        "x": inputs,
        "target": targets,
        "labels": labels,
        "files": files,
        "backgrounds": backgrounds,
        "paired": int(keep.sum()),
        "total": int(len(keep)),
    }


def classifier_probabilities(model, features, pain_bias=0.0, classes=None):
    scores = np.asarray(model.decision_function(features), dtype=np.float64)
    if scores.ndim == 1:
        scores = np.stack([-scores, scores], axis=1)
    if pain_bias and classes is not None:
        pain_index = list(classes).index("pain")
        scores[:, pain_index] += float(pain_bias)
    scores -= scores.max(axis=1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities.astype(np.float32)


def metric_block(truth, probability, classes):
    prediction = probability.argmax(axis=1)
    labels = list(range(len(classes)))
    pain_index = list(classes).index("pain")
    non_pain = truth != pain_index
    pain = truth == pain_index
    return {
        "n": int(len(truth)),
        "accuracy": round(float(accuracy_score(truth, prediction)), 6),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(truth, prediction)),
            6,
        ),
        "macro_recall": round(
            float(recall_score(
                truth,
                prediction,
                labels=labels,
                average="macro",
                zero_division=0,
            )),
            6,
        ),
        "recall": {
            label: round(float(value), 6)
            for label, value in zip(
                classes,
                recall_score(
                    truth,
                    prediction,
                    labels=labels,
                    average=None,
                    zero_division=0,
                ),
            )
        },
        "pain_recall": round(
            float(np.mean(prediction[pain] == pain_index))
            if pain.any() else 0.0,
            6,
        ),
        "false_pain_rate": round(
            float(np.mean(prediction[non_pain] == pain_index))
            if non_pain.any() else 0.0,
            6,
        ),
        "confusion_matrix": confusion_matrix(
            truth,
            prediction,
            labels=labels,
        ).tolist(),
    }


def recording_metrics(truth, probability, files, classes):
    probabilities = []
    recording_truth = []
    for path in sorted(set(files)):
        indices = np.flatnonzero(files == path)
        probabilities.append(probability[indices].mean(axis=0))
        recording_truth.append(int(truth[indices[0]]))
    return metric_block(
        np.asarray(recording_truth),
        np.asarray(probabilities),
        classes,
    )


def oof_summary():
    data = paired_training_data()
    cached = np.load(DENOISED_OOF, allow_pickle=True)
    classes = cached["classes"].astype(str)
    noise_probability = cached["noise_prob"]
    validation_probability = cached["validation_prob"]
    validation_truth = cached["validation_y"].astype(np.int64)
    noise_truth = encoder_class_indices(classes, data["labels"])
    if len(noise_probability) != len(noise_truth):
        raise RuntimeError("denoised OOF predictions are misaligned")

    bias_rows = []
    for bias in np.round(np.arange(0.0, 1.01, 0.1), 1):
        adjusted = classifier_probabilities_from_probability(
            noise_probability,
            pain_bias=float(bias),
            classes=classes,
        )
        validation_adjusted = classifier_probabilities_from_probability(
            validation_probability,
            pain_bias=float(bias),
            classes=classes,
        )
        noise = metric_block(noise_truth, adjusted, classes)
        recording = recording_metrics(
            noise_truth,
            adjusted,
            data["files"],
            classes,
        )
        validation = metric_block(
            validation_truth,
            validation_adjusted,
            classes,
        )
        safe = all(
            block["false_pain_rate"] < MIN_FALSE_PAIN_SAFETY
            for block in (noise, recording, validation)
        )
        bias_rows.append({
            "pain_logit_bias": float(bias),
            "safe": safe,
            "noise": noise,
            "recording": recording,
            "validation": validation,
        })

    safe_rows = [row for row in bias_rows if row["safe"]]
    if not safe_rows:
        raise RuntimeError("no pain bias satisfies the false-pain gate")
    selected = max(
        safe_rows,
        key=lambda row: (
            row["noise"]["pain_recall"]
            + row["recording"]["pain_recall"]
            + row["validation"]["pain_recall"],
            row["recording"]["balanced_accuracy"],
            row["noise"]["balanced_accuracy"],
        ),
    )
    if abs(selected["pain_logit_bias"] - PAIN_BIAS) > 1e-9:
        raise RuntimeError(
            "OOF safety selection changed; review before freezing: "
            f"{selected['pain_logit_bias']}"
        )
    report = {
        "schema": "cry-agent-denoised-cause-oof-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "playback": "none",
        "training_pairs": data["paired"],
        "training_rows": data["total"],
        "classes": classes.tolist(),
        "safety_gate": {
            "maximum_false_pain_rate": MIN_FALSE_PAIN_SAFETY,
            "applies_to": [
                "training_noise_segments",
                "training_noise_recordings",
                "independent_noise_segments",
            ],
        },
        "selected_pain_logit_bias": selected["pain_logit_bias"],
        "selected": {
            key: selected[key]
            for key in ("noise", "recording", "validation")
        },
        "bias_sweep": bias_rows,
    }
    write_oof_report(report)
    return report


def classifier_probabilities_from_probability(
    probabilities,
    pain_bias,
    classes,
):
    values = np.log(np.clip(probabilities, 1e-12, 1.0))
    if pain_bias:
        values[:, list(classes).index("pain")] += float(pain_bias)
    values -= values.max(axis=1, keepdims=True)
    output = np.exp(values)
    output /= output.sum(axis=1, keepdims=True)
    return output.astype(np.float32)


def write_oof_report(report):
    os.makedirs(os.path.dirname(OOF_REPORT), exist_ok=True)
    with open(OOF_REPORT, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    selected = report["selected"]
    lines = [
        "# Denoised noise-robust cause candidate",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "No audio was played. The external 12-mixture challenge was not read "
        "or used while selecting this configuration.",
        "",
        f"- Paired noisy/clean rows: {report['training_pairs']} / "
        f"{report['training_rows']}",
        f"- Selected pain logit bias: "
        f"{report['selected_pain_logit_bias']:.1f}",
        "",
        "| Evaluation | Accuracy | Balanced accuracy | Pain recall | "
        "False pain |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = (
        ("training noise segments", "noise"),
        ("training noise recordings", "recording"),
        ("independent noise segments", "validation"),
    )
    for label, key in labels:
        block = selected[key]
        lines.append(
            f"| {label} | {block['accuracy']:.2%} | "
            f"{block['balanced_accuracy']:.2%} | "
            f"{block['pain_recall']:.2%} | "
            f"{block['false_pain_rate']:.2%} |"
        )
    lines.extend([
        "",
        "The safety gate must hold below 2% false pain for both noise "
        "segments and recordings before the model is frozen.",
        "",
    ])
    with open(OOF_REPORT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def train_denoiser(epochs, seed, batch_size):
    data = paired_training_data()
    input_scaler = StandardScaler().fit(data["x"])
    target_scaler = StandardScaler().fit(data["target"])
    train_x = input_scaler.transform(data["x"]).astype(np.float32)
    train_y = target_scaler.transform(data["target"]).astype(np.float32)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = Denoiser().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )
    loss_function = nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)
    x_tensor = torch.from_numpy(train_x)
    y_tensor = torch.from_numpy(train_y)
    started = time.time()
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(
            len(x_tensor),
            generator=generator,
        )
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            if len(indices) < 2:
                continue
            batch_x = x_tensor[indices].to(device)
            batch_y = y_tensor[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(indices)
        scheduler.step()
        epoch_loss = total_loss / len(x_tensor)
        history.append(epoch_loss)
        print(
            f"epoch {epoch + 1:02d}/{epochs} "
            f"mse={epoch_loss:.6f} "
            f"elapsed={time.time() - started:.0f}s",
            flush=True,
        )
    return model.cpu(), input_scaler, target_scaler, history, data


def predict_denoised(
    model,
    input_scaler,
    target_scaler,
    features,
    batch_size=512,
):
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model.to(device).eval()
    values = input_scaler.transform(
        np.asarray(features, dtype=np.float32)
    ).astype(np.float32)
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            batch = torch.from_numpy(
                values[start:start + batch_size]
            ).to(device)
            outputs.append(model(batch).cpu().numpy())
    predictions = np.vstack(outputs)
    model.cpu()
    return target_scaler.inverse_transform(predictions).astype(np.float32)


def build_candidate(report, epochs, seed, batch_size):
    selected = report["selected"]
    if report["selected_pain_logit_bias"] != PAIN_BIAS:
        raise RuntimeError("refusing to train with an unreviewed pain bias")
    for key in ("noise", "recording", "validation"):
        if selected[key]["false_pain_rate"] >= MIN_FALSE_PAIN_SAFETY:
            raise RuntimeError(f"OOF safety gate failed for {key}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model, input_scaler, target_scaler, history, data = train_denoiser(
        epochs,
        seed,
        batch_size,
    )
    model_path = os.path.join(OUTPUT_DIR, "denoiser.pt")
    input_scaler_path = os.path.join(OUTPUT_DIR, "input_scaler.joblib")
    target_scaler_path = os.path.join(OUTPUT_DIR, "target_scaler.joblib")
    classifier_path = os.path.join(OUTPUT_DIR, "cry_classifier.joblib")
    encoder_path = os.path.join(OUTPUT_DIR, "label_encoder.joblib")
    torch.save(model.state_dict(), model_path)
    joblib.dump(input_scaler, input_scaler_path)
    joblib.dump(target_scaler, target_scaler_path)
    shutil.copy2(CLASSIFIER_SOURCE, classifier_path)
    shutil.copy2(ENCODER_SOURCE, encoder_path)

    validation = np.load(NOISE_CACHE, allow_pickle=True)
    validation_meta = validation["validation_meta"].tolist()
    validation_x = np.concatenate([
        validation["validation_x"].astype(np.float32),
        np.load(EXTENDED_NOISE_VALIDATION)["X"].astype(np.float32),
    ], axis=1)
    denoised_validation = predict_denoised(
        model,
        input_scaler,
        target_scaler,
        validation_x,
    )
    classifier = joblib.load(classifier_path)
    encoder = joblib.load(encoder_path)
    classes = encoder.classes_.astype(str)
    validation_truth = encoder_class_indices(
        classes,
        [row["label"] for row in validation_meta],
    )
    validation_sweep = []
    for bias in np.round(np.arange(0.0, PAIN_BIAS + 0.01, 0.1), 1):
        validation_probability = classifier_probabilities(
            classifier,
            denoised_validation,
            pain_bias=float(bias),
            classes=classes,
        )
        block = metric_block(
            validation_truth,
            validation_probability,
            classes,
        )
        block["safe"] = (
            block["false_pain_rate"] < MIN_FALSE_PAIN_SAFETY
        )
        block["pain_logit_bias"] = float(bias)
        validation_sweep.append(block)
    safe_validation = [
        block for block in validation_sweep if block["safe"]
    ]
    if not safe_validation:
        raise RuntimeError(
            "final denoiser has no independent-validation pain bias below "
            "the 2% false-pain safety gate"
        )
    selected_validation = min(
        safe_validation,
        key=lambda block: (
            -block["pain_recall"],
            -block["accuracy"],
            block["pain_logit_bias"],
        ),
    )
    final_pain_bias = selected_validation["pain_logit_bias"]
    final_validation = {
        key: value
        for key, value in selected_validation.items()
        if key not in ("safe", "pain_logit_bias")
    }

    metadata = {
        "schema": "cry-agent-denoised-cause-candidate-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "frozen_pending_external_holdout",
        "playback": "none",
        "architecture": [INPUT_FEATURE_COUNT, 512, 256, BASE_FEATURE_COUNT],
        "training": {
            "rows": len(data["x"]),
            "epochs": epochs,
            "seed": seed,
            "batch_size": batch_size,
            "optimizer": "AdamW",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "loss": "MSE",
            "elapsed_final_epoch_history": history,
        },
        "input": {
            "width": INPUT_FEATURE_COUNT,
            "base_features": BASE_FEATURE_COUNT,
            "extended_features": EXTENDED_FEATURE_COUNT,
            "loudness": "peak",
        },
        "classes": classes.tolist(),
        "pain_logit_bias": final_pain_bias,
        "oof_selected_pain_logit_bias": PAIN_BIAS,
        "final_validation_bias_sweep": validation_sweep,
        "oof_safety": report["selected"],
        "final_independent_validation": final_validation,
        "hashes": {
            "denoiser.pt": sha256(model_path),
            "input_scaler.joblib": sha256(input_scaler_path),
            "target_scaler.joblib": sha256(target_scaler_path),
            "cry_classifier.joblib": sha256(classifier_path),
            "label_encoder.joblib": sha256(encoder_path),
            "oof_source": sha256(DENOISED_OOF),
        },
        "source_classifier": CLASSIFIER_SOURCE,
        "external_holdout_evaluated": False,
    }
    metadata_path = os.path.join(OUTPUT_DIR, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(
        "frozen candidate: "
        f"{OUTPUT_DIR} "
        f"validation_acc={final_validation['accuracy']:.4f} "
        f"validation_false_pain={final_validation['false_pain_rate']:.4f} "
        f"pain_bias={final_pain_bias:.1f}",
        flush=True,
    )
    return metadata


def load_candidate():
    metadata_path = os.path.join(OUTPUT_DIR, "metadata.json")
    with open(metadata_path, encoding="utf-8") as handle:
        metadata = json.load(handle)
    model_path = os.path.join(OUTPUT_DIR, "denoiser.pt")
    for filename, expected in metadata["hashes"].items():
        if filename == "oof_source":
            path = DENOISED_OOF
        else:
            path = os.path.join(OUTPUT_DIR, filename)
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"frozen candidate hash mismatch for {filename}"
            )
    model = Denoiser()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    return {
        "metadata": metadata,
        "model": model,
        "input_scaler": joblib.load(
            os.path.join(OUTPUT_DIR, "input_scaler.joblib")
        ),
        "target_scaler": joblib.load(
            os.path.join(OUTPUT_DIR, "target_scaler.joblib")
        ),
        "classifier": joblib.load(
            os.path.join(OUTPUT_DIR, "cry_classifier.joblib")
        ),
        "encoder": joblib.load(
            os.path.join(OUTPUT_DIR, "label_encoder.joblib")
        ),
    }


def predict_file(candidate, path):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    inputs = []
    for segment in segs(audio, SR):
        base = extract_features(segment, SR, loudness="peak")
        if base is None:
            continue
        extended = extended_features(segment, SR)
        inputs.append(np.concatenate([base, extended]))
    if not inputs:
        raise RuntimeError(f"no analyzable segments in {path}")
    denoised = predict_denoised(
        candidate["model"],
        candidate["input_scaler"],
        candidate["target_scaler"],
        np.asarray(inputs, dtype=np.float32),
    )
    classes = candidate["encoder"].classes_.astype(str)
    probability = classifier_probabilities(
        candidate["classifier"],
        denoised,
        pain_bias=candidate["metadata"]["pain_logit_bias"],
        classes=classes,
    ).mean(axis=0)
    index = int(probability.argmax())
    return {
        "predicted": classes[index],
        "confidence": round(float(probability[index]), 6),
        "probabilities": {
            label: round(float(value), 6)
            for label, value in zip(classes, probability)
        },
        "segments": int(len(inputs)),
    }


def evaluate_external_holdout():
    candidate = load_candidate()
    if candidate["metadata"]["external_holdout_evaluated"]:
        raise RuntimeError("external holdout has already been evaluated")
    with open(ENV_MANIFEST, encoding="utf-8") as handle:
        manifest = json.load(handle)
    items = [row for row in manifest["files"] if row["kind"] == "cry_mix"]
    rows = []
    started = time.time()
    for item in items:
        result = predict_file(
            candidate,
            os.path.join(ENV_DIR, item["file"]),
        )
        result.update({
            "file": item["file"],
            "expected": item["expected_cause"],
            "correct": result["predicted"] == item["expected_cause"],
        })
        rows.append(result)
        print(
            f"{item['file']} expected={item['expected_cause']} "
            f"predicted={result['predicted']} "
            f"confidence={result['confidence']:.3f}",
            flush=True,
        )
    correct = sum(row["correct"] for row in rows)
    pain_rows = [row for row in rows if row["expected"] == "pain"]
    pain_correct = sum(row["correct"] for row in pain_rows)
    non_pain = [row for row in rows if row["expected"] != "pain"]
    false_pain = sum(
        row["predicted"] == "pain" for row in non_pain
    )
    report = {
        "schema": "cry-agent-denoised-cause-external-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "playback": "none",
        "frozen_before_evaluation": True,
        "candidate": OUTPUT_DIR,
        "accuracy": round(correct / len(rows), 6),
        "correct": int(correct),
        "n": len(rows),
        "pain_accuracy": round(
            pain_correct / len(pain_rows)
            if pain_rows else 0.0,
            6,
        ),
        "pain_correct": int(pain_correct),
        "pain_n": len(pain_rows),
        "false_pain_rate": round(
            false_pain / len(non_pain)
            if non_pain else 0.0,
            6,
        ),
        "beats_current_external_accuracy": bool(
            correct > CURRENT_EXTERNAL_ACCURACY
        ),
        "elapsed_seconds": round(time.time() - started, 1),
        "files": rows,
    }
    report_path = os.path.join(OUTPUT_DIR, "external_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    metadata_path = os.path.join(OUTPUT_DIR, "metadata.json")
    metadata = candidate["metadata"]
    metadata["external_holdout_evaluated"] = True
    metadata["external_result"] = {
        "correct": int(correct),
        "n": len(rows),
        "pain_correct": int(pain_correct),
        "pain_n": len(pain_rows),
        "false_pain_rate": report["false_pain_rate"],
        "beats_current": report["beats_current_external_accuracy"],
    }
    metadata["status"] = (
        "external_regression_passed"
        if report["beats_current_external_accuracy"]
        else "external_regression_failed"
    )
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps({
        key: report[key]
        for key in (
            "accuracy",
            "correct",
            "n",
            "pain_correct",
            "pain_n",
            "false_pain_rate",
            "beats_current_external_accuracy",
        )
    }, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("oof", "train", "evaluate"),
    )
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    print(json.dumps({
        "playback": "none",
        "command": args.command,
    }, indent=2), flush=True)
    if args.command == "oof":
        report = oof_summary()
        print(json.dumps({
            "selected_pain_logit_bias": (
                report["selected_pain_logit_bias"]
            ),
            "noise": report["selected"]["noise"],
            "recording": report["selected"]["recording"],
            "validation": report["selected"]["validation"],
        }, indent=2))
    elif args.command == "train":
        report = oof_summary()
        build_candidate(
            report,
            epochs=args.epochs,
            seed=args.seed,
            batch_size=args.batch_size,
        )
    else:
        evaluate_external_holdout()


if __name__ == "__main__":
    main()
