"""Grouped evaluation of an end-to-end log-mel cause classifier.

This research script never opens an audio output device. It reads cached
spectrograms and evaluates recording-grouped cross-validation.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from torch import nn

from train_noise_robust_cause import challenge_exclusions

CACHE_DIR = os.path.expanduser("~/.cache/cry-agent")
CLEAN_CACHE = os.path.join(
    CACHE_DIR,
    "train8_peak_pain_v3_capped4.npz",
)
NOISE_CACHE = os.path.join(
    CACHE_DIR,
    "noise_robust_cause_pain_v3.npz",
)
LOGMEL_CLEAN = os.path.join(CACHE_DIR, "logmel_clean_v1.npz")
LOGMEL_NOISE_TRAIN = os.path.join(
    CACHE_DIR,
    "logmel_noise_train_v1.npz",
)
LOGMEL_NOISE_VALIDATION = os.path.join(
    CACHE_DIR,
    "logmel_noise_validation_v1.npz",
)
OUTPUT = os.path.join(CACHE_DIR, "logmel_cnn_oof_v1.npz")
REPORT = "reports/logmel_cause_cv_v1.json"


class LogMelCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1),
            nn.BatchNorm2d(192),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(192, n_classes),
        )

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def load_data():
    clean = np.load(CLEAN_CACHE, allow_pickle=True)
    excluded = challenge_exclusions()
    files = clean["files"].astype(str)
    keep = np.asarray([
        os.path.basename(path) not in excluded for path in files
    ])
    clean_x = np.load(LOGMEL_CLEAN)["X"][keep]
    clean_text = clean["y"][keep].astype(str)
    clean_files = files[keep]

    noise = np.load(NOISE_CACHE, allow_pickle=True)
    noise_x = np.load(LOGMEL_NOISE_TRAIN)["X"]
    noise_meta = noise["train_meta"].tolist()
    noise_text = np.asarray([row["label"] for row in noise_meta])
    noise_files = np.asarray([row["file"] for row in noise_meta])

    validation_x = np.load(LOGMEL_NOISE_VALIDATION)["X"]
    validation_meta = noise["validation_meta"].tolist()
    validation_text = np.asarray([
        row["label"] for row in validation_meta
    ])
    validation_files = np.asarray([
        row["file"] for row in validation_meta
    ])
    encoder = LabelEncoder().fit(np.concatenate([
        clean_text,
        noise_text,
        validation_text,
    ]))
    return {
        "clean_x": clean_x,
        "clean_y": encoder.transform(clean_text),
        "clean_files": clean_files,
        "noise_x": noise_x,
        "noise_y": encoder.transform(noise_text),
        "noise_files": noise_files,
        "validation_x": validation_x,
        "validation_y": encoder.transform(validation_text),
        "validation_files": validation_files,
        "encoder": encoder,
    }


def predict(model, x, device, batch_size=512):
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(
                x[start:start + batch_size].astype(np.float32)
            ).unsqueeze(1).to(device)
            output.append(torch.softmax(model(batch), dim=1).cpu().numpy())
    return np.vstack(output)


def augment_batch(batch, generator):
    """Apply deterministic frequency and time masks to a training batch."""
    out = batch.copy()
    for row in range(len(out)):
        freq_start = int(generator.integers(0, 48))
        out[row, freq_start:freq_start + 8] = -1
        time_start = int(generator.integers(0, 108))
        out[row, :, time_start:time_start + 12] = -1
        shift = int(generator.integers(-8, 9))
        if shift:
            out[row] = np.roll(out[row], shift, axis=1)
    return out


def train_fold(
    train_x,
    train_y,
    eval_sets,
    n_classes,
    epochs,
    seed,
    device,
):
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    counts = np.bincount(train_y, minlength=n_classes)
    weights = len(train_y) / (n_classes * np.maximum(counts, 1))
    weights = np.clip(weights, 0.35, 8.0)
    weight_tensor = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )
    model = LogMelCNN(n_classes).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=2e-3,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )
    loss_function = nn.CrossEntropyLoss(weight=weight_tensor)
    for epoch in range(epochs):
        model.train()
        order = generator.permutation(len(train_x))
        for start in range(0, len(order), 128):
            indices = order[start:start + 128]
            if len(indices) < 4:
                continue
            values = augment_batch(
                train_x[indices].astype(np.float32),
                generator,
            )
            batch_x = torch.from_numpy(values).unsqueeze(1).to(device)
            batch_y = torch.from_numpy(train_y[indices]).long().to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()
    return model, [predict(model, x, device) for x in eval_sets]


def metrics(y, probability, classes):
    prediction = probability.argmax(axis=1)
    return {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, prediction)), 4),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(y, prediction)),
            4,
        ),
        "recall": {
            label: round(float(value), 4)
            for label, value in zip(
                classes,
                recall_score(
                    y,
                    prediction,
                    labels=range(len(classes)),
                    average=None,
                    zero_division=0,
                ),
            )
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = load_data()
    classes = [str(value) for value in data["encoder"].classes_]
    n_classes = len(classes)
    combined_x = np.concatenate([
        data["clean_x"],
        data["noise_x"],
    ])
    combined_y = np.concatenate([
        data["clean_y"],
        data["noise_y"],
    ])
    combined_groups = np.concatenate([
        data["clean_files"],
        data["noise_files"],
    ])
    clean_probability = np.full(
        (len(data["clean_y"]), n_classes),
        np.nan,
        dtype=np.float32,
    )
    noise_probability = np.full(
        (len(data["noise_y"]), n_classes),
        np.nan,
        dtype=np.float32,
    )
    validation_probability = np.full(
        (len(data["validation_y"]), n_classes),
        np.nan,
        dtype=np.float32,
    )
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    splitter = StratifiedGroupKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=args.seed,
    )
    clean_count = len(data["clean_y"])
    started = time.time()
    for fold, (train_index, test_index) in enumerate(
        splitter.split(combined_x, combined_y, combined_groups),
        start=1,
    ):
        clean_test = test_index[test_index < clean_count]
        noise_test = test_index[test_index >= clean_count] - clean_count
        test_groups = set(combined_groups[test_index])
        validation_test = np.asarray([
            index
            for index, group in enumerate(data["validation_files"])
            if group in test_groups
        ], dtype=int)
        model, probabilities = train_fold(
            combined_x[train_index],
            combined_y[train_index],
            [
                data["clean_x"][clean_test],
                data["noise_x"][noise_test],
                data["validation_x"][validation_test],
            ],
            n_classes,
            args.epochs,
            args.seed + fold,
            device,
        )
        clean_probability[clean_test] = probabilities[0]
        noise_probability[noise_test] = probabilities[1]
        validation_probability[validation_test] = probabilities[2]
        print(
            f"fold {fold}/{args.folds} "
            f"elapsed={time.time() - started:.0f}s",
            flush=True,
        )
    if np.isnan(clean_probability).any() or np.isnan(
        noise_probability
    ).any() or np.isnan(validation_probability).any():
        raise RuntimeError("cross-validation left rows without predictions")
    report = {
        "schema": "cry-agent-logmel-cnn-cv-v1",
        "playback": "none",
        "epochs": args.epochs,
        "folds": args.folds,
        "device": str(device),
        "clean": metrics(
            data["clean_y"],
            clean_probability,
            classes,
        ),
        "noise": metrics(
            data["noise_y"],
            noise_probability,
            classes,
        ),
        "validation": metrics(
            data["validation_y"],
            validation_probability,
            classes,
        ),
    }
    np.savez_compressed(
        OUTPUT,
        clean_prob=clean_probability,
        clean_y=data["clean_y"],
        noise_prob=noise_probability,
        noise_y=data["noise_y"],
        validation_prob=validation_probability,
        validation_y=data["validation_y"],
        classes=data["encoder"].classes_,
    )
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
