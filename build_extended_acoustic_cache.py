"""Build extended log-mel features without decoding audio for playback.

The cache is intentionally separate from the existing 95-feature cache so
that an extended model can be rejected without disturbing production data.
This script reads audio, creates mixture waveforms, and extracts features.
It never starts a player or sends samples to an audio output device.
"""
import argparse
import io
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
import pyarrow.parquet as pq

from test_environment_audio import (
    _fit_or_tile,
    _mix_at_snr,
    synthesize_environment,
)
from train_combined_v2 import SR, segs

CLEAN_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
)
NOISE_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/noise_robust_cause_pain_v3.npz"
)
ESC50_PARQUET = os.path.expanduser("~/cry-data/esc50/esc50-0.parquet")
OUTPUT_DIR = os.path.expanduser("~/.cache/cry-agent")
FEATURE_COUNT = 410

BACKGROUND_CATEGORIES = (
    "air_conditioner",
    "breathing",
    "ceiling_fan",
    "clock_tick",
    "crickets",
    "door_close",
    "door_wood_creaks",
    "footsteps",
    "insects",
    "keyboard_typing",
    "laughing",
    "plastic_wrapper",
    "quiet_nursery",
    "rain",
    "snoring",
    "tv_murmur",
    "vacuum_cleaner",
    "washing_machine",
    "white_noise_machine",
    "wooden_footsteps",
)


def extended_features(y, sr=SR):
    """Compact time-frequency statistics that complement the MFCC model."""
    y = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=512,
        hop_length=256,
        n_mels=64,
        power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    mel_stats = np.concatenate([
        logmel.mean(axis=1),
        logmel.std(axis=1),
        np.percentile(logmel, 10, axis=1),
        np.percentile(logmel, 90, axis=1),
    ])
    if logmel.shape[1] > 1:
        delta = np.diff(logmel, axis=1)
        delta_stats = np.concatenate([
            delta.mean(axis=1),
            delta.std(axis=1),
        ])
    else:
        delta_stats = np.zeros(128, dtype=np.float32)
    contrast = librosa.feature.spectral_contrast(
        y=y,
        sr=sr,
        n_fft=512,
        hop_length=256,
    )
    contrast_stats = np.concatenate([
        contrast.mean(axis=1),
        contrast.std(axis=1),
        np.percentile(contrast, 90, axis=1)
        - np.percentile(contrast, 10, axis=1),
    ])
    f0, voiced, _ = librosa.pyin(
        y=y,
        sr=sr,
        fmin=80,
        fmax=500,
        frame_length=1024,
    )
    valid_f0 = f0[voiced & np.isfinite(f0)]
    if len(valid_f0):
        f0_stats = np.asarray([
            valid_f0.mean(),
            valid_f0.std(),
            np.percentile(valid_f0, 10),
            np.percentile(valid_f0, 90),
            len(valid_f0) / len(f0),
        ])
    else:
        f0_stats = np.zeros(5)
    return np.concatenate([
        mel_stats,
        delta_stats,
        contrast_stats,
        f0_stats,
    ]).astype(np.float32)


def _extract_one(args):
    y, sr = args
    return extended_features(y, sr)


def featurize(raw, jobs):
    payload = [(np.asarray(y, dtype=np.float32), SR) for y in raw]
    if jobs <= 1:
        return [_extract_one(item) for item in payload]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(_extract_one, payload, chunksize=16))


def clean_jobs():
    data = np.load(CLEAN_CACHE, allow_pickle=True)
    files = data["files"].astype(str)
    groups = defaultdict(list)
    for index, path in enumerate(files):
        groups[path].append(index)
    for path, indices in groups.items():
        yield path, indices


def build_clean(jobs, batch_size):
    data = np.load(CLEAN_CACHE, allow_pickle=True)
    files = data["files"].astype(str)
    expected_count = len(files)
    output = np.empty((expected_count, FEATURE_COUNT), dtype=np.float32)
    pending_raw = []
    pending_indices = []
    processed = 0
    started = time.time()
    for path, indices in clean_jobs():
        audio, _ = librosa.load(path, sr=SR, mono=True)
        source_segments = segs(audio, SR)
        if len(source_segments) > len(indices):
            selected = np.linspace(
                0,
                len(source_segments) - 1,
                num=len(indices),
                dtype=int,
            )
            source_segments = [
                source_segments[index] for index in selected
            ]
        if len(source_segments) != len(indices):
            raise RuntimeError(
                f"segment mismatch for {path}: "
                f"{len(source_segments)} != {len(indices)}"
            )
        pending_raw.extend(source_segments)
        pending_indices.extend(indices)
        if len(pending_raw) < batch_size:
            continue
        features = featurize(pending_raw, jobs)
        for index, feature in zip(pending_indices, features):
            output[index] = feature
        processed += len(features)
        print(
            f"  clean extended features: {processed}/{expected_count} "
            f"elapsed={time.time() - started:.0f}s",
            flush=True,
        )
        pending_raw.clear()
        pending_indices.clear()
    if pending_raw:
        features = featurize(pending_raw, jobs)
        for index, feature in zip(pending_indices, features):
            output[index] = feature
        processed += len(features)
    if processed != expected_count:
        raise RuntimeError(
            f"clean feature count {processed} != {expected_count}"
        )
    path = os.path.join(OUTPUT_DIR, "extended_clean_v1.npz")
    np.savez_compressed(path, X=output)
    print(f"saved {path} shape={output.shape}")


def load_backgrounds(names):
    metadata = pq.read_table(
        ESC50_PARQUET,
        columns=["filename", "fold", "category"],
    ).to_pydict()
    selected = sorted(
        filename
        for filename, fold, category in zip(
            metadata["filename"],
            metadata["fold"],
            metadata["category"],
        )
        if filename in names
        and category in BACKGROUND_CATEGORIES
        and int(fold) in (2, 3)
    )
    table = pq.read_table(
        ESC50_PARQUET,
        filters=[("filename", "in", selected)],
        columns=["filename", "category", "audio"],
    ).to_pylist()
    backgrounds = {}
    for row in table:
        audio, _ = librosa.load(
            io.BytesIO(row["audio"]["bytes"]),
            sr=SR,
            mono=True,
        )
        backgrounds[row["filename"]] = np.asarray(audio, dtype=np.float32)
    for name in names:
        if not str(name).startswith("synthetic:"):
            continue
        _, category, seed = str(name).split(":", 2)
        backgrounds[name] = synthesize_environment(
            category,
            seed=int(seed),
        )
    return backgrounds


def noise_metadata():
    data = np.load(NOISE_CACHE, allow_pickle=True)
    return {
        "train": (
            data["train_meta"].tolist(),
            len(data["train_x"]),
        ),
        "validation": (
            data["validation_meta"].tolist(),
            len(data["validation_x"]),
        ),
    }


def build_noise(jobs, batch_size):
    groups = noise_metadata()
    background_names = {
        row["background"]
        for metadata, _ in groups.values()
        for row in metadata
    }
    backgrounds = load_backgrounds(background_names)
    for split, (metadata, expected_count) in groups.items():
        output_path = os.path.join(
            OUTPUT_DIR,
            f"extended_noise_{split}_v1.npz",
        )
        if os.path.exists(output_path):
            print(f"skip existing {output_path}")
            continue
        grouped = defaultdict(list)
        for index, row in enumerate(metadata):
            grouped[row["file"]].append((index, row))
        output = np.empty((expected_count, FEATURE_COUNT), dtype=np.float32)
        pending_raw = []
        pending_indices = []
        processed = 0
        started = time.time()
        for path, rows in grouped.items():
            audio, _ = librosa.load(path, sr=SR, mono=True)
            source_segments = segs(audio, SR)
            for index, row in rows:
                source = source_segments[
                    int(row.get("source_segment", 0))
                    % len(source_segments)
                ]
                background = backgrounds[row["background"]]
                background = _fit_or_tile(background, len(source))
                mixed = _mix_at_snr(
                    source,
                    background,
                    float(row["snr_db"]),
                )
                pending_raw.append(mixed)
                pending_indices.append(index)
                if len(pending_raw) >= batch_size:
                    features = featurize(pending_raw, jobs)
                    for feature_index, feature in zip(
                        pending_indices,
                        features,
                    ):
                        output[feature_index] = feature
                    processed += len(features)
                    print(
                        f"  {split} extended features: "
                        f"{processed}/{expected_count} "
                        f"elapsed={time.time() - started:.0f}s",
                        flush=True,
                    )
                    pending_raw.clear()
                    pending_indices.clear()
        if pending_raw:
            features = featurize(pending_raw, jobs)
            for feature_index, feature in zip(pending_indices, features):
                output[feature_index] = feature
            processed += len(features)
        if processed != expected_count:
            raise RuntimeError(
                f"{split} feature count {processed} != {expected_count}"
            )
        np.savez_compressed(output_path, X=output)
        print(f"saved {output_path} shape={output.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("clean", "noise", "all"),
                        default="clean")
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    jobs = args.jobs or max(1, (os.cpu_count() or 2) - 1)
    report = {
        "playback": "none",
        "sample_rate": SR,
        "feature_schema": (
            "64-band log-mel mean/std/p10/p90, mel temporal delta "
            "mean/std, spectral-contrast mean/std/range, F0 statistics"
        ),
        "feature_count": FEATURE_COUNT,
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.dataset in ("clean", "all"):
        build_clean(jobs, args.batch_size)
    if args.dataset in ("noise", "all"):
        build_noise(jobs, args.batch_size)


if __name__ == "__main__":
    main()
