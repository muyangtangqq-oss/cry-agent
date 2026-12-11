"""Build fixed-size log-mel tensors for the end-to-end cause model."""
import argparse
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np

from build_extended_acoustic_cache import (
    CLEAN_CACHE,
    NOISE_CACHE,
    OUTPUT_DIR,
    clean_jobs,
    load_backgrounds,
    noise_metadata,
)
from test_environment_audio import _fit_or_tile, _mix_at_snr
from train_combined_v2 import SR, segs

N_MELS = 64
N_FRAMES = 128


def logmel(y, sr=SR):
    y = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=512,
        hop_length=256,
        n_mels=N_MELS,
        power=2.0,
    )
    values = librosa.power_to_db(mel, ref=np.max, top_db=80)
    fixed = np.full((N_MELS, N_FRAMES), -80.0, dtype=np.float32)
    width = min(N_FRAMES, values.shape[1])
    fixed[:, :width] = values[:, :width]
    return fixed.astype(np.float16)


def _extract_one(args):
    return logmel(*args)


def featurize(raw, jobs):
    payload = [(np.asarray(y, dtype=np.float32), SR) for y in raw]
    if jobs <= 1:
        return [_extract_one(item) for item in payload]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(_extract_one, payload, chunksize=16))


def flush(output, indices, raw, jobs):
    features = featurize(raw, jobs)
    for index, feature in zip(indices, features):
        output[index] = feature
    count = len(features)
    raw.clear()
    indices.clear()
    return count


def build_clean(jobs, batch_size):
    data = np.load(CLEAN_CACHE, allow_pickle=True)
    count = len(data["files"])
    output = np.empty((count, N_MELS, N_FRAMES), dtype=np.float16)
    raw = []
    indices = []
    processed = 0
    started = time.time()
    for path, rows in clean_jobs():
        audio, _ = librosa.load(path, sr=SR, mono=True)
        source_segments = segs(audio, SR)
        if len(source_segments) > len(rows):
            selected = np.linspace(
                0,
                len(source_segments) - 1,
                num=len(rows),
                dtype=int,
            )
            source_segments = [
                source_segments[index] for index in selected
            ]
        if len(source_segments) != len(rows):
            raise RuntimeError(
                f"segment mismatch for {path}: "
                f"{len(source_segments)} != {len(rows)}"
            )
        raw.extend(source_segments)
        indices.extend(rows)
        if len(raw) >= batch_size:
            processed += flush(output, indices, raw, jobs)
            print(
                f"  clean log-mel: {processed}/{count} "
                f"elapsed={time.time() - started:.0f}s",
                flush=True,
            )
    if raw:
        processed += flush(output, indices, raw, jobs)
    if processed != count:
        raise RuntimeError(f"clean count {processed} != {count}")
    path = os.path.join(OUTPUT_DIR, "logmel_clean_v1.npz")
    np.savez_compressed(path, X=output)
    print(f"saved {path} shape={output.shape}")


def build_noise(jobs, batch_size):
    groups = noise_metadata()
    background_names = {
        row["background"]
        for metadata, _ in groups.values()
        for row in metadata
    }
    backgrounds = load_backgrounds(background_names)
    for split, (metadata, count) in groups.items():
        output_path = os.path.join(
            OUTPUT_DIR,
            f"logmel_noise_{split}_v1.npz",
        )
        if os.path.exists(output_path):
            print(f"skip existing {output_path}")
            continue
        grouped = defaultdict(list)
        for index, row in enumerate(metadata):
            grouped[row["file"]].append((index, row))
        output = np.empty((count, N_MELS, N_FRAMES), dtype=np.float16)
        raw = []
        indices = []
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
                raw.append(_mix_at_snr(
                    source,
                    background,
                    float(row["snr_db"]),
                ))
                indices.append(index)
                if len(raw) >= batch_size:
                    processed += flush(output, indices, raw, jobs)
                    print(
                        f"  {split} log-mel: {processed}/{count} "
                        f"elapsed={time.time() - started:.0f}s",
                        flush=True,
                    )
        if raw:
            processed += flush(output, indices, raw, jobs)
        if processed != count:
            raise RuntimeError(f"{split} count {processed} != {count}")
        np.savez_compressed(output_path, X=output)
        print(f"saved {output_path} shape={output.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("clean", "noise", "all"),
        default="clean",
    )
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    jobs = args.jobs or max(1, (os.cpu_count() or 2) - 1)
    if args.dataset in ("clean", "all"):
        build_clean(jobs, args.batch_size)
    if args.dataset in ("noise", "all"):
        build_noise(jobs, args.batch_size)


if __name__ == "__main__":
    main()
