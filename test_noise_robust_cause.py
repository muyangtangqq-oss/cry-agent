"""Validate the noise-robust and harmonic cause paths without playback."""
import argparse
import json
import os

import joblib
import librosa
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from test_environment_audio import _fit_or_tile, _mix_at_snr
from train_augmented import featurize
from train_combined_v2 import SR, segs
from train_noise_robust_cause import (
    build_cache,
    background_sets,
)

HARMONIC_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/noise_harmonic_validation_v1.npz"
)
REPORT = "reports/noise_robust_harmonic.md"
REPORT_JSON = "reports/noise_robust_harmonic.json"


def _harmonic_mix(row, backgrounds):
    audio, _ = librosa.load(row["file"], sr=SR, mono=True)
    segments = segs(audio, SR)
    source = segments[row.get("source_segment", 0) % len(segments)]
    background = backgrounds[row["background"]]
    background_audio = _fit_or_tile(background["audio"], len(source))
    mixed = _mix_at_snr(source, background_audio, row["snr_db"])
    return librosa.effects.harmonic(mixed, margin=3.0)


def load_harmonic_validation(rows, jobs, rebuild=False):
    if os.path.exists(HARMONIC_CACHE) and not rebuild:
        return np.load(HARMONIC_CACHE)["X"].astype(np.float32)
    backgrounds = {
        row["name"]: row for row in background_sets()["validation"]
    }
    harmonic = [_harmonic_mix(row, backgrounds) for row in rows]
    print(f"  extracting harmonic features for {len(harmonic)} clips")
    features = featurize(harmonic, jobs)
    X = np.asarray(
        [feature for feature in features if feature is not None],
        dtype=np.float32,
    )
    np.savez_compressed(HARMONIC_CACHE, X=X)
    return X


def metrics(y, prediction):
    return {
        "accuracy": round(float(accuracy_score(y, prediction)), 4),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(y, prediction)), 4
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument(
        "--model-dir",
        default=os.path.expanduser(
            "~/.config/cry-agent/models_noise_robust_noiseaug"
        ),
    )
    args = parser.parse_args()
    jobs = args.jobs or max(1, (os.cpu_count() or 2) - 1)

    model = joblib.load(
        os.path.join(args.model_dir, "cry_classifier.joblib")
    )
    encoder = joblib.load(
        os.path.join(args.model_dir, "label_encoder.joblib")
    )
    bank = build_cache(jobs)
    rows = bank["validation_meta"].tolist()
    y_text = np.asarray([row["label"] for row in rows])
    y = encoder.transform(y_text)
    raw_x = bank["validation_x"].astype(np.float32)
    harmonic_x = load_harmonic_validation(
        rows, jobs, rebuild=args.rebuild_cache
    )
    assert len(raw_x) == len(harmonic_x) == len(y)

    raw = model.predict(raw_x)
    harmonic = model.predict(harmonic_x)
    result = {
        "schema": "cry-agent-noise-harmonic-validation-v1",
        "playback": "none",
        "model": os.path.abspath(os.path.expanduser(args.model_dir)),
        "samples": int(len(y)),
        "raw": metrics(y, raw),
        "harmonic": metrics(y, harmonic),
        "rows": [
            {
                "file": row["file"],
                "background": row["background"],
                "snr_db": row["snr_db"],
                "expected": encoder.classes_[truth],
                "raw": encoder.classes_[raw_prediction],
                "harmonic": encoder.classes_[harmonic_prediction],
            }
            for row, truth, raw_prediction, harmonic_prediction in zip(
                rows, y, raw, harmonic
            )
        ],
    }
    assert result["samples"] >= 1000
    assert result["raw"]["accuracy"] >= 0.70, result["raw"]
    assert result["raw"]["balanced_accuracy"] >= 0.50, result["raw"]
    assert len(result["rows"]) == result["samples"]
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    with open(REPORT, "w", encoding="utf-8") as handle:
        handle.write(
            "\n".join([
                "# Noise-robust harmonic validation",
                "",
                "No audio was played. This uses the fold-3 background bank,",
                "which is separate from both training and the external fold-1",
                "environment challenge.",
                "",
                "| Path | Accuracy | Balanced accuracy |",
                "|---|---:|---:|",
                f"| Raw | {result['raw']['accuracy']:.1%} | "
                f"{result['raw']['balanced_accuracy']:.1%} |",
                f"| Harmonic | {result['harmonic']['accuracy']:.1%} | "
                f"{result['harmonic']['balanced_accuracy']:.1%} |",
                "",
            ])
        )
    print(
        f"raw: acc={result['raw']['accuracy']:.3f} "
        f"bal={result['raw']['balanced_accuracy']:.3f}"
    )
    print(
        f"harmonic: acc={result['harmonic']['accuracy']:.3f} "
        f"bal={result['harmonic']['balanced_accuracy']:.3f}"
    )
    print(f"report={REPORT}")


if __name__ == "__main__":
    main()
