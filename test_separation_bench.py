"""Benchmark cheap source separation for the cry gate.

Compares raw audio with librosa HPSS harmonic/percussive components on the
real-microphone recordings. Full vocal separation (Demucs) is much heavier and
is intentionally not in the live path.
"""
import glob
import json
import os
import time

import joblib
import librosa
import numpy as np

from train_combined_v2 import extract_features, segs

BASE = os.path.expanduser("~/.cache/cry-agent/gate_mic")
MODEL = os.path.expanduser("~/.config/cry-agent/models/cry_gate.joblib")
THRESHOLD = 0.09


def main():
    meta = {
        row["file"]: row
        for row in json.load(open(os.path.join(BASE, "meta.json")))
    }
    model = joblib.load(MODEL)
    files = sorted(glob.glob(os.path.join(BASE, "*.wav")))
    if not files:
        raise SystemExit(f"no calibration wavs under {BASE}")

    for mode in ("raw", "harmonic", "percussive"):
        started = time.time()
        rows = []
        for path in files:
            y, sr = librosa.load(path, sr=16000, mono=True)
            if mode == "harmonic":
                y = librosa.effects.hpss(y)[0]
            elif mode == "percussive":
                y = librosa.effects.hpss(y)[1]
            feats = [
                extract_features(seg, 16000, loudness="peak")
                for seg in segs(y, 16000)
            ]
            score = float(model.predict_proba(np.asarray(feats))[:, 1].mean())
            rows.append((meta[os.path.basename(path)]["label"], score))
        elapsed = (time.time() - started) / len(files) * 1000

        parts = []
        for label in ("cry", "noise", "speech", "ambient"):
            scores = [s for lab, s in rows if lab == label]
            passed = sum(s >= THRESHOLD for s in scores)
            parts.append(f"{label}={passed}/{len(scores)}")
        print(f"{mode:11s} {' '.join(parts)}  {elapsed:.0f} ms/6s clip")


if __name__ == "__main__":
    main()
