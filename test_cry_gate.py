"""Checks for the cry-vs-environment binary gate."""
import glob
import os
import tempfile

import joblib
import librosa
import numpy as np
import soundfile as sf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from audio_inference import CryAudioClassifier
from train_cry_gate import make_model

POS = os.path.expanduser("~/.cache/cry-agent/train8_peak.npz")
NEG = os.path.expanduser("~/.cache/cry-agent/cry_gate_neg.npz")
MODEL = os.path.expanduser("~/.config/cry-agent/models/cry_gate.joblib")
DONATE = os.path.expanduser("~/cry-data/donate")


def main():
    pos = np.load(POS, allow_pickle=True)
    neg = np.load(NEG, allow_pickle=True)
    model = joblib.load(MODEL)

    X = np.vstack([pos["X"], neg["X"]]).astype(np.float32)
    y = np.r_[np.ones(len(pos["X"])), np.zeros(len(neg["X"]))]
    groups = np.r_[pos["files"].astype(str), neg["clip"].astype(str)]
    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42
    )
    train_idx, test_idx = next(splitter.split(X, y, groups))
    held_out = make_model().fit(X[train_idx], y[train_idx])
    p = held_out.predict_proba(X[test_idx])[:, 1]
    y_test = y[test_idx]
    auc = roc_auc_score(y_test, p)
    threshold = 0.07
    tpr = float((p[y_test == 1] >= threshold).mean())
    fpr = float((p[y_test == 0] >= threshold).mean())
    print(f"cry gate AUC={auc:.4f} TPR={tpr:.3f} FPR={fpr:.3f}")
    assert auc > 0.98, auc
    assert tpr > 0.97, tpr
    assert fpr < 0.16, fpr

    classifier = CryAudioClassifier()
    assert classifier.cry_gate is not None
    assert 0.05 <= classifier.cry_gate_threshold <= 0.15

    donation = None
    for path in sorted(glob.glob(os.path.join(DONATE, "hungry", "*.wav"))):
        y, _ = librosa.load(path, sr=None, mono=True)
        if np.sqrt(np.mean(y ** 2)) >= 0.01:
            donation = path
            break
    assert donation, "no loud donation clip"
    accepted = classifier.classify_file(donation)
    assert not accepted.get("cry_gate")
    assert accepted["cause"] != "unknown"
    print(f"  donation accepted: p={accepted['cry_probability']:.3f} "
          f"cause={accepted['cause']}")

    with tempfile.TemporaryDirectory() as tmp:
        noise_path = os.path.join(tmp, "noise.wav")
        rng = np.random.default_rng(0)
        sf.write(noise_path, rng.normal(
            0, 0.02, 16000 * 5).astype(np.float32), 16000)
        rejected = classifier.classify_file(noise_path)
        assert rejected.get("cry_gate")
        assert rejected["cause"] == "unknown"
        print(f"  white noise rejected: p={rejected['cry_probability']:.3f}")

    print("all cry-gate tests passed")


if __name__ == "__main__":
    main()
