"""Tests for causal session centering in audio_inference."""
import os

import numpy as np

from audio_inference import CryAudioClassifier


def test_causal_centering():
    model_dir = os.path.expanduser("~/.config/cry-agent/models")
    if not os.path.exists(os.path.join(model_dir, "cry_classifier.joblib")):
        print("skip: no model installed")
        return

    clf = CryAudioClassifier()
    clf.session_norm = True
    clf.session_min_history = 3
    clf.reset_session()

    X = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
    out, used = clf._normalize_features(X)
    assert used is True
    assert np.allclose(out[0], X[0])
    assert np.allclose(out[2], X[2])
    assert np.allclose(out[3], X[3] - X[:3].mean(axis=0))
    assert np.allclose(out[4], X[4] - X[:4].mean(axis=0))
    print("causal centering ok")


def test_window_limits_history():
    clf = CryAudioClassifier()
    clf.session_norm = True
    clf.session_min_history = 1
    clf.session_window = 2
    clf._session_buffer = type(clf._session_buffer)(maxlen=2)
    clf.reset_session()

    X = np.array([[0.0], [2.0], [10.0], [20.0]], dtype=np.float32)
    out, _ = clf._normalize_features(X)
    assert np.allclose(out[1], [[2.0]])
    assert np.allclose(out[2], [[10.0 - 1.0]])
    assert np.allclose(out[3], [[20.0 - 6.0]])
    print("window limit ok")


def test_reset_clears_buffer():
    clf = CryAudioClassifier()
    clf.session_norm = True
    clf.session_min_history = 1
    clf.reset_session()
    clf._normalize_features(np.ones((2, 4), dtype=np.float32))
    assert len(clf._session_buffer) == 2
    clf.reset_session()
    assert len(clf._session_buffer) == 0
    print("reset ok")


if __name__ == "__main__":
    test_causal_centering()
    test_window_limits_history()
    test_reset_clears_buffer()
    print("all session-norm tests passed")
