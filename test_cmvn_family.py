"""CMVN x family calibration: cross-device vs in-family accuracy.

Protocol mirrors test_loco (leave-one-corpus-out) and test_adaptation
(recording-level few-shot calibration):

  * one corpus is held out as the new device / new family
  * the global model is trained on the remaining corpora
  * cross-device: evaluate the held-out corpus with no calibration
  * in-family:    calibrate on 30% of its recordings, test on the rest

Modes:
  peak        peak loudness normalization (production baseline)
  rms         RMS loudness normalization
  rms+cmvn    RMS + per-recording feature mean subtraction (CMVN)

Usage:
  CRY_DONATE_DIR=... CRY_DS_DIR=... python test_cmvn_family.py
"""
import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder

from adapt import FamilyCalibrator
from feature_norm import file_cmvn
from test_adaptation import build_global_model, split_recordings
from test_loco import CLASSES
from train_augmented import featurize, load_raw

REPORT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "reports"
)

MODES = [
    ("peak", "peak", False),
    ("rms", "rms", False),
    ("rms+cmvn", "rms", True),
]


def score(y_true, proba):
    pred = np.argmax(proba, axis=1)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
    }


def load_cached_features(raw, sources, mode, loudness, jobs, cache_dir):
    """Featurize per corpus and cache so ablations do not re-extract."""
    os.makedirs(cache_dir, exist_ok=True)
    parts = []
    for corpus in sorted(set(sources)):
        idx = np.where(sources == corpus)[0]
        path = os.path.join(cache_dir, f"{corpus}_{mode}.npz")
        if os.path.exists(path):
            Xc = np.load(path)["X"]
            if Xc.shape[0] == len(idx):
                print(f"      cache hit {path}", flush=True)
                parts.append((idx, Xc))
                continue
        print(f"      extracting {corpus} ({len(idx)} segments)", flush=True)
        Xc = np.asarray(
            featurize([raw[i] for i in idx], jobs, loudness=loudness),
            dtype=np.float32,
        )
        np.savez_compressed(path, X=Xc)
        parts.append((idx, Xc))

    X = np.empty((len(raw), parts[0][1].shape[1]), dtype=np.float32)
    for idx, Xc in parts:
        X[idx] = Xc
    return X


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--cal-fraction", type=float, default=0.3)
    parser.add_argument("--min-segments", type=int, default=2)
    parser.add_argument(
        "--cache-dir",
        default=os.path.expanduser("~/.cache/cry-agent/cmvn_family"),
    )
    parser.add_argument("--out", default=os.path.join(REPORT_DIR, "cmvn_family.json"))
    args = parser.parse_args()

    t0 = time.time()
    print("[1/3] loading raw segments", flush=True)
    raw, labels, sources, files = load_raw()
    keep = np.isin(labels, CLASSES)
    raw = [seg for seg, flag in zip(raw, keep) if flag]
    labels = np.asarray(labels)[keep]
    sources = np.asarray(sources)[keep]
    files = np.asarray(files)[keep]

    le = LabelEncoder().fit(CLASSES)
    y = le.transform(labels)
    corpora = sorted(set(sources))
    print(f"      segments={len(raw)} corpora={corpora}", flush=True)
    for c in corpora:
        counts = np.bincount(y[sources == c], minlength=len(CLASSES))
        print(f"      {c}: {int((sources == c).sum())} segments {counts.tolist()}", flush=True)

    results = []
    cache = {}

    for mode_name, loudness, use_cmvn in MODES:
        print(f"[2/3] featurizing mode={mode_name}", flush=True)
        X = load_cached_features(
            raw, sources, loudness, loudness, args.jobs, args.cache_dir
        )
        if use_cmvn:
            X, normalized = file_cmvn(X, files, min_segments=args.min_segments)
            print(f"      cmvn normalized {normalized}/{len(X)} segments", flush=True)
        cache[mode_name] = X

    for held_out in corpora:
        print(f"[3/3] held-out corpus: {held_out}", flush=True)
        train_idx = np.where(sources != held_out)[0]
        pool_idx = np.where(sources == held_out)[0]

        for mode_name, _, _ in MODES:
            X = cache[mode_name]
            scaler, model = build_global_model(X[train_idx], y[train_idx])

            in_domain = score(
                y[train_idx], model.predict_proba(scaler.transform(X[train_idx]))
            )
            cross = score(
                y[pool_idx], model.predict_proba(scaler.transform(X[pool_idx]))
            )

            source_mean = X[train_idx].mean(axis=0)
            source_cov = np.cov(X[train_idx], rowvar=False)

            fam_rows = []
            for seed in range(args.seeds):
                cal_idx, test_idx = split_recordings(
                    files, y, pool_idx, args.cal_fraction, seed
                )
                if len(cal_idx) == 0 or len(test_idx) == 0:
                    continue
                calibrator = FamilyCalibrator.fit(
                    model, scaler, list(range(len(CLASSES))),
                    X[cal_idx], y[cal_idx], files=files[cal_idx],
                    X_unlabeled=X[pool_idx],
                    source_mean=source_mean, source_cov=source_cov,
                )
                fam_rows.append({
                    "seed": seed,
                    "method": calibrator.method,
                    "shots": calibrator.shots,
                    **score(y[test_idx], calibrator.predict_proba(X[test_idx])),
                })

            row = {
                "held_out": held_out,
                "mode": mode_name,
                "in_domain": in_domain,
                "cross_device": cross,
                "in_family": {
                    "accuracy": float(np.mean([r["accuracy"] for r in fam_rows])),
                    "balanced_accuracy": float(
                        np.mean([r["balanced_accuracy"] for r in fam_rows])
                    ),
                    "n": int(np.mean([r["n"] for r in fam_rows])),
                    "methods": [r["method"] for r in fam_rows],
                    "shots": [r["shots"] for r in fam_rows],
                },
            }
            results.append(row)
            print(
                "      {:9s} cross {:.3f}/{:.3f}  family {:.3f}/{:.3f}".format(
                    mode_name,
                    cross["accuracy"], cross["balanced_accuracy"],
                    row["in_family"]["accuracy"],
                    row["in_family"]["balanced_accuracy"],
                ),
                flush=True,
            )

    summary = {}
    for mode_name, _, _ in MODES:
        subset = [r for r in results if r["mode"] == mode_name]
        summary[mode_name] = {
            "cross_accuracy": float(np.mean([r["cross_device"]["accuracy"] for r in subset])),
            "cross_balanced": float(np.mean([r["cross_device"]["balanced_accuracy"] for r in subset])),
            "family_accuracy": float(np.mean([r["in_family"]["accuracy"] for r in subset])),
            "family_balanced": float(np.mean([r["in_family"]["balanced_accuracy"] for r in subset])),
            "in_domain_accuracy": float(np.mean([r["in_domain"]["accuracy"] for r in subset])),
            "in_domain_balanced": float(np.mean([r["in_domain"]["balanced_accuracy"] for r in subset])),
        }

    payload = {
        "corpora": corpora,
        "segments": int(len(raw)),
        "seeds": args.seeds,
        "cal_fraction": args.cal_fraction,
        "min_segments": args.min_segments,
        "loudness_mapping": {m[0]: {"loudness": m[1], "cmvn": m[2]} for m in MODES},
        "summary": summary,
        "per_corpus": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {args.out} in {payload['elapsed_sec']}s")


if __name__ == "__main__":
    main()
