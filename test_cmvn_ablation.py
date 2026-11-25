"""Ablations on the cached CMVN experiment features.

Variants:
  peak           production baseline
  rms            RMS loudness only
  cmvn2          RMS + per-recording mean (min 2 segments)
  cmvn6          RMS + per-recording mean (only recordings with 6+ segments)
  session        RMS + per-corpus/session mean subtraction

Each variant reports cross-device and in-family accuracy, with and without
uniform prior correction, because both corpora are ~80% "hungry" and raw
accuracy hides minority-class failure.

Usage:
  python test_cmvn_ablation.py
"""
import json
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.preprocessing import LabelEncoder

from adapt import FamilyCalibrator, PriorCorrector
from feature_norm import file_cmvn
from test_adaptation import build_global_model, split_recordings
from test_loco import CLASSES
from test_cmvn_family import load_cached_features
from train_augmented import load_raw

REPORT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
CACHE_DIR = os.path.expanduser("~/.cache/cry-agent/cmvn_family")


def metrics(y_true, proba):
    pred = np.argmax(proba, axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "recall": [float(v) for v in recall_score(
            y_true, pred, labels=list(range(len(CLASSES))),
            average=None, zero_division=0)],
        "pred_hist": np.bincount(pred, minlength=len(CLASSES)).tolist(),
        "n": int(len(y_true)),
    }


def main():
    raw, labels, sources, files = load_raw()
    keep = np.isin(labels, CLASSES)
    raw = [seg for seg, flag in zip(raw, keep) if flag]
    labels = np.asarray(labels)[keep]
    sources = np.asarray(sources)[keep]
    files = np.asarray(files)[keep]
    y = LabelEncoder().fit(CLASSES).transform(labels)
    corpora = sorted(set(sources))

    peak = load_cached_features(raw, sources, "peak", "peak", 8, CACHE_DIR)
    rms = load_cached_features(raw, sources, "rms", "rms", 8, CACHE_DIR)

    variants = {"peak": peak, "rms": rms}
    for ms in (2, 6):
        X, normalized = file_cmvn(rms, files, min_segments=ms)
        print(f"cmvn{ms}: normalized {normalized}/{len(X)}")
        variants[f"cmvn{ms}"] = X

    session = rms.copy()
    for c in corpora:
        idx = sources == c
        session[idx] -= session[idx].mean(axis=0)
    variants["session"] = session

    results = []
    for held_out in corpora:
        train_idx = np.where(sources != held_out)[0]
        pool_idx = np.where(sources == held_out)[0]
        print(f"\n=== held out: {held_out}")
        for name, X in variants.items():
            scaler, model = build_global_model(X[train_idx], y[train_idx])
            prior = PriorCorrector(list(range(len(CLASSES)))).fit(y[train_idx])

            cross_proba = model.predict_proba(scaler.transform(X[pool_idx]))
            cross = metrics(y[pool_idx], cross_proba)
            cross_prior = metrics(y[pool_idx], prior.transform(cross_proba))

            source_mean = X[train_idx].mean(axis=0)
            source_cov = np.cov(X[train_idx], rowvar=False)
            fam = []
            fam_prior = []
            fam_global = []
            methods = []
            for seed in range(3):
                cal_idx, test_idx = split_recordings(
                    files, y, pool_idx, 0.3, seed
                )
                fam_global.append(metrics(
                    y[test_idx],
                    model.predict_proba(scaler.transform(X[test_idx])),
                ))
                cal = FamilyCalibrator.fit(
                    model, scaler, list(range(len(CLASSES))),
                    X[cal_idx], y[cal_idx], files=files[cal_idx],
                    X_unlabeled=X[pool_idx],
                    source_mean=source_mean, source_cov=source_cov,
                )
                proba = cal.predict_proba(X[test_idx])
                fam.append(metrics(y[test_idx], proba))
                fam_prior.append(metrics(y[test_idx], prior.transform(proba)))
                methods.append(cal.method)

            row = {
                "held_out": held_out,
                "variant": name,
                "cross": cross,
                "cross_prior": cross_prior,
                "family": {
                    "accuracy": float(np.mean([m["accuracy"] for m in fam])),
                    "balanced_accuracy": float(np.mean([m["balanced_accuracy"] for m in fam])),
                    "accuracy_median": float(np.median([m["accuracy"] for m in fam])),
                    "balanced_median": float(np.median([m["balanced_accuracy"] for m in fam])),
                    "recall": np.mean([m["recall"] for m in fam], axis=0).tolist(),
                    "methods": methods,
                },
                "family_prior": {
                    "accuracy": float(np.mean([m["accuracy"] for m in fam_prior])),
                    "balanced_accuracy": float(np.mean([m["balanced_accuracy"] for m in fam_prior])),
                },
                "family_global": {
                    "accuracy": float(np.mean([m["accuracy"] for m in fam_global])),
                    "balanced_accuracy": float(np.mean([m["balanced_accuracy"] for m in fam_global])),
                },
            }
            results.append(row)
            print(
                f"{name:8s} cross {cross['accuracy']:.3f}/{cross['balanced_accuracy']:.3f}"
                f"  cross+prior {cross_prior['accuracy']:.3f}/{cross_prior['balanced_accuracy']:.3f}"
                f"  fam {row['family']['accuracy']:.3f}/{row['family']['balanced_accuracy']:.3f}"
                f"  fam+prior {row['family_prior']['accuracy']:.3f}/{row['family_prior']['balanced_accuracy']:.3f}"
            )

    out = os.path.join(REPORT_DIR, "cmvn_ablation.json")
    with open(out, "w") as fh:
        json.dump({"corpora": corpora, "results": results}, fh, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
