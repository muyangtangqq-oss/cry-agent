"""Causal rolling-buffer version of the session-centering experiment.

The earlier `session` variant subtracted the mean of the whole corpus, which
is not available at inference time. Here the mean only uses segments that
already arrived:

  * segments are streamed in a seeded order within each corpus
  * the first `warmup` segments seed the buffer and are not scored
  * each later segment is centered by the mean of the last W buffer entries
    (W = None means expanding window)

Both training and evaluation features are produced the same way, so the
feature space stays consistent.

Variants:
  expanding   center by all past segments
  w100        center by the last 100 segments
  w30         center by the last 30 segments

Usage:
  CRY_DONATE_DIR=... CRY_DS_DIR=... python test_cmvn_rolling.py
"""
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder

from adapt import FamilyCalibrator, PriorCorrector
from test_adaptation import build_global_model, split_recordings
from test_cmvn_family import load_cached_features
from test_loco import CLASSES
from train_augmented import load_raw

REPORT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
CACHE_DIR = os.path.expanduser("~/.cache/cry-agent/cmvn_family")

VARIANTS = [
    ("rms", "none"),
    ("oracle", "oracle"),
    ("expanding", None),
    ("w100", 100),
    ("w30", 30),
]
WARMUP = 10
MIN_CALIB_GAIN = 0.05


def metrics(y_true, proba):
    pred = np.argmax(proba, axis=1)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
    }


def causal_center(X, indices, window, warmup=WARMUP):
    """Center each segment by the mean of previously seen segments."""
    out = X.copy()
    history = []
    scored = []
    for idx in indices:
        if len(history) >= warmup:
            window_slice = history if window is None else history[-window:]
            out[idx] = X[idx] - np.mean(window_slice, axis=0)
            scored.append(idx)
        history.append(X[idx])
    return out, np.asarray(scored, dtype=int)


def main():
    t0 = time.time()
    raw, labels, sources, files = load_raw()
    keep = np.isin(labels, CLASSES)
    raw = [seg for seg, flag in zip(raw, keep) if flag]
    labels = np.asarray(labels)[keep]
    sources = np.asarray(sources)[keep]
    files = np.asarray(files)[keep]
    y = LabelEncoder().fit(CLASSES).transform(labels)
    corpora = sorted(set(sources))

    rms = load_cached_features(raw, sources, "rms", "rms", 8, CACHE_DIR)

    results = []
    seeds = 3
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        orders = {
            c: rng.permutation(np.where(sources == c)[0]) for c in corpora
        }
        for variant, window in VARIANTS:
            if window == "none":
                X = rms.copy()
                scored = {c: np.where(sources == c)[0] for c in corpora}
            elif window == "oracle":
                X = rms.copy()
                scored = {}
                for c in corpora:
                    idx = np.where(sources == c)[0]
                    X[idx] -= X[idx].mean(axis=0)
                    scored[c] = idx
            else:
                X = rms.copy()
                scored = {}
                for c in corpora:
                    X, kept = causal_center(X, orders[c], window)
                    scored[c] = kept
            keep_mask = np.zeros(len(y), dtype=bool)
            for kept in scored.values():
                keep_mask[kept] = True

            for held_out in corpora:
                train_idx = np.where(keep_mask & (sources != held_out))[0]
                pool_idx = np.where(keep_mask & (sources == held_out))[0]
                scaler, model = build_global_model(X[train_idx], y[train_idx])
                prior = PriorCorrector(list(range(len(CLASSES)))).fit(y[train_idx])

                proba = model.predict_proba(scaler.transform(X[pool_idx]))
                cross = metrics(y[pool_idx], proba)
                cross_prior = metrics(y[pool_idx], prior.transform(proba))

                cal_idx, test_idx = split_recordings(
                    files, y, pool_idx, 0.3, seed
                )
                cal = FamilyCalibrator.fit(
                    model, scaler, list(range(len(CLASSES))),
                    X[cal_idx], y[cal_idx], files=files[cal_idx],
                    X_unlabeled=X[pool_idx],
                    source_mean=X[train_idx].mean(axis=0),
                    source_cov=np.cov(X[train_idx], rowvar=False),
                )
                raw_method = cal.method
                validation = dict(cal.validation)
                if raw_method != "global":
                    gain = validation.get(raw_method, 0.0) - validation.get("global", 0.0)
                    if gain < MIN_CALIB_GAIN:
                        cal.method = "global"
                fam_proba = cal.predict_proba(X[test_idx])
                fam = metrics(y[test_idx], fam_proba)
                fam_prior = metrics(y[test_idx], prior.transform(fam_proba))
                fam_global = metrics(
                    y[test_idx], model.predict_proba(scaler.transform(X[test_idx]))
                )

                results.append({
                    "seed": seed, "variant": variant, "held_out": held_out,
                    "cross": cross, "cross_prior": cross_prior,
                    "family": fam, "family_prior": fam_prior,
                    "family_global": fam_global,
                    "method": cal.method,
                    "raw_method": raw_method,
                    "validation": validation,
                    "n_cross": int(len(pool_idx)),
                })
                print(
                    f"seed{seed} {variant:9s} held={held_out:7s}"
                    f" cross {cross['accuracy']:.3f}/{cross['balanced_accuracy']:.3f}"
                    f" +prior {cross_prior['balanced_accuracy']:.3f}"
                    f" fam {fam['accuracy']:.3f}/{fam['balanced_accuracy']:.3f}"
                    f" +prior {fam_prior['balanced_accuracy']:.3f}",
                    flush=True,
                )

    summary = {}
    for variant, _ in VARIANTS:
        rows = [r for r in results if r["variant"] == variant]
        def avg(key, field):
            return float(np.mean([r[key][field] for r in rows]))
        def med(key, field):
            return float(np.median([r[key][field] for r in rows]))
        summary[variant] = {
            "cross_accuracy": avg("cross", "accuracy"),
            "cross_balanced": avg("cross", "balanced_accuracy"),
            "cross_prior_accuracy": avg("cross_prior", "accuracy"),
            "cross_prior_balanced": avg("cross_prior", "balanced_accuracy"),
            "family_accuracy": avg("family", "accuracy"),
            "family_accuracy_median": med("family", "accuracy"),
            "family_balanced": avg("family", "balanced_accuracy"),
            "family_balanced_median": med("family", "balanced_accuracy"),
            "family_global_accuracy": avg("family_global", "accuracy"),
            "family_global_balanced": avg("family_global", "balanced_accuracy"),
            "family_prior_accuracy": avg("family_prior", "accuracy"),
            "family_prior_balanced": avg("family_prior", "balanced_accuracy"),
        }

    payload = {
        "corpora": corpora,
        "seeds": seeds,
        "warmup": WARMUP,
        "summary": summary,
        "rows": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out = os.path.join(REPORT_DIR, "cmvn_rolling.json")
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {out} in {payload['elapsed_sec']}s")
    for variant, _ in VARIANTS:
        s = summary[variant]
        print(
            f"{variant:9s} cross {s['cross_accuracy']:.3f}/{s['cross_balanced']:.3f}"
            f" +prior {s['cross_prior_balanced']:.3f}"
            f" fam(global) {s['family_global_accuracy']:.3f}/{s['family_global_balanced']:.3f}"
            f" fam(cal) {s['family_accuracy']:.3f}({s['family_accuracy_median']:.3f})/{s['family_balanced']:.3f}"
            f" +prior {s['family_prior_balanced']:.3f}"
        )


if __name__ == "__main__":
    main()
