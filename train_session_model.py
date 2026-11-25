"""Train an 8-class model with optional session centering, plus A/B metrics.

The production model predates session_norm, so this script retrains both
variants from the same features and compares them fairly:

  baseline   peak features, no centering
  session    peak features centered per corpus (mean of the whole corpus;
             the causal version was validated separately)

Both variants get the same 5-fold CV and leave-one-corpus-out numbers, then
the final model is written to its own directory. The live service is not
touched.

Usage:
  CRY_DONATE_DIR=... CRY_DBL_DIR=... CRY_DS_DIR=... \
  python train_session_model.py --jobs 8
"""
import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
from imblearn.over_sampling import SVMSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from train_augmented import featurize, load_raw

CACHE = os.path.expanduser("~/.cache/cry-agent/train8_peak.npz")
REPORT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")


def load_features(jobs):
    if os.path.exists(CACHE):
        data = np.load(CACHE, allow_pickle=True)
        print(f"cache hit {CACHE}")
        return data["X"], data["y"], data["sources"], data["files"]
    raw, labels, sources, files = load_raw()
    print(f"extracting {len(raw)} segments with {jobs} workers")
    X = np.asarray(featurize(raw, jobs, loudness="peak"), dtype=np.float32)
    y = np.asarray(labels).astype(str)
    sources = np.asarray(sources).astype(str)
    files = np.asarray(files).astype(str)
    np.savez_compressed(CACHE, X=X, y=y, sources=sources, files=files)
    return X, y, sources, files


def make_pipeline(y_encoded):
    counts = np.bincount(y_encoded)
    present = counts[counts > 0]
    if present.min() < 2:
        return ImbPipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=1.0, kernel="rbf", gamma="scale",
                        class_weight="balanced", probability=True,
                        random_state=42)),
        ])
    k = max(1, min(3, int(present.min()) - 1))
    return ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SVMSMOTE(random_state=42, k_neighbors=k)),
        ("clf", SVC(C=1.0, kernel="rbf", gamma="scale",
                    class_weight="balanced", probability=True,
                    random_state=42)),
    ])


def cross_validate(X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pred = np.zeros(len(y), dtype=int)
    for tr, te in skf.split(X, y):
        pipe = make_pipeline(y[tr])
        pipe.fit(X[tr], y[tr])
        pred[te] = pipe.predict(X[te])
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def leave_one_corpus_out(X, y, sources):
    rows = {}
    for corpus in sorted(set(sources)):
        tr = np.where(sources != corpus)[0]
        te = np.where(sources == corpus)[0]
        pipe = make_pipeline(y[tr])
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        rows[corpus] = {
            "n": int(len(te)),
            "accuracy": float(accuracy_score(y[te], pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y[te], pred)),
        }
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--prefix", default="models")
    args = parser.parse_args()

    t0 = time.time()
    X_raw, labels, sources, files = load_features(args.jobs)
    le = LabelEncoder()
    y = le.fit_transform(labels)
    print(f"segments={len(y)} classes={list(le.classes_)}")
    for c in sorted(set(sources)):
        print(f"  {c}: {int((sources == c).sum())}")

    variants = {"baseline": X_raw}
    session = X_raw.copy()
    for c in sorted(set(sources)):
        idx = sources == c
        session[idx] -= session[idx].mean(axis=0)
    variants["session"] = session

    report = {"classes": list(le.classes_), "n_segments": int(len(y))}
    for name, X in variants.items():
        print(f"\n=== {name}")
        cv = cross_validate(X, y)
        print(f"  CV {cv['accuracy']:.3f}/{cv['balanced_accuracy']:.3f}")
        loco = leave_one_corpus_out(X, y, sources)
        for c, m in loco.items():
            print(f"  LOCO {c:8s} {m['accuracy']:.3f}/{m['balanced_accuracy']:.3f}")
        macro = {
            "accuracy": float(np.mean([m["accuracy"] for m in loco.values()])),
            "balanced_accuracy": float(
                np.mean([m["balanced_accuracy"] for m in loco.values()])
            ),
        }
        print(f"  LOCO macro {macro['accuracy']:.3f}/{macro['balanced_accuracy']:.3f}")

        final = make_pipeline(y)
        final.fit(X, y)
        out_dir = os.path.expanduser(f"~/.config/cry-agent/{args.prefix}_{name}")
        os.makedirs(out_dir, exist_ok=True)
        joblib.dump(final, os.path.join(out_dir, "cry_classifier.joblib"))
        joblib.dump(le, os.path.join(out_dir, "label_encoder.joblib"))
        with open(os.path.join(out_dir, "model_config.json"), "w") as fh:
            json.dump({
                "model_type": "svm_rbf",
                "training": "donate+dbl+dynamic",
                "n_features": int(X.shape[1]),
                "classes": list(le.classes_),
                "cv_accuracy": round(cv["accuracy"], 4),
                "cv_balanced_accuracy": round(cv["balanced_accuracy"], 4),
                "loco": loco,
                "loco_macro": macro,
                "sample_rate": 16000,
                "feature_loudness": "peak",
                "session_norm": name == "session",
                "session_window": 0,
                "session_min_history": 5,
                "trained_with_session_norm": name == "session",
            }, fh, indent=2)
        report[name] = {"cv": cv, "loco": loco, "loco_macro": macro, "dir": out_dir}
        print(f"  saved {out_dir}")

    os.makedirs(REPORT_DIR, exist_ok=True)
    out = os.path.join(REPORT_DIR, "session_model_ab.json")
    with open(out, "w") as fh:
        json.dump({**report, "elapsed_sec": round(time.time() - t0, 1)}, fh, indent=2)
    print(f"\nwrote {out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
