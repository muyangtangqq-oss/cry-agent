"""Train a cry-vs-environment binary gate.

Positives: 2 s segments from the three cry corpora (cached 8-class features).
Negatives: ESC-50 environmental clips, excluding its `crying_baby` category.

The gate is deliberately tuned for high cry recall; it is meant to reject
silence/noise/TV before the 8-class cause classifier sees the audio.
"""
import argparse
import io
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")

import joblib
import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from external_challenges import (
    challenge_source_files,
    environment_regression_background_files,
    environment_regression_background_names,
    is_reserved_training_source,
    validate_challenge_paths,
)
from train_combined_v2 import extract_features, segs

POS_CACHE = os.path.expanduser("~/.cache/cry-agent/train8_peak.npz")
NEG_CACHE = os.path.expanduser("~/.cache/cry-agent/cry_gate_neg.npz")
ESC_PARQUET = os.path.expanduser("~/cry-data/esc50/esc50-0.parquet")
MODEL_DIR = os.path.expanduser(os.environ.get(
    "CRY_AGENT_MODEL_DIR",
    "~/.config/cry-agent/models",
))
MIC_DIR = os.path.expanduser("~/.cache/cry-agent/gate_mic")


def _feature_one(args):
    y, sr = args
    return extract_features(y, sr, loudness="peak")


def build_negatives(path, jobs):
    def keep_backgrounds(X, category, fold, clip):
        category = np.asarray(category)
        fold = np.asarray(fold, dtype=int)
        clip = np.asarray(clip)
        excluded = environment_regression_background_names()
        keep = np.asarray([
            os.path.basename(str(value)) not in excluded for value in clip
        ])
        return X[keep], category[keep], fold[keep], clip[keep]

    if os.path.exists(NEG_CACHE):
        data = np.load(NEG_CACHE, allow_pickle=True)
        print(f"loaded negatives {NEG_CACHE} {data['X'].shape}", flush=True)
        return keep_backgrounds(
            data["X"],
            data["category"].astype(str),
            data["fold"].astype(int),
            data["clip"].astype(str),
        )

    table = pq.read_table(path, columns=["filename", "fold", "category", "audio"])
    rows = table.to_pylist()
    chunks, categories, folds, clips = [], [], [], []
    for row in rows:
        if row["category"] == "crying_baby":
            continue
        try:
            y, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
        except Exception:
            continue
        if y.ndim > 1:
            y = y.mean(axis=1)
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
        parts = segs(y, 16000)
        picked = parts[1:3] if len(parts) >= 4 else parts[:2]
        for seg in picked:
            chunks.append(seg.astype(np.float32))
            categories.append(row["category"])
            folds.append(row["fold"])
            clips.append(row["filename"])
    print(f"ESC negatives: {len(chunks)} segments, extracting...", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        feats = list(pool.map(_feature_one, [(c, 16000) for c in chunks],
                              chunksize=8))
    keep = [i for i, f in enumerate(feats) if f is not None]
    X = np.asarray([feats[i] for i in keep], dtype=np.float32)
    categories = np.asarray([categories[i] for i in keep])
    folds = np.asarray([folds[i] for i in keep])
    clips = np.asarray([clips[i] for i in keep])
    np.savez_compressed(
        NEG_CACHE, X=X, category=categories, fold=folds, clip=clips
    )
    print(f"  shape={X.shape} time={time.time() - t0:.0f}s", flush=True)
    return keep_backgrounds(X, categories, folds, clips)


def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(C=2.0, kernel="rbf", gamma="scale",
                    probability=True, class_weight="balanced",
                    random_state=42)),
    ])


def build_real_mic(mic_dir, excluded=None):
    excluded = set(excluded or ())
    meta_path = os.path.join(mic_dir, "meta.json")
    if not os.path.exists(meta_path):
        return np.empty((0, 95), dtype=np.float32), np.empty(0), np.empty(0)
    meta = json.load(open(meta_path))
    X, y, groups = [], [], []
    for row in meta:
        if is_reserved_training_source(row["file"], excluded):
            continue
        path = os.path.join(mic_dir, row["file"])
        try:
            audio, sr = librosa.load(path, sr=16000, mono=True)
        except Exception:
            continue
        for seg in segs(audio, 16000):
            feat = extract_features(seg, 16000, loudness="peak")
            if feat is None:
                continue
            X.append(feat)
            y.append(1 if row["label"] == "cry" else 0)
            groups.append("mic_" + row["file"])
    return (np.asarray(X, dtype=np.float32), np.asarray(y, dtype=int),
            np.asarray(groups, dtype=str))


def exclude_challenge_positives(X, files, sources, excluded):
    """Drop cached positive rows whose source is an external challenge."""
    excluded = set(excluded or ())
    keep = np.asarray([
        os.path.basename(os.fspath(path)) not in excluded for path in files
    ])
    return (
        X[keep],
        np.asarray(files)[keep],
        np.asarray(sources)[keep],
        keep,
    )


def choose_real_threshold(y, p, max_fpr=0.10, min_tpr=0.85):
    best = None
    fallback = None
    for t in np.linspace(0.005, 0.995, 199):
        m = metrics_at(y, p, t)
        score = m["tpr"] - 2 * m["fpr"]
        if fallback is None or score > fallback[0]:
            fallback = (score, m)
        if m["tpr"] >= min_tpr and m["fpr"] <= max_fpr:
            if best is None or m["tpr"] > best["tpr"]:
                best = m
    return best or fallback[1]


def metrics_at(y, p, threshold):
    pred = p >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "threshold": round(float(threshold), 4),
        "tpr": tp / max(tp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
    }


def choose_threshold(y, p, max_fpr=0.05):
    best = None
    for t in np.linspace(0.01, 0.99, 197):
        m = metrics_at(y, p, t)
        if m["fpr"] <= max_fpr:
            if best is None or m["tpr"] > best["tpr"]:
                best = m
    if best is None:
        best = metrics_at(y, p, 0.5)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", default=os.path.join(MODEL_DIR, "cry_gate.joblib"))
    parser.add_argument("--max-fpr", type=float, default=0.05)
    parser.add_argument("--mic-dir", default=MIC_DIR)
    parser.add_argument("--mic-weight", type=float, default=8.0)
    parser.add_argument("--threshold", type=float, default=None,
                        help="override the auto-selected operating point")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    excluded = challenge_source_files()
    pos = np.load(POS_CACHE, allow_pickle=True)
    Xp, files, sources = pos["X"].astype(np.float32), pos["files"].astype(str), pos["sources"].astype(str)
    validate_challenge_paths(files)
    Xp, files, sources, _ = exclude_challenge_positives(
        Xp, files, sources, excluded
    )
    Xn, neg_cat, neg_fold, neg_clip = build_negatives(
        ESC_PARQUET, args.jobs
    )
    Xm, ym, gm = build_real_mic(args.mic_dir, excluded=excluded)

    rng = np.random.default_rng(42)
    n_pos = min(len(Xp), int(len(Xn) * 1.5))
    pos_idx = rng.choice(len(Xp), size=n_pos, replace=False)
    X = np.vstack([Xp[pos_idx], Xn, Xm])
    y = np.r_[np.ones(n_pos, dtype=int), np.zeros(len(Xn), dtype=int), ym]
    groups = np.r_[files[pos_idx], np.char.add("neg_", neg_clip)]
    groups = np.r_[groups, gm]
    weights = np.r_[np.ones(n_pos + len(Xn)), np.full(len(Xm), args.mic_weight)]
    real_mask = np.r_[np.zeros(n_pos + len(Xn), dtype=bool),
                      np.ones(len(Xm), dtype=bool)]

    print(f"positives={n_pos} negatives={len(Xn)} mic={len(Xm)} "
          f"features={X.shape[1]}", flush=True)

    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        pipe = make_model().fit(
            X[tr], y[tr], clf__sample_weight=weights[tr]
        )
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y, oof)
    np.savez_compressed(
        os.path.expanduser("~/.cache/cry-agent/cry_gate_oof.npz"),
        y=y, p=oof, real=real_mask, groups=groups,
    )
    chosen = choose_threshold(y, oof, args.max_fpr)
    if args.threshold is not None:
        chosen = metrics_at(y, oof, args.threshold)
    print(f"grouped CV AUC={auc:.4f} {chosen}", flush=True)
    if real_mask.any():
        real_chosen = choose_real_threshold(
            y[real_mask], oof[real_mask]
        )
        if args.threshold is not None:
            real_chosen = metrics_at(
                y[real_mask], oof[real_mask], args.threshold
            )
        print(f"real-mic OOF {real_chosen}", flush=True)
    else:
        real_chosen = None

    # Cross-corpus: train on donate+dbl and the first ESC folds, test dynamic
    # plus the last available ESC fold.
    test_fold = int(np.max(neg_fold))
    train_mask = np.zeros(len(y), dtype=bool)
    test_mask = np.zeros(len(y), dtype=bool)
    train_mask[:n_pos] = sources[pos_idx] != "dynamic"
    train_mask[n_pos:n_pos + len(Xn)] = neg_fold != test_fold
    test_mask[:n_pos] = sources[pos_idx] == "dynamic"
    test_mask[n_pos:n_pos + len(Xn)] = neg_fold == test_fold
    cross_pipe = make_model().fit(
        X[train_mask], y[train_mask],
        clf__sample_weight=weights[train_mask],
    )
    cross_p = cross_pipe.predict_proba(X[test_mask])[:, 1]
    cross_auc = roc_auc_score(y[test_mask], cross_p)
    cross = choose_threshold(y[test_mask], cross_p, args.max_fpr)
    if args.threshold is not None:
        cross = metrics_at(y[test_mask], cross_p, args.threshold)
    print(f"cross-corpus AUC={cross_auc:.4f} {cross}", flush=True)

    # Final model on all data, threshold from grouped CV.
    model = make_model().fit(X, y, clf__sample_weight=weights)
    final_threshold = (
        real_chosen["threshold"] if real_chosen else chosen["threshold"]
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(model, args.out)
    meta = {
        "model": args.out,
        "features": int(X.shape[1]),
        "positives": int(n_pos),
        "negatives": int(len(Xn)),
        "cv_auc": float(auc),
        "threshold": float(args.threshold or final_threshold),
        "cv": chosen,
        "cross_corpus_auc": float(cross_auc),
        "cross_corpus": cross,
        "max_fpr": args.max_fpr,
        "negatives_source": (
            "ESC-50 excluding crying_baby and the exact environment "
            "regression backgrounds"
        ),
        "excluded_challenge_source_files": sorted(excluded),
        "excluded_environment_background_files": sorted(
            environment_regression_background_files()
        ),
        "mic_recordings": int(len({g for g in gm})),
        "mic_samples": int(len(Xm)),
        "mic_weight": args.mic_weight,
        "real_mic": real_chosen,
    }
    with open(os.path.join(os.path.dirname(args.out), "cry_gate.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
