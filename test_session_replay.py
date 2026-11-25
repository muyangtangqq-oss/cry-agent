"""Replay held-out corpora as continuous sessions.

This mirrors the production streaming path instead of whole-corpus centering:
recordings from one family/device arrive in random order, and each segment is
centered by the segments seen before it (warmup = 5).

Variants:
  baseline      model trained on raw features, evaluated raw
  session       model trained on corpus-centered features, causal replay
  session_file  session model with the buffer reset per file (single-file API)

Also runs recording-level family calibration on 30% of the held-out corpus.
"""
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder

from adapt import FamilyCalibrator
from test_adaptation import split_recordings
from train_augmented import build_variants, expand_train, load_raw, make_pipeline

CACHE = os.path.expanduser("~/.cache/cry-agent/train8_peak.npz")
REPORT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "reports", "session_replay.json"
)
WARMUP = 5
SEEDS = 3


def metrics(y_true, proba):
    pred = np.argmax(proba, axis=1)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
    }


def file_order(files, pool_idx, seed):
    rng = np.random.default_rng(seed)
    by_file = {}
    for idx in pool_idx:
        by_file.setdefault(str(files[idx]), []).append(int(idx))
    names = sorted(by_file)
    rng.shuffle(names)
    order = []
    for name in names:
        segs = by_file[name]
        rng.shuffle(segs)
        order.extend(segs)
    return order


def causal_center(X, order, warmup=WARMUP, window=0):
    out = X.copy()
    history = []
    scored = []
    for idx in order:
        if len(history) >= warmup:
            window_slice = history if window <= 0 else history[-window:]
            out[idx] = X[idx] - np.mean(window_slice, axis=0)
            scored.append(idx)
        history.append(X[idx])
    return out, np.asarray(scored, dtype=int)


def per_file_center(X, files, pool_idx):
    out = X.copy()
    by_file = {}
    for idx in pool_idx:
        by_file.setdefault(str(files[idx]), []).append(int(idx))
    for segs in by_file.values():
        block = X[segs]
        out[segs] = block - block.mean(axis=0, keepdims=True)
    return out


def file_level(y_true, proba, files, idx):
    by_file = {}
    for row, i in enumerate(idx):
        by_file.setdefault(str(files[i]), []).append(row)
    yt, yp = [], []
    for rows in by_file.values():
        yt.append(int(y_true[rows[0]]))
        yp.append(int(np.argmax(proba[rows].mean(axis=0))))
    row = metrics(np.asarray(yt), np.eye(proba.shape[1])[np.asarray(yp)])
    return {
        "file_n": row["n"],
        "file_accuracy": row["accuracy"],
        "file_balanced_accuracy": row["balanced_accuracy"],
    }


def fit_model(X, y, variants, train_idx):
    X_tr, y_tr = expand_train(train_idx, list(X), y, variants)
    pipe = make_pipeline(y_tr)
    pipe.fit(X_tr, y_tr)
    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["clf"]
    return pipe, scaler, clf


def family_eval(model, scaler, X_train, X_pool, y, files, pool_idx, seeds):
    source_mean = X_train.mean(axis=0)
    source_cov = np.cov(X_train, rowvar=False)
    rows = []
    for seed in range(seeds):
        cal_idx, test_idx = split_recordings(files, y, pool_idx, 0.3, seed)
        if len(cal_idx) == 0 or len(test_idx) == 0:
            continue
        try:
            cal = FamilyCalibrator.fit(
                model, scaler, list(range(len(np.unique(y)))),
                X_pool[cal_idx], y[cal_idx], files=files[cal_idx],
                X_unlabeled=X_pool[pool_idx],
                source_mean=source_mean, source_cov=source_cov,
            )
            proba = cal.predict_proba(X_pool[test_idx])
            rows.append({
                "seed": seed,
                "method": cal.method,
                "shots": int(cal.shots),
                **metrics(y[test_idx], proba),
            })
        except Exception as exc:
            rows.append({"seed": seed, "error": repr(exc)})
    ok = [r for r in rows if "accuracy" in r]
    out = {"seeds": rows}
    if ok:
        out.update({
            "accuracy": float(np.mean([r["accuracy"] for r in ok])),
            "balanced_accuracy": float(
                np.mean([r["balanced_accuracy"] for r in ok])
            ),
            "median_accuracy": float(np.median([r["accuracy"] for r in ok])),
        })
    return out


def main():
    t0 = time.time()
    data = np.load(CACHE, allow_pickle=True)
    X, labels, sources, files = (
        data["X"].astype(np.float32), data["y"].astype(str),
        data["sources"].astype(str), data["files"].astype(str),
    )
    raw, raw_labels, _, _ = load_raw()
    assert len(raw) == len(X)

    le = LabelEncoder().fit(labels)
    y = le.transform(labels)
    corpora = sorted(set(sources))
    classes = list(le.classes_)

    print(f"segments={len(X)} corpora={corpora} classes={len(classes)}",
          flush=True)
    print("building augmented variants...", flush=True)
    variants, generated = build_variants(
        raw, labels, 300, 40, 8, loudness="peak", files=files
    )
    print(f"  variants={sum(len(v) for v in variants.values())} "
          f"{dict(generated)}", flush=True)

    results = {"classes": classes, "warmup": WARMUP, "seeds": SEEDS}
    for name in ("baseline", "session"):
        Xb = X.copy()
        if name == "session":
            for c in corpora:
                idx = sources == c
                Xb[idx] -= Xb[idx].mean(axis=0)

        var = {}
        for owner, feats in variants.items():
            if name == "session":
                mean = Xb[sources == sources[owner]].mean(axis=0)
                var[owner] = [f - mean for f in feats]
            else:
                var[owner] = feats

        rows = {}
        for held_out in corpora:
            tr = np.where(sources != held_out)[0]
            pool = np.where(sources == held_out)[0]
            print(f"\n[{name}] held out {held_out} train={len(tr)} pool={len(pool)}",
                  flush=True)
            pipe, scaler, _ = fit_model(Xb, y, var, tr)

            seed_rows = []
            single = None
            for seed in range(SEEDS):
                order = file_order(files, pool, seed)
                if name == "session":
                    Xp, scored = causal_center(Xb, order)
                    X_single = per_file_center(Xb, files, pool)
                else:
                    Xp, scored = Xb, pool
                    X_single = Xb

                proba = pipe.predict_proba(Xp[scored])
                row = metrics(y[scored], proba)
                row.update(file_level(y, proba, files, scored))
                row["seed"] = seed
                seed_rows.append(row)

                if seed == 0:
                    single_proba = pipe.predict_proba(X_single[pool])
                    single = metrics(y[pool], single_proba)
                    single["per_file"] = file_level(
                        y, single_proba, files, pool
                    )

            rows[held_out] = {
                "n": int(np.mean([r["n"] for r in seed_rows])),
                "accuracy": float(np.mean([r["accuracy"] for r in seed_rows])),
                "balanced_accuracy": float(
                    np.mean([r["balanced_accuracy"] for r in seed_rows])
                ),
                "file_accuracy": float(
                    np.mean([r["file_accuracy"] for r in seed_rows])
                ),
                "single_file": single,
                "family": family_eval(
                    pipe, scaler, Xb[tr], Xp if name == "session" else Xb,
                    y, files, scored if name == "session" else pool, SEEDS,
                ),
                "seeds_detail": seed_rows,
            }
            r = rows[held_out]
            fam = r["family"].get("accuracy", float("nan"))
            print(f"  replay acc={r['accuracy']:.3f} "
                  f"bacc={r['balanced_accuracy']:.3f} "
                  f"single={single['accuracy']:.3f} "
                  f"family={fam:.3f}", flush=True)

        results[name] = rows
        results[name + "_macro"] = {
            "accuracy": float(np.mean([r["accuracy"] for r in rows.values()])),
            "balanced_accuracy": float(
                np.mean([r["balanced_accuracy"] for r in rows.values()])
            ),
            "single_file_accuracy": float(
                np.mean([r["single_file"]["accuracy"] for r in rows.values()])
            ),
            "family_accuracy": float(np.mean(
                [r["family"].get("accuracy", np.nan) for r in rows.values()]
            )),
        }
        print(f"\n{name} MACRO {results[name + '_macro']}", flush=True)

    results["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {REPORT} in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
