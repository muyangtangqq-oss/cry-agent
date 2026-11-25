"""Leave-one-corpus-out A/B with augmentation, baseline vs session centering.

Uses the cached base features from train_session_model.py, rebuilds the
augmented copies once, then trains one model per held-out corpus.
"""
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder

from train_augmented import build_variants, expand_train, load_raw, make_pipeline

CACHE = os.path.expanduser("~/.cache/cry-agent/train8_peak.npz")
REPORT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")


def main():
    t0 = time.time()
    data = np.load(CACHE, allow_pickle=True)
    X, labels, sources, files = (
        data["X"], data["y"].astype(str), data["sources"].astype(str),
        data["files"].astype(str),
    )
    raw, raw_labels, _, _ = load_raw()
    assert len(raw) == len(X), (len(raw), len(X))

    le = LabelEncoder().fit(labels)
    y = le.transform(labels)
    corpora = sorted(set(sources))

    print("building augmented variants...", flush=True)
    variants, generated = build_variants(
        raw, labels, 300, 40, 8, loudness="peak", files=files
    )
    print(f"  variants={sum(len(v) for v in variants.values())} {dict(generated)}",
          flush=True)

    base = {"baseline": X.copy(), "session": X.copy()}
    for c in corpora:
        idx = sources == c
        base["session"][idx] -= base["session"][idx].mean(axis=0)

    out = {"classes": list(le.classes_), "generated": dict(generated)}
    for name in ("baseline", "session"):
        Xb = base[name]
        var = {}
        for owner, feats in variants.items():
            if name == "session":
                mean = base["session"][sources == sources[owner]].mean(axis=0)
                var[owner] = [f - mean for f in feats]
            else:
                var[owner] = feats

        rows = {}
        for c in corpora:
            tr = np.where(sources != c)[0]
            te = np.where(sources == c)[0]
            X_tr, y_tr = expand_train(tr, list(Xb), y, var)
            pipe = make_pipeline(y_tr)
            pipe.fit(X_tr, y_tr)
            pred = pipe.predict(Xb[te])
            rows[c] = {
                "n": int(len(te)),
                "accuracy": float(accuracy_score(y[te], pred)),
                "balanced": float(balanced_accuracy_score(y[te], pred)),
            }
            print(f"{name:9s} {c:8s} {rows[c]['accuracy']:.3f}/{rows[c]['balanced']:.3f}",
                  flush=True)
        macro = {
            "accuracy": float(np.mean([r["accuracy"] for r in rows.values()])),
            "balanced": float(np.mean([r["balanced"] for r in rows.values()])),
        }
        print(f"{name:9s} MACRO {macro['accuracy']:.3f}/{macro['balanced']:.3f}",
              flush=True)
        out[name] = {"per_corpus": rows, "macro": macro}

    path = os.path.join(REPORT_DIR, "loco_aug_session_ab.json")
    out["elapsed_sec"] = round(time.time() - t0, 1)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {path} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
