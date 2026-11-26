"""Write a device-level cry-gate threshold from grouped OOF predictions."""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

OOF = os.path.expanduser("~/.cache/cry-agent/cry_gate_oof.npz")
OUT = os.path.expanduser(
    "~/.config/cry-agent/cry_gate_calibration.json"
)


def metrics(y, p, threshold):
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    fn = int((~pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    tn = int((~pred & (y == 0)).sum())
    return {
        "threshold": round(float(threshold), 4),
        "tpr": tp / max(tp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "n_pos": tp + fn,
        "n_neg": fp + tn,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--min-tpr", type=float, default=0.90)
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()

    data = np.load(OOF, allow_pickle=True)
    y, p, real, groups = (
        data["y"], data["p"], data["real"], data["groups"]
    )
    by_group = defaultdict(list)
    labels = {}
    for label, prob, group, is_real in zip(y, p, groups, real):
        if not is_real:
            continue
        by_group[group].append(float(prob))
        labels[group] = int(label)
    keys = sorted(by_group)
    y_clip = np.asarray([labels[k] for k in keys])
    p_clip = np.asarray([np.mean(by_group[k]) for k in keys])

    candidates = []
    for t in np.linspace(0.005, 0.995, 199):
        m = metrics(y_clip, p_clip, t)
        if m["tpr"] >= args.min_tpr:
            candidates.append(m)
    if candidates:
        chosen = min(candidates, key=lambda m: (m["fpr"], -m["tpr"]))
    else:
        chosen = max(
            (metrics(y_clip, p_clip, t)
             for t in np.linspace(0.005, 0.995, 199)),
            key=lambda m: m["tpr"] - 2 * m["fpr"],
        )

    device = args.device
    if not device:
        try:
            import sounddevice as sd

            device = sd.query_devices(kind="input")["name"]
        except Exception:
            device = "default"
    payload = {
        "device": device,
        "default": chosen,
        "devices": {device: chosen},
        "source": "grouped OOF over gate_mic recordings",
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
