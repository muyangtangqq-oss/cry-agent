"""Collect real-microphone positives/negatives for the cry gate.

Plays known clips through the speakers (or TTS) and records them with the
selected microphone. The resulting wavs are used for device-level calibration
and as hard negatives in gate retraining.
"""
import argparse
import glob
import io
import json
import os
import subprocess
import time

import librosa
import numpy as np
import pyarrow.parquet as pq
import sounddevice as sd
import soundfile as sf

OUT = os.path.expanduser("~/.cache/cry-agent/gate_mic")
ESC = os.path.expanduser("~/cry-data/esc50/esc50-0.parquet")
DONATE = os.path.expanduser("~/cry-data/donate")
DBL = os.path.expanduser(
    "~/cry-data/full/data/infantcry-dbl-v2/dunstan  337"
)
DS = os.path.expanduser("~/cry-data/full/data/dynamic-superb")
ESC_CATEGORIES = [
    "vacuum_cleaner", "rain", "laughing", "coughing", "sneezing",
    "breathing", "footsteps", "keyboard_typing", "clock_tick",
    "washing_machine", "door_wood_creaks", "car_horn", "clapping",
    "insects", "snoring",
]
TTS = [
    "宝宝今天很乖，我们准备睡觉了",
    "电视声音有点大，我把音量调小一点",
    "该换尿布了，先喝点奶吧",
]


def dump_esc():
    os.makedirs(os.path.join(OUT, "esc"), exist_ok=True)
    table = pq.read_table(ESC, columns=["category", "audio"]).to_pylist()
    found = {}
    for row in table:
        c = row["category"]
        if c not in ESC_CATEGORIES or c in found:
            continue
        y, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
        if y.ndim > 1:
            y = y.mean(axis=1)
        path = os.path.join(OUT, "esc", f"{c}.wav")
        sf.write(path, y.astype(np.float32), sr)
        found[c] = path
    return found


def longest(folder, n=2):
    files = sorted(glob.glob(os.path.join(folder, "*.wav")),
                   key=os.path.getsize, reverse=True)
    return files[:n]


def pos_clips():
    clips = []
    for folder in ("hungry", "belly_pain", "discomfort", "burping", "tired"):
        for path in longest(os.path.join(DONATE, folder), 1):
            clips.append(("cry", path))
    for base in (DBL, DS):
        for folder in sorted(glob.glob(os.path.join(base, "*"))):
            if not os.path.isdir(folder):
                continue
            for path in longest(folder, 1):
                clips.append(("cry", path))
            if len(clips) >= 12:
                break
    return clips[:14]


def record(play_cmd, duration, sr):
    rec = sd.rec(int(sr * duration), samplerate=sr, channels=2,
                 device=DEVICE, dtype="float32")
    time.sleep(0.15)
    proc = subprocess.Popen(play_cmd) if play_cmd else None
    sd.wait()
    if proc is not None:
        proc.wait()
    time.sleep(0.4)
    return rec.mean(axis=1)


def main():
    global DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--sr", type=int, default=48000)
    parser.add_argument("--volume", type=float, default=0.9)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    DEVICE = args.device

    os.makedirs(OUT, exist_ok=True)
    esc = dump_esc()
    jobs = []
    for label, path in pos_clips():
        jobs.append((label, os.path.splitext(os.path.basename(path))[0],
                     ["afplay", "-v", str(args.volume), path]))
    for c in ESC_CATEGORIES:
        if c in esc:
            jobs.append(("noise", c,
                         ["afplay", "-v", str(args.volume), esc[c]]))
    for i, text in enumerate(TTS):
        jobs.append(("speech", f"tts_{i}", ["say", text]))
    jobs += [("ambient", f"ambient_{i}", None) for i in range(3)]

    meta_path = os.path.join(OUT, "meta.json")
    meta = []
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
    done = {m["file"] for m in meta}

    for label, name, cmd in jobs:
        fname = f"{label}_{name}.wav"
        if args.skip_existing and fname in done:
            continue
        print(f"recording {fname} ...", flush=True)
        y = record(cmd, args.duration, args.sr)
        sf.write(os.path.join(OUT, fname), y, args.sr)
        meta.append({
            "file": fname,
            "label": label,
            "peak": round(float(np.abs(y).max()), 4),
            "rms": round(float(np.sqrt(np.mean(y ** 2))), 5),
        })
        json.dump(meta, open(meta_path, "w"), indent=2)

    print(f"done: {len(meta)} recordings in {OUT}")


if __name__ == "__main__":
    main()
