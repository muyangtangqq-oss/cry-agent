"""Play known clips through the speakers and classify the mic recording.

This is an end-to-end acoustic check: speaker + room + microphone, not the
clean corpus files. Baseline and session models receive the same recordings;
the session model keeps its causal buffer across clips, like a live session.
"""
import argparse
import glob
import os
import random
import subprocess
import time

import numpy as np
import sounddevice as sd

from audio_inference import CryAudioClassifier

MODEL_DIR = os.path.expanduser("~/.config/cry-agent/models")
SESSION_DIR = os.path.expanduser(
    "~/.config/cry-agent/models_aug_session"
)
DONATE = os.path.expanduser("~/cry-data/donate")
LABELS = {
    "belly_pain": "pain",
    "burping": "burp",
    "discomfort": "discomfort",
    "hungry": "hungry",
    "tired": "sleepy",
}


def pick_clips(per_class, duration):
    clips = []
    for folder, label in LABELS.items():
        files = glob.glob(os.path.join(DONATE, folder, "*.wav"))
        files.sort(key=os.path.getsize, reverse=True)
        for path in files[:per_class]:
            clips.append((label, path))
    return clips


def record_clip(path, device, sr, duration, volume):
    frames = int(sr * duration)
    rec = sd.rec(frames, samplerate=sr, channels=2, device=device,
                 dtype="float32")
    time.sleep(0.15)
    proc = subprocess.Popen(
        ["afplay", "-v", str(volume), path],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    sd.wait()
    proc.wait()
    time.sleep(0.4)
    return rec.mean(axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--sr", type=int, default=48000)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--volume", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--allow-playback",
        action="store_true",
        help="actually play clips through the speakers",
    )
    args = parser.parse_args()

    if not args.allow_playback:
        print(
            "SKIP: live speaker/microphone check requires "
            "--allow-playback"
        )
        return

    clips = pick_clips(args.per_class, args.duration)
    random.Random(args.seed).shuffle(clips)
    print(f"recording {len(clips)} clips via device {args.device}", flush=True)

    recordings = []
    for i, (label, path) in enumerate(clips, 1):
        print(f"  [{i}/{len(clips)}] {label:11s} {os.path.basename(path)[:28]}",
              end="", flush=True)
        y = record_clip(path, args.device, args.sr, args.duration, args.volume)
        recordings.append((label, path, y))
        print(f"  peak={np.abs(y).max():.3f}", flush=True)

    base = CryAudioClassifier(
        model_path=os.path.join(MODEL_DIR, "cry_classifier.joblib"),
        ood_enabled=False,
    )
    sess = CryAudioClassifier(
        model_path=os.path.join(SESSION_DIR, "cry_classifier.joblib"),
        ood_enabled=False,
    )

    rows = []
    for label, path, y in recordings:
        rb = base.classify_array(y, args.sr)
        rs = sess.classify_array(y, args.sr)
        rows.append((label, rb["cause"], rs["cause"],
                     rb["confidence"], rs["confidence"]))
        print(f"{label:11s} baseline={rb['cause']:11s} "
              f"{rb['confidence']:.2f}  session={rs['cause']:11s} "
              f"{rs['confidence']:.2f}", flush=True)

    for name, idx in (("baseline", 1), ("session", 2)):
        acc = np.mean([row[idx] == row[0] for row in rows])
        print(f"{name}: {acc:.3f} ({sum(row[idx] == row[0] for row in rows)}"
              f"/{len(rows)})")


if __name__ == "__main__":
    main()
