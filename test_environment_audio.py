"""Generate and evaluate deterministic household-environment audio tests.

The environment beds are synthetic, while cry overlays use real clips from the
local Donate-a-Cry corpus. This script only writes files and runs inference; it
never opens an audio device for playback.
"""
import argparse
import glob
import hashlib
import json
import os
import time

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from audio_inference import CryAudioClassifier
from baby_profile import BabyProfile
from config import load_config
from external_challenges import (
    validate_background_sources,
    validate_challenge_sources,
)
from pipeline import CryAgentPipeline

SR = 16000
DURATION = 6.0
DEFAULT_OUTPUT = os.path.join("test_audio", "environment")
DEFAULT_REPORT = os.path.join("reports", "environment_audio.json")
CRY_ROOT = os.path.expanduser("~/cry-data/donate")
REAL_ENV_ROOT = os.path.expanduser("~/.cache/cry-agent/gate_mic/esc")
REAL_ENV_DURATION = 5.0

CLASS_DIRS = {
    "hungry": "hungry",
    "sleepy": "tired",
    "pain": "belly_pain",
    "burp": "burping",
    "discomfort": "discomfort",
}

ENVIRONMENT_SCENARIOS = (
    "quiet_nursery",
    "air_conditioner",
    "ceiling_fan",
    "white_noise_machine",
    "tv_murmur",
    "door_close",
    "plastic_wrapper",
    "wooden_footsteps",
)

MIX_SCENARIOS = (
    ("hungry", "quiet_nursery", 20.0),
    ("sleepy", "air_conditioner", 15.0),
    ("pain", "ceiling_fan", 10.0),
    ("burp", "plastic_wrapper", 10.0),
    ("discomfort", "tv_murmur", 8.0),
    ("hungry", "air_conditioner", 5.0),
)

REAL_ENVIRONMENT_SCENARIOS = (
    "vacuum_cleaner.wav",
    "washing_machine.wav",
    "rain.wav",
    "clock_tick.wav",
    "keyboard_typing.wav",
    "door_wood_creaks.wav",
    "footsteps.wav",
    "laughing.wav",
)

REAL_MIX_SCENARIOS = (
    ("hungry", "vacuum_cleaner.wav", 10.0),
    ("sleepy", "rain.wav", 8.0),
    ("pain", "washing_machine.wav", 10.0),
    ("burp", "footsteps.wav", 8.0),
    ("discomfort", "laughing.wav", 8.0),
    ("hungry", "door_wood_creaks.wav", 8.0),
)


def _rms(y):
    return float(np.sqrt(np.mean(np.asarray(y, dtype=np.float64) ** 2) + 1e-12))


def _normalize_rms(y, target=0.08):
    y = np.asarray(y, dtype=np.float64)
    return y * (float(target) / _rms(y))


def _fit_or_tile(y, n):
    y = np.asarray(y, dtype=np.float64)
    if len(y) >= n:
        start = max(0, (len(y) - n) // 2)
        return y[start:start + n]
    repeats = int(np.ceil(n / max(len(y), 1)))
    return np.tile(y, repeats)[:n]


def _colored_noise(rng, n, exponent):
    white = rng.normal(size=n)
    spectrum = np.fft.rfft(white)
    frequencies = np.fft.rfftfreq(n, 1.0 / SR)
    shape = 1.0 / np.maximum(frequencies, 1.0) ** (exponent / 2.0)
    shape[0] = 0.0
    return np.fft.irfft(spectrum * shape, n=n)


def _bandpass(y, low, high, order=3):
    nyquist = SR / 2.0
    low = max(20.0, min(float(low), nyquist * 0.95))
    high = max(low + 20.0, min(float(high), nyquist * 0.98))
    sos = butter(order, [low, high], btype="bandpass", fs=SR, output="sos")
    return sosfilt(sos, y)


def _lowpass(y, cutoff, order=3):
    sos = butter(order, min(cutoff, SR * 0.45), btype="lowpass",
                 fs=SR, output="sos")
    return sosfilt(sos, y)


def _smooth_envelope(rng, n, points=32, low=0.15, high=1.0):
    anchors = rng.uniform(low, high, points)
    envelope = np.interp(
        np.arange(n), np.linspace(0, n - 1, points), anchors
    )
    return _lowpass(envelope, 5.0, order=2)


def _impulse(n, at, frequency, length, amplitude=1.0, decay=18.0):
    out = np.zeros(n)
    start = int(at * SR)
    if start >= n:
        return out
    size = min(int(length * SR), n - start)
    t = np.arange(size) / SR
    pulse = np.sin(2 * np.pi * frequency * t) * np.exp(-decay * t)
    out[start:start + size] = amplitude * pulse
    return out


def _room_tone(rng, n, level=0.004):
    pink = _colored_noise(rng, n, exponent=1.1)
    brown = _colored_noise(rng, n, exponent=2.0)
    t = np.arange(n) / SR
    hum = 0.20 * np.sin(2 * np.pi * 60.0 * t)
    hum += 0.08 * np.sin(2 * np.pi * 120.0 * t)
    bed = _normalize_rms(pink, 1.0) + 0.35 * _normalize_rms(brown, 1.0)
    bed += 0.08 * hum
    return _normalize_rms(bed, level)


def synthesize_environment(kind, seed):
    rng = np.random.default_rng(seed)
    n = int(SR * DURATION)
    t = np.arange(n) / SR
    room = _room_tone(rng, n)

    if kind == "quiet_nursery":
        event = room
        event += _impulse(n, 2.4, 1400.0, 0.035, 0.025, decay=40.0)
        event += _impulse(n, 4.7, 1800.0, 0.028, 0.018, decay=48.0)
    elif kind == "air_conditioner":
        air = _normalize_rms(_colored_noise(rng, n, 1.2), 0.055)
        air = _lowpass(air + room * 2.0, 1800.0)
        modulation = 0.85 + 0.12 * np.sin(2 * np.pi * 0.23 * t)
        compressor = (
            0.04 * np.sin(2 * np.pi * 60.0 * t)
            + 0.018 * np.sin(2 * np.pi * 120.0 * t)
        )
        event = air * modulation + compressor + room
    elif kind == "ceiling_fan":
        fan = _bandpass(_colored_noise(rng, n, 0.9), 80.0, 1200.0)
        fan = _normalize_rms(fan, 0.045)
        chop = 0.72 + 0.20 * np.sin(2 * np.pi * 7.5 * t)
        motor = 0.012 * np.sin(2 * np.pi * 92.0 * t)
        event = fan * chop + motor + room
    elif kind == "white_noise_machine":
        white = _bandpass(rng.normal(size=n), 180.0, 6000.0)
        pink = _bandpass(_colored_noise(rng, n, 1.0), 100.0, 5000.0)
        event = _normalize_rms(white + 0.8 * pink, 0.075) + room
    elif kind == "tv_murmur":
        speech_band = _bandpass(_colored_noise(rng, n, 0.7), 220.0, 2600.0)
        speech_band = _normalize_rms(speech_band, 0.045)
        syllables = _smooth_envelope(rng, n, points=45, low=0.08, high=1.0)
        syllables *= 0.55 + 0.45 * np.sin(2 * np.pi * 3.3 * t) ** 2
        event = speech_band * syllables + room
    elif kind == "door_close":
        creak_t = np.linspace(0, 0.9, int(0.9 * SR))
        creak_freq = np.linspace(140.0, 320.0, len(creak_t))
        creak = 0.035 * np.sin(
            2 * np.pi * np.cumsum(creak_freq) / SR
        ) * np.exp(-1.2 * creak_t)
        event = room.copy()
        start = int(0.9 * SR)
        event[start:start + len(creak)] += creak
        event += _impulse(n, 1.9, 74.0, 0.42, 0.45, decay=11.0)
        event += _impulse(n, 1.92, 920.0, 0.08, 0.10, decay=34.0)
    elif kind == "plastic_wrapper":
        event = room.copy()
        crackle = rng.normal(size=n) * (rng.random(n) < 0.0018)
        crackle = _bandpass(crackle, 1200.0, 7000.0)
        envelope = _smooth_envelope(rng, n, 40, 0.02, 0.55)
        event += _normalize_rms(crackle * envelope, 0.055)
    elif kind == "wooden_footsteps":
        event = room.copy()
        for step_at in (1.1, 1.55, 2.45, 2.88, 4.2, 4.62):
            event += _impulse(n, step_at, 88.0, 0.20, 0.24, decay=20.0)
            event += _impulse(n, step_at + 0.012, 420.0, 0.06, 0.045,
                              decay=38.0)
    else:
        raise ValueError(f"Unknown environment scenario: {kind}")

    return _normalize_rms(event, 0.12)


def _select_real_cry(cause, duration=DURATION):
    directory = os.path.join(CRY_ROOT, CLASS_DIRS[cause])
    paths = sorted(glob.glob(os.path.join(directory, "*.wav")))
    if not paths:
        raise FileNotFoundError(f"No real cry clips found for {cause}: {directory}")

    candidates = []
    for path in paths[:30]:
        info = sf.info(path)
        candidates.append((min(info.duration, duration), path))
    path = max(candidates)[1]
    y, _ = librosa.load(path, sr=SR, mono=True)
    return _normalize_rms(_fit_or_tile(y, int(SR * duration)), 0.12), path


def _read_real_environment(filename, duration):
    path = os.path.join(REAL_ENV_ROOT, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Real environment clip not found: {path}")
    y, _ = librosa.load(path, sr=SR, mono=True)
    y = _normalize_rms(_fit_or_tile(y, int(SR * duration)), 0.10)
    return y, path


def _mix_at_snr(signal, background, snr_db):
    signal = _normalize_rms(signal, 0.12)
    background = _normalize_rms(background, 0.12)
    target_noise_rms = _rms(signal) / (10.0 ** (snr_db / 20.0))
    background = background * (target_noise_rms / _rms(background))
    return signal + background


def _write(path, y):
    peak = float(np.max(np.abs(y)) + 1e-9)
    if peak > 0.88:
        y = y * (0.88 / peak)
    sf.write(path, np.asarray(y, dtype=np.float32), SR, subtype="PCM_16")


def generate(output_dir):
    output_dir = os.path.abspath(os.path.expanduser(output_dir))
    os.makedirs(output_dir, exist_ok=True)
    manifest = {
        "schema": "cry-agent-synthetic-environment-tests-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sample_rate": SR,
        "duration_seconds": DURATION,
        "playback": "disabled; files were generated and analyzed without audio output",
        "method": (
            "Deterministic synthetic room/device/event beds plus a local ESC-50 "
            "field-recording subset. Cry mixtures use a real local "
            "Donate-a-Cry recording."
        ),
        "files": [],
    }

    for index, kind in enumerate(ENVIRONMENT_SCENARIOS):
        filename = f"env_{index + 1:02d}_{kind}.wav"
        path = os.path.join(output_dir, filename)
        _write(path, synthesize_environment(kind, seed=1701 + index))
        manifest["files"].append({
            "file": filename,
            "kind": "environment",
            "scenario": kind,
            "expected_cry": False,
        })

    for index, (cause, kind, snr_db) in enumerate(MIX_SCENARIOS):
        filename = f"mix_{index + 1:02d}_{cause}_{kind}_{snr_db:g}db.wav"
        path = os.path.join(output_dir, filename)
        cry, source_path = _select_real_cry(cause)
        background = synthesize_environment(kind, seed=2401 + index)
        _write(path, _mix_at_snr(cry, background, snr_db))
        with open(source_path, "rb") as source_file:
            digest = hashlib.sha256(source_file.read()).hexdigest()[:16]
        manifest["files"].append({
            "file": filename,
            "kind": "cry_mix",
            "scenario": kind,
            "expected_cry": True,
            "expected_cause": cause,
            "snr_db": snr_db,
            "source_corpus": "Donate-a-Cry",
            "source_file": os.path.basename(source_path),
            "source_sha256_16": digest,
        })

    for index, filename in enumerate(REAL_ENVIRONMENT_SCENARIOS):
        destination = f"realenv_{index + 1:02d}_{os.path.splitext(filename)[0]}.wav"
        path = os.path.join(output_dir, destination)
        y, source_path = _read_real_environment(filename, REAL_ENV_DURATION)
        _write(path, y)
        manifest["files"].append({
            "file": destination,
            "kind": "environment",
            "scenario": os.path.splitext(filename)[0],
            "expected_cry": False,
            "source_corpus": "ESC-50 local subset",
            "source_file": os.path.basename(source_path),
        })

    for index, (cause, environment_file, snr_db) in enumerate(REAL_MIX_SCENARIOS):
        filename = (
            f"realmix_{index + 1:02d}_{cause}_"
            f"{os.path.splitext(environment_file)[0]}_{snr_db:g}db.wav"
        )
        path = os.path.join(output_dir, filename)
        cry, source_path = _select_real_cry(cause, REAL_ENV_DURATION)
        background, background_path = _read_real_environment(
            environment_file, REAL_ENV_DURATION
        )
        _write(path, _mix_at_snr(cry, background, snr_db))
        with open(source_path, "rb") as source_file:
            digest = hashlib.sha256(source_file.read()).hexdigest()[:16]
        manifest["files"].append({
            "file": filename,
            "kind": "cry_mix",
            "scenario": os.path.splitext(environment_file)[0],
            "expected_cry": True,
            "expected_cause": cause,
            "snr_db": snr_db,
            "source_corpus": "Donate-a-Cry",
            "source_file": os.path.basename(source_path),
            "source_sha256_16": digest,
            "background_corpus": "ESC-50 local subset",
            "background_file": os.path.basename(background_path),
        })

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest_path, manifest


def evaluate(output_dir, report_path):
    output_dir = os.path.abspath(os.path.expanduser(output_dir))
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)

    classifier = CryAudioClassifier()
    pipeline = CryAgentPipeline(load_config())
    pipeline.audio_clf = classifier
    rows = []
    for item in manifest["files"]:
        audio_path = os.path.join(output_dir, item["file"])
        result = classifier.classify_file(audio_path)
        pipeline.reset_session()
        pipeline_result = pipeline.run(
            audio_path=audio_path,
            profile=BabyProfile(age_days=42),
            judge=False,
        )
        primary_gate_admitted = not bool(result.get("cry_gate"))
        secondary_gate_rejected = bool(result.get("non_cry_gate", False))
        accepted_as_cry = primary_gate_admitted and not secondary_gate_rejected
        row = {
            **item,
            "predicted_cause": result.get("cause"),
            "confidence": result.get("confidence"),
            "cry_probability": result.get("cry_probability"),
            "gate_threshold": result.get("cry_gate_threshold"),
            "primary_gate_admitted": primary_gate_admitted,
            "secondary_gate_rejected": secondary_gate_rejected,
            "non_cry_probability": result.get("non_cry_probability"),
            "non_cry_threshold": result.get("non_cry_threshold"),
            "accepted_as_cry": accepted_as_cry,
            "ood": result.get("ood"),
            "ood_score": result.get("ood_score"),
            "ood_threshold": result.get("ood_threshold"),
            "pipeline_cause": pipeline_result.cause,
            "pipeline_confidence": pipeline_result.confidence,
            "pipeline_model": pipeline_result.model,
            "pipeline_trusted": pipeline_result.trusted,
            "pipeline_ood_decision": pipeline_result.ood_decision,
        }
        if item["kind"] == "environment":
            row["behavior_ok"] = not accepted_as_cry
        else:
            source_path = os.path.join(
                CRY_ROOT,
                CLASS_DIRS[item["expected_cause"]],
                item["source_file"],
            )
            if os.path.isfile(source_path):
                source_result = classifier.classify_file(source_path)
                row["source_baseline"] = {
                    "predicted_cause": source_result.get("cause"),
                    "confidence": source_result.get("confidence"),
                    "cry_probability": source_result.get("cry_probability"),
                    "accepted_as_cry": not bool(
                        source_result.get("cry_gate")
                    ),
                }
            else:
                row["source_baseline"] = None
            row["behavior_ok"] = (
                accepted_as_cry
                and result.get("cause") == item["expected_cause"]
            )
        rows.append(row)

    environmental = [row for row in rows if row["kind"] == "environment"]
    cry_mixes = [row for row in rows if row["kind"] == "cry_mix"]
    accepted_mixes = [row for row in cry_mixes if row["accepted_as_cry"]]
    baseline_mixes = [
        row for row in cry_mixes if row.get("source_baseline")
    ]
    report = {
        "schema": "cry-agent-environment-audio-evaluation-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "playback": "none",
        "summary": {
            "files": len(rows),
            "environment_rejected": sum(
                not row["accepted_as_cry"] for row in environmental
            ),
            "environment_total": len(environmental),
            "cry_mixes_accepted": len(accepted_mixes),
            "cry_mixes_total": len(cry_mixes),
            "accepted_cry_cause_correct": sum(
                row["predicted_cause"] == row["expected_cause"]
                for row in accepted_mixes
            ),
            "source_baseline_available": len(baseline_mixes),
            "source_baseline_cause_correct": sum(
                row["source_baseline"]["predicted_cause"] == row["expected_cause"]
                for row in baseline_mixes
            ),
            "cause_changed_by_mixture": sum(
                row["source_baseline"]["predicted_cause"]
                != row["predicted_cause"]
                for row in baseline_mixes
            ),
            "pipeline_cause_correct": sum(
                row["pipeline_cause"] == row["expected_cause"]
                for row in cry_mixes
            ),
            "environment_pipeline_unknown": sum(
                row["pipeline_cause"] == "unknown" for row in environmental
            ),
            "environment_false_positives": [
                row["file"] for row in environmental if row["accepted_as_cry"]
            ],
            "primary_gate_admissions": [
                row["file"] for row in environmental
                if row["primary_gate_admitted"]
            ],
            "secondary_gate_rejections": [
                row["file"] for row in environmental
                if row["secondary_gate_rejected"]
            ],
            "environment_cause_false_positives": [
                row["file"] for row in environmental
                if row["pipeline_cause"] != "unknown"
            ],
            "ood_flagged": sum(bool(row["ood"]) for row in rows),
        },
        "rows": rows,
    }
    report_path = os.path.abspath(os.path.expanduser(report_path))
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    write_markdown_report(report, os.path.splitext(report_path)[0] + ".md")
    return report_path, report


def write_markdown_report(report, path):
    summary = report["summary"]
    lines = [
        "# Synthetic household-environment audio test",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "No audio was played. Deterministic synthetic beds and a local ESC-50 "
        "field-recording subset were combined with real Donate-a-Cry recordings "
        "for the mixture cases.",
        "",
        "## Summary",
        "",
        f"- Environment clips rejected by the cry gate: "
        f"{summary['environment_rejected']}/{summary['environment_total']}",
        f"- Cry mixtures admitted by the cry gate: "
        f"{summary['cry_mixes_accepted']}/{summary['cry_mixes_total']}",
        f"- Correct cause among admitted mixtures: "
        f"{summary['accepted_cry_cause_correct']}/{summary['cry_mixes_accepted']}",
        f"- Correct cause for original cry sources: "
        f"{summary['source_baseline_cause_correct']}/"
        f"{summary['source_baseline_available']}",
        f"- Cause prediction changed by environmental mixture: "
        f"{summary['cause_changed_by_mixture']}/"
        f"{summary['source_baseline_available']}",
        f"- Final local pipeline cause correct for cry mixtures: "
        f"{summary['pipeline_cause_correct']}/{summary['cry_mixes_total']}",
        f"- Environment clips ending as unknown: "
        f"{summary['environment_pipeline_unknown']}/{summary['environment_total']}",
        f"- Environment clips still receiving a concrete cause: "
        f"{len(summary['environment_cause_false_positives'])}/"
        f"{summary['environment_total']}",
        f"- OOD flagged: {summary['ood_flagged']}/{summary['files']}",
        "",
    ]
    if summary["source_baseline_available"] == 0:
        lines.extend([
            "Source baselines were not computed because the original "
            "Donate-a-Cry recordings were unavailable in evaluate-only mode.",
            "",
        ])
    if summary["environment_false_positives"]:
        lines.extend([
            "Clips admitted by the low-threshold Cry Gate but caught by the "
            "audio-only cause certainty gate: "
            + ", ".join(f"`{name}`" for name in summary["environment_false_positives"]),
            "",
        ])

    lines.extend([
        "## Results",
        "",
        "| File | Expected | Gate | Cry p | Non-cry p | Mixed prediction | Source baseline | Final local | OOD |",
        "|---|---|---:|---:|---:|---|---|---|---:|",
    ])
    for row in report["rows"]:
        expected = (
            "non-cry" if row["kind"] == "environment"
            else row["expected_cause"]
        )
        baseline = (
            (row.get("source_baseline") or {}).get("predicted_cause", "—")
        )
        ood = row.get("ood")
        lines.append(
            f"| `{row['file']}` | {expected} | "
            f"{'admit' if row['accepted_as_cry'] else 'reject'} | "
            f"{row['cry_probability']:.3f} | "
            f"{row['non_cry_probability'] if row['non_cry_probability'] is not None else '—'} | "
            f"{row['predicted_cause']} ({row['confidence']:.3f}) | "
            f"{baseline} | "
            f"{row['pipeline_cause']} ({row['pipeline_confidence']:.3f}) | "
            f"{'yes' if ood else 'no' if ood is not None else '—'} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "These files test robustness to specific synthetic household disturbances; "
        "they are not a substitute for recordings from real homes. A mixture "
        "changing the predicted cause points to a scenario worth collecting and "
        "labelling during the family pilot.",
        "",
    ])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(
        description="Generate and evaluate household-environment audio without playback"
    )
    parser.add_argument("--out-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    if args.evaluate_only:
        manifest_path = os.path.join(
            os.path.abspath(os.path.expanduser(args.out_dir)), "manifest.json"
        )
    else:
        validate_challenge_sources(CRY_ROOT)
        validate_background_sources(REAL_ENV_ROOT)
        manifest_path, _ = generate(args.out_dir)
    print(f"manifest={manifest_path}")
    if args.generate_only:
        return

    report_path, report = evaluate(args.out_dir, args.report)
    summary = report["summary"]
    print(f"report={report_path}")
    print(
        "environment_rejected="
        f"{summary['environment_rejected']}/{summary['environment_total']}"
    )
    print(
        "cry_mixes_accepted="
        f"{summary['cry_mixes_accepted']}/{summary['cry_mixes_total']}"
    )
    print(
        "accepted_cry_cause_correct="
        f"{summary['accepted_cry_cause_correct']}/{summary['cry_mixes_accepted']}"
    )
    print(
        "source_baseline_cause_correct="
        f"{summary['source_baseline_cause_correct']}/"
        f"{summary['source_baseline_available']}"
    )
    print(
        "pipeline_cause_correct="
        f"{summary['pipeline_cause_correct']}/{summary['cry_mixes_total']}"
    )
    print(
        "environment_false_positives="
        + ",".join(summary["environment_false_positives"])
    )


if __name__ == "__main__":
    main()
