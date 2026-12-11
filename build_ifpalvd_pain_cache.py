"""Extract audio from IFPaLVD and append clinically labeled pain cries.

IFPaLVD is an infant video dataset with FLACC pain and cry annotations. This
script uses ffmpeg to decode the audio track to 16 kHz mono WAV, but never
opens an audio output device. Only ``Pain Level != No Pain`` and
``Cry == Cry`` clips are added to the cause-training cache.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from train_combined_v2 import SR, extract_features, segs

BASE_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_auxpain_v1.npz"
)
VIDEO_DIR = os.path.expanduser("~/cry-data/IFPaLVD_videos")
LABEL_CSV = os.path.expanduser("~/cry-data/IFPaLVD_labels.csv")
AUDIO_DIR = os.path.expanduser("~/cry-data/IFPaLVD_audio")
OUTPUT_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v2.npz"
)
AUDIT_JSON = "reports/ifpalvd_source_data.json"
AUDIT_MD = "reports/ifpalvd_source_data.md"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pcm_sha256(path):
    audio, _ = sf.read(str(path), dtype="float32", always_2d=False)
    if np.asarray(audio).ndim > 1:
        audio = np.asarray(audio).mean(axis=1)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    return hashlib.sha256(audio.tobytes()).hexdigest()


def extract_one(args):
    path, label = args
    audio, _ = librosa.load(path, sr=SR, mono=True)
    rows = []
    for segment_index, segment in enumerate(segs(audio, SR)):
        feature = extract_features(segment, SR, loudness="peak")
        if feature is not None:
            rows.append((feature, label, path, segment_index))
    return rows


def load_labels():
    labels = {}
    with open(LABEL_CSV, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            video_name = row["filename"].replace("case ", "kasus ", 1)
            labels[video_name.lower()] = {
                "pain_level": row["pain_level"],
                "cry_label": row["cry_label"],
            }
    return labels


def extract_audio(video, output):
    tmp = output.with_name(f".{output.stem}.tmp.wav")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-c:a",
            "pcm_s16le",
            str(tmp),
        ],
        check=True,
    )
    os.replace(tmp, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=9)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if os.path.exists(OUTPUT_CACHE) and not args.rebuild:
        print(f"cache hit: {OUTPUT_CACHE}")
        return

    started = time.time()
    base = np.load(BASE_CACHE, allow_pickle=True)
    base_files = sorted(set(base["files"].astype(str)))
    known_bytes = set()
    known_pcm = set()
    for path in base_files:
        if not os.path.isfile(path):
            continue
        known_bytes.add(file_sha256(path))
        if path.lower().endswith(".wav"):
            try:
                known_pcm.add(pcm_sha256(path))
            except Exception:
                pass

    labels = load_labels()
    video_dir = Path(VIDEO_DIR).expanduser()
    audio_dir = Path(AUDIO_DIR).expanduser()
    audio_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(video_dir.glob("*.avi"))
    video_names = {video.name.lower() for video in videos}
    pain_cry_labels = [
        (video_name, label)
        for video_name, label in labels.items()
        if (
            label["pain_level"] != "No Pain"
            and label["cry_label"] == "Cry"
        )
    ]
    available_pain_cry = [
        (video_name, label)
        for video_name, label in pain_cry_labels
        if video_name in video_names
    ]
    unavailable_pain_cry = [
        (video_name, label)
        for video_name, label in pain_cry_labels
        if video_name not in video_names
    ]
    extracted_rows = []
    rejected = Counter()
    extraction_errors = []
    for video in videos:
        label = labels.get(video.name.lower())
        if label is None:
            rejected["unmatched_label"] += 1
            continue
        output = audio_dir / f"{video.stem}.wav"
        try:
            if not output.exists():
                extract_audio(video, output)
            byte_hash = file_sha256(output)
            waveform_hash = pcm_sha256(output)
        except Exception as error:
            rejected["extract_error"] += 1
            extraction_errors.append({
                "file": video.name,
                "error": repr(error),
            })
            continue
        if byte_hash in known_bytes:
            rejected["duplicate_bytes"] += 1
            continue
        if waveform_hash in known_pcm:
            rejected["duplicate_pcm"] += 1
            continue
        if (
            label["pain_level"] == "No Pain"
            or label["cry_label"] != "Cry"
        ):
            rejected["not_pain_cry"] += 1
            continue
        case_id = video.stem.split("_", 1)[0].replace("kasus ", "").strip()
        extracted_rows.append({
            "file": str(output),
            "video": video.name,
            "case_id": case_id,
            "pain_level": label["pain_level"],
            "cry_label": label["cry_label"],
            "sha256": byte_hash,
            "pcm_sha256": waveform_hash,
        })

    if not extracted_rows:
        raise RuntimeError("no IFPaLVD pain/cry clips passed filtering")
    candidates = [(row["file"], "pain") for row in extracted_rows]
    print(
        f"base={len(base['X'])} segments from {len(base_files)} recordings; "
        f"IFPaLVD pain+cry recordings={len(candidates)}; "
        f"cases={len(set(row['case_id'] for row in extracted_rows))}; "
        f"rejected={dict(sorted(rejected.items()))}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        extracted = []
        for index, rows in enumerate(
            pool.map(extract_one, candidates, chunksize=1), start=1
        ):
            extracted.extend(rows)
            if index % 10 == 0:
                print(
                    f"  featurized {index}/{len(candidates)} files "
                    f"({len(extracted)} segments)",
                    flush=True,
                )

    X = np.vstack([
        base["X"].astype(np.float32),
        np.asarray([row[0] for row in extracted], dtype=np.float32),
    ])
    y = np.concatenate([
        base["y"].astype(str),
        np.asarray([row[1] for row in extracted], dtype=str),
    ])
    sources = np.concatenate([
        base["sources"].astype(str),
        np.full(len(extracted), "ifpalvd", dtype=object),
    ]).astype(str)
    files = np.concatenate([
        base["files"].astype(str),
        np.asarray([row[2] for row in extracted], dtype=str),
    ])
    os.makedirs(os.path.dirname(OUTPUT_CACHE), exist_ok=True)
    np.savez_compressed(
        OUTPUT_CACHE, X=X, y=y, sources=sources, files=files
    )

    audit = {
        "schema": "cry-agent-ifpalvd-source-audit-v1",
        "playback": "none",
        "source": {
            "dataset": "IFPaLVD",
            "video_doi": "10.6084/m9.figshare.17913911.v1",
            "labels_doi": "10.6084/m9.figshare.16910299.v1",
            "pain_labels": "FLACC No Pain / Moderate Pain / Severe Pain",
            "cry_labels": "Cry / No Cry",
            "license": "not declared in original Figshare metadata",
        },
        "base_cache": BASE_CACHE,
        "output_cache": OUTPUT_CACHE,
        "added_recordings": len(extracted_rows),
        "added_cases": len(set(row["case_id"] for row in extracted_rows)),
        "added_segments": int(
            sum(y == "pain") - sum(base["y"].astype(str) == "pain")
        ),
        "pain_levels": dict(Counter(
            row["pain_level"] for row in extracted_rows
        )),
        "public_archive_completeness": {
            "label_table_clip_entries": len(labels),
            "video_clips_in_public_archive": len(videos),
            "label_entries_with_matching_video": sum(
                name in labels for name in video_names
            ),
            "pain_cry_label_entries": len(pain_cry_labels),
            "pain_cry_entries_with_usable_video": len(
                available_pain_cry
            ),
            "pain_cry_entries_missing_video": len(
                unavailable_pain_cry
            ),
            "cases_with_usable_pain_cry_videos": len({
                name.split("_", 1)[0]
                for name, _ in available_pain_cry
            }),
            "cases_with_unavailable_pain_cry_labels": len({
                name.split("_", 1)[0]
                for name, _ in unavailable_pain_cry
            }),
        },
        "rejected": dict(sorted(rejected.items())),
        "extraction_errors": extraction_errors,
        "clips": extracted_rows,
        "limitations": [
            "Only clips labeled Cry and Moderate Pain or Severe Pain are included.",
            "Case numbers are used for grouped validation so pre/post recordings from the same infant stay together.",
            "The original Figshare records do not declare a license value.",
            "The videos are decoded locally for research validation; no audio output device is opened.",
        ],
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(AUDIT_JSON), exist_ok=True)
    with open(AUDIT_JSON, "w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    lines = [
        "# IFPaLVD pain source audit",
        "",
        "No audio was played. Audio tracks were decoded locally with ffmpeg.",
        "",
        "IFPaLVD is an infant video dataset with FLACC pain grading and",
        "cry/no-cry labels. This experiment includes only recordings labeled",
        "Moderate/Severe Pain **and** Cry.",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| Pain+cry recordings | {audit['added_recordings']} |",
        f"| Distinct case groups | {audit['added_cases']} |",
        f"| Added 2-second segments | {audit['added_segments']} |",
    ]
    for label, count in sorted(audit["pain_levels"].items()):
        lines.append(f"| {label} | {count} |")
    lines.extend([
        "",
        "## Public archive completeness",
        "",
        "The published label table contains "
        f"{audit['public_archive_completeness']['label_table_clip_entries']} "
        "clip entries, including "
        f"{audit['public_archive_completeness']['pain_cry_label_entries']} "
        "Moderate/Severe Pain clips labeled Cry. The public archive "
        "contains "
        f"{audit['public_archive_completeness']['video_clips_in_public_archive']} "
        "matching videos. Only "
        f"{audit['public_archive_completeness']['pain_cry_entries_with_usable_video']} "
        "of the labeled pain cries have a usable video, so no additional "
        "clinically labeled pain recordings can be extracted.",
        "",
        "| Availability check | Count |",
        "|---|---:|",
        f"| Label-table clip entries | "
        f"{audit['public_archive_completeness']['label_table_clip_entries']:,} |",
        f"| Video clips in the public archive | "
        f"{audit['public_archive_completeness']['video_clips_in_public_archive']:,} |",
        f"| Label entries with a matching video | "
        f"{audit['public_archive_completeness']['label_entries_with_matching_video']:,} |",
        f"| Pain+cry label entries | "
        f"{audit['public_archive_completeness']['pain_cry_label_entries']:,} |",
        f"| Pain+cry entries with a usable video | "
        f"{audit['public_archive_completeness']['pain_cry_entries_with_usable_video']:,} |",
        f"| Pain+cry entries missing a video | "
        f"{audit['public_archive_completeness']['pain_cry_entries_missing_video']:,} |",
        f"| Cases with usable pain+cry videos | "
        f"{audit['public_archive_completeness']['cases_with_usable_pain_cry_videos']:,} |",
        f"| Cases with unavailable pain+cry labels | "
        f"{audit['public_archive_completeness']['cases_with_unavailable_pain_cry_labels']:,} |",
        "",
        "Source records:",
        "",
        "- Videos: https://doi.org/10.6084/m9.figshare.17913911.v1",
        "- Labels: https://doi.org/10.6084/m9.figshare.16910299.v1",
        "",
        "The original Figshare metadata has no declared license value.",
        "This source is therefore retained in the research experiment and",
        "must not be promoted to production unless usage rights are confirmed.",
        "Validation groups whole case IDs, preventing pre/post clips from the",
        "same infant from crossing train and test folds.",
        "",
    ])
    with open(AUDIT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(
        f"saved {OUTPUT_CACHE}: {X.shape}; "
        f"added pain segments={audit['added_segments']}; "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )
    print(f"audit={AUDIT_MD}")


if __name__ == "__main__":
    main()
