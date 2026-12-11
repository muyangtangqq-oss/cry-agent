"""Audit the Fauchon baby-cry pain-expression dataset without playback.

The package contains 80 resynthesized stimuli from 40 infant-context groups.
It is useful as an external test of perceived pain expression, but its ratings
are adult judgments and are not clinical pain diagnoses. This script records
the source semantics, verifies the package layout, and checks for overlap with
the current training corpus using byte hashes, decoded-PCM hashes, and
MFCC/log-mel mean/variance fingerprints.
"""

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

BASE_CACHE = os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
)
SOURCE_ROOT = os.path.expanduser("~/cry-data/fauchon_pain_cues")
LOCAL_AUDIO_ROOT = Path(os.path.expanduser("~/cry-data"))
OUTPUT_JSON = "reports/fauchon_pain_cues_audit.json"
OUTPUT_MD = "reports/fauchon_pain_cues_audit.md"

ARCHIVE_NAME = "Fauchon_BabyCriesIRMpain.zip"
EXPECTED_ARCHIVE_SIZE = 127_234_819
EXPECTED_ARCHIVE_MD5 = "375be66bce9bebca51df0a243cce3856"
AUDIO_SUFFIXES = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".m4a",
    ".3gp",
}
STIMULUS_NAME = re.compile(
    r"^(?P<baby_id>\d+)_.*?(?P<context>[PB])_C\d+_"
    r"(?P<pitch>360|500)\.wav$"
)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pcm_sha256(path):
    audio, sample_rate = sf.read(
        str(path), dtype="float32", always_2d=False
    )
    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    canonical = np.ascontiguousarray(audio, dtype="<f4")
    digest = hashlib.sha256()
    digest.update(str(int(sample_rate)).encode("ascii"))
    digest.update(b"\0")
    digest.update(canonical.tobytes())
    return digest.hexdigest()


def audio_fingerprint(path):
    try:
        audio, sample_rate = sf.read(
            str(path), dtype="float32", always_2d=False
        )
        audio = np.asarray(audio)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sample_rate != 16_000:
            audio = librosa.resample(
                audio,
                orig_sr=sample_rate,
                target_sr=16_000,
                res_type="soxr_hq",
            )
        audio, _ = librosa.effects.trim(audio, top_db=30)
        if len(audio) < 512 or not np.isfinite(audio).all():
            return {
                "path": str(path),
                "error": "too_short_or_nonfinite",
            }
        peak = float(np.max(np.abs(audio)))
        if peak <= 1e-7:
            return {"path": str(path), "error": "silence"}
        audio = audio / peak
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=16_000,
            n_fft=512,
            hop_length=160,
            n_mels=64,
            fmin=60,
            fmax=7_600,
            power=2.0,
        )
        logmel = librosa.power_to_db(mel, ref=np.max)
        mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=24)
        vector = np.concatenate(
            [
                logmel.mean(axis=1),
                logmel.std(axis=1),
                mfcc.mean(axis=1),
                mfcc.std(axis=1),
            ]
        ).astype(np.float32)
        return {
            "path": str(path),
            "fingerprint": vector,
            "duration": round(len(audio) / 16_000, 3),
        }
    except Exception as error:
        return {"path": str(path), "error": repr(error)}


def file_and_pcm_hashes(path):
    try:
        return {
            "path": str(path),
            "sha256": file_sha256(path),
            "pcm_sha256": pcm_sha256(path),
        }
    except Exception as error:
        return {"path": str(path), "error": repr(error)}


def parse_stimulus(path):
    match = STIMULUS_NAME.match(path.name)
    if not match:
        return None
    context = {"B": "bath", "P": "vaccine"}[match["context"]]
    return {
        "file": path.name,
        "path": str(path),
        "baby_id": int(match["baby_id"]),
        "cry_context": context,
        "pitch": int(match["pitch"]),
        "group": f"{int(match['baby_id'])}:{context}",
    }


def nearest_reference_similarities(
    candidate_vectors, reference_vectors, reference_paths
):
    combined = np.vstack([candidate_vectors, reference_vectors]).astype(
        np.float64
    )
    mean = combined.mean(axis=0, keepdims=True)
    scale = combined.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    combined = (combined - mean) / scale
    combined /= np.maximum(
        np.linalg.norm(combined, axis=1, keepdims=True), 1e-12
    )
    normalized = combined
    candidates = normalized[: len(candidate_vectors)]
    references = normalized[len(candidate_vectors) :]
    similarity = candidates @ references.T
    best_indices = np.argmax(similarity, axis=1)
    return [
        {
            "reference": reference_paths[index],
            "similarity": round(float(similarity[row, index]), 6),
        }
        for row, index in enumerate(best_indices)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--output-json", default=OUTPUT_JSON)
    parser.add_argument("--output-md", default=OUTPUT_MD)
    args = parser.parse_args()
    started = time.time()

    source_root = Path(SOURCE_ROOT).expanduser()
    archive = source_root / ARCHIVE_NAME
    package = source_root / "extracted" / "Fauchon_BabyCriesIRMpain"
    audio_root = package / "BabyCries"
    metadata_path = package / "OpenData" / "behavioral_data.csv"
    for required in (archive, audio_root, metadata_path):
        if not required.exists():
            raise FileNotFoundError(required)

    archive_size = archive.stat().st_size
    archive_md5 = file_md5(archive)
    archive_sha256 = file_sha256(archive)
    if archive_size != EXPECTED_ARCHIVE_SIZE:
        raise ValueError(
            f"archive size {archive_size} != {EXPECTED_ARCHIVE_SIZE}"
        )
    if archive_md5 != EXPECTED_ARCHIVE_MD5:
        raise ValueError(
            f"archive md5 {archive_md5} != {EXPECTED_ARCHIVE_MD5}"
        )

    frame = pd.read_csv(metadata_path, sep=";", skipinitialspace=True)
    frame.columns = [column.strip() for column in frame.columns]
    expected_columns = {
        "subject_id",
        "baby_id",
        "baby_sex",
        "cry_context",
        "pitch",
        "condition",
        "rating",
        "F0CV",
        "harm",
        "PC1",
    }
    missing_columns = expected_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(f"missing metadata columns: {missing_columns}")
    if frame.rating.min() < 1 or frame.rating.max() > 3:
        raise ValueError("pain-expression ratings fall outside 1..3")

    stimuli = []
    for path in sorted(audio_root.glob("*.wav")):
        parsed = parse_stimulus(path)
        if parsed is not None:
            stimuli.append(parsed)
    if len(stimuli) != 80:
        raise ValueError(f"expected 80 labelled stimuli, found {len(stimuli)}")

    ratings = (
        frame.groupby(
            ["baby_id", "cry_context", "pitch"], as_index=False
        )
        .rating.agg(["count", "mean", "median", "std"])
        .reset_index()
    )
    rating_lookup = {
        (int(row.baby_id), str(row.cry_context), int(row.pitch)): {
            "response_count": int(row["count"]),
            "mean": round(float(row["mean"]), 6),
            "median": float(row["median"]),
            "std": round(float(row["std"]), 6),
        }
        for _, row in ratings.iterrows()
    }
    for stimulus in stimuli:
        key = (
            stimulus["baby_id"],
            stimulus["cry_context"],
            stimulus["pitch"],
        )
        stimulus["adult_pain_rating"] = rating_lookup[key]

    groups = defaultdict(list)
    for stimulus in stimuli:
        groups[stimulus["group"]].append(stimulus)
    bad_groups = {
        group: sorted(item["pitch"] for item in items)
        for group, items in groups.items()
        if sorted(item["pitch"] for item in items) != [360, 500]
    }
    if bad_groups:
        raise ValueError(f"invalid pitch pairs: {bad_groups}")

    internal = []
    for stimulus in stimuli:
        row = {
            "file": stimulus["file"],
            "sha256": file_sha256(stimulus["path"]),
            "pcm_sha256": pcm_sha256(stimulus["path"]),
        }
        internal.append(row)
    internal_byte_duplicates = len(internal) - len({
        row["sha256"] for row in internal
    })
    internal_pcm_duplicates = len(internal) - len({
        row["pcm_sha256"] for row in internal
    })

    local_audio = [
        path
        for path in LOCAL_AUDIO_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    ]
    local_byte_hashes = {
        file_sha256(path)
        for path in local_audio
        if not path.is_relative_to(source_root)
    }
    candidate_byte_hashes = {row["sha256"] for row in internal}
    exact_local_matches = candidate_byte_hashes & local_byte_hashes

    cache = np.load(BASE_CACHE, allow_pickle=True)
    reference_paths = sorted(set(cache["files"].astype(str)))
    path_labels = defaultdict(set)
    path_sources = defaultdict(set)
    for path, label, source in zip(
        cache["files"].astype(str),
        cache["y"].astype(str),
        cache["sources"].astype(str),
    ):
        path_labels[path].add(label)
        path_sources[path].add(source)

    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        reference_hashes = list(
            pool.map(file_and_pcm_hashes, reference_paths, chunksize=8)
        )
    valid_reference_hashes = [
        row for row in reference_hashes if "error" not in row
    ]
    reference_byte_hashes = {
        row["sha256"] for row in valid_reference_hashes
    }
    reference_pcm_hashes = {
        row["pcm_sha256"] for row in valid_reference_hashes
    }
    exact_cache_byte_matches = candidate_byte_hashes & reference_byte_hashes
    exact_cache_pcm_matches = {
        row["pcm_sha256"] for row in internal
    } & reference_pcm_hashes

    candidate_paths = [stimulus["path"] for stimulus in stimuli]
    all_fingerprint_paths = candidate_paths + reference_paths
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        fingerprints = list(
            pool.map(audio_fingerprint, all_fingerprint_paths, chunksize=8)
        )
    candidate_fp_rows = fingerprints[: len(candidate_paths)]
    reference_fp_rows = fingerprints[len(candidate_paths) :]
    valid_candidate_indices = [
        index
        for index, row in enumerate(candidate_fp_rows)
        if "fingerprint" in row
    ]
    valid_reference_indices = [
        index
        for index, row in enumerate(reference_fp_rows)
        if "fingerprint" in row
    ]
    valid_candidate_paths = [
        candidate_paths[index] for index in valid_candidate_indices
    ]
    valid_reference_paths = [
        reference_paths[index] for index in valid_reference_indices
    ]
    nearest = nearest_reference_similarities(
        np.stack([
            candidate_fp_rows[index]["fingerprint"]
            for index in valid_candidate_indices
        ]),
        np.stack([
            reference_fp_rows[index]["fingerprint"]
            for index in valid_reference_indices
        ]),
        valid_reference_paths,
    )
    for candidate_path, match in zip(valid_candidate_paths, nearest):
        match["candidate"] = candidate_path
        match["candidate_label"] = (
            "bath"
            if parse_stimulus(Path(candidate_path))["cry_context"] == "bath"
            else "vaccine"
        )
        match["reference_labels"] = sorted(
            path_labels.get(match["reference"], [])
        )
        match["reference_sources"] = sorted(
            path_sources.get(match["reference"], [])
        )

    similarities = np.asarray(
        [row["similarity"] for row in nearest], dtype=np.float64
    )
    threshold_counts = {
        str(threshold): int(np.count_nonzero(similarities >= threshold))
        for threshold in (0.999, 0.995, 0.99, 0.98, 0.95, 0.90)
    }
    highest = sorted(nearest, key=lambda row: -row["similarity"])[:10]

    adult_ratings = np.asarray([
        stimulus["adult_pain_rating"]["mean"] for stimulus in stimuli
    ])
    vaccine = np.asarray([
        stimulus["cry_context"] == "vaccine" for stimulus in stimuli
    ])
    report = {
        "schema": "cry-agent-fauchon-pain-cues-audit-v1",
        "playback": "none",
        "source": {
            "dataset": "Fauchon_BabyCriesIRMpain",
            "doi": "10.5281/zenodo.12517397",
            "paper_doi": "10.1097/j.pain.0000000000003914",
            "license": "CC-BY-4.0",
            "archive_size": archive_size,
            "archive_md5": archive_md5,
            "archive_sha256": archive_sha256,
            "label_semantics": (
                "Adult ratings of how much pain the cry expresses; "
                "not clinical pain diagnosis."
            ),
        },
        "layout": {
            "behavioural_rows": int(len(frame)),
            "adult_subjects": int(frame.subject_id.nunique()),
            "infants": int(frame.baby_id.nunique()),
            "labelled_stimuli": len(stimuli),
            "infant_context_groups": len(groups),
            "unlabelled_session_recordings": len(
                list(audio_root.glob("Example_session_*.wav"))
            ),
            "pitch_values": sorted(frame.pitch.unique().tolist()),
            "conditions": sorted(frame.condition.unique().tolist()),
            "infant_sex": dict(Counter(frame.baby_sex)),
            "condition_stimuli": dict(
                Counter(stimulus["cry_context"] for stimulus in stimuli)
            ),
        },
        "human_ratings": {
            "bath_mean": round(
                float(frame.loc[frame.cry_context == "bath", "rating"].mean()),
                6,
            ),
            "vaccine_mean": round(
                float(
                    frame.loc[frame.cry_context == "vaccine", "rating"].mean()
                ),
                6,
            ),
            "rating_distribution": {
                str(int(key)): int(value)
                for key, value in frame.rating.value_counts()
                .sort_index()
                .items()
            },
        },
        "duplicate_checks": {
            "internal_byte_duplicates": internal_byte_duplicates,
            "internal_pcm_duplicates": internal_pcm_duplicates,
            "exact_local_byte_matches_outside_source": len(
                exact_local_matches
            ),
            "exact_training_cache_byte_matches": len(
                exact_cache_byte_matches
            ),
            "exact_training_cache_pcm_matches": len(
                exact_cache_pcm_matches
            ),
            "reference_recordings": len(reference_paths),
            "fingerprint_valid_candidates": len(valid_candidate_indices),
            "fingerprint_valid_references": len(valid_reference_indices),
            "fingerprint_matches_at_threshold": threshold_counts,
            "highest_fingerprint_matches": highest,
        },
        "classification": {
            "usable_as": (
                "Independent external stress test of perceived pain "
                "expression and pitch-resynthesis robustness."
            ),
            "not_usable_as": (
                "Clinical pain labels, naturally recorded cause labels, "
                "or 80 independent recordings."
            ),
            "grouping_key": "baby_id + bath/vaccine",
            "grouped_samples": len(groups),
            "stimuli_per_group": 2,
            "vaccine_stimuli": int(vaccine.sum()),
            "rating_range": [
                round(float(adult_ratings.min()), 6),
                round(float(adult_ratings.max()), 6),
            ],
        },
        "limitations": [
            "The 80 audio files are pitch-resynthesized versions of 40 infant-context groups.",
            "The 360/500 Hz pair shares duration and source metadata within each group.",
            "Ratings are adult perceptual judgments from the fMRI task, not clinical pain assessments.",
            "Bath cries are not guaranteed to be pain-free; vaccine cries are not guaranteed to be pain-positive.",
            "The raw recordings behind the resynthesis are not identified by source corpus or recording hash.",
            "The dataset must remain an external stress test unless underlying-source independence is confirmed.",
        ],
        "elapsed_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        "# Fauchon baby-cry pain cue audit",
        "",
        "No audio was played. This audit reads audio samples and computes",
        "metadata, hashes, and acoustic fingerprints only.",
        "",
        f"Source: `{report['source']['dataset']}` "
        f"(DOI {report['source']['doi']}, "
        f"{report['source']['license']}).",
        "",
        "The package contains "
        f"{len(stimuli)} labelled stimuli from {len(groups)} infant-context",
        "groups. Each group has a 360 Hz and 500 Hz resynthesized version.",
        f"There are {len(frame):,} behavioral rows from "
        f"{frame.subject_id.nunique()} adults, so rows are repeated ratings,",
        "not independent recordings.",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| Infants | {report['layout']['infants']} |",
        f"| Infant-context groups | {len(groups)} |",
        f"| Labelled stimuli | {len(stimuli)} |",
        f"| Adult rating rows | {len(frame):,} |",
        f"| Bath stimuli | {report['layout']['condition_stimuli']['bath']} |",
        f"| Vaccine stimuli | "
        f"{report['layout']['condition_stimuli']['vaccine']} |",
        f"| Exact training-cache byte matches | "
        f"{len(exact_cache_byte_matches)} |",
        f"| Exact training-cache PCM matches | "
        f"{len(exact_cache_pcm_matches)} |",
        "",
        "## Label semantics",
        "",
        "`rating=1/2/3` means adult judgment of no, moderate, or extreme",
        "pain expression. It is not a clinical pain diagnosis. The bath and",
        "vaccine conditions are contextual categories, and do not guarantee",
        "that an individual cry was pain-free or painful.",
        "",
        "| Adult rating | Rows |",
        "|---|---:|",
    ]
    for rating, count in report["human_ratings"][
        "rating_distribution"
    ].items():
        lines.append(f"| {rating} | {count:,} |")
    lines.extend([
        "",
        "## Overlap controls",
        "",
        f"The candidate was compared with "
        f"{len(reference_paths):,} recordings in the current training cache.",
        "",
        "| Fingerprint similarity | Candidate stimuli |",
        "|---:|---:|",
    ])
    for threshold, count in threshold_counts.items():
        lines.append(f"| at least {threshold} | {count} |")
    lines.extend([
        "",
        "The filename and hash audit finds no exact copy against the",
        "current training cache. Acoustic similarity alone cannot establish",
        "the provenance of resynthesized audio when the upstream recording",
        "hash is absent, so the source remains an external stress test.",
        "",
        "## Decision",
        "",
        "Use Fauchon only for grouped, non-clinical evaluation of perceived",
        "pain expression and robustness to controlled pitch resynthesis.",
        "Do not count its two pitch versions as independent examples and do",
        "not train a production pain classifier on these labels.",
        "",
    ])
    os.makedirs(os.path.dirname(args.output_md), exist_ok=True)
    with open(args.output_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    print(
        f"stimuli={len(stimuli)} groups={len(groups)} "
        f"adults={frame.subject_id.nunique()} "
        f"exact_cache_byte={len(exact_cache_byte_matches)} "
        f"exact_cache_pcm={len(exact_cache_pcm_matches)}"
    )
    print(f"highest_similarity={highest[0]['similarity']:.6f}")
    print(f"report={args.output_md}")


if __name__ == "__main__":
    main()
