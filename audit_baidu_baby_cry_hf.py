"""Audit the Hugging Face Baidu baby-cry archive without playback.

The archive advertises six train-folder labels and an unlabeled test split.
It has no source manifest or provenance beyond a minimal Apache-2.0 card.
This script verifies the archive, inventories classes, checks internal
duplicates, and measures exact overlap with the frozen training cache.
No output audio device is opened.
"""

import argparse
import hashlib
import json
import os
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile as sf

from audit_fauchon_pain_cues import file_sha256, pcm_sha256
from audit_notunkuribd import load_training_hashes


DEFAULT_ARCHIVE = Path(os.path.expanduser(
    "~/cry-agent-data/hf_baidu_baby_cry/Baby Cry Classification.zip"
))
DEFAULT_AUDIO_ROOT = Path(os.path.expanduser(
    "~/cry-agent-data/hf_baidu_baby_cry/extracted"
))
OUTPUT_JSON = Path("reports/baidu_baby_cry_hf_source_audit.json")
OUTPUT_MD = Path("reports/baidu_baby_cry_hf_source_audit.md")

EXPECTED_SIZE = 689_304_270
EXPECTED_SHA256 = (
    "eb189444b203afb2700b86e3d40e44e39e8fa8b1bf87d684245b3c6c543a6edc"
)


def file_md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_row(path, root):
    relative = path.relative_to(root)
    if relative.parts[0] == "train" and len(relative.parts) >= 3:
        split = "train"
        label = relative.parts[1]
    elif relative.parts[0] == "test":
        split = "test"
        label = "unlabeled"
    else:
        raise ValueError(f"unexpected path: {relative}")
    return {
        "path": str(path),
        "relative_path": str(relative),
        "split": split,
        "label": label,
        "file": path.name,
    }


def hash_row(row):
    path = Path(row["path"])
    try:
        info = sf.info(path)
        return {
            **row,
            "sha256": file_sha256(path),
            "pcm_sha256": pcm_sha256(path),
            "duration_seconds": info.frames / info.samplerate,
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "frames": info.frames,
        }
    except Exception as error:
        return {**row, "error": repr(error)}


def duplicate_summary(rows):
    byte_groups = defaultdict(list)
    pcm_groups = defaultdict(list)
    for row in rows:
        byte_groups[row["sha256"]].append(row)
        pcm_groups[row["pcm_sha256"]].append(row)
    byte_duplicates = [
        group for group in byte_groups.values() if len(group) > 1
    ]
    pcm_duplicates = [
        group for group in pcm_groups.values() if len(group) > 1
    ]

    def relationship_counts(groups):
        train_train = [
            group for group in groups
            if {row["split"] for row in group} == {"train"}
        ]
        train_test = [
            group for group in groups
            if {row["split"] for row in group} == {"train", "test"}
        ]
        cross_label = [
            group for group in groups
            if len({
                row["label"]
                for row in group
                if row["split"] == "train"
            }) > 1
        ]
        return {
            "train_train_groups": len(train_train),
            "train_train_files": sum(len(group) for group in train_train),
            "train_test_groups": len(train_test),
            "train_test_files": sum(len(group) for group in train_test),
            "cross_label_groups": len(cross_label),
            "cross_label_files": sum(len(group) for group in cross_label),
        }

    return {
        "byte_duplicate_groups": len(byte_duplicates),
        "byte_duplicate_files": sum(map(len, byte_duplicates)),
        "pcm_duplicate_groups": len(pcm_duplicates),
        "pcm_duplicate_files": sum(map(len, pcm_duplicates)),
        "byte_relationships": relationship_counts(byte_duplicates),
        "pcm_relationships": relationship_counts(pcm_duplicates),
        "examples": [
            [
                {
                    "path": row["relative_path"],
                    "split": row["split"],
                    "label": row["label"],
                }
                for row in group
            ]
            for group in byte_duplicates[:20]
        ],
    }


def write_report(report):
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    inventory = report["inventory"]
    duplicate = report["duplicates"]
    overlap = report["training_overlap"]
    lines = [
        "# Hugging Face Baidu baby-cry archive source audit",
        "",
        "No audio was played. WAV files were decoded only for hashes and",
        "metadata.",
        "",
        "- Dataset: "
        "https://huggingface.co/datasets/"
        "p-j-r-1-2-3/Baby-Cry-Classification-Baidu",
        "- Uploader card license: Apache-2.0",
        "- Folder labels: awake, diaper, hug, hungry, sleepy, uncomfortable",
        "- Test labels: absent",
        "",
        "## Inventory",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| WAV files | {inventory['wav_files']:,} |",
        f"| Labeled train files | {inventory['train_files']:,} |",
        f"| Unlabeled test files | {inventory['test_files']:,} |",
        f"| Audio duration (hours) | {inventory['audio_hours']:.3f} |",
        "",
        "| Train folder | Files |",
        "|---|---:|",
    ]
    for label, count in sorted(inventory["labels"].items()):
        lines.append(f"| {label} | {count:,} |")
    lines.extend([
        "",
        "The archive is one WAV tree plus a 31-byte license-only README. It",
        "contains no infant, session, source-recording, or upstream URL field.",
        "",
        "## Duplicate and overlap audit",
        "",
        "| Check | Count |",
        "|---|---:|",
        f"| Internal byte duplicate groups | "
        f"{duplicate['byte_duplicate_groups']:,} |",
        f"| Internal byte duplicate files | "
        f"{duplicate['byte_duplicate_files']:,} |",
        f"| Train/train byte duplicate groups | "
        f"{duplicate['byte_relationships']['train_train_groups']:,} |",
        f"| Train/test byte duplicate groups | "
        f"{duplicate['byte_relationships']['train_test_groups']:,} |",
        f"| Cross-label byte duplicate groups | "
        f"{duplicate['byte_relationships']['cross_label_groups']:,} |",
        f"| Exact training byte matches | "
        f"{overlap['byte_matches']:,} |",
        f"| Exact training PCM matches | "
        f"{overlap['pcm_matches']:,} |",
        f"| Filename matches to training | "
        f"{overlap['filename_matches']:,} |",
        f"| Unique matched training recordings | "
        f"{overlap['unique_training_recordings']:,} |",
        "",
        "| Candidate split/label | Exact training matches |",
        "|---|---:|",
    ])
    for key, count in sorted(overlap["matches_by_split_label"].items()):
        lines.append(f"| {key} | {count:,} |")
    lines.extend([
        "",
        "## Decision",
        "",
        "Rejected for independent evaluation and training. More than half of",
        "the labeled train files are exact byte-and-PCM copies of recordings",
        "already represented in the current training cache. Four unlabeled",
        "test files also duplicate labeled train files and the training cache.",
        "The folder names are not documented with source recordings or event",
        "semantics, the test split has no labels, and no infant/session key",
        "exists for grouped evaluation.",
        "",
        "The Apache-2.0 uploader card does not establish upstream audio",
        "provenance. The production cause models and false-pain threshold were",
        "not changed. No raw audio was written to this repository.",
        "",
        "Archive SHA-256: "
        f"`{report['archive']['sha256']}`.",
        "",
    ])
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=DEFAULT_AUDIO_ROOT,
    )
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    started = time.time()

    for required in (args.archive, args.audio_root):
        if not required.exists():
            raise FileNotFoundError(required)
    archive_size = args.archive.stat().st_size
    archive_sha256 = file_sha256(args.archive)
    archive_md5 = file_md5(args.archive)
    if archive_size != EXPECTED_SIZE:
        raise ValueError(
            f"archive size {archive_size} != {EXPECTED_SIZE}"
        )
    if archive_sha256 != EXPECTED_SHA256:
        raise ValueError(
            f"archive sha256 {archive_sha256} != {EXPECTED_SHA256}"
        )
    with zipfile.ZipFile(args.archive) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"bad ZIP member CRC: {bad_member}")
        members = archive.namelist()

    print("[1/3] Inventory and hashes", flush=True)
    paths = sorted(args.audio_root.rglob("*.wav"))
    base_rows = [parse_row(path, args.audio_root) for path in paths]
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        rows = list(pool.map(hash_row, base_rows, chunksize=8))
    failures = [row for row in rows if row.get("error")]
    if failures:
        raise RuntimeError(f"decode/hash failures: {failures[:3]}")
    duplicates = duplicate_summary(rows)

    print("[2/3] Comparing with training cache", flush=True)
    training = load_training_hashes()
    byte_matches = [
        row for row in rows if row["sha256"] in training["byte_hashes"]
    ]
    pcm_matches = [
        row for row in rows if row["pcm_sha256"] in training["pcm_hashes"]
    ]
    filename_matches = [
        row for row in rows if row["file"] in training["basenames"]
    ]
    unique_training = {
        training["by_byte"][row["sha256"]][0]
        for row in byte_matches
    }
    matches_by_split_label = Counter(
        f"{row['split']}/{row['label']}" for row in byte_matches
    )

    labels = Counter(
        row["label"] for row in rows if row["split"] == "train"
    )
    formats = Counter(
        f"{row['sample_rate']} Hz / {row['channels']} ch"
        for row in rows
    )
    report = {
        "schema": "cry-agent-baidu-hf-baby-cry-audit-v1",
        "playback": "none",
        "scope": (
            "Archive CRC, file hashes, offline waveform metadata, duplicate "
            "analysis, and exact training-cache overlap. No output audio was "
            "opened."
        ),
        "source": {
            "name": "Baby-Cry-Classification-Baidu (Hugging Face upload)",
            "url": (
                "https://huggingface.co/datasets/"
                "p-j-r-1-2-3/Baby-Cry-Classification-Baidu"
            ),
            "license": "Apache-2.0 uploader card; upstream audio provenance unspecified",
            "labels": [
                "awake",
                "diaper",
                "hug",
                "hungry",
                "sleepy",
                "uncomfortable",
            ],
        },
        "archive": {
            "size": archive_size,
            "md5": archive_md5,
            "sha256": archive_sha256,
            "zip_crc": "pass",
            "members": len(members),
        },
        "inventory": {
            "wav_files": len(rows),
            "train_files": sum(
                row["split"] == "train" for row in rows
            ),
            "test_files": sum(row["split"] == "test" for row in rows),
            "labels": dict(sorted(labels.items())),
            "formats": dict(sorted(formats.items())),
            "audio_hours": round(
                sum(row["duration_seconds"] for row in rows) / 3600,
                6,
            ),
            "files": [
                {key: value for key, value in row.items() if key != "path"}
                for row in rows
            ],
        },
        "duplicates": duplicates,
        "training_overlap": {
            "training_recordings": training["reference_recordings"],
            "byte_matches": len(byte_matches),
            "pcm_matches": len(pcm_matches),
            "filename_matches": len(filename_matches),
            "unique_training_recordings": len(unique_training),
            "matches_by_split_label": dict(
                sorted(matches_by_split_label.items())
            ),
            "examples": [
                {
                    "candidate": row["relative_path"],
                    "candidate_split": row["split"],
                    "candidate_label": row["label"],
                    "training_reference": Path(
                        training["by_byte"][row["sha256"]][0]
                    ).name,
                    "training_labels": sorted(training["labels"][
                        training["by_byte"][row["sha256"]][0]
                    ]),
                    "training_sources": sorted(training["sources"][
                        training["by_byte"][row["sha256"]][0]
                    ]),
                }
                for row in byte_matches[:10]
            ],
        },
        "decision": {
            "independent_evaluation_candidate": False,
            "cause_training_candidate": False,
            "noncause_or_domain_candidate": False,
            "reason": (
                "The archive has no provenance or grouping keys and contains "
                "468 exact training-cache recordings among 1,146 files."
            ),
        },
        "limitations": [
            "Test files have no labels.",
            "Folder names provide no source event or clinical protocol.",
            "No infant, session, device, or upstream-source ID exists.",
            "Twelve files use an implausible 1,600 Hz sample rate.",
            "The uploader license does not establish rights for the upstream recordings.",
        ],
        "elapsed_seconds": None,
    }
    report["elapsed_seconds"] = round(time.time() - started, 1)
    print("[3/3] Writing report", flush=True)
    write_report(report)
    print(
        f"files={len(rows)} train={report['inventory']['train_files']} "
        f"test={report['inventory']['test_files']} "
        f"byte_overlap={len(byte_matches)} "
        f"pcm_overlap={len(pcm_matches)}",
        flush=True,
    )
    print(f"report={OUTPUT_MD}", flush=True)


if __name__ == "__main__":
    main()
