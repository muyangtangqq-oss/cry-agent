"""Audit the NotunKuriBD source collection without audio playback.

The public Dataverse dataset is a repackaged collection. This script reads
the archives directly, validates their checksums, computes byte and decoded-
PCM fingerprints for every WAV, and compares them with the current training
cache. It never opens an output audio device or writes raw audio into the
repository.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf


SOURCE_ROOT = Path(os.path.expanduser("~/cry-agent-data/notunkuribd"))
V1_ARCHIVE = SOURCE_ROOT / "NotunKuriBD_V1.0.zip"
FULL_ARCHIVE = SOURCE_ROOT / "NotunKuriBD_Dataset_and_Metadata.zip"
TRAINING_CACHE = Path(os.path.expanduser(
    "~/.cache/cry-agent/train8_peak_pain_v3_capped4.npz"
))
TRAINING_HASHES = Path(os.path.expanduser(
    "~/.cache/cry-agent/training_unique_hashes_v1.npz"
))
OUTPUT_JSON = Path("reports/notunkuribd_source_audit.json")
OUTPUT_MD = Path("reports/notunkuribd_source_audit.md")

ARCHIVES = {
    "v1": {
        "path": V1_ARCHIVE,
        "expected_size": 153_038_332,
        "expected_md5": "4fb0d8ea03de0c2c2663aba830cc3546",
        "expected_sha256": (
            "b3ec11843f2e1b9cd83ec90d662cf97bc527519ec68272921945fb921fa88dd9"
        ),
    },
    "full": {
        "path": FULL_ARCHIVE,
        "expected_size": 697_188_250,
        "expected_md5": "7aeef33bc5101b561b3276f983186878",
        "expected_sha256": (
            "52dcc482dedc0b0d9d746c161d692d7b2548658562deac9426901d0cdffed181"
        ),
    },
}

FULL_METADATA_PATH = "Merged Dataset and Metadata/metadata.csv"
FULL_INFO_PATH = "Merged Dataset and Metadata/Dataset Info.txt"

# These are filename families, not authoritative provenance claims.
DONATE_A_CRY_NAME = re.compile(
    r"-[0-9]+\.[0-9]+-[fm]-[0-9]+-[a-z]{2}\.wav$",
    re.IGNORECASE,
)
ANONYMOUS_NAME = re.compile(
    r"^anonymous[0-9]+_[BD]_[0-9]+\.wav$",
    re.IGNORECASE,
)
NUMERIC_BATCH_NAME = re.compile(r"^[0-9]{10}\.wav$")
SIMPLE_NAME = re.compile(r"^[0-9]{1,3}[a-z]?\.wav$", re.IGNORECASE)
DATED_NAME = re.compile(
    r"^[0-9]{2}-[0-9]{2}-[0-9]{4}[_ T-].*\.wav$",
    re.IGNORECASE,
)


def file_md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wav_fingerprints(payload):
    byte_sha256 = hashlib.sha256(payload).hexdigest()
    audio, sample_rate = sf.read(
        io.BytesIO(payload),
        dtype="float32",
        always_2d=False,
    )
    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    canonical = np.ascontiguousarray(audio, dtype="<f4")
    digest = hashlib.sha256()
    digest.update(str(int(sample_rate)).encode("ascii"))
    digest.update(b"\0")
    digest.update(canonical.tobytes())
    return {
        "sha256": byte_sha256,
        "pcm_sha256": digest.hexdigest(),
        "sample_rate": int(sample_rate),
        "frames": int(len(audio)),
        "duration_seconds": round(float(len(audio) / sample_rate), 6),
    }


def filename_family(filename):
    normalized = filename.casefold()
    if "sordo" in normalized or "sorda" in normalized:
        return "spanish_niño_sordo"
    if DONATE_A_CRY_NAME.search(filename):
        return "donate_a_cry_pattern"
    if ANONYMOUS_NAME.match(filename):
        return "anonymous_BD_sequence"
    if NUMERIC_BATCH_NAME.match(filename):
        return "ten_digit_numeric"
    if SIMPLE_NAME.match(filename):
        return "simple_numeric"
    if DATED_NAME.match(filename):
        return "date_named"
    return "other"


def archive_hash_audit(label, expected, progress_every=2_000):
    path = Path(expected["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    md5 = file_md5(path)
    sha256 = file_sha256(path)
    if size != expected["expected_size"]:
        raise ValueError(
            f"{label} size {size} != {expected['expected_size']}"
        )
    if md5 != expected["expected_md5"]:
        raise ValueError(
            f"{label} md5 {md5} != {expected['expected_md5']}"
        )
    if sha256 != expected["expected_sha256"]:
        raise ValueError(
            f"{label} sha256 {sha256} != {expected['expected_sha256']}"
        )

    records = []
    failures = []
    with zipfile.ZipFile(path) as archive:
        audio_infos = [
            info
            for info in archive.infolist()
            if not info.is_dir() and info.filename.lower().endswith(".wav")
        ]
        for index, info in enumerate(audio_infos, start=1):
            try:
                payload = archive.read(info)
                fingerprints = wav_fingerprints(payload)
            except Exception as error:
                failures.append({
                    "path": info.filename,
                    "error": repr(error),
                })
                continue
            parts = Path(info.filename).parts
            records.append({
                "path": info.filename,
                "filename": Path(info.filename).name,
                "folder": parts[-2] if len(parts) > 1 else "",
                "size": info.file_size,
                **fingerprints,
            })
            if index % progress_every == 0:
                print(
                    f"  {label}: fingerprinted "
                    f"{index}/{len(audio_infos)}",
                    flush=True,
                )
    return {
        "path": path,
        "size": size,
        "md5": md5,
        "sha256": sha256,
        "wav_entries": len(audio_infos),
        "records": records,
        "failures": failures,
    }


def duplicate_summary(records):
    byte_groups = defaultdict(list)
    pcm_groups = defaultdict(list)
    for index, row in enumerate(records):
        byte_groups[row["sha256"]].append(index)
        pcm_groups[row["pcm_sha256"]].append(index)
    byte_duplicates = [
        indices for indices in byte_groups.values() if len(indices) > 1
    ]
    pcm_duplicates = [
        indices for indices in pcm_groups.values() if len(indices) > 1
    ]

    def examples(groups):
        return [
            [records[index]["path"] for index in group]
            for group in groups[:10]
        ]

    return {
        "byte_duplicate_groups": len(byte_duplicates),
        "byte_duplicate_files": sum(map(len, byte_duplicates)),
        "pcm_duplicate_groups": len(pcm_duplicates),
        "pcm_duplicate_files": sum(map(len, pcm_duplicates)),
        "largest_byte_duplicate_group": max(
            (len(group) for group in byte_duplicates),
            default=1,
        ),
        "largest_pcm_duplicate_group": max(
            (len(group) for group in pcm_duplicates),
            default=1,
        ),
        "examples": examples(byte_duplicates or pcm_duplicates),
    }


def load_training_hashes():
    with np.load(TRAINING_CACHE, allow_pickle=True) as cache:
        cache_paths = sorted(set(cache["files"].astype(str)))
        by_basename = defaultdict(list)
        reference_labels = defaultdict(set)
        reference_sources = defaultdict(set)
        for path, label, source in zip(
            cache["files"].astype(str),
            cache["y"].astype(str),
            cache["sources"].astype(str),
        ):
            by_basename[Path(path).name].append(path)
            reference_labels[path].add(label)
            reference_sources[path].add(source)

    with np.load(TRAINING_HASHES, allow_pickle=True) as hashes:
        rows = {
            "files": hashes["files"].astype(str).tolist(),
            "sha256": hashes["sha256"].astype(str).tolist(),
            "pcm_sha256": hashes["pcm_sha256"].astype(str).tolist(),
        }
    if set(rows["files"]) != set(by_basename):
        raise ValueError(
            "training hash-cache filenames do not match the current "
            "training cache"
        )

    by_byte = defaultdict(list)
    by_pcm = defaultdict(list)
    for row in zip(
        rows["files"],
        rows["sha256"],
        rows["pcm_sha256"],
    ):
        for path in by_basename[row[0]]:
            by_byte[row[1]].append(path)
            by_pcm[row[2]].append(path)
    return {
        "paths": cache_paths,
        "basenames": set(by_basename),
        "byte_hashes": set(rows["sha256"]),
        "pcm_hashes": set(rows["pcm_sha256"]),
        "by_byte": by_byte,
        "by_pcm": by_pcm,
        "labels": reference_labels,
        "sources": reference_sources,
        "reference_recordings": len(cache_paths),
    }


def overlap_examples(records, training, limit=12):
    found = []
    for row in records:
        if row["sha256"] not in training["byte_hashes"]:
            continue
        references = training["by_byte"][row["sha256"]]
        reference = references[0]
        found.append({
            "candidate": row["path"],
            "training_reference": reference,
            "training_labels": sorted(
                training["labels"].get(reference, [])
            ),
            "training_sources": sorted(
                training["sources"].get(reference, [])
            ),
        })
        if len(found) == limit:
            break
    return found


def load_full_metadata(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        metadata_payload = archive.read(FULL_METADATA_PATH)
        info_text = archive.read(FULL_INFO_PATH).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(
        metadata_payload.decode("cp1252")
    )))
    if len(rows) != 28_104:
        raise ValueError(f"expected 28104 metadata rows, found {len(rows)}")
    names = [row["slice_file_name"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("metadata contains duplicate slice_file_name values")
    return rows, info_text


def summarize(
    records,
    metadata_rows,
    training,
    v1_byte_hashes,
    v1_pcm_hashes,
):
    rows_by_key = {
        (row["folder"], row["filename"]): row for row in records
    }
    metadata_keys = {
        (f"fold{int(row['fold'])}", row["slice_file_name"])
        for row in metadata_rows
    }
    if len(rows_by_key) != len(records):
        raise ValueError("archive contains duplicate fold/filename keys")
    missing_files = sorted(metadata_keys - set(rows_by_key))
    unexpected_files = sorted(set(rows_by_key) - metadata_keys)
    if missing_files or unexpected_files:
        raise ValueError(
            f"metadata/archive mismatch: missing={missing_files[:5]} "
            f"unexpected={unexpected_files[:5]}"
        )

    metadata_by_key = {
        (
            f"fold{int(row['fold'])}",
            row["slice_file_name"],
        ): row
        for row in metadata_rows
    }
    fold_rows = defaultdict(lambda: {
        "files": 0,
        "positive": 0,
        "negative": 0,
        "training_filename_matches": 0,
        "training_byte_matches": 0,
        "training_pcm_matches": 0,
        "v1_byte_matches": 0,
    })
    families = Counter()
    family_positive = Counter()
    sample_rates = Counter()
    for row in records:
        metadata = metadata_by_key[(row["folder"], row["filename"])]
        fold = int(metadata["fold"])
        label = metadata["class"]
        summary = fold_rows[fold]
        summary["files"] += 1
        summary["positive" if label == "yes" else "negative"] += 1
        summary["training_filename_matches"] += (
            row["filename"] in training["basenames"]
        )
        summary["training_byte_matches"] += (
            row["sha256"] in training["byte_hashes"]
        )
        summary["training_pcm_matches"] += (
            row["pcm_sha256"] in training["pcm_hashes"]
        )
        summary["v1_byte_matches"] += row["sha256"] in v1_byte_hashes
        family = filename_family(row["filename"])
        families[family] += 1
        if label == "yes":
            family_positive[family] += 1
        sample_rates[row["sample_rate"]] += 1

    return {
        "metadata_rows": len(metadata_rows),
        "metadata_unique_filenames": len({
            row["slice_file_name"] for row in metadata_rows
        }),
        "archive_wav_files": len(records),
        "missing_metadata_files": 0,
        "unexpected_audio_files": 0,
        "positive_asphyxia_files": sum(
            row["class"] == "yes" for row in metadata_rows
        ),
        "negative_files": sum(
            row["class"] == "no" for row in metadata_rows
        ),
        "folds": {
            str(fold): fold_rows[fold] for fold in sorted(fold_rows)
        },
        "filename_family_counts": dict(sorted(families.items())),
        "positive_filename_family_counts": dict(
            sorted(family_positive.items())
        ),
        "sample_rates": dict(sorted(sample_rates.items())),
        "training_filename_matches": sum(
            row["filename"] in training["basenames"] for row in records
        ),
        "training_byte_matches": sum(
            row["sha256"] in training["byte_hashes"] for row in records
        ),
        "training_pcm_matches": sum(
            row["pcm_sha256"] in training["pcm_hashes"] for row in records
        ),
        "v1_byte_matches": sum(
            row["sha256"] in v1_byte_hashes for row in records
        ),
        "v1_pcm_matches": sum(
            row["pcm_sha256"] in v1_pcm_hashes for row in records
        ),
    }


def write_report(
    v1_audit,
    full_audit,
    metadata_rows,
    metadata_info,
    training,
    v1_duplicates,
    full_duplicates,
    summary,
):
    v1_records = v1_audit["records"]
    full_records = full_audit["records"]
    v1_byte_hashes = {row["sha256"] for row in v1_records}
    v1_pcm_hashes = {row["pcm_sha256"] for row in v1_records}
    v1_training_byte = sum(
        row["sha256"] in training["byte_hashes"] for row in v1_records
    )
    v1_training_pcm = sum(
        row["pcm_sha256"] in training["pcm_hashes"] for row in v1_records
    )
    full_training_byte = sum(
        row["sha256"] in training["byte_hashes"] for row in full_records
    )
    full_training_pcm = sum(
        row["pcm_sha256"] in training["pcm_hashes"] for row in full_records
    )
    v1_full_byte = sum(
        row["sha256"] in v1_byte_hashes for row in full_records
    )
    v1_full_pcm = sum(
        row["pcm_sha256"] in v1_pcm_hashes for row in full_records
    )
    full_name_set = {row["filename"] for row in full_records}
    v1_full_names = sum(
        row["filename"] in full_name_set for row in v1_records
    )
    donate_names = sum(
        filename_family(row["filename"]) == "donate_a_cry_pattern"
        for row in v1_records
    )
    spanish_names = sum(
        filename_family(row["filename"]) == "spanish_niño_sordo"
        for row in v1_records
    )

    report = {
        "schema": "cry-agent-notunkuribd-source-audit-v1",
        "playback": "none",
        "scope": (
            "ZIP CRC verification, byte hashes, offline waveform decoding, "
            "decoded-PCM hashes, and metadata inventory. No output audio "
            "device was opened."
        ),
        "source": {
            "name": "NotunKuriBD V1.0 and merged metadata archive",
            "doi": "10.7910/DVN/A24KZU",
            "license": "CC0",
            "dataset_info": metadata_info.strip(),
            "label_semantics": (
                "Binary uploader-provided Asphyxia positive/negative labels. "
                "They are not cry-cause or clinical pain labels."
            ),
        },
        "reference": {
            "cache": str(TRAINING_CACHE),
            "hash_cache": str(TRAINING_HASHES),
            "unique_recordings": training["reference_recordings"],
        },
        "v1": {
            "archive_size": v1_audit["size"],
            "archive_md5": v1_audit["md5"],
            "archive_sha256": v1_audit["sha256"],
            "wav_entries": v1_audit["wav_entries"],
            "decoded_files": len(v1_records),
            "decode_failures": v1_audit["failures"],
            "duplicates": v1_duplicates,
            "training_byte_matches": v1_training_byte,
            "training_pcm_matches": v1_training_pcm,
            "full_archive_filename_matches": v1_full_names,
            "full_archive_byte_matches": v1_full_byte,
            "full_archive_pcm_matches": v1_full_pcm,
            "donate_a_cry_pattern_filenames": donate_names,
            "spanish_niño_sordo_filenames": spanish_names,
        },
        "full": {
            "archive_size": full_audit["size"],
            "archive_md5": full_audit["md5"],
            "archive_sha256": full_audit["sha256"],
            "wav_entries": full_audit["wav_entries"],
            "decoded_files": len(full_records),
            "decode_failures": full_audit["failures"],
            "duplicates": full_duplicates,
            "summary": summary,
            "training_filename_matches": summary[
                "training_filename_matches"
            ],
            "training_byte_matches": full_training_byte,
            "training_pcm_matches": full_training_pcm,
            "v1_byte_matches": v1_full_byte,
            "v1_pcm_matches": v1_full_pcm,
            "training_overlap_examples": overlap_examples(
                full_records, training
            ),
        },
        "grouping": {
            "metadata_fields": sorted(metadata_rows[0]),
            "available_grouping_fields": [],
            "grouped_validation_possible": False,
            "warning": (
                "The package provides only fold and binary label. It has no "
                "infant, recording-session, upstream-source, or source-hash "
                "field."
            ),
        },
        "decision": {
            "external_cause_validation_candidate": False,
            "independent_pain_validation_candidate": False,
            "cause_training_candidate": False,
            "reason": (
                "The archive is a merged repackage with explicit content "
                "overlap against the current training cache, mixed filename "
                "families, missing recording groups, and only an uploader "
                "Asphyxia binary label. Its CC0 distribution metadata does "
                "not establish the rights of every upstream recording."
            ),
        },
        "limitations": [
            "The binary Asphyxia label has no event-level cause or pain score.",
            "No infant, session, original-source, or source-hash field is supplied.",
            "Filename patterns show several unrelated collection families.",
            "The archive itself contains recordings already present in training.",
            "The negative class is an undefined mixture rather than a validated non-pain condition.",
            "The current production false-pain threshold remains unchanged.",
        ],
        "elapsed_seconds": None,
    }

    lines = [
        "# NotunKuriBD source audit",
        "",
        "No audio was played. ZIP entries were CRC-checked and decoded only",
        "for byte hashes, decoded-PCM hashes, and metadata inventory.",
        "",
        "- DOI: https://doi.org/10.7910/DVN/A24KZU",
        "- Distribution license: CC0",
        "- Labels: binary `Asphyxia (Positive)` and "
        "`Asphyxia (Negative)`",
        "- Grouping keys: none",
        "",
        "## Inventory and overlap",
        "",
        "| Item | V1 | Full archive |",
        "|---|---:|---:|",
        f"| WAV entries | {v1_audit['wav_entries']:,} | "
        f"{full_audit['wav_entries']:,} |",
        f"| Asphyxia positive | — | "
        f"{summary['positive_asphyxia_files']:,} |",
        f"| Asphyxia negative | — | "
        f"{summary['negative_files']:,} |",
        f"| Internal byte duplicates | "
        f"{v1_duplicates['byte_duplicate_files']:,} | "
        f"{full_duplicates['byte_duplicate_files']:,} |",
        f"| Internal decoded-PCM duplicates | "
        f"{v1_duplicates['pcm_duplicate_files']:,} | "
        f"{full_duplicates['pcm_duplicate_files']:,} |",
        f"| Exact training byte matches | {v1_training_byte:,} | "
        f"{full_training_byte:,} |",
        f"| Exact training PCM matches | {v1_training_pcm:,} | "
        f"{full_training_pcm:,} |",
        f"| Filename matches to training | — | "
        f"{summary['training_filename_matches']:,} |",
        f"| Exact byte matches to V1 | — | {v1_full_byte:,} |",
        f"| Exact PCM matches to V1 | — | {v1_full_pcm:,} |",
        "",
        f"V1 has {donate_names:,} filenames using a Donate-a-Cry-style",
        f"pattern and {spanish_names:,} filenames explicitly marked",
        "`niño/niña sordo`. The full archive has "
        f"{summary['filename_family_counts'].get('donate_a_cry_pattern', 0):,} "
        "Donate-a-Cry-pattern files and "
        f"{summary['filename_family_counts'].get('spanish_niño_sordo', 0):,} "
        "Spanish `sordo` files.",
        "",
        "## Fold composition",
        "",
        "| Fold | Positive | Negative | Files | Training byte matches |",
        "|---:|---:|---:|---:|---:|",
    ]
    for fold, values in summary["folds"].items():
        lines.append(
            f"| {fold} | {values['positive']:,} | "
            f"{values['negative']:,} | {values['files']:,} | "
            f"{values['training_byte_matches']:,} |"
        )
    lines.extend([
        "",
        "## Filename families",
        "",
        "| Family | All files | Positive |",
        "|---|---:|---:|",
    ])
    for family, count in summary["filename_family_counts"].items():
        lines.append(
            f"| {family} | {count:,} | "
            f"{summary['positive_filename_family_counts'].get(family, 0):,} |"
        )
    lines.extend([
        "",
        "These filename families are descriptive only. The package does not",
        "provide an authoritative upstream mapping.",
        "",
        "## Decision",
        "",
        "NotunKuriBD is rejected as independent cause or pain validation data",
        "and as training data. It is a merged collection: V1 already contains",
        "hundreds of exact recordings from the current training cache, the",
        "full archive inherits those files, and several unrelated filename",
        "families are mixed into one binary class.",
        "",
        "The `Asphyxia (Negative)` class is an undefined mixture, not a",
        "validated non-pain condition. There is also no infant or session key",
        "for grouped evaluation. The production false-pain threshold remains",
        "unchanged.",
        "",
        "V1 is fully contained in the full archive at the content level:",
        f"{v1_full_byte:,} of {len(v1_records):,} V1 files have an exact byte",
        f"match and {v1_full_pcm:,} have an exact decoded-PCM match. No raw",
        "audio was written to this repository.",
        "",
    ])
    return report, "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=OUTPUT_MD)
    args = parser.parse_args()
    started = time.time()

    print("[1/5] Verifying and fingerprinting V1", flush=True)
    v1_audit = archive_hash_audit("v1", ARCHIVES["v1"])
    if v1_audit["failures"]:
        raise RuntimeError(f"V1 decode failures: {v1_audit['failures'][:3]}")
    v1_duplicates = duplicate_summary(v1_audit["records"])

    print("[2/5] Verifying and fingerprinting full archive", flush=True)
    full_audit = archive_hash_audit("full", ARCHIVES["full"])
    if full_audit["failures"]:
        raise RuntimeError(
            f"full archive decode failures: "
            f"{full_audit['failures'][:3]}"
        )
    full_duplicates = duplicate_summary(full_audit["records"])

    print("[3/5] Loading training fingerprints", flush=True)
    training = load_training_hashes()

    print("[4/5] Checking metadata and provenance signals", flush=True)
    metadata_rows, metadata_info = load_full_metadata(FULL_ARCHIVE)
    summary = summarize(
        full_audit["records"],
        metadata_rows,
        training,
        {row["sha256"] for row in v1_audit["records"]},
        {row["pcm_sha256"] for row in v1_audit["records"]},
    )

    print("[5/5] Writing reports", flush=True)
    report, markdown = write_report(
        v1_audit,
        full_audit,
        metadata_rows,
        metadata_info,
        training,
        v1_duplicates,
        full_duplicates,
        summary,
    )
    report["elapsed_seconds"] = round(time.time() - started, 1)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(markdown, encoding="utf-8")

    print(
        f"v1_files={len(v1_audit['records'])} "
        f"full_files={len(full_audit['records'])} "
        f"v1_training_pcm={report['v1']['training_pcm_matches']} "
        f"full_training_pcm={report['full']['training_pcm_matches']}",
        flush=True,
    )
    print(f"report={args.output_md}", flush=True)


if __name__ == "__main__":
    main()
