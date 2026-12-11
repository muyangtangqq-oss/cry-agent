"""Source-disjointness contract for external environment challenges.

The environment regression suite is only meaningful if its source recordings
and background recordings never enter model training.  Keep the manifest
parsing and the reserved ESC-50 fold in one place so every trainer applies the
same exclusions.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path


CHALLENGE_MANIFEST = "manifests/environment_challenge_sources.json"
CHALLENGE_MANIFEST_SCHEMA = "cry-agent-external-challenge-sources-v1"
BACKGROUND_MANIFEST = "manifests/environment_regression_backgrounds.json"
BACKGROUND_MANIFEST_SCHEMA = (
    "cry-agent-environment-regression-backgrounds-v1"
)
ENVIRONMENT_REGRESSION_FOLDS = frozenset({1})
_HASH16 = re.compile(r"^[0-9a-f]{16}$")


def _resolve(path):
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def load_challenge_manifest(manifest_path=CHALLENGE_MANIFEST):
    """Load and validate the versioned external-challenge manifest."""
    path = _resolve(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"challenge source manifest is required: {path}"
        )
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise ValueError(f"{path}: manifest must be an object")
    if manifest.get("schema") != CHALLENGE_MANIFEST_SCHEMA:
        raise ValueError(
            f"{path}: unexpected schema {manifest.get('schema')!r}"
        )
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: manifest has no challenge files")
    normalized = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: files[{index}] must be an object")
        if row.get("kind") != "cry_mix":
            raise ValueError(
                f"{path}: files[{index}] has unsupported kind "
                f"{row.get('kind')!r}"
            )
        missing = [
            name
            for name in ("source_corpus", "source_file", "source_sha256_16")
            if not row.get(name)
        ]
        if missing:
            raise ValueError(
                f"{path}: files[{index}] missing fields {missing}"
            )
        source_file = str(row["source_file"]).strip()
        if not source_file or os.path.basename(source_file) != source_file:
            raise ValueError(
                f"{path}: files[{index}] source_file must be a basename"
            )
        digest = str(row["source_sha256_16"]).strip().lower()
        if not _HASH16.fullmatch(digest):
            raise ValueError(
                f"{path}: files[{index}] source_sha256_16 is not 16 hex chars"
            )
        normalized.append({
            "kind": "cry_mix",
            "source_corpus": str(row["source_corpus"]).strip(),
            "source_file": source_file,
            "source_sha256_16": digest,
        })
    return {"schema": CHALLENGE_MANIFEST_SCHEMA, "files": normalized}


def challenge_source_files(manifest_path=CHALLENGE_MANIFEST):
    """Return the basenames that must never enter training."""
    manifest = load_challenge_manifest(manifest_path)
    return {row["source_file"] for row in manifest["files"]}


def load_background_manifest(manifest_path=BACKGROUND_MANIFEST):
    """Load the exact ESC-50 recordings used by the environment suite."""
    path = _resolve(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"environment background manifest is required: {path}"
        )
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise ValueError(f"{path}: manifest must be an object")
    if manifest.get("schema") != BACKGROUND_MANIFEST_SCHEMA:
        raise ValueError(
            f"{path}: unexpected schema {manifest.get('schema')!r}"
        )
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: manifest has no background files")
    normalized = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: files[{index}] must be an object")
        if row.get("kind") != "background":
            raise ValueError(
                f"{path}: files[{index}] has unsupported kind "
                f"{row.get('kind')!r}"
            )
        missing = [
            name
            for name in (
                "source_corpus",
                "category",
                "source_file",
                "environment_file",
                "source_sha256_16",
            )
            if not row.get(name)
        ]
        if missing:
            raise ValueError(
                f"{path}: files[{index}] missing fields {missing}"
            )
        source_file = str(row["source_file"]).strip()
        if not source_file or os.path.basename(source_file) != source_file:
            raise ValueError(
                f"{path}: files[{index}] source_file must be a basename"
            )
        digest = str(row["source_sha256_16"]).strip().lower()
        if not _HASH16.fullmatch(digest):
            raise ValueError(
                f"{path}: files[{index}] source_sha256_16 is not 16 hex chars"
            )
        normalized.append({
            "kind": "background",
            "source_corpus": str(row["source_corpus"]).strip(),
            "category": str(row["category"]).strip(),
            "source_file": source_file,
            "environment_file": str(row["environment_file"]).strip(),
            "source_sha256_16": digest,
        })
    return {"schema": BACKGROUND_MANIFEST_SCHEMA, "files": normalized}


def environment_regression_background_files(
    manifest_path=BACKGROUND_MANIFEST,
):
    manifest = load_background_manifest(manifest_path)
    return {row["source_file"] for row in manifest["files"]}


def environment_regression_background_names(
    manifest_path=BACKGROUND_MANIFEST,
):
    """Return every basename a reserved background can appear under.

    The ESC-50 corpus uses numeric source names, while the gate-mic collector
    writes ``noise_<category>.wav`` and imported extras may use
    ``<category>.wav``.  All of these aliases must be excluded from training.
    """
    manifest = load_background_manifest(manifest_path)
    names = set()
    for row in manifest["files"]:
        category = row["category"]
        names.update({
            row["source_file"],
            row["environment_file"],
            category,
            f"{category}.wav",
            f"noise_{category}.wav",
        })
    return names


def validate_background_sources(
    source_root, manifest_path=BACKGROUND_MANIFEST
):
    """Verify the local ESC-50 copies against the background manifest."""
    manifest = load_background_manifest(manifest_path)
    root = _resolve(source_root)
    if not root.is_dir():
        raise FileNotFoundError(f"background source root not found: {root}")
    for row in manifest["files"]:
        candidates = [
            root / row["source_file"],
            root / f"{row['category']}.wav",
        ]
        path = next((candidate for candidate in candidates
                     if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(
                "environment background is missing from source root: "
                f"{row['source_file']} under {root}"
            )
        actual = file_sha256_16(path)
        if actual != row["source_sha256_16"]:
            raise ValueError(
                "environment background hash mismatch: "
                f"{path} is {actual}, manifest says "
                f"{row['source_sha256_16']}"
            )
    return manifest


def strip_source_prefix(filename):
    """Strip the gate-mic source prefixes before comparing a basename."""
    name = os.path.basename(os.fspath(filename))
    for prefix in ("cry_", "neg_", "mic_", "noise_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def is_challenge_source_name(name, excluded=None):
    excluded = excluded or challenge_source_files()
    basename = os.path.basename(os.fspath(name))
    return basename in excluded or strip_source_prefix(basename) in excluded


def file_sha256_16(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def validate_challenge_sources(
    source_root,
    manifest_path=CHALLENGE_MANIFEST,
    *,
    require_present=True,
):
    """Fail closed if a manifest source is missing or its hash changed.

    ``source_root`` is the training corpus root (for example the Donate
    directory).  When ``require_present`` is true every manifest source must
    be present there; otherwise a typo in the manifest would silently leave
    the recording in training.  Clean subsets and caches built after applying
    the exclusions may omit those sources; their present matches are still
    hash-checked.
    """
    manifest = load_challenge_manifest(manifest_path)
    root = _resolve(source_root)
    if not root.is_dir():
        raise FileNotFoundError(f"challenge source root not found: {root}")
    found = {}
    for directory, _, filenames in os.walk(root):
        for filename in filenames:
            found.setdefault(filename, []).append(
                os.path.join(directory, filename)
            )
    for row in manifest["files"]:
        paths = found.get(row["source_file"])
        if not paths:
            if require_present:
                raise FileNotFoundError(
                    "challenge source is missing from training root: "
                    f"{row['source_file']} under {root}"
                )
            continue
        for path in paths:
            actual = file_sha256_16(path)
            if actual != row["source_sha256_16"]:
                raise ValueError(
                    "challenge source hash mismatch: "
                    f"{path} is {actual}, manifest says "
                    f"{row['source_sha256_16']}"
                )
    return manifest


def is_reserved_training_source(name, challenge_files=None):
    """Check both challenge cry sources and reserved regression backgrounds."""
    challenge = challenge_files or challenge_source_files()
    backgrounds = environment_regression_background_names()
    return (
        is_challenge_source_name(name, challenge)
        or strip_source_prefix(name) in backgrounds
    )


def validate_challenge_paths(paths, manifest_path=CHALLENGE_MANIFEST):
    """Validate any cached source path that matches the manifest."""
    manifest = load_challenge_manifest(manifest_path)
    by_name = {}
    for path in paths:
        by_name.setdefault(os.path.basename(os.fspath(path)), []).append(path)
    for row in manifest["files"]:
        for path in by_name.get(row["source_file"], []):
            actual = file_sha256_16(path)
            if actual != row["source_sha256_16"]:
                raise ValueError(
                    "challenge source hash mismatch: "
                    f"{path} is {actual}, manifest says "
                    f"{row['source_sha256_16']}"
                )
    return manifest
