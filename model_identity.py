"""Stable fingerprints for the components that produce classification scores."""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


SCORE_SCHEMA = "cry-agent-fused-cause-probabilities-v1"


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@lru_cache(maxsize=256)
def _file_sha256(path: str, stat_key: tuple[int, int, int, int]) -> str:
    """Hash a file, caching by a metadata key that includes ctime.

    mtime can be restored after an in-place rewrite, so it is not sufficient
    on its own.  ctime changes on every content or metadata update and cannot
    be set directly, which invalidates stale entries in practice.
    """
    del stat_key
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path: str | os.PathLike[str] | None) -> str | None:
    if not path:
        return None
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        return None
    stat = resolved.stat()
    stat_key = (
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )
    return _file_sha256(str(resolved), stat_key)


def score_stack_fingerprint(scenario, audio_classifier=None) -> str:
    """Hash model artifacts, effective settings, and score-producing code."""
    manifest: dict[str, Any] = {
        "schema": SCORE_SCHEMA,
        "scenario": {
            "name": scenario.name,
            "config_sha256": (
                file_sha256(getattr(scenario, "path", None))
                or _canonical_hash(getattr(scenario, "raw", {}))
            ),
            "classes": list(scenario.classes),
        },
        "score_code": {},
        "audio": None,
    }
    source_root = Path(__file__).resolve().parent
    for filename in (
        "audio_inference.py",
        "model_identity.py",
        "multimodal_signals.py",
        "pipeline.py",
        "scenario_engine.py",
    ):
        manifest["score_code"][filename] = file_sha256(
            source_root / filename
        )

    if audio_classifier is not None:
        identity_provider = getattr(
            audio_classifier, "scoring_identity", None
        )
        if not callable(identity_provider):
            return ""
        identity = identity_provider()
        artifacts = {}
        raw_artifacts = identity.get("artifacts") or {}
        for name, path in raw_artifacts.items():
            artifacts[name] = file_sha256(path)
        required = ("classifier", "label_encoder")
        if any(not artifacts.get(name) for name in required):
            return ""
        settings = identity.get("settings") or {}
        required_groups = []
        if settings.get("family_adapter_present"):
            required_groups.append(("family_adapter",))
        if settings.get("cry_gate_enabled"):
            gate_required = ["cry_gate"]
            for name in ("cry_gate_meta", "cry_gate_calibration"):
                if raw_artifacts.get(name):
                    gate_required.append(name)
            required_groups.append(tuple(gate_required))
        if settings.get("non_cry_gate_enabled"):
            required_groups.append((
                "non_cry_gate",
                "non_cry_gate_meta",
            ))
        if settings.get("ood_detector_enabled"):
            required_groups.append(("ood_detector",))
        if settings.get("noise_robust_cause_enabled"):
            required_groups.append((
                "noise_robust_cause",
                "noise_robust_label_encoder",
                "noise_robust_model_config",
            ))
        if any(
            not artifacts.get(name)
            for group in required_groups
            for name in group
        ):
            return ""
        manifest["audio"] = {
            "artifacts": artifacts,
            "settings": settings,
        }
    return f"sha256:{_canonical_hash(manifest)}"


def decision_stack_fingerprint(
    score_fingerprint: str,
    decision_model: str,
    judge_model: str = "",
) -> str:
    """Bind score artifacts to the final decision branch/model identifier."""
    if not score_fingerprint:
        return ""
    payload = {
        "schema": SCORE_SCHEMA,
        "score_stack": score_fingerprint,
        "decision_model": str(decision_model or ""),
        "judge_model": str(judge_model or ""),
    }
    return f"sha256:{_canonical_hash(payload)}"
