"""Application bridge from pilot feedback events to family calibration."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from feedback_learning import (
    CLASSES,
    SCORE_SCHEMA,
    SYNTHETIC_MODEL_FINGERPRINT,
    CalibrationArtifact,
    FeedbackDataError,
    FeedbackStore,
    LearningConfig,
    LearningLoop,
    normalize_class_order,
    optional_model_fingerprint,
)


class FamilyFeedbackRuntime:
    """Mirror pilot event metadata into a versioned feedback-learning store.

    Audio paths are never copied into the feedback database. Only class
    probabilities, feedback labels, trust flags, and pseudonymous family IDs
    are used.
    """

    def __init__(self, pilot_store, root=None):
        self.pilot_store = pilot_store
        self.root = Path(
            os.path.expanduser(
                root
                or os.environ.get("CRY_AGENT_FEEDBACK_RUNTIME_DIR")
                or os.path.join(pilot_store.root, "feedback_learning")
            )
        ).resolve()
        self.store = FeedbackStore(self.root / "feedback.db")
        self.loop = LearningLoop(self.store, self.root / "artifacts")
        self.pilot_store.set_event_created_hook(self.sync_pilot_event)

    @staticmethod
    def sidecar_id(event_id: int) -> str:
        return f"pilot:{int(event_id)}"

    @staticmethod
    def _fallback_probabilities(
        predicted_cause: str, confidence: float
    ) -> dict[str, float]:
        confidence = max(0.0, min(1.0, float(confidence or 0.0)))
        remaining = max(1e-6, 1.0 - confidence)
        return {
            cause: (
                confidence
                if cause == predicted_cause
                else remaining / (len(CLASSES) - 1)
            )
            for cause in CLASSES
        }

    @staticmethod
    def _stored_probabilities(
        row: Mapping[str, Any],
    ) -> Mapping[str, float] | None:
        raw = row.get("probabilities_json")
        if raw:
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except json.JSONDecodeError:
                    raw = None
            if isinstance(raw, dict) and any(cause in raw for cause in CLASSES):
                return raw
        raw_signals = row.get("signals_json")
        if raw_signals:
            if isinstance(raw_signals, str):
                try:
                    raw_signals = json.loads(raw_signals)
                except json.JSONDecodeError:
                    raw_signals = None
            if isinstance(raw_signals, dict):
                for key in ("all_scores", "probabilities"):
                    candidate = raw_signals.get(key)
                    if isinstance(candidate, dict) and any(
                        cause in candidate for cause in CLASSES
                    ):
                        return candidate
        return None

    def _feedback_fields(
        self, row: Mapping[str, Any]
    ) -> tuple[str, str | None, float] | None:
        if row.get("feedback_ts") is None:
            return None
        if row.get("feedback_cause") == "unknown":
            return "unknown", None, 0.5
        if row.get("feedback_correct"):
            return "correct", row.get("cause"), 0.8
        actual_cause = row.get("feedback_cause")
        if actual_cause in CLASSES:
            return "wrong", str(actual_cause), 0.8
        return None

    def sync_pilot_event(self, event_id: int) -> str | None:
        sidecar_id = self.sidecar_id(event_id)
        row = self.pilot_store.get_event(event_id)
        if row is None:
            raise FeedbackDataError(f"unknown pilot event: {event_id}")
        family = self.pilot_store.get_family(str(row["family_id"]))
        if family is None or family["withdrawn"]:
            self.store.delete_event(sidecar_id)
            return None
        existing = self.store.get_event(sidecar_id)
        if existing is None:
            predicted_cause = str(row.get("cause") or "")
            if predicted_cause not in CLASSES:
                return None
            probabilities = self._stored_probabilities(row)
            if probabilities is None:
                probabilities = self._fallback_probabilities(
                    predicted_cause, float(row.get("confidence") or 0.0)
                )
            try:
                class_order = tuple(
                    json.loads(row.get("class_order_json") or "[]")
                )
            except (TypeError, json.JSONDecodeError):
                class_order = CLASSES
            class_order = normalize_class_order(class_order or CLASSES)
            self.store.add_event(
                family_id=str(row["family_id"]),
                predicted_cause=predicted_cause,
                probabilities=probabilities,
                model_version=str(row.get("model") or "pilot"),
                model_fingerprint=optional_model_fingerprint(
                    row.get("model_fingerprint")
                ),
                score_schema=str(
                    row.get("score_schema") or SCORE_SCHEMA
                ),
                class_order=class_order,
                occurred_at=float(row["ts"]),
                trusted=bool(row.get("trusted", True)),
                ood=bool(row.get("ood", False)),
                context={
                    "source": "pilot",
                    "pilot_event_id": int(event_id),
                },
                event_id=sidecar_id,
            )
        self.sync_feedback(event_id)
        return sidecar_id

    def sync_feedback(self, event_id: int) -> None:
        sidecar_id = self.sidecar_id(event_id)
        event = self.store.get_event(sidecar_id)
        if event is None:
            if self.sync_pilot_event(event_id) is None:
                return
            event = self.store.get_event(sidecar_id)
        row = self.pilot_store.get_event(event_id)
        if row is None:
            raise FeedbackDataError(f"unknown pilot event: {event_id}")
        feedback = self._feedback_fields(row)
        if feedback is None or event is None or event.feedback_status is not None:
            return
        status, actual_cause, parent_confidence = feedback
        self.store.record_feedback(
            sidecar_id,
            status=status,
            actual_cause=actual_cause,
            parent_confidence=parent_confidence,
        )

    def sync_all(self) -> dict[str, int]:
        synced = 0
        labeled = 0
        skipped = 0
        failed = 0
        purged_families = 0
        purged_events = 0
        with self.pilot_store._connect() as connection:
            withdrawn = [
                str(row["family_id"])
                for row in connection.execute(
                    "SELECT family_id FROM families WHERE withdrawn = 1"
                ).fetchall()
            ]
            event_ids = [
                int(row["id"])
                for row in connection.execute(
                    """
                    SELECT e.id
                    FROM events e
                    JOIN families f ON f.family_id = e.family_id
                    WHERE f.withdrawn = 0
                    ORDER BY e.id
                    """
                ).fetchall()
            ]
        for family_id in withdrawn:
            deleted = self.store.delete_family(family_id)
            if deleted:
                purged_families += 1
                purged_events += deleted
        if purged_families:
            self.loop.reset_artifacts()
        for event_id in event_ids:
            try:
                sidecar_id = self.sync_pilot_event(event_id)
                if sidecar_id is None:
                    skipped += 1
                    self.pilot_store.mark_feedback_synced(event_id)
                    continue
                self.pilot_store.mark_feedback_synced(event_id)
                synced += 1
                event = self.store.get_event(sidecar_id)
                if event and event.reliable_label() is not None:
                    labeled += 1
            except Exception as exc:
                failed += 1
                self.pilot_store.mark_feedback_sync_failed(event_id, exc)
        return {
            "synced": synced,
            "labeled": labeled,
            "skipped": skipped,
            "failed": failed,
            "purged_families": purged_families,
            "purged_events": purged_events,
        }

    def active_learning_candidates(self, limit: int = 20) -> list[dict[str, Any]]:
        self.sync_all()
        return self.store.active_learning_candidates(limit)

    def calibrate(
        self,
        probabilities: Mapping[str, float] | Sequence[float],
        family_id: str,
        *,
        model_version: str | None = None,
        model_fingerprint: str | None = None,
        score_schema: str | None = None,
        class_order: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        self.sync_all()
        artifact = CalibrationArtifact.load(
            self.loop.champion_path, missing_ok=True
        )
        base_values = (
            [float(probabilities.get(cause, 0.0)) for cause in CLASSES]
            if isinstance(probabilities, Mapping)
            else [float(value) for value in probabilities]
        )
        if len(base_values) != len(CLASSES):
            raise FeedbackDataError(
                f"expected {len(CLASSES)} probabilities"
            )
        compatible, compatibility_reason = artifact.compatible_with(
            model_version=model_version,
            model_fingerprint=model_fingerprint,
            score_schema=score_schema,
            class_order=class_order,
        )
        calibrated = artifact.apply(
            base_values,
            family_id,
            model_version=model_version,
            model_fingerprint=model_fingerprint,
            score_schema=score_schema,
            class_order=class_order,
        )
        selected_index = max(
            range(len(CLASSES)),
            key=lambda index: calibrated[index],
        )
        return {
            "active_version": int(artifact.version),
            "family_id": family_id,
            "base": {
                cause: round(value, 6)
                for cause, value in zip(CLASSES, base_values)
            },
            "calibrated": {
                cause: round(value, 6)
                for cause, value in zip(CLASSES, calibrated)
            },
            "selected_cause": CLASSES[selected_index],
            "family_support": int(
                artifact.family_support.get(family_id, 0)
            ),
            "compatibility": {
                "matched": compatible,
                "reason": compatibility_reason,
            },
        }

    @staticmethod
    def _smoke_config() -> LearningConfig:
        return LearningConfig(
            min_train_events=20,
            min_eval_events=8,
            min_families=2,
            require_pain_evaluation=False,
            require_family_disjoint_evaluation=False,
        )

    def run_cycle(
        self, *, profile: str = "safe-default", auto_promote: bool = False
    ) -> dict[str, Any]:
        self.sync_all()
        if profile == "synthetic-smoke":
            test_mode = os.environ.get(
                "CRY_AGENT_FEEDBACK_TEST_MODE", "0"
            ).strip().lower()
            if test_mode not in ("1", "true", "yes"):
                raise FeedbackDataError(
                    "synthetic-smoke is available only in feedback test mode"
                )
            self.loop.config = self._smoke_config()
        elif profile == "safe-default":
            self.loop.config = LearningConfig()
        else:
            raise FeedbackDataError(f"unknown learning profile: {profile}")
        report = self.loop.run_cycle(auto_promote=auto_promote)
        report["profile"] = profile
        return report

    def summary(self) -> dict[str, Any]:
        self.sync_all()
        artifact = CalibrationArtifact.load(
            self.loop.champion_path, missing_ok=True
        )
        payload = self.store.summary()
        payload.update(
            {
                "runtime_root": str(self.root),
                "active_artifact_version": artifact.version,
            }
        )
        return payload

    def learning_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        self.sync_all()
        return self.store.learning_runs(limit)

    def seed_test_data(
        self,
        *,
        events_per_family: int = 60,
        seed: int = 23,
    ) -> dict[str, int]:
        """Create synthetic pilot and feedback events without audio files."""
        rng = random.Random(seed)
        cycles = (
            ("fam_http_A", ("hungry", "discomfort", "sleepy", "lonely")),
            ("fam_http_B", ("hungry", "sleepy", "discomfort", "lonely")),
            ("fam_http_C", ("hungry", "lonely", "sleepy", "discomfort")),
        )
        counts = {
            "families": 0,
            "events": 0,
            "correct": 0,
            "wrong": 0,
            "unknown": 0,
            "pending": 0,
        }
        base_time = time.time() - events_per_family * 180
        for family_index, (family_id, cycle) in enumerate(cycles):
            if self.pilot_store.get_family(family_id) is None:
                self.pilot_store.add_family(
                    age_days=42,
                    audio_retention=False,
                    notes="synthetic full-app integration test",
                    family_id=family_id,
                )
                counts["families"] += 1
            for index in range(events_per_family):
                actual = cycle[index % len(cycle)]
                predicted = (
                    actual
                    if index % len(cycle) == 0
                    else cycle[(index % len(cycle) + 1) % len(cycle)]
                )
                probabilities = {cause: 0.015 for cause in CLASSES}
                probabilities[predicted] = 0.68
                probabilities[actual] += 0.20
                if index % 13 == 0 and actual != "pain":
                    probabilities["pain"] += 0.06
                total = sum(probabilities.values())
                probabilities = {
                    cause: value / total
                    for cause, value in probabilities.items()
                }
                result = SimpleNamespace(
                    cause=predicted,
                    confidence=max(probabilities.values()),
                    model="synthetic-full-app-v1",
                    model_fingerprint=SYNTHETIC_MODEL_FINGERPRINT,
                    score_schema=SCORE_SCHEMA,
                    class_order=CLASSES,
                    fused_cause=predicted,
                    fused_confidence=max(probabilities.values()),
                    audio_cause=predicted,
                    audio_confidence=max(probabilities.values()),
                    vision_cause=None,
                    vision_confidence=0.0,
                    escalated=False,
                    critical_override=False,
                    audio_ood=index % 19 == 0,
                    trusted=index % 17 != 0,
                    latency_ms=1.0,
                    scenario="baby_cry",
                    all_scores=probabilities,
                    per_signal={"synthetic": True},
                )
                event_id = self.pilot_store.log_result(
                    family_id,
                    result,
                    occurred_at=(
                        base_time
                        + family_index * 10000
                        + index * 60
                    ),
                )
                counts["events"] += 1
                if index % 7 == 0:
                    counts["pending"] += 1
                elif index % 11 == 0:
                    self.pilot_store.record_feedback(
                        event_id,
                        actual_cause="unknown",
                        correct=False,
                    )
                    self.sync_feedback(event_id)
                    counts["unknown"] += 1
                elif predicted == actual:
                    self.pilot_store.record_feedback(
                        event_id,
                        actual_cause=actual,
                        correct=True,
                    )
                    self.sync_feedback(event_id)
                    counts["correct"] += 1
                else:
                    self.pilot_store.record_feedback(
                        event_id,
                        actual_cause=actual,
                        correct=False,
                    )
                    self.sync_feedback(event_id)
                    counts["wrong"] += 1
        return counts
