"""Feedback-driven family calibration and offline learning-loop prototype.

This module is intentionally self-contained.  It operates only on stored model
probabilities and parent feedback.  It never opens, decodes, copies, or plays
an audio file.

The production integration point is deliberately narrow:

* persist the classifier's complete class-probability vector with each event;
* record one parent response as ``correct``, ``wrong``, or ``unknown``;
* schedule ``LearningLoop.run_cycle()`` as a batch job;
* promote a new calibration artifact only after a chronological shadow test
  passes the configured safety gates.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sqlite3
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote


CLASSES: tuple[str, ...] = (
    "burp",
    "discomfort",
    "hungry",
    "lonely",
    "pain",
    "sleepy",
    "startle",
    "temperature",
)
SCORE_SCHEMA = "cry-agent-fused-cause-probabilities-v1"
SYNTHETIC_MODEL_FINGERPRINT = f"sha256:{'c' * 64}"
FEEDBACK_STATUSES = frozenset(("correct", "wrong", "unknown"))


class FeedbackDataError(ValueError):
    """Raised when feedback or probability data is invalid."""


def normalize_class_order(class_order: Sequence[str]) -> tuple[str, ...]:
    ordered_classes = tuple(str(value) for value in class_order)
    if set(ordered_classes) != set(CLASSES) or len(ordered_classes) != len(CLASSES):
        raise FeedbackDataError(
            f"class order must contain exactly: {list(CLASSES)}"
        )
    return ordered_classes


def validate_model_fingerprint(model_fingerprint: str | None) -> str:
    fingerprint = str(model_fingerprint or "").strip()
    prefix = "sha256:"
    digest = fingerprint.removeprefix(prefix)
    if (
        not fingerprint.startswith(prefix)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise FeedbackDataError(
            "model_fingerprint must be a sha256:<64 lowercase hex> digest"
        )
    return fingerprint


def optional_model_fingerprint(model_fingerprint: str | None) -> str:
    """Treat legacy or malformed stored fingerprints as unavailable."""
    if not str(model_fingerprint or "").strip():
        return ""
    try:
        return validate_model_fingerprint(model_fingerprint)
    except FeedbackDataError:
        return ""


def compatibility_contract(
    model_version: str,
    *,
    score_schema: str = SCORE_SCHEMA,
    class_order: Sequence[str] = CLASSES,
    model_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Build the compatibility key used by training and artifact application."""
    ordered_classes = normalize_class_order(class_order)
    schema = str(score_schema or SCORE_SCHEMA)
    version = str(model_version or "unknown")
    fingerprint = validate_model_fingerprint(model_fingerprint)
    return {
        "model_version": version,
        "model_fingerprint": fingerprint,
        "score_schema": schema,
        "class_order": ordered_classes,
    }


def _now() -> float:
    return time.time()


def _iso_utc(timestamp: float | None = None) -> str:
    value = time.time() if timestamp is None else timestamp
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(value))


def _family_initial(family_id: str) -> str:
    """Return a non-sensitive terminal marker for preview output."""
    return family_id[-1:] or "?"


def _normalize_probabilities(
    probabilities: Mapping[str, float] | Sequence[float],
    classes: Sequence[str] = CLASSES,
    *,
    allow_missing: bool = True,
) -> list[float]:
    classes = tuple(str(value) for value in classes)
    if isinstance(probabilities, Mapping):
        values = []
        for cause in classes:
            raw = probabilities.get(cause, 0.0)
            try:
                values.append(float(raw))
            except (TypeError, ValueError) as exc:
                raise FeedbackDataError(
                    f"invalid probability for {cause}: {raw!r}"
                ) from exc
    else:
        values = [float(value) for value in probabilities]
        if len(values) != len(classes):
            raise FeedbackDataError(
                f"expected {len(classes)} probabilities, got {len(values)}"
            )
    if not allow_missing and not any(values):
        raise FeedbackDataError("at least one probability must be positive")
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise FeedbackDataError("probabilities must be finite and non-negative")
    total = sum(values)
    if total <= 0:
        raise FeedbackDataError("probabilities must have a positive sum")
    return [value / total for value in values]


def _normalize_row(row: Sequence[float]) -> list[float]:
    values = [max(float(value), 0.0) for value in row]
    total = sum(values)
    if total <= 0:
        return [1.0 / len(values)] * len(values)
    return [value / total for value in values]


def _identity_matrix(size: int) -> list[list[float]]:
    return [
        [1.0 if row == column else 0.0 for column in range(size)]
        for row in range(size)
    ]


def _argmax(values: Sequence[float]) -> int:
    return max(range(len(values)), key=lambda index: values[index])


def _predicted_label(probabilities: Sequence[float], classes: Sequence[str]) -> str:
    return str(classes[_argmax(probabilities)])


@dataclass(frozen=True)
class EventRecord:
    event_id: str
    family_id: str
    occurred_at: float
    predicted_cause: str
    probabilities: tuple[float, ...]
    confidence: float
    margin: float
    model_version: str
    model_fingerprint: str = ""
    score_schema: str = SCORE_SCHEMA
    class_order: tuple[str, ...] = CLASSES
    trusted: bool = True
    ood: bool = False
    context: dict[str, Any] = field(default_factory=dict)
    feedback_status: str | None = None
    actual_cause: str | None = None
    parent_confidence: float | None = None
    feedback_at: float | None = None

    def reliable_label(self) -> str | None:
        if self.feedback_status == "correct":
            return self.predicted_cause
        if self.feedback_status == "wrong" and self.actual_cause in CLASSES:
            return self.actual_cause
        return None

    def compatibility(self) -> dict[str, Any]:
        return compatibility_contract(
            self.model_version,
            score_schema=self.score_schema,
            class_order=self.class_order,
            model_fingerprint=self.model_fingerprint,
        )

    def feedback_weight(self, correct_weight: float = 0.75) -> float:
        label = self.reliable_label()
        if label is None:
            return 0.0
        base = correct_weight if self.feedback_status == "correct" else 1.0
        parent_confidence = (
            1.0 if self.parent_confidence is None else self.parent_confidence
        )
        return max(0.0, min(1.0, parent_confidence)) * base


class FeedbackStore:
    """SQLite event and feedback store used by the isolated prototype."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self, *, readonly: bool = False) -> sqlite3.Connection:
        if readonly:
            uri = f"file:{quote(str(self.path))}?mode=ro"
            connection = sqlite3.connect(uri, uri=True)
        else:
            connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS families (
                    family_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    family_id TEXT NOT NULL,
                    occurred_at REAL NOT NULL,
                    predicted_cause TEXT NOT NULL,
                    probabilities_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    margin REAL NOT NULL,
                    model_version TEXT NOT NULL,
                    model_fingerprint TEXT NOT NULL DEFAULT '',
                    score_schema TEXT NOT NULL DEFAULT '',
                    class_order_json TEXT NOT NULL DEFAULT '[]',
                    trusted INTEGER NOT NULL DEFAULT 1,
                    ood INTEGER NOT NULL DEFAULT 0,
                    context_json TEXT NOT NULL DEFAULT '{}',
                    feedback_status TEXT,
                    actual_cause TEXT,
                    parent_confidence REAL,
                    feedback_at REAL,
                    FOREIGN KEY (family_id) REFERENCES families(family_id)
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_events_family_time
                    ON events(family_id, occurred_at);
                CREATE INDEX IF NOT EXISTS idx_feedback_events_feedback
                    ON events(feedback_status, occurred_at);
                CREATE TABLE IF NOT EXISTS learning_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    decision TEXT NOT NULL,
                    promoted INTEGER NOT NULL,
                    champion_version INTEGER NOT NULL,
                    candidate_version INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL,
                    reasons_json TEXT NOT NULL
                );
                """
            )
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(events)")
            }
            if "model_fingerprint" not in columns:
                connection.execute(
                    "ALTER TABLE events ADD COLUMN "
                    "model_fingerprint TEXT NOT NULL DEFAULT ''"
                )
            if "score_schema" not in columns:
                connection.execute(
                    "ALTER TABLE events ADD COLUMN "
                    "score_schema TEXT NOT NULL DEFAULT ''"
                )
            if "class_order_json" not in columns:
                connection.execute(
                    "ALTER TABLE events ADD COLUMN "
                    "class_order_json TEXT NOT NULL DEFAULT '[]'"
                )

    def add_event(
        self,
        *,
        family_id: str,
        predicted_cause: str,
        probabilities: Mapping[str, float] | Sequence[float],
        model_version: str = "prototype-base",
        model_fingerprint: str | None = None,
        score_schema: str = SCORE_SCHEMA,
        class_order: Sequence[str] = CLASSES,
        occurred_at: float | None = None,
        trusted: bool = True,
        ood: bool = False,
        context: Mapping[str, Any] | None = None,
        event_id: str | None = None,
    ) -> str:
        family_id = str(family_id).strip()
        if not family_id:
            raise FeedbackDataError("family_id is required")
        if predicted_cause not in CLASSES:
            raise FeedbackDataError(f"unknown predicted cause: {predicted_cause}")
        normalized = _normalize_probabilities(probabilities)
        ranked = sorted(normalized, reverse=True)
        confidence = ranked[0]
        margin = ranked[0] - ranked[1]
        ordered_classes = normalize_class_order(class_order)
        schema = str(score_schema or SCORE_SCHEMA)
        if model_fingerprint:
            contract = compatibility_contract(
                model_version,
                score_schema=schema,
                class_order=ordered_classes,
                model_fingerprint=model_fingerprint,
            )
            stored_fingerprint = contract["model_fingerprint"]
            stored_schema = contract["score_schema"]
            stored_classes = contract["class_order"]
        else:
            stored_fingerprint = ""
            stored_schema = schema
            stored_classes = ordered_classes
        event_id = event_id or f"evt_{uuid.uuid4().hex}"
        with self._connect() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO families (family_id, created_at) "
                "VALUES (?, ?)",
                (family_id, _now()),
            )
            connection.execute(
                """
                INSERT INTO events (
                    event_id, family_id, occurred_at, predicted_cause,
                    probabilities_json, confidence, margin, model_version,
                    model_fingerprint, score_schema, class_order_json,
                    trusted, ood, context_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    family_id,
                    _now() if occurred_at is None else float(occurred_at),
                    predicted_cause,
                    json.dumps(
                        {
                            cause: round(value, 8)
                            for cause, value in zip(CLASSES, normalized)
                        },
                        separators=(",", ":"),
                    ),
                    confidence,
                    margin,
                    str(model_version or "unknown"),
                    stored_fingerprint,
                    stored_schema,
                    json.dumps(
                        list(stored_classes), separators=(",", ":")
                    ),
                    int(bool(trusted)),
                    int(bool(ood)),
                    json.dumps(dict(context or {}), separators=(",", ":")),
                ),
            )
        return event_id

    def record_feedback(
        self,
        event_id: str,
        *,
        status: str,
        actual_cause: str | None = None,
        parent_confidence: float = 1.0,
        allow_partial_wrong: bool = False,
    ) -> None:
        if status not in FEEDBACK_STATUSES:
            raise FeedbackDataError(f"unsupported feedback status: {status}")
        parent_confidence = float(parent_confidence)
        if not math.isfinite(parent_confidence) or not (
            0.0 <= parent_confidence <= 1.0
        ):
            raise FeedbackDataError("parent_confidence must be between 0 and 1")
        with self._connect() as connection:
            row = connection.execute(
                "SELECT predicted_cause, feedback_status FROM events "
                "WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            if row is None:
                raise FeedbackDataError(f"unknown event: {event_id}")
            if row["feedback_status"] is not None:
                raise FeedbackDataError(
                    f"feedback already recorded for event: {event_id}"
                )
            if status == "correct":
                actual_cause = row["predicted_cause"]
            elif status == "unknown":
                actual_cause = None
            else:
                actual_cause = (
                    None if actual_cause is None else str(actual_cause).strip()
                )
                if actual_cause in (None, "", "unknown"):
                    if not allow_partial_wrong:
                        raise FeedbackDataError(
                            "wrong feedback requires a concrete actual_cause"
                        )
                    actual_cause = None
                elif actual_cause not in CLASSES:
                    raise FeedbackDataError(
                        f"unknown actual cause: {actual_cause}"
                    )
                elif actual_cause == row["predicted_cause"]:
                    raise FeedbackDataError(
                        "wrong feedback must differ from the prediction"
                    )
            connection.execute(
                """
                UPDATE events
                SET feedback_status = ?, actual_cause = ?,
                    parent_confidence = ?, feedback_at = ?
                WHERE event_id = ?
                """,
                (
                    status,
                    actual_cause,
                    parent_confidence,
                    _now(),
                    event_id,
                ),
            )

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> EventRecord:
        probabilities_by_class = json.loads(row["probabilities_json"])
        probabilities = tuple(
            float(probabilities_by_class.get(cause, 0.0))
            for cause in CLASSES
        )
        model_version = str(row["model_version"])
        try:
            stored_order = tuple(json.loads(row["class_order_json"] or "[]"))
        except (TypeError, json.JSONDecodeError):
            stored_order = ()
        class_order = normalize_class_order(stored_order or CLASSES)
        model_fingerprint = optional_model_fingerprint(
            row["model_fingerprint"]
        )
        return EventRecord(
            event_id=str(row["event_id"]),
            family_id=str(row["family_id"]),
            occurred_at=float(row["occurred_at"]),
            predicted_cause=str(row["predicted_cause"]),
            probabilities=probabilities,
            confidence=float(row["confidence"]),
            margin=float(row["margin"]),
            model_version=model_version,
            model_fingerprint=model_fingerprint,
            score_schema=str(row["score_schema"] or SCORE_SCHEMA),
            class_order=class_order,
            trusted=bool(row["trusted"]),
            ood=bool(row["ood"]),
            context=json.loads(row["context_json"] or "{}"),
            feedback_status=row["feedback_status"],
            actual_cause=row["actual_cause"],
            parent_confidence=row["parent_confidence"],
            feedback_at=row["feedback_at"],
        )

    def list_events(
        self,
        *,
        family_id: str | None = None,
        reliable_only: bool = False,
        pending_only: bool = False,
    ) -> list[EventRecord]:
        clauses: list[str] = []
        parameters: list[Any] = []
        if family_id is not None:
            clauses.append("family_id = ?")
            parameters.append(family_id)
        if reliable_only:
            clauses.append(
                "(feedback_status = 'correct' OR "
                "(feedback_status = 'wrong' AND actual_cause IS NOT NULL))"
            )
        if pending_only:
            clauses.append("feedback_status IS NULL")
        query = "SELECT * FROM events"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY occurred_at, event_id"
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [self._row_to_event(row) for row in rows]

    def get_event(self, event_id: str) -> EventRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
        return None if row is None else self._row_to_event(row)

    def delete_event(self, event_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM events WHERE event_id = ?", (event_id,)
            )
            return cursor.rowcount > 0

    def delete_family(self, family_id: str) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM events WHERE family_id = ?", (family_id,)
            )
            deleted = cursor.rowcount
            connection.execute(
                "DELETE FROM families WHERE family_id = ?", (family_id,)
            )
            return int(deleted)

    def active_learning_candidates(self, limit: int = 20) -> list[dict[str, Any]]:
        events = self.list_events(pending_only=True)
        ranked = []
        for event in events:
            pilot_event_id = event.context.get("pilot_event_id")
            if not isinstance(pilot_event_id, int):
                pilot_event_id = None
            uncertainty = (1.0 - event.confidence) + (1.0 - event.margin)
            if not event.trusted:
                uncertainty += 0.25
            if event.ood:
                uncertainty += 0.25
            if not event.model_fingerprint:
                uncertainty += 0.25
            reasons = []
            if event.confidence < 0.60:
                reasons.append("low_confidence")
            if event.margin < 0.15:
                reasons.append("close_classes")
            if not event.trusted:
                reasons.append("low_trust")
            if event.ood:
                reasons.append("ood")
            if not event.model_fingerprint:
                reasons.append("unverified_model_fingerprint")
            ranked.append(
                {
                    "event_id": event.event_id,
                    "pilot_event_id": pilot_event_id,
                    "family_id": event.family_id,
                    "predicted_cause": event.predicted_cause,
                    "confidence": round(event.confidence, 4),
                    "margin": round(event.margin, 4),
                    "priority": round(uncertainty, 4),
                    "reasons": reasons or ["targeted_confirmation"],
                }
            )
        ranked.sort(
            key=lambda item: (
                -item["priority"],
                item["family_id"],
                item["event_id"],
            )
        )
        return ranked[: max(0, int(limit))]

    def summary(self) -> dict[str, Any]:
        with self._connect() as connection:
            events = connection.execute(
                "SELECT COUNT(*) AS n FROM events"
            ).fetchone()["n"]
            feedback = connection.execute(
                "SELECT COUNT(*) AS n FROM events "
                "WHERE feedback_status IS NOT NULL"
            ).fetchone()["n"]
            reliable = connection.execute(
                "SELECT COUNT(*) AS n FROM events WHERE "
                "feedback_status = 'correct' OR "
                "(feedback_status = 'wrong' AND actual_cause IS NOT NULL)"
            ).fetchone()["n"]
            families = connection.execute(
                "SELECT COUNT(DISTINCT family_id) AS n FROM events"
            ).fetchone()["n"]
            decisions = connection.execute(
                "SELECT decision, COUNT(*) AS n FROM learning_runs "
                "GROUP BY decision ORDER BY decision"
            ).fetchall()
        return {
            "database": str(self.path),
            "events": int(events),
            "feedback": int(feedback),
            "reliable_feedback": int(reliable),
            "families": int(families),
            "learning_runs": {
                str(row["decision"]): int(row["n"]) for row in decisions
            },
        }

    def add_learning_run(
        self,
        *,
        decision: str,
        promoted: bool,
        champion_version: int,
        candidate_version: int,
        metrics: Mapping[str, Any],
        reasons: Sequence[str],
    ) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO learning_runs (
                    created_at, decision, promoted, champion_version,
                    candidate_version, metrics_json, reasons_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _now(),
                    decision,
                    int(bool(promoted)),
                    int(champion_version),
                    int(candidate_version),
                    json.dumps(metrics, sort_keys=True),
                    json.dumps(list(reasons)),
                ),
            )
            return int(cursor.lastrowid)

    def learning_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, created_at, decision, promoted,
                       champion_version, candidate_version,
                       metrics_json, reasons_json
                FROM learning_runs
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "created_at": _iso_utc(float(row["created_at"])),
                "decision": str(row["decision"]),
                "promoted": bool(row["promoted"]),
                "champion_version": int(row["champion_version"]),
                "candidate_version": int(row["candidate_version"]),
                "metrics": json.loads(row["metrics_json"]),
                "reasons": json.loads(row["reasons_json"]),
            }
            for row in rows
        ]


def import_pilot_database(
    source_path: str | os.PathLike[str],
    store: FeedbackStore,
) -> dict[str, int]:
    """Read a pilot SQLite database without touching retained audio.

    The importer reads only event metadata and feedback labels.  It is useful
    for evaluating the prototype against already collected pilot feedback.
    Audio paths are deliberately ignored.
    """
    source = Path(source_path).expanduser().resolve()
    if not source.exists():
        raise FeedbackDataError(f"pilot database does not exist: {source}")
    uri = f"file:{quote(str(source))}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    stats = Counter()
    try:
        event_columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(events)")
        }

        def optional_column(name: str) -> str:
            return name if name in event_columns else f"NULL AS {name}"

        withdrawn = {
            str(row["family_id"])
            for row in connection.execute(
                "SELECT family_id FROM families WHERE withdrawn = 1"
            )
        }
        rows = connection.execute(
            f"""
            SELECT id, family_id, ts, cause, confidence, model, trusted, ood,
                   signals_json, feedback_cause, feedback_correct, feedback_ts,
                   {optional_column("probabilities_json")},
                   {optional_column("model_fingerprint")},
                   {optional_column("score_schema")},
                   {optional_column("class_order_json")}
            FROM events ORDER BY ts, id
            """
        ).fetchall()
        for row in rows:
            family_id = str(row["family_id"])
            if family_id in withdrawn:
                stats["skipped_withdrawn"] += 1
                continue
            predicted = str(row["cause"] or "")
            if predicted not in CLASSES:
                stats["skipped_invalid_prediction"] += 1
                continue
            score_schema = str(row["score_schema"] or SCORE_SCHEMA)
            if score_schema != SCORE_SCHEMA:
                stats["skipped_incompatible_contract"] += 1
                continue
            try:
                class_order = normalize_class_order(
                    tuple(json.loads(row["class_order_json"] or "[]"))
                    or CLASSES
                )
            except (TypeError, ValueError, json.JSONDecodeError):
                stats["skipped_incompatible_contract"] += 1
                continue
            model_fingerprint = optional_model_fingerprint(
                row["model_fingerprint"]
            )

            score_map = None
            try:
                stored_probabilities = json.loads(
                    row["probabilities_json"] or "{}"
                )
            except (TypeError, json.JSONDecodeError):
                stored_probabilities = {}
            if (
                isinstance(stored_probabilities, dict)
                and any(cause in stored_probabilities for cause in CLASSES)
            ):
                score_map = stored_probabilities
            raw_signals = row["signals_json"]
            try:
                signals = json.loads(raw_signals or "{}")
            except (TypeError, json.JSONDecodeError):
                signals = {}
            if score_map is None:
                raw_probabilities = (
                    signals.get("probabilities")
                    or signals.get("all_scores")
                    or {}
                )
                if (
                    isinstance(raw_probabilities, dict)
                    and any(cause in raw_probabilities for cause in CLASSES)
                ):
                    score_map = raw_probabilities
            if score_map is not None:
                probabilities = _normalize_probabilities(score_map)
                stats["imported_full_probabilities"] += 1
            else:
                confidence = max(
                    0.0, min(1.0, float(row["confidence"] or 0.0))
                )
                remaining = max(1e-6, 1.0 - confidence)
                probabilities = [
                    confidence if cause == predicted else remaining
                    / (len(CLASSES) - 1)
                    for cause in CLASSES
                ]
                probabilities = _normalize_probabilities(probabilities)
                stats["imported_fallback_probabilities"] += 1
            event_id = f"pilot:{int(row['id'])}"
            store.add_event(
                family_id=family_id,
                predicted_cause=predicted,
                probabilities=probabilities,
                model_version=str(row["model"] or "pilot"),
                model_fingerprint=model_fingerprint,
                score_schema=score_schema,
                class_order=class_order,
                occurred_at=float(row["ts"]),
                trusted=bool(row["trusted"]),
                ood=bool(row["ood"]),
                event_id=event_id,
            )
            if row["feedback_ts"] is None:
                stats["imported_unlabeled"] += 1
                continue
            if row["feedback_cause"] == "unknown":
                status = "unknown"
            elif row["feedback_correct"]:
                status = "correct"
            else:
                status = "wrong"
            try:
                store.record_feedback(
                    event_id,
                    status=status,
                    actual_cause=row["feedback_cause"],
                    parent_confidence=0.8,
                )
                stats[f"imported_{status}"] += 1
            except FeedbackDataError:
                stats["skipped_invalid_feedback"] += 1
    finally:
        connection.close()
    return dict(stats)


def _fit_transition(
    events: Iterable[EventRecord],
    *,
    prior: Sequence[Sequence[float]],
    prior_strength: float,
    correct_weight: float,
    family_balanced: bool = False,
) -> tuple[list[list[float]], int]:
    counts = [
        [max(0.0, float(value)) * prior_strength for value in row]
        for row in prior
    ]
    support = 0
    causes = {cause: index for index, cause in enumerate(CLASSES)}
    materialized = list(events)
    family_totals: dict[str, float] = defaultdict(float)
    if family_balanced:
        for event in materialized:
            if event.reliable_label() is not None:
                family_totals[event.family_id] += event.feedback_weight(
                    correct_weight
                )
    for event in materialized:
        label = event.reliable_label()
        weight = event.feedback_weight(correct_weight)
        if label is None or weight <= 0:
            continue
        if family_balanced:
            weight /= max(family_totals[event.family_id], 1e-12)
        # Calibration is applied to the probability vector, so train each
        # transition from that vector's argmax. The stored final cause may
        # differ when a judge, OOD gate, or safety override changed the result.
        predicted_index = _argmax(event.probabilities)
        actual_index = causes[label]
        if predicted_index is None:
            continue
        counts[predicted_index][actual_index] += weight
        support += 1
    return [_normalize_row(row) for row in counts], support


@dataclass
class CalibrationArtifact:
    version: int
    global_transition: list[list[float]]
    family_transitions: dict[str, list[list[float]]] = field(default_factory=dict)
    family_support: dict[str, int] = field(default_factory=dict)
    model_version: str = ""
    model_fingerprint: str = ""
    score_schema: str = ""
    class_order: tuple[str, ...] = CLASSES
    trained_at: str = field(default_factory=lambda: _iso_utc())
    source_events: int = 0
    correct_weight: float = 0.75
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def identity(cls) -> "CalibrationArtifact":
        return cls(version=0, global_transition=_identity_matrix(len(CLASSES)))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CalibrationArtifact":
        classes = tuple(payload.get("classes", CLASSES))
        if classes != CLASSES:
            raise FeedbackDataError(
                f"artifact classes do not match prototype classes: {classes}"
            )
        class_order = tuple(payload.get("class_order", CLASSES))
        return cls(
            version=int(payload["version"]),
            global_transition=[
                list(map(float, row)) for row in payload["global_transition"]
            ],
            family_transitions={
                str(family): [
                    list(map(float, row)) for row in matrix
                ]
                for family, matrix in payload.get(
                    "family_transitions", {}
                ).items()
            },
            family_support={
                str(family): int(value)
                for family, value in payload.get("family_support", {}).items()
            },
            model_version=str(payload.get("model_version", "")),
            model_fingerprint=optional_model_fingerprint(
                payload.get("model_fingerprint")
            ),
            score_schema=str(payload.get("score_schema", "")),
            class_order=class_order,
            trained_at=str(payload.get("trained_at", _iso_utc())),
            source_events=int(payload.get("source_events", 0)),
            correct_weight=float(payload.get("correct_weight", 0.75)),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": "cry-agent-family-feedback-calibration-v1",
            "classes": list(CLASSES),
            **asdict(self),
        }
        payload["class_order"] = list(self.class_order)
        return payload

    def compatibility(self) -> dict[str, Any] | None:
        if not self.model_fingerprint:
            return None
        return compatibility_contract(
            self.model_version,
            score_schema=self.score_schema,
            class_order=self.class_order,
            model_fingerprint=self.model_fingerprint,
        )

    def compatible_with(
        self,
        *,
        model_version: str | None,
        model_fingerprint: str | None,
        score_schema: str | None,
        class_order: Sequence[str] | None,
    ) -> tuple[bool, str]:
        artifact_key = self.compatibility()
        if artifact_key is None:
            return False, "artifact_missing_compatibility"
        if not model_fingerprint:
            return False, "request_missing_compatibility"
        requested = compatibility_contract(
            model_version or "unknown",
            score_schema=score_schema or SCORE_SCHEMA,
            class_order=class_order or CLASSES,
            model_fingerprint=model_fingerprint,
        )
        for field in (
            "model_fingerprint",
            "score_schema",
            "class_order",
        ):
            if artifact_key[field] != requested[field]:
                return False, f"{field}_mismatch"
        return True, "matched"

    def apply(
        self,
        probabilities: Mapping[str, float] | Sequence[float],
        family_id: str | None = None,
        *,
        model_version: str | None = None,
        model_fingerprint: str | None = None,
        score_schema: str | None = None,
        class_order: Sequence[str] | None = None,
    ) -> list[float]:
        base = _normalize_probabilities(probabilities)
        compatible, _ = self.compatible_with(
            model_version=model_version,
            model_fingerprint=model_fingerprint,
            score_schema=score_schema,
            class_order=class_order,
        )
        if self.version > 0 and not compatible:
            return base
        transition = self.family_transitions.get(
            str(family_id), self.global_transition
        )
        adjusted = [
            sum(base[row] * transition[row][column] for row in range(len(CLASSES)))
            for column in range(len(CLASSES))
        ]
        return _normalize_row(adjusted)

    def save(self, path: str | os.PathLike[str]) -> None:
        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            dir=destination.parent,
            text=True,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        missing_ok: bool = False,
    ) -> "CalibrationArtifact":
        source = Path(path).expanduser()
        if not source.exists():
            if missing_ok:
                return cls.identity()
            raise FileNotFoundError(source)
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))


def fit_calibration(
    events: Iterable[EventRecord],
    *,
    version: int = 1,
    prior_strength: float = 4.0,
    family_prior_strength: float = 6.0,
    correct_weight: float = 0.75,
) -> CalibrationArtifact:
    reliable = [event for event in events if event.reliable_label() is not None]
    if not reliable:
        raise FeedbackDataError("no reliable feedback is available")
    if any(not event.model_fingerprint for event in reliable):
        raise FeedbackDataError(
            "calibration events are missing model fingerprints"
        )
    contracts = {
        (
            event.model_fingerprint,
            event.score_schema,
            tuple(event.class_order),
            event.model_version,
        )
        for event in reliable
    }
    if len(contracts) != 1:
        raise FeedbackDataError(
            "calibration events contain incompatible model contracts"
        )
    first = reliable[0]
    identity = _identity_matrix(len(CLASSES))
    global_transition, source_events = _fit_transition(
        reliable,
        prior=identity,
        prior_strength=prior_strength,
        correct_weight=correct_weight,
        family_balanced=True,
    )
    by_family: dict[str, list[EventRecord]] = defaultdict(list)
    for event in reliable:
        by_family[event.family_id].append(event)
    family_transitions: dict[str, list[list[float]]] = {}
    family_support: dict[str, int] = {}
    for family_id, family_events in by_family.items():
        transition, support = _fit_transition(
            family_events,
            prior=global_transition,
            prior_strength=family_prior_strength,
            correct_weight=correct_weight,
        )
        family_transitions[family_id] = transition
        family_support[family_id] = support
    return CalibrationArtifact(
        version=version,
        global_transition=global_transition,
        family_transitions=family_transitions,
        family_support=family_support,
        model_version=first.model_version,
        model_fingerprint=first.model_fingerprint,
        score_schema=first.score_schema,
        class_order=tuple(first.class_order),
        source_events=source_events,
        correct_weight=correct_weight,
        metadata={
            "families": len(by_family),
            "prior_strength": prior_strength,
            "family_prior_strength": family_prior_strength,
            "global_family_balanced": True,
        },
    )


def _macro_f1(labels: Sequence[str], predictions: Sequence[str]) -> float:
    scores: list[float] = []
    for cause in CLASSES:
        true_positive = sum(
            label == cause and prediction == cause
            for label, prediction in zip(labels, predictions)
        )
        false_positive = sum(
            label != cause and prediction == cause
            for label, prediction in zip(labels, predictions)
        )
        false_negative = sum(
            label == cause and prediction != cause
            for label, prediction in zip(labels, predictions)
        )
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(
            2 * true_positive / denominator if denominator else 0.0
        )
    return sum(scores) / len(CLASSES)


def _metrics(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[str],
) -> dict[str, Any]:
    if len(probabilities) != len(labels):
        raise FeedbackDataError("probabilities and labels must have equal length")
    if not labels:
        return {"n": 0}
    predictions = [_predicted_label(row, CLASSES) for row in probabilities]
    correct = sum(
        label == prediction
        for label, prediction in zip(labels, predictions)
    )
    recalls = {}
    support = {}
    for cause in CLASSES:
        indexes = [index for index, label in enumerate(labels) if label == cause]
        support[cause] = len(indexes)
        if indexes:
            recalls[cause] = sum(
                predictions[index] == cause for index in indexes
            ) / len(indexes)
        else:
            recalls[cause] = None
    log_loss = 0.0
    confidences = []
    correctness = []
    for row, label in zip(probabilities, labels):
        index = CLASSES.index(label)
        log_loss -= math.log(max(1e-12, float(row[index])))
        confidence = max(row)
        prediction = _predicted_label(row, CLASSES)
        confidences.append(confidence)
        correctness.append(1.0 if prediction == label else 0.0)
    log_loss /= len(labels)
    ece = 0.0
    for bucket in range(10):
        low, high = bucket / 10.0, (bucket + 1) / 10.0
        indexes = [
            index
            for index, confidence in enumerate(confidences)
            if low <= confidence < high or (
                bucket == 9 and confidence == 1.0
            )
        ]
        if indexes:
            bucket_accuracy = sum(correctness[index] for index in indexes) / len(
                indexes
            )
            bucket_confidence = sum(confidences[index] for index in indexes) / len(
                indexes
            )
            ece += (
                len(indexes)
                / len(labels)
                * abs(bucket_accuracy - bucket_confidence)
            )
    true_pain = [
        index for index, label in enumerate(labels) if label == "pain"
    ]
    true_non_pain = [
        index for index, label in enumerate(labels) if label != "pain"
    ]
    pain_recall = (
        sum(predictions[index] == "pain" for index in true_pain)
        / len(true_pain)
        if true_pain
        else None
    )
    false_pain_rate = (
        sum(predictions[index] == "pain" for index in true_non_pain)
        / len(true_non_pain)
        if true_non_pain
        else None
    )
    return {
        "n": len(labels),
        "accuracy": round(correct / len(labels), 6),
        "balanced_accuracy": round(
            sum(value or 0.0 for value in recalls.values()) / len(CLASSES),
            6,
        ),
        "macro_f1": round(_macro_f1(labels, predictions), 6),
        "log_loss": round(log_loss, 6),
        "ece": round(ece, 6),
        "pain_recall": None if pain_recall is None else round(pain_recall, 6),
        "false_pain_rate": (
            None if false_pain_rate is None else round(false_pain_rate, 6)
        ),
        "n_pain": len(true_pain),
        "n_non_pain": len(true_non_pain),
        "observed_classes": sum(value > 0 for value in support.values()),
        "support": support,
        "recall": {
            cause: (
                None if value is None else round(value, 6)
            )
            for cause, value in recalls.items()
        },
    }


def evaluate_artifact(
    artifact: CalibrationArtifact,
    events: Sequence[EventRecord],
) -> dict[str, Any]:
    labelled = [event for event in events if event.reliable_label() is not None]
    labels = [str(event.reliable_label()) for event in labelled]
    base = [list(event.probabilities) for event in labelled]
    calibrated = [
        artifact.apply(
            event.probabilities,
            event.family_id,
            model_version=event.model_version,
            model_fingerprint=event.model_fingerprint,
            score_schema=event.score_schema,
            class_order=event.class_order,
        )
        for event in labelled
    ]
    base_metrics = _metrics(base, labels)
    calibrated_metrics = _metrics(calibrated, labels)
    return {
        "base": base_metrics,
        "calibrated": calibrated_metrics,
        "families": len({event.family_id for event in labelled}),
    }


@dataclass(frozen=True)
class LearningConfig:
    train_fraction: float = 0.70
    min_train_events: int = 20
    min_eval_events: int = 10
    min_families: int = 2
    prior_strength: float = 4.0
    family_prior_strength: float = 6.0
    correct_feedback_weight: float = 0.75
    max_log_loss_increase: float = 0.005
    max_accuracy_drop: float = 0.005
    max_ece_increase: float = 0.005
    max_false_pain_rate: float = 0.02
    max_pain_recall_drop: float = 0.02
    require_pain_evaluation: bool = True
    min_pain_eval_events: int = 5
    min_non_pain_eval_events: int = 10
    require_family_disjoint_evaluation: bool = True


def family_disjoint_evaluation(
    events: Sequence[EventRecord],
    *,
    prior_strength: float = 4.0,
    family_prior_strength: float = 6.0,
    correct_feedback_weight: float = 0.75,
) -> dict[str, Any]:
    """Evaluate leave-one-family-out calibration for unseen households."""
    reliable = [
        event
        for event in events
        if event.reliable_label() is not None and event.model_fingerprint
    ]
    by_family: dict[str, list[EventRecord]] = defaultdict(list)
    for event in reliable:
        by_family[event.family_id].append(event)
    families = sorted(by_family)
    if len(families) < 2:
        return {
            "base": {"n": 0},
            "calibrated": {"n": 0},
            "families": len(families),
            "folds": [],
        }

    labels: list[str] = []
    base_rows: list[list[float]] = []
    calibrated_rows: list[list[float]] = []
    folds: list[dict[str, Any]] = []
    for held_out in families:
        training = [
            event for event in reliable if event.family_id != held_out
        ]
        evaluation = by_family[held_out]
        if not training or not evaluation:
            continue
        artifact = fit_calibration(
            training,
            version=0,
            prior_strength=prior_strength,
            family_prior_strength=family_prior_strength,
            correct_weight=correct_feedback_weight,
        )
        fold_labels: list[str] = []
        fold_base_rows: list[list[float]] = []
        fold_calibrated_rows: list[list[float]] = []
        for event in evaluation:
            label = str(event.reliable_label())
            base_row = list(event.probabilities)
            calibrated_row = artifact.apply(
                event.probabilities,
                event.family_id,
                model_version=event.model_version,
                model_fingerprint=event.model_fingerprint,
                score_schema=event.score_schema,
                class_order=event.class_order,
            )
            labels.append(label)
            base_rows.append(base_row)
            calibrated_rows.append(calibrated_row)
            fold_labels.append(label)
            fold_base_rows.append(base_row)
            fold_calibrated_rows.append(calibrated_row)
        folds.append(
            {
                "held_out_family": held_out,
                "train_events": len(training),
                "evaluation_events": len(evaluation),
                "metrics": {
                    "base": _metrics(fold_base_rows, fold_labels),
                    "calibrated": _metrics(
                        fold_calibrated_rows, fold_labels
                    ),
                },
            }
        )
    return {
        "base": _metrics(base_rows, labels),
        "calibrated": _metrics(calibrated_rows, labels),
        "families": len(folds),
        "folds": folds,
    }


def temporal_split(
    events: Sequence[EventRecord],
    *,
    train_fraction: float,
) -> tuple[list[EventRecord], list[EventRecord]]:
    """Split each family chronologically, keeping all events group-local."""
    if not 0.0 < train_fraction < 1.0:
        raise FeedbackDataError("train_fraction must be between 0 and 1")
    by_family: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        if event.reliable_label() is not None:
            by_family[event.family_id].append(event)
    train: list[EventRecord] = []
    evaluation: list[EventRecord] = []
    for family_events in by_family.values():
        ordered = sorted(
            family_events, key=lambda event: (event.occurred_at, event.event_id)
        )
        if len(ordered) < 2:
            train.extend(ordered)
            continue
        cut = int(round(len(ordered) * train_fraction))
        cut = min(max(cut, 1), len(ordered) - 1)
        train.extend(ordered[:cut])
        evaluation.extend(ordered[cut:])
    train.sort(key=lambda event: (event.occurred_at, event.event_id))
    evaluation.sort(key=lambda event: (event.occurred_at, event.event_id))
    return train, evaluation


class LearningLoop:
    """Batch feedback-learning cycle with shadow evaluation and promotion."""

    def __init__(
        self,
        store: FeedbackStore,
        artifact_dir: str | os.PathLike[str],
        *,
        config: LearningConfig | None = None,
    ):
        self.store = store
        self.artifact_dir = Path(artifact_dir).expanduser().resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or LearningConfig()
        self.champion_path = self.artifact_dir / "champion.json"
        self.candidate_path = self.artifact_dir / "candidate.json"

    def _promotion_reasons(
        self,
        *,
        train: Sequence[EventRecord],
        evaluation: Sequence[EventRecord],
        champion_metrics: Mapping[str, Any],
        candidate_metrics: Mapping[str, Any],
        family_disjoint_metrics: Mapping[str, Any],
    ) -> list[str]:
        config = self.config
        reasons: list[str] = []
        if len(train) < config.min_train_events:
            reasons.append(
                f"insufficient_training_events:{len(train)}"
                f"<{config.min_train_events}"
            )
        if len(evaluation) < config.min_eval_events:
            reasons.append(
                f"insufficient_evaluation_events:{len(evaluation)}"
                f"<{config.min_eval_events}"
            )
        evaluation_families = len({event.family_id for event in evaluation})
        if evaluation_families < config.min_families:
            reasons.append(
                f"insufficient_evaluation_families:{evaluation_families}"
                f"<{config.min_families}"
            )
        if "log_loss" not in candidate_metrics["calibrated"]:
            reasons.append("no_evaluation_metrics")
            return reasons
        if (
            candidate_metrics["calibrated"]["log_loss"]
            > champion_metrics["calibrated"]["log_loss"]
            + config.max_log_loss_increase
        ):
            reasons.append("log_loss_regression")
        if (
            candidate_metrics["calibrated"]["accuracy"]
            < champion_metrics["calibrated"]["accuracy"]
            - config.max_accuracy_drop
        ):
            reasons.append("accuracy_regression")
        if (
            candidate_metrics["calibrated"]["ece"]
            > champion_metrics["calibrated"]["ece"]
            + config.max_ece_increase
        ):
            reasons.append("calibration_regression")
        candidate = candidate_metrics["calibrated"]
        champion = champion_metrics["calibrated"]
        if config.require_pain_evaluation:
            if (
                candidate.get("n_pain", 0) < config.min_pain_eval_events
                or candidate.get("n_non_pain", 0)
                < config.min_non_pain_eval_events
            ):
                reasons.append("insufficient_pain_evaluation")
            else:
                if (
                    candidate["false_pain_rate"] is None
                    or candidate["false_pain_rate"]
                    > config.max_false_pain_rate
                ):
                    reasons.append("false_pain_rate_above_limit")
                if (
                    candidate["pain_recall"] is None
                    or champion["pain_recall"] is None
                    or candidate["pain_recall"]
                    < champion["pain_recall"] - config.max_pain_recall_drop
                ):
                    reasons.append("pain_recall_regression")
        if config.require_family_disjoint_evaluation:
            unseen = family_disjoint_metrics
            unseen_base = unseen.get("base", {})
            unseen_candidate = unseen.get("calibrated", {})
            if unseen_candidate.get("n", 0) == 0:
                reasons.append("no_family_disjoint_evaluation")
            else:
                if (
                    unseen_candidate["log_loss"]
                    > unseen_base["log_loss"] + config.max_log_loss_increase
                ):
                    reasons.append("family_disjoint_log_loss_regression")
                if (
                    unseen_candidate["accuracy"]
                    < unseen_base["accuracy"] - config.max_accuracy_drop
                ):
                    reasons.append("family_disjoint_accuracy_regression")
                if (
                    unseen_candidate["ece"]
                    > unseen_base["ece"] + config.max_ece_increase
                ):
                    reasons.append("family_disjoint_calibration_regression")
                if config.require_pain_evaluation:
                    if (
                        unseen_candidate.get("n_pain", 0)
                        < config.min_pain_eval_events
                        or unseen_candidate.get("n_non_pain", 0)
                        < config.min_non_pain_eval_events
                    ):
                        reasons.append(
                            "family_disjoint_insufficient_pain_evaluation"
                        )
                    else:
                        if (
                            unseen_candidate["false_pain_rate"] is None
                            or unseen_candidate["false_pain_rate"]
                            > config.max_false_pain_rate
                        ):
                            reasons.append(
                                "family_disjoint_false_pain_rate_above_limit"
                            )
                        if (
                            unseen_candidate["pain_recall"] is None
                            or unseen_base.get("pain_recall") is None
                            or unseen_candidate["pain_recall"]
                            < unseen_base["pain_recall"]
                            - config.max_pain_recall_drop
                        ):
                            reasons.append(
                                "family_disjoint_pain_recall_regression"
                            )
                    for fold in unseen.get("folds", []):
                        base = (fold.get("metrics") or {}).get(
                            "base", {}
                        )
                        candidate_fold = (
                            fold.get("metrics") or {}
                        ).get("calibrated", {})
                        family_id = fold.get("held_out_family", "?")
                        if (
                            candidate_fold.get("n_non_pain", 0)
                            >= config.min_non_pain_eval_events
                            and (
                                candidate_fold.get("false_pain_rate") is None
                                or candidate_fold["false_pain_rate"]
                                > config.max_false_pain_rate
                            )
                        ):
                            reasons.append(
                                "family_disjoint_fold_false_pain_rate:"
                                f"{family_id}"
                            )
                        if (
                            candidate_fold.get("n_pain", 0)
                            >= config.min_pain_eval_events
                            and (
                                candidate_fold.get("pain_recall") is None
                                or base.get("pain_recall") is None
                                or candidate_fold["pain_recall"]
                                < base["pain_recall"]
                                - config.max_pain_recall_drop
                            )
                        ):
                            reasons.append(
                                "family_disjoint_fold_pain_recall:"
                                f"{family_id}"
                            )
        return reasons

    def reset_artifacts(self) -> None:
        """Remove promoted and candidate data after privacy withdrawal."""
        for path in (self.champion_path, self.candidate_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def run_cycle(self, *, auto_promote: bool = False) -> dict[str, Any]:
        all_reliable = self.store.list_events(reliable_only=True)
        missing_fingerprint = sum(
            not event.model_fingerprint for event in all_reliable
        )
        identified = [
            event for event in all_reliable if event.model_fingerprint
        ]
        champion = CalibrationArtifact.load(
            self.champion_path, missing_ok=True
        )
        candidate_version = champion.version + 1
        active_contract = champion.compatibility()
        if champion.version > 0 and active_contract is None:
            reasons = ["active_artifact_missing_compatibility"]
            report = {
                "decision": "insufficient_data",
                "promoted": False,
                "reasons": reasons,
                "events": {
                    "all_reliable": len(all_reliable),
                    "missing_model_fingerprint": missing_fingerprint,
                    "reliable": 0,
                    "incompatible": len(identified),
                    "train": 0,
                    "evaluation": 0,
                },
                "champion_version": champion.version,
                "candidate_version": candidate_version,
            }
            self.store.add_learning_run(
                decision=report["decision"],
                promoted=False,
                champion_version=champion.version,
                candidate_version=candidate_version,
                metrics={},
                reasons=reasons,
            )
            return report
        if active_contract is not None:
            key = (
                active_contract["model_version"],
                active_contract["model_fingerprint"],
                active_contract["score_schema"],
                tuple(active_contract["class_order"]),
            )
            reliable = [
                event
                for event in identified
                if (
                    event.model_version,
                    event.model_fingerprint,
                    event.score_schema,
                    tuple(event.class_order),
                )
                == key
            ]
        else:
            groups: dict[tuple[Any, ...], list[EventRecord]] = defaultdict(list)
            for event in identified:
                groups[
                    (
                        event.model_version,
                        event.model_fingerprint,
                        event.score_schema,
                        tuple(event.class_order),
                    )
                ].append(event)
            if groups:
                key = max(
                    groups,
                    key=lambda candidate: (
                        max(event.occurred_at for event in groups[candidate]),
                        candidate[1],
                    ),
                )
                reliable = groups[key]
            else:
                reliable = []
        incompatible_events = len(identified) - len(reliable)
        train, evaluation = temporal_split(
            reliable, train_fraction=self.config.train_fraction
        )
        if not train:
            reasons = ["no_reliable_training_events"]
            if all_reliable and not identified:
                reasons = ["no_feedback_with_model_fingerprint"]
            elif identified and incompatible_events == len(identified):
                reasons = ["no_feedback_for_active_model"]
            report = {
                "decision": "insufficient_data",
                "promoted": False,
                "reasons": reasons,
                "events": {
                    "all_reliable": len(all_reliable),
                    "missing_model_fingerprint": missing_fingerprint,
                    "reliable": len(reliable),
                    "incompatible": incompatible_events,
                    "train": 0,
                    "evaluation": len(evaluation),
                },
                "champion_version": champion.version,
                "candidate_version": candidate_version,
            }
            self.store.add_learning_run(
                decision=report["decision"],
                promoted=False,
                champion_version=champion.version,
                candidate_version=candidate_version,
                metrics={},
                reasons=report["reasons"],
            )
            return report
        candidate = fit_calibration(
            train,
            version=candidate_version,
            prior_strength=self.config.prior_strength,
            family_prior_strength=self.config.family_prior_strength,
            correct_weight=self.config.correct_feedback_weight,
        )
        candidate.save(self.candidate_path)
        family_disjoint = family_disjoint_evaluation(
            reliable,
            prior_strength=self.config.prior_strength,
            family_prior_strength=self.config.family_prior_strength,
            correct_feedback_weight=self.config.correct_feedback_weight,
        )
        champion_metrics = evaluate_artifact(champion, evaluation)
        candidate_metrics = evaluate_artifact(candidate, evaluation)
        reasons = self._promotion_reasons(
            train=train,
            evaluation=evaluation,
            champion_metrics=champion_metrics,
            candidate_metrics=candidate_metrics,
            family_disjoint_metrics=family_disjoint,
        )
        eligible = not reasons
        promoted = bool(eligible and auto_promote)
        if promoted:
            candidate.save(self.champion_path)
            decision = "promoted"
        elif eligible:
            decision = "shadow_ready"
        else:
            decision = "shadow_rejected"
        metrics = {
            "champion": champion_metrics,
            "candidate": candidate_metrics,
            "family_disjoint": family_disjoint,
        }
        run_id = self.store.add_learning_run(
            decision=decision,
            promoted=promoted,
            champion_version=champion.version,
            candidate_version=candidate.version,
            metrics=metrics,
            reasons=reasons,
        )
        return {
            "run_id": run_id,
            "decision": decision,
            "promoted": promoted,
            "eligible": eligible,
            "reasons": reasons,
            "events": {
                "all_reliable": len(all_reliable),
                "missing_model_fingerprint": missing_fingerprint,
                "reliable": len(reliable),
                "incompatible": incompatible_events,
                "train": len(train),
                "evaluation": len(evaluation),
                "evaluation_families": len(
                    {event.family_id for event in evaluation}
                ),
            },
            "champion_version": champion.version,
            "candidate_version": candidate.version,
            "active_version": (
                candidate.version if promoted else champion.version
            ),
            "metrics": metrics,
            "artifacts": {
                "champion": str(self.champion_path),
                "candidate": str(self.candidate_path),
            },
        }


def seed_demo_data(
    store: FeedbackStore,
    *,
    events_per_family: int = 80,
    seed: int = 17,
) -> dict[str, int]:
    """Create synthetic events and feedback without reading audio."""
    rng = random.Random(seed)
    start = time.time() - events_per_family * 3 * 60
    families = (
        ("fam_demo_A", ("hungry", "discomfort", "sleepy", "lonely")),
        ("fam_demo_B", ("hungry", "sleepy", "discomfort", "lonely")),
        ("fam_demo_C", ("hungry", "lonely", "sleepy", "discomfort")),
    )
    inserted = Counter()
    for family_index, (family_id, actual_cycle) in enumerate(families):
        for index in range(events_per_family):
            actual = actual_cycle[index % len(actual_cycle)]
            predicted = (
                actual
                if index % len(actual_cycle) == 0
                else actual_cycle[
                    (index % len(actual_cycle) + 1) % len(actual_cycle)
                ]
            )
            probabilities = {
                cause: 0.015 for cause in CLASSES
            }
            probabilities[predicted] = 0.68
            probabilities[actual] += 0.20
            if index % 13 == 0 and actual != "pain":
                probabilities["pain"] += 0.06
            total = sum(probabilities.values())
            probabilities = {
                cause: value / total for cause, value in probabilities.items()
            }
            event_id = store.add_event(
                family_id=family_id,
                predicted_cause=predicted,
                probabilities=probabilities,
                model_version="synthetic-global-v1",
                model_fingerprint=SYNTHETIC_MODEL_FINGERPRINT,
                occurred_at=start + family_index * 1000 + index * 60,
                trusted=index % 17 != 0,
                ood=index % 19 == 0,
                context={"synthetic": True},
            )
            inserted["events"] += 1
            if index % 7 == 0:
                inserted["pending"] += 1
            elif index % 11 == 0:
                store.record_feedback(
                    event_id,
                    status="unknown",
                    parent_confidence=0.5,
                )
                inserted["unknown"] += 1
            elif predicted == actual:
                store.record_feedback(
                    event_id,
                    status="correct",
                    parent_confidence=round(rng.uniform(0.75, 1.0), 2),
                )
                inserted["correct"] += 1
            else:
                store.record_feedback(
                    event_id,
                    status="wrong",
                    actual_cause=actual,
                    parent_confidence=round(rng.uniform(0.80, 1.0), 2),
                )
                inserted["wrong"] += 1
    inserted["families"] = len(families)
    return dict(inserted)


def _default_root() -> Path:
    return Path(__file__).resolve().parent / "prototype_data"


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Family-level feedback calibration prototype. "
            "It never reads or plays audio."
        )
    )
    parser.add_argument(
        "--root",
        default=os.environ.get(
            "CRY_AGENT_FEEDBACK_PROTOTYPE_ROOT",
            str(_default_root()),
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    seed_parser = subparsers.add_parser(
        "seed-demo", help="insert synthetic events and feedback"
    )
    seed_parser.add_argument("--events-per-family", type=int, default=80)
    seed_parser.add_argument("--seed", type=int, default=17)

    cycle_parser = subparsers.add_parser(
        "cycle", help="fit and shadow-test a family calibration artifact"
    )
    cycle_parser.add_argument(
        "--promote",
        action="store_true",
        help="promote only when every safety gate passes",
    )
    cycle_parser.add_argument(
        "--allow-small-demo",
        action="store_true",
        help="lower thresholds for a smoke test with synthetic data",
    )

    active_parser = subparsers.add_parser(
        "active", help="list uncertain unlabeled events for parent review"
    )
    active_parser.add_argument("--limit", type=int, default=20)

    import_parser = subparsers.add_parser(
        "import-pilot", help="read event metadata from a pilot SQLite database"
    )
    import_parser.add_argument("--source", required=True)

    subparsers.add_parser("summary", help="show prototype storage summary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root).expanduser().resolve()
    store = FeedbackStore(root / "prototype.db")
    loop = LearningLoop(store, root / "artifacts")
    if args.command == "seed-demo":
        _print_json(
            seed_demo_data(
                store,
                events_per_family=args.events_per_family,
                seed=args.seed,
            )
        )
    elif args.command == "cycle":
        config = loop.config
        if args.allow_small_demo:
            config = LearningConfig(
                train_fraction=0.70,
                min_train_events=20,
                min_eval_events=8,
                min_families=2,
                require_pain_evaluation=False,
            )
        loop.config = config
        _print_json(loop.run_cycle(auto_promote=args.promote))
    elif args.command == "active":
        _print_json(
            {
                "candidates": store.active_learning_candidates(
                    limit=args.limit
                )
            }
        )
    elif args.command == "import-pilot":
        _print_json(
            import_pilot_database(args.source, store)
        )
    elif args.command == "summary":
        _print_json(store.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
