"""Local pilot harness for 3-5 volunteer families.

The pilot is intentionally local-first:
  - pseudonymous family IDs, no names
  - audio retention is opt-in per family
  - every prediction can carry parent feedback
  - reports and anonymized exports are generated from SQLite

This does not diagnose or treat anything. It collects evidence for whether
the classifier and multimodal fusion work in real homes.

CLI:
  python pilot.py init --consent --age-days 42 --audio-retention
  python pilot.py run --family fam_xxx --audio clip.wav --postures rooting
  python pilot.py feedback --event 12 --cause hungry
  python pilot.py report
  python pilot.py export --out pilot_export
"""
import argparse
import csv
import hashlib
import hmac
import json
import os
import secrets
import shutil
import sqlite3
import statistics
import time
from collections import Counter, defaultdict

from feedback_learning import (
    CLASSES,
    SCORE_SCHEMA,
    normalize_class_order,
    validate_model_fingerprint,
)

DEFAULT_ROOT = os.path.expanduser("~/.config/cry-agent/pilot")
CONSENT_VERSION = "pilot-1.0"
FEEDBACK_CAUSES = (
    "hungry",
    "sleepy",
    "discomfort",
    "pain",
    "burp",
    "lonely",
    "startle",
    "temperature",
)


def _json_default(value):
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def _attr(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class PilotStore:
    def __init__(self, root=None):
        self.root = os.path.expanduser(
            root or os.environ.get("CRY_AGENT_PILOT_DIR") or DEFAULT_ROOT
        )
        os.makedirs(self.root, exist_ok=True)
        os.makedirs(os.path.join(self.root, "audio"), exist_ok=True)
        self.db_path = os.path.join(self.root, "pilot.db")
        self._event_created_hook = None
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self):
        with self._connect() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS families (
                family_id TEXT PRIMARY KEY,
                age_days INTEGER NOT NULL,
                consent_version TEXT NOT NULL,
                consented_at REAL NOT NULL,
                audio_retention INTEGER NOT NULL DEFAULT 0,
                notes TEXT,
                withdrawn INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                family_id TEXT NOT NULL,
                ts REAL NOT NULL,
                scenario TEXT NOT NULL,
                cause TEXT,
                confidence REAL,
                raw_cause TEXT,
                raw_confidence REAL,
                model TEXT,
                fused_cause TEXT,
                fused_confidence REAL,
                audio_cause TEXT,
                audio_confidence REAL,
                vision_cause TEXT,
                vision_confidence REAL,
                escalated INTEGER NOT NULL DEFAULT 0,
                critical_override INTEGER NOT NULL DEFAULT 0,
                ood INTEGER NOT NULL DEFAULT 0,
                trusted INTEGER NOT NULL DEFAULT 1,
                latency_ms REAL,
                audio_path TEXT,
                signals_json TEXT,
                probabilities_json TEXT,
                feedback_cause TEXT,
                feedback_correct INTEGER,
                feedback_ts REAL,
                feedback_notes TEXT,
                FOREIGN KEY (family_id) REFERENCES families(family_id)
            );
            CREATE INDEX IF NOT EXISTS idx_events_family
                ON events(family_id, ts);
            CREATE TABLE IF NOT EXISTS family_tokens (
                token_hash TEXT PRIMARY KEY,
                family_id TEXT NOT NULL,
                created_at REAL NOT NULL,
                last_used_at REAL,
                revoked_at REAL,
                FOREIGN KEY (family_id) REFERENCES families(family_id)
            );
            CREATE INDEX IF NOT EXISTS idx_family_tokens_family
                ON family_tokens(family_id);
            CREATE TABLE IF NOT EXISTS feedback_sync_outbox (
                event_id INTEGER PRIMARY KEY,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                updated_at REAL NOT NULL,
                FOREIGN KEY (event_id) REFERENCES events(id)
            );
            """)
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(events)")
            }
            if "ood" not in columns:
                conn.execute(
                    "ALTER TABLE events ADD COLUMN ood INTEGER NOT NULL DEFAULT 0"
                )
            if "trusted" not in columns:
                conn.execute(
                    "ALTER TABLE events ADD COLUMN trusted INTEGER NOT NULL DEFAULT 1"
                )
            if "probabilities_json" not in columns:
                conn.execute(
                    "ALTER TABLE events ADD COLUMN probabilities_json TEXT"
                )
            if "model_fingerprint" not in columns:
                conn.execute(
                    "ALTER TABLE events ADD COLUMN model_fingerprint TEXT"
                )
            if "score_schema" not in columns:
                conn.execute(
                    "ALTER TABLE events ADD COLUMN score_schema TEXT"
                )
            if "class_order_json" not in columns:
                conn.execute(
                    "ALTER TABLE events ADD COLUMN class_order_json TEXT"
                )
            if "raw_cause" not in columns:
                conn.execute("ALTER TABLE events ADD COLUMN raw_cause TEXT")
            if "raw_confidence" not in columns:
                conn.execute(
                    "ALTER TABLE events ADD COLUMN raw_confidence REAL"
                )

    # ---- families -----------------------------------------------------------
    def add_family(self, age_days, consent_version=CONSENT_VERSION,
                   audio_retention=False, notes="", family_id=None):
        family_id = family_id or f"fam_{secrets.token_hex(4)}"
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO families "
                "(family_id, age_days, consent_version, consented_at, "
                " audio_retention, notes) VALUES (?, ?, ?, ?, ?, ?)",
                (family_id, int(age_days), consent_version, time.time(),
                 int(bool(audio_retention)), notes),
            )
        return family_id

    def get_family(self, family_id):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM families WHERE family_id = ?", (family_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_families(self):
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT f.*, COUNT(e.id) AS events
                FROM families f LEFT JOIN events e ON e.family_id = f.family_id
                GROUP BY f.family_id ORDER BY f.consented_at
            """).fetchall()
        return [dict(r) for r in rows]

    def parent_family_summaries(self):
        """Minimal active-family metadata for the parent feedback page."""
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT
                    f.family_id,
                    f.age_days,
                    COUNT(e.id) AS events,
                    COALESCE(SUM(
                        CASE WHEN e.feedback_ts IS NOT NULL THEN 1 ELSE 0 END
                    ), 0) AS feedback_events,
                    COALESCE(SUM(
                        CASE WHEN e.feedback_ts IS NULL THEN 1 ELSE 0 END
                    ), 0) AS pending_events
                FROM families f
                LEFT JOIN events e ON e.family_id = f.family_id
                WHERE f.withdrawn = 0
                GROUP BY f.family_id
                ORDER BY f.consented_at
            """).fetchall()
        return [dict(row) for row in rows]

    def set_event_created_hook(self, callback):
        """Register an optional observer for newly logged pilot events."""
        self._event_created_hook = callback

    @staticmethod
    def _token_hash(token):
        return hashlib.sha256(str(token).encode("utf-8")).hexdigest()

    def issue_parent_token(self, family_id):
        """Issue a household-scoped bearer token and return it once."""
        family = self.get_family(family_id)
        if not family:
            raise ValueError(f"Unknown family: {family_id}")
        if family["withdrawn"]:
            raise ValueError(f"Family {family_id} has withdrawn consent")
        token = f"parent_{secrets.token_urlsafe(32)}"
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO family_tokens "
                "(token_hash, family_id, created_at) VALUES (?, ?, ?)",
                (self._token_hash(token), family_id, time.time()),
            )
        return token

    def authenticate_parent_token(self, token):
        """Resolve a parent bearer token to its active family."""
        if not token or not str(token).startswith("parent_"):
            return None
        token_hash = self._token_hash(token)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT f.*
                FROM family_tokens t
                JOIN families f ON f.family_id = t.family_id
                WHERE t.token_hash = ?
                  AND t.revoked_at IS NULL
                  AND f.withdrawn = 0
                """,
                (token_hash,),
            ).fetchone()
            if row is not None:
                conn.execute(
                    "UPDATE family_tokens SET last_used_at = ? "
                    "WHERE token_hash = ? AND revoked_at IS NULL",
                    (time.time(), token_hash),
                )
        return dict(row) if row else None

    def revoke_parent_tokens(self, family_id):
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE family_tokens SET revoked_at = ?
                WHERE family_id = ? AND revoked_at IS NULL
                """,
                (time.time(), family_id),
            )

    def withdraw(self, family_id, delete_audio=True):
        with self._connect() as conn:
            conn.execute(
                "UPDATE families SET withdrawn = 1 WHERE family_id = ?",
                (family_id,),
            )
            conn.execute(
                """
                UPDATE events
                SET audio_path = NULL, feedback_notes = NULL
                WHERE family_id = ?
                """,
                (family_id,),
            )
            conn.execute(
                """
                UPDATE family_tokens SET revoked_at = ?
                WHERE family_id = ? AND revoked_at IS NULL
                """,
                (time.time(), family_id),
            )
        audio_dir = os.path.join(self.root, "audio", family_id)
        if delete_audio and os.path.isdir(audio_dir):
            shutil.rmtree(audio_dir)

    def feedback_sync_events(self, limit=100):
        limit = max(1, min(int(limit), 1000))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_id, attempts, last_error, updated_at
                FROM feedback_sync_outbox
                ORDER BY updated_at, event_id LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_feedback_synced(self, event_id):
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM feedback_sync_outbox WHERE event_id = ?",
                (event_id,),
            )

    def mark_feedback_sync_failed(self, event_id, error):
        message = str(error)[:1000]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_sync_outbox (
                    event_id, attempts, last_error, updated_at
                ) VALUES (?, 1, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    attempts = feedback_sync_outbox.attempts + 1,
                    last_error = excluded.last_error,
                    updated_at = excluded.updated_at
                """,
                (event_id, message, time.time()),
            )

    def _notify_feedback_sync(self, event_id):
        if self._event_created_hook is None:
            return
        try:
            self._event_created_hook(event_id)
        except Exception as exc:
            self.mark_feedback_sync_failed(event_id, exc)
        else:
            self.mark_feedback_synced(event_id)

    # ---- events -------------------------------------------------------------
    def log_result(
        self,
        family_id,
        result,
        audio_path=None,
        signals=None,
        occurred_at=None,
    ):
        family = self.get_family(family_id)
        if not family:
            raise ValueError(f"Unknown family: {family_id}")
        if family["withdrawn"]:
            raise ValueError(f"Family {family_id} has withdrawn consent")

        payload = {
            "cause": _attr(result, "cause"),
            "confidence": _attr(result, "confidence"),
            "raw_cause": _attr(
                result, "raw_cause", _attr(result, "cause")
            ),
            "raw_confidence": _attr(
                result, "raw_confidence", _attr(result, "confidence")
            ),
            "model": _attr(result, "model"),
            "fused_cause": _attr(result, "fused_cause"),
            "fused_confidence": _attr(result, "fused_confidence"),
            "audio_cause": _attr(result, "audio_cause"),
            "audio_confidence": _attr(result, "audio_confidence"),
            "vision_cause": _attr(result, "vision_cause"),
            "vision_confidence": _attr(result, "vision_confidence"),
            "escalated": int(bool(_attr(result, "escalated", False))),
            "critical_override": int(bool(_attr(result, "critical_override", False))),
            "ood": int(bool(_attr(result, "audio_ood", False))),
            "trusted": int(bool(_attr(result, "trusted", True))),
            "latency_ms": _attr(result, "latency_ms"),
            "scenario": _attr(result, "scenario", "baby_cry"),
            "signals_json": json.dumps(
                signals if signals is not None else _attr(result, "per_signal", {}),
                default=_json_default,
            ),
            "probabilities_json": json.dumps(
                _attr(result, "all_scores", {}) or {},
                default=_json_default,
                separators=(",", ":"),
            ),
        }
        class_order = normalize_class_order(
            _attr(result, "class_order", None) or CLASSES
        )
        score_schema = str(
            _attr(result, "score_schema")
            or SCORE_SCHEMA
        )
        model_fingerprint = str(
            _attr(result, "model_fingerprint") or ""
        ).strip()
        if model_fingerprint:
            model_fingerprint = validate_model_fingerprint(
                model_fingerprint
            )
        with self._connect() as conn:
            cur = conn.execute("""
                INSERT INTO events (
                    family_id, ts, scenario, cause, confidence,
                    raw_cause, raw_confidence, model,
                    fused_cause, fused_confidence, audio_cause, audio_confidence,
                    vision_cause, vision_confidence, escalated,
                    critical_override, ood, trusted, latency_ms, signals_json,
                    probabilities_json, model_fingerprint, score_schema,
                    class_order_json
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?
                )
            """, (
                family_id,
                time.time() if occurred_at is None else float(occurred_at),
                payload["scenario"], payload["cause"],
                payload["confidence"], payload["raw_cause"],
                payload["raw_confidence"], payload["model"],
                payload["fused_cause"],
                payload["fused_confidence"], payload["audio_cause"],
                payload["audio_confidence"], payload["vision_cause"],
                payload["vision_confidence"], payload["escalated"],
                payload["critical_override"], payload["ood"],
                payload["trusted"], payload["latency_ms"],
                payload["signals_json"],
                payload["probabilities_json"],
                str(model_fingerprint),
                score_schema,
                json.dumps(list(class_order), separators=(",", ":")),
            ))
            event_id = cur.lastrowid
            conn.execute(
                """
                INSERT INTO feedback_sync_outbox (
                    event_id, attempts, updated_at
                ) VALUES (?, 0, ?)
                """,
                (event_id, time.time()),
            )

        if audio_path and family["audio_retention"]:
            ext = os.path.splitext(audio_path)[1] or ".wav"
            dest_dir = os.path.join(self.root, "audio", family_id)
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, f"{event_id:06d}{ext}")
            shutil.copy2(audio_path, dest)
            rel = os.path.relpath(dest, self.root)
            with self._connect() as conn:
                conn.execute(
                    "UPDATE events SET audio_path = ? WHERE id = ?",
                    (rel, event_id),
                )
        self._notify_feedback_sync(event_id)
        return event_id

    def record_feedback(self, event_id, actual_cause=None, correct=None,
                        notes=""):
        with self._connect() as conn:
            event = conn.execute(
                "SELECT cause, feedback_ts FROM events WHERE id = ?", (event_id,)
            ).fetchone()
            if not event:
                raise ValueError(f"Unknown event: {event_id}")
            if event["feedback_ts"] is not None:
                raise ValueError(f"Feedback already recorded for event: {event_id}")
            if actual_cause and actual_cause != "unknown":
                if actual_cause not in FEEDBACK_CAUSES:
                    raise ValueError(f"Unknown feedback cause: {actual_cause}")
            if correct is None and actual_cause is not None:
                correct = event["cause"] == actual_cause
            if correct is None:
                raise ValueError("Provide either actual_cause or correct")
            conn.execute("""
                UPDATE events SET feedback_cause = ?, feedback_correct = ?,
                    feedback_ts = ?, feedback_notes = ? WHERE id = ?
            """, (actual_cause, int(bool(correct)), time.time(), notes, event_id))
            conn.execute(
                """
                INSERT INTO feedback_sync_outbox (
                    event_id, attempts, updated_at
                ) VALUES (?, 0, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    updated_at = excluded.updated_at
                """,
                (event_id, time.time()),
            )
        self._notify_feedback_sync(event_id)

    def get_event(self, event_id):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM events WHERE id = ?", (event_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_parent_events(self, family_id, limit=20, pending_only=False):
        """Recent events with parent-safe fields and feedback state."""
        family = self.get_family(family_id)
        if not family:
            raise ValueError(f"Unknown family: {family_id}")
        limit = max(1, min(int(limit), 100))
        query = """
            SELECT id, ts, cause, confidence, raw_cause, raw_confidence,
                model, fused_cause,
                fused_confidence, audio_cause, audio_confidence, escalated,
                critical_override, ood, trusted, latency_ms, feedback_cause,
                feedback_correct, feedback_ts, feedback_notes
            FROM events
            WHERE family_id = ?
        """
        if pending_only:
            query += " AND feedback_ts IS NULL"
        query += " ORDER BY ts DESC, id DESC LIMIT ?"
        with self._connect() as conn:
            rows = conn.execute(query, (family_id, limit)).fetchall()
        return [dict(row) for row in rows]

    def session_ood(self, family_id, window=12, min_samples=8,
                    threshold=0.40):
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT ood FROM events WHERE family_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (family_id, window),
            ).fetchall()
        if len(rows) < min_samples:
            return False
        return (sum(r["ood"] for r in rows) / len(rows)) >= threshold

    def mark_untrusted(self, event_id):
        with self._connect() as conn:
            conn.execute(
                "UPDATE events SET trusted = 0 WHERE id = ?", (event_id,)
            )

    # ---- reporting ----------------------------------------------------------
    def report(self, family_id=None):
        query = "SELECT * FROM events"
        params = ()
        if family_id:
            query += " WHERE family_id = ?"
            params = (family_id,)
        query += " ORDER BY ts"
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(query, params).fetchall()]
            families = [dict(r) for r in conn.execute(
                "SELECT * FROM families ORDER BY consented_at"
            ).fetchall()]

        feedback = [r for r in rows if r["feedback_correct"] is not None]
        verified = [
            r for r in feedback if r["feedback_cause"] != "unknown"
        ]
        correct = sum(1 for r in verified if r["feedback_correct"])
        latencies = sorted(
            r["latency_ms"] for r in rows if r["latency_ms"] is not None
        )
        per_cause = defaultdict(lambda: {"total": 0, "correct": 0})
        for row in verified:
            label = row["feedback_cause"] or row["cause"] or "unknown"
            per_cause[label]["total"] += 1
            per_cause[label]["correct"] += int(bool(row["feedback_correct"]))

        summary = {
            "families": len(families),
            "active_families": sum(1 for f in families if not f["withdrawn"]),
            "events": len(rows),
            "feedback_events": len(feedback),
            "feedback_coverage": round(len(feedback) / max(len(rows), 1), 3),
            "accuracy_on_feedback": (
                round(correct / len(verified), 3) if verified else None
            ),
            "model_usage": dict(Counter(r["model"] for r in rows)),
            "escalation_rate": round(
                sum(1 for r in rows if r["escalated"]) / max(len(rows), 1), 3
            ),
            "override_rate": round(
                sum(1 for r in rows if r["critical_override"])
                / max(len(rows), 1), 3
            ),
            "ood_rate": round(
                sum(1 for r in rows if r["ood"]) / max(len(rows), 1), 3
            ),
            "untrusted_rate": round(
                sum(1 for r in rows if not r["trusted"]) / max(len(rows), 1), 3
            ),
            "latency_ms": {
                "p50": round(statistics.median(latencies), 1) if latencies else None,
                "p95": round(latencies[int(len(latencies) * 0.95) - 1], 1)
                if latencies else None,
            },
            "audio_retained": sum(1 for r in rows if r["audio_path"]),
            "per_cause_feedback": {
                cause: {
                    "total": stats["total"],
                    "correct": stats["correct"],
                    "accuracy": round(stats["correct"] / stats["total"], 3),
                }
                for cause, stats in sorted(per_cause.items())
            },
            "domain_shift_families": [],
        }

        if not family_id:
            by_family = {}
            for fam in families:
                fam_rows = [r for r in rows if r["family_id"] == fam["family_id"]]
                fam_feedback = [
                    r for r in fam_rows if r["feedback_correct"] is not None
                ]
                by_family[fam["family_id"]] = {
                    "age_days": fam["age_days"],
                    "withdrawn": bool(fam["withdrawn"]),
                    "events": len(fam_rows),
                    "feedback": len(fam_feedback),
                    "accuracy": round(
                        sum(1 for r in fam_feedback if r["feedback_correct"])
                        / max(len(fam_feedback), 1), 3
                    ) if fam_feedback else None,
                    "ood_rate": round(
                        sum(1 for r in fam_rows if r["ood"])
                        / max(len(fam_rows), 1), 3
                    ),
                    "session_ood": self.session_ood(fam["family_id"]),
                }
                if by_family[fam["family_id"]]["session_ood"]:
                    summary["domain_shift_families"].append(fam["family_id"])
            summary["by_family"] = by_family
        return summary

    # ---- export -------------------------------------------------------------
    def _export_salt(self):
        path = os.path.join(self.root, ".export_salt")
        if not os.path.exists(path):
            with open(path, "w") as f:
                f.write(secrets.token_hex(32))
        with open(path) as f:
            return f.read().strip().encode()

    def export(self, out_dir, family_id=None, include_audio=False,
               include_notes=False):
        out_dir = os.path.expanduser(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        salt = self._export_salt()

        def fam_hash(value):
            return hmac.new(salt, value.encode(), hashlib.sha256).hexdigest()[:16]

        query = """
            SELECT e.*, f.age_days, f.consent_version, f.withdrawn
            FROM events e JOIN families f ON f.family_id = e.family_id
            WHERE f.withdrawn = 0
        """
        params = ()
        if family_id:
            query += " AND e.family_id = ?"
            params = (family_id,)
        query += " ORDER BY e.ts"
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(query, params).fetchall()]

        fields = [
            "event_id", "family_hash", "timestamp", "scenario", "cause",
            "confidence", "model", "fused_cause", "fused_confidence",
            "audio_cause", "audio_confidence", "vision_cause",
            "vision_confidence", "escalated", "critical_override",
            "latency_ms", "feedback_cause", "feedback_correct",
            "audio_retained", "age_days", "consent_version",
            "ood", "trusted",
        ]
        if include_notes:
            fields.append("feedback_notes")
        csv_path = os.path.join(out_dir, "events.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            audio_count = 0
            for row in rows:
                retained = bool(row["audio_path"])
                if include_audio and retained:
                    src = os.path.join(self.root, row["audio_path"])
                    if os.path.exists(src):
                        dest_dir = os.path.join(out_dir, "audio")
                        os.makedirs(dest_dir, exist_ok=True)
                        shutil.copy2(
                            src,
                            os.path.join(dest_dir, os.path.basename(src)),
                        )
                        audio_count += 1
                record = {
                    "event_id": row["id"],
                    "family_hash": fam_hash(row["family_id"]),
                    "timestamp": time.strftime(
                        "%Y-%m-%dT%H:%M:%S", time.localtime(row["ts"])
                    ),
                    "scenario": row["scenario"],
                    "cause": row["cause"],
                    "confidence": row["confidence"],
                    "model": row["model"],
                    "fused_cause": row["fused_cause"],
                    "fused_confidence": row["fused_confidence"],
                    "audio_cause": row["audio_cause"],
                    "audio_confidence": row["audio_confidence"],
                    "vision_cause": row["vision_cause"],
                    "vision_confidence": row["vision_confidence"],
                    "escalated": row["escalated"],
                    "critical_override": row["critical_override"],
                    "latency_ms": row["latency_ms"],
                    "feedback_cause": row["feedback_cause"],
                    "feedback_correct": row["feedback_correct"],
                    "audio_retained": retained,
                    "age_days": row["age_days"],
                    "consent_version": row["consent_version"],
                    "ood": row["ood"],
                    "trusted": row["trusted"],
                }
                if include_notes:
                    record["feedback_notes"] = row["feedback_notes"]
                writer.writerow(record)

        manifest = {
            "schema": "cry-agent-pilot-export-v1",
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rows": len(rows),
            "audio_files": audio_count,
            "families": len({r["family_id"] for r in rows}),
            "include_audio": bool(include_audio),
            "include_notes": bool(include_notes),
            "notes": "Family IDs are HMAC-pseudonymized. No names are stored.",
        }
        with open(os.path.join(out_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        return manifest

    def export_training_set(self, out_dir, family_id=None):
        """Copy only labeled, audio-retained events into class folders.

        This is the bridge from household feedback to offline retraining.
        """
        out_dir = os.path.expanduser(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        query = """
            SELECT e.id, e.family_id, e.audio_path, e.feedback_cause
            FROM events e
            JOIN families f ON f.family_id = e.family_id
            WHERE f.withdrawn = 0
              AND e.feedback_cause IS NOT NULL
              AND e.feedback_cause != 'unknown'
              AND e.audio_path IS NOT NULL
        """
        params = ()
        if family_id:
            query += " AND e.family_id = ?"
            params = (family_id,)
        query += " ORDER BY e.id"
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(query, params).fetchall()]

        counts = Counter()
        for row in rows:
            src = os.path.join(self.root, row["audio_path"])
            if not os.path.exists(src):
                continue
            label = row["feedback_cause"]
            label_dir = os.path.join(out_dir, label)
            os.makedirs(label_dir, exist_ok=True)
            ext = os.path.splitext(src)[1] or ".wav"
            shutil.copy2(
                src, os.path.join(label_dir, f"pilot_{row['id']:06d}{ext}")
            )
            counts[label] += 1

        manifest = {
            "schema": "cry-agent-pilot-training-v1",
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "clips": sum(counts.values()),
            "per_class": dict(sorted(counts.items())),
            "note": "Only events with parent-confirmed cause and opt-in audio.",
        }
        with open(os.path.join(out_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        return manifest

    def labeled_audio(self, family_id):
        """Audio-retained events with a parent-confirmed cause."""
        family = self.get_family(family_id)
        if not family or family["withdrawn"]:
            return []
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT audio_path, feedback_cause
                FROM events
                WHERE family_id = ?
                  AND feedback_cause IS NOT NULL
                  AND feedback_cause != 'unknown'
                  AND audio_path IS NOT NULL
                ORDER BY id
            """, (family_id,)).fetchall()
        clips = []
        for row in rows:
            path = os.path.join(self.root, row["audio_path"])
            if os.path.exists(path):
                clips.append((path, row["feedback_cause"]))
        return clips

    def family_audio(self, family_id):
        """All retained audio for unsupervised family adaptation."""
        family = self.get_family(family_id)
        if not family or family["withdrawn"]:
            return []
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT DISTINCT audio_path FROM events
                WHERE family_id = ? AND audio_path IS NOT NULL
            """, (family_id,)).fetchall()
        paths = []
        for row in rows:
            path = os.path.join(self.root, row["audio_path"])
            if os.path.exists(path):
                paths.append(path)
        return paths


def _pairs(items):
    values = {}
    for item in items or []:
        key, _, raw = item.partition("=")
        if not key or not _:
            raise SystemExit(f"Expected key=value, got: {item}")
        try:
            values[key] = float(raw)
        except ValueError:
            values[key] = raw
    return values


def _print_report(report):
    print(f"Families:           {report['active_families']}/{report['families']} active")
    print(f"Events:             {report['events']}")
    print(f"Feedback coverage:  {report['feedback_coverage']:.0%} "
          f"({report['feedback_events']} events)")
    if report["accuracy_on_feedback"] is None:
        print("Accuracy:           n/a")
    else:
        print(f"Accuracy:           {report['accuracy_on_feedback']:.1%}")
    print(f"Escalation rate:    {report['escalation_rate']:.0%}")
    print(f"Override rate:      {report['override_rate']:.0%}")
    print(f"OOD / untrusted:    {report['ood_rate']:.0%} / "
          f"{report['untrusted_rate']:.0%}")
    print(f"Latency p50/p95:    {report['latency_ms']['p50']} / "
          f"{report['latency_ms']['p95']} ms")
    print(f"Audio retained:     {report['audio_retained']}")
    if report["per_cause_feedback"]:
        print("\nFeedback by cause:")
        for cause, stats in report["per_cause_feedback"].items():
            print(f"  {cause:15s} {stats['correct']:>3d}/{stats['total']:<3d} "
                  f"{stats['accuracy']:.0%}")
    if report.get("by_family"):
        print("\nBy family:")
        for family_id, stats in report["by_family"].items():
            acc = "n/a" if stats["accuracy"] is None else f"{stats['accuracy']:.0%}"
            print(f"  {family_id:16s} age={stats['age_days']:>4d}d "
                  f"events={stats['events']:>3d} feedback={stats['feedback']:>3d} "
                  f"acc={acc} ood={stats['ood_rate']:.0%}"
                  + (" DOMAIN-SHIFT" if stats["session_ood"] else ""))


def main():
    parser = argparse.ArgumentParser(description="cry-agent pilot harness")
    parser.add_argument("--root", help="pilot data directory")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="enroll one family")
    p_init.add_argument("--age-days", type=int, required=True)
    p_init.add_argument("--consent", action="store_true", required=True)
    p_init.add_argument("--consent-version", default=CONSENT_VERSION)
    p_init.add_argument("--audio-retention", action="store_true")
    p_init.add_argument("--notes", default="")
    p_init.add_argument("--family-id")

    p_run = sub.add_parser("run", help="run the pipeline once and log it")
    p_run.add_argument("--family", required=True)
    p_run.add_argument("--scenario", default="baby_cry")
    p_run.add_argument("--audio")
    p_run.add_argument("--postures", default="")
    p_run.add_argument("--face")
    p_run.add_argument("--temp", type=float)
    p_run.add_argument("--noise", type=float)
    p_run.add_argument("--feed-gap", type=float)
    p_run.add_argument("--sleep-gap", type=float)
    p_run.add_argument("--adapter", help="family calibrator .joblib")
    p_run.add_argument("--no-adapter", action="store_true")
    p_run.add_argument("--context-field", action="append", metavar="K=V")
    p_run.add_argument("--sensor", action="append", metavar="K=V")

    p_feedback = sub.add_parser("feedback", help="record parent feedback")
    p_feedback.add_argument("--event", type=int, required=True)
    p_feedback.add_argument("--cause")
    p_feedback.add_argument("--correct", action="store_true")
    p_feedback.add_argument("--wrong", action="store_true")
    p_feedback.add_argument("--notes", default="")

    p_report = sub.add_parser("report", help="print pilot metrics")
    p_report.add_argument("--family")
    p_report.add_argument("--json", action="store_true")

    p_export = sub.add_parser("export", help="export anonymized events")
    p_export.add_argument("--out", required=True)
    p_export.add_argument("--family")
    p_export.add_argument("--include-audio", action="store_true")
    p_export.add_argument("--include-notes", action="store_true")

    p_train = sub.add_parser(
        "export-training",
        help="copy audio-retained, feedback-labeled events into class folders",
    )
    p_train.add_argument("--out", required=True)
    p_train.add_argument("--family")

    p_cal = sub.add_parser(
        "calibrate",
        help="build a per-family calibrator from feedback-labelled audio",
    )
    p_cal.add_argument("--family", required=True)
    p_cal.add_argument("--out")
    p_cal.add_argument("--shots", type=int, default=20)
    p_cal.add_argument("--min-clips", type=int, default=10)

    p_withdraw = sub.add_parser("withdraw", help="withdraw consent")
    p_withdraw.add_argument("--family", required=True)
    p_withdraw.add_argument("--keep-audio", action="store_true")

    sub.add_parser("families", help="list enrolled families")
    args = parser.parse_args()
    store = PilotStore(args.root)

    if args.command == "init":
        family_id = store.add_family(
            args.age_days, args.consent_version, args.audio_retention,
            args.notes, args.family_id,
        )
        parent_token = store.issue_parent_token(family_id)
        print(f"family_id={family_id}")
        print(f"parent_token={parent_token}")
        print(
            "parent_link=/parent#token=<parent_token> "
            "(share only with this household)"
        )
        print(f"audio_retention={bool(args.audio_retention)}")
        print(f"consent_version={args.consent_version}")
        return

    if args.command == "families":
        for family in store.list_families():
            status = "withdrawn" if family["withdrawn"] else "active"
            print(f"{family['family_id']:18s} age={family['age_days']:>4d}d "
                  f"events={family['events']:>3d} audio={family['audio_retention']} "
                  f"{status}")
        return

    if args.command == "report":
        report = store.report(args.family)
        if args.json:
            print(json.dumps(report, indent=2, default=_json_default))
        else:
            _print_report(report)
        return

    if args.command == "export":
        manifest = store.export(
            args.out, args.family, args.include_audio, args.include_notes
        )
        print(json.dumps(manifest, indent=2))
        return

    if args.command == "export-training":
        manifest = store.export_training_set(args.out, args.family)
        print(json.dumps(manifest, indent=2))
        return

    if args.command == "withdraw":
        store.withdraw(args.family, delete_audio=not args.keep_audio)
        print(f"withdrawn {args.family}")
        return

    if args.command == "feedback":
        if not args.cause and not args.correct and not args.wrong:
            raise SystemExit("Pass --cause, --correct, or --wrong")
        correct = True if args.correct else (False if args.wrong else None)
        store.record_feedback(args.event, args.cause, correct, args.notes)
        print(f"feedback recorded for event {args.event}")
        return

    if args.command == "calibrate":
        import joblib
        import numpy as np

        from adapt import FamilyCalibrator
        from audio_inference import CryAudioClassifier

        family = store.get_family(args.family)
        if not family:
            raise SystemExit(f"Unknown family: {args.family}")
        if family["withdrawn"]:
            raise SystemExit(f"Family {args.family} has withdrawn consent")

        labeled = store.labeled_audio(args.family)
        if len(labeled) < args.min_clips:
            raise SystemExit(
                f"Need at least {args.min_clips} labelled audio clips, "
                f"found {len(labeled)}. Record feedback with --cause first."
            )

        clf = CryAudioClassifier()
        X_labeled, y_labeled, files = [], [], []
        for path, label in labeled:
            for feat in clf.features_from_file(path):
                X_labeled.append(feat)
                y_labeled.append(label)
                files.append(path)

        X_unlabeled = []
        for path in store.family_audio(args.family):
            X_unlabeled.extend(clf.features_from_file(path))

        stats_path = os.path.join(
            os.path.dirname(clf.model_path), "source_stats.npz"
        )
        mean = cov = None
        if os.path.exists(stats_path):
            stats = np.load(stats_path)
            mean, cov = stats["mean"], stats["cov"]

        calibrator = FamilyCalibrator.fit(
            clf.pipeline,
            clf.pipeline.named_steps["scaler"],
            clf.classes,
            np.asarray(X_labeled),
            y_labeled,
            files=files,
            X_unlabeled=np.asarray(X_unlabeled) if X_unlabeled else None,
            source_mean=mean,
            source_cov=cov,
            max_shots=args.shots,
        )
        out = args.out or os.path.join(
            store.root, "adapters", f"{args.family}.joblib"
        )
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        joblib.dump(calibrator, out)
        print(f"adapter={out}")
        print(f"method={calibrator.method} shots={calibrator.shots} "
              f"clips={len(labeled)} segments={len(X_labeled)}")
        if calibrator.validation:
            print("validation_balanced_accuracy="
                  + json.dumps(calibrator.validation, sort_keys=True))
        return

    if args.command == "run":
        from config import load_config
        from pipeline import CryAgentPipeline
        from baby_profile import BabyProfile

        family = store.get_family(args.family)
        if not family:
            raise SystemExit(f"Unknown family: {args.family}")
        if family["withdrawn"]:
            raise SystemExit(f"Family {args.family} has withdrawn consent")

        scenario = args.scenario
        pipeline = CryAgentPipeline(load_config(), scenario)
        if not args.no_adapter:
            adapter_path = args.adapter or os.path.join(
                store.root, "adapters", f"{args.family}.joblib"
            )
            if os.path.exists(adapter_path):
                pipeline.audio_clf = pipeline._audio()
                pipeline.audio_clf.load_family_adapter(adapter_path)
                print(f"adapter={adapter_path}")
        profile = BabyProfile(age_days=family["age_days"])
        if args.feed_gap is not None:
            profile.last_feed_time = time.time() - args.feed_gap * 3600
        if args.sleep_gap is not None:
            profile.last_sleep_end = time.time() - args.sleep_gap * 3600

        result = pipeline.run(
            audio_path=args.audio,
            postures=[p.strip() for p in args.postures.split(",") if p.strip()],
            face_state=args.face,
            room_temp=args.temp,
            ambient_noise_db=args.noise,
            profile=profile,
            context_values=_pairs(args.context_field),
            env_values=_pairs(args.sensor),
        )
        event_id = store.log_result(args.family, result, args.audio)
        print(f"event_id={event_id}")
        print(f"cause={result.cause} confidence={result.confidence:.0%} "
              f"model={result.model} latency={result.latency_ms:.0f}ms")
        print(f"ood={result.audio_ood} trusted={result.trusted}")
        if store.session_ood(args.family):
            store.mark_untrusted(event_id)
            print("WARNING: session-level OOD shift detected; "
                  "this event is marked untrusted.")
        if args.audio and not family["audio_retention"]:
            print("audio not retained (family did not opt in)")
        if args.audio and family["audio_retention"]:
            print("audio retained locally for this family")


if __name__ == "__main__":
    main()
