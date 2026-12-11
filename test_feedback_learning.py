import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from feedback_learning import (
    CLASSES,
    CalibrationArtifact,
    FeedbackDataError,
    FeedbackStore,
    LearningConfig,
    LearningLoop,
    SCORE_SCHEMA,
    SYNTHETIC_MODEL_FINGERPRINT,
    family_disjoint_evaluation,
    fit_calibration,
    import_pilot_database,
    seed_demo_data,
)
from feedback_runtime import FamilyFeedbackRuntime
from pilot import PilotStore


TEST_MODEL_FINGERPRINT = SYNTHETIC_MODEL_FINGERPRINT


def event_probabilities(actual, predicted="hungry"):
    probabilities = {cause: 0.02 for cause in CLASSES}
    probabilities[predicted] = 0.68
    probabilities[actual] += 0.18
    total = sum(probabilities.values())
    return {cause: value / total for cause, value in probabilities.items()}


def apply_event(artifact, event):
    contract = event.compatibility()
    return artifact.apply(
        event.probabilities,
        event.family_id,
        model_version=contract["model_version"],
        model_fingerprint=contract["model_fingerprint"],
        score_schema=contract["score_schema"],
        class_order=contract["class_order"],
    )


class FeedbackStoreTests(unittest.TestCase):
    def test_feedback_status_semantics_and_active_learning(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            correct = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities=event_probabilities("hungry"),
                model_fingerprint=TEST_MODEL_FINGERPRINT,
            )
            store.record_feedback(correct, status="correct")
            wrong = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities=event_probabilities("discomfort"),
                model_fingerprint=TEST_MODEL_FINGERPRINT,
            )
            store.record_feedback(
                wrong, status="wrong", actual_cause="discomfort"
            )
            unknown = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities=event_probabilities("sleepy"),
                model_fingerprint=TEST_MODEL_FINGERPRINT,
            )
            store.record_feedback(unknown, status="unknown")
            pending = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities={"hungry": 0.36, "sleepy": 0.34},
                trusted=False,
                ood=True,
                model_fingerprint=TEST_MODEL_FINGERPRINT,
            )

            self.assertEqual(store.get_event(correct).reliable_label(), "hungry")
            self.assertEqual(
                store.get_event(wrong).reliable_label(), "discomfort"
            )
            self.assertIsNone(store.get_event(unknown).reliable_label())
            candidates = store.active_learning_candidates(limit=1)
            self.assertEqual(candidates[0]["event_id"], pending)
            self.assertIn("low_trust", candidates[0]["reasons"])
            self.assertIn("ood", candidates[0]["reasons"])

    def test_wrong_feedback_requires_real_cause(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            event_id = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities=event_probabilities("sleepy"),
                model_fingerprint=TEST_MODEL_FINGERPRINT,
            )
            with self.assertRaises(FeedbackDataError):
                store.record_feedback(event_id, status="wrong")
            store.record_feedback(
                event_id,
                status="wrong",
                allow_partial_wrong=True,
            )
            self.assertIsNone(store.get_event(event_id).reliable_label())

    def test_missing_model_fingerprint_is_never_used_for_training(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            event_id = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities=event_probabilities("hungry"),
            )
            store.record_feedback(event_id, status="correct")
            with self.assertRaisesRegex(
                FeedbackDataError, "missing model fingerprints"
            ):
                fit_calibration(store.list_events(reliable_only=True))
            loop = LearningLoop(
                store,
                Path(root) / "artifacts",
                config=LearningConfig(
                    min_train_events=1,
                    min_eval_events=1,
                    min_families=1,
                    require_pain_evaluation=False,
                    require_family_disjoint_evaluation=False,
                ),
            )
            report = loop.run_cycle(auto_promote=True)
            self.assertFalse(report["promoted"])
            self.assertIn(
                "no_feedback_with_model_fingerprint",
                report["reasons"],
            )

    def test_legacy_fingerprint_is_unavailable_without_breaking_load(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            event_id = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities=event_probabilities("hungry"),
            )
            store.record_feedback(event_id, status="correct")
            with store._connect() as connection:
                connection.execute(
                    "UPDATE events SET model_fingerprint = ? "
                    "WHERE event_id = ?",
                    ("a" * 64, event_id),
                )
            event = store.get_event(event_id)
            self.assertEqual(event.model_fingerprint, "")

            artifact = CalibrationArtifact.identity()
            artifact.version = 1
            artifact.model_version = "legacy"
            artifact.model_fingerprint = "b" * 64
            artifact.score_schema = SCORE_SCHEMA
            artifact.class_order = CLASSES
            path = Path(root) / "legacy.json"
            artifact.save(path)
            loaded = CalibrationArtifact.load(path)
            self.assertEqual(loaded.model_fingerprint, "")
            self.assertIsNone(loaded.compatibility())


class CalibrationTests(unittest.TestCase):
    def test_transition_source_uses_probability_argmax_not_final_cause(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            event_id = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities=event_probabilities(
                    "discomfort", predicted="pain"
                ),
                model_fingerprint=TEST_MODEL_FINGERPRINT,
            )
            store.record_feedback(
                event_id,
                status="wrong",
                actual_cause="sleepy",
            )
            event = store.get_event(event_id)
            artifact = fit_calibration(
                [event],
                prior_strength=0.01,
                family_prior_strength=0.01,
            )
            pain_index = CLASSES.index("pain")
            hungry_index = CLASSES.index("hungry")
            sleepy_index = CLASSES.index("sleepy")
            self.assertEqual(
                max(
                    range(len(CLASSES)),
                    key=lambda index: (
                        artifact.global_transition[pain_index][index]
                    ),
                ),
                sleepy_index,
            )
            self.assertEqual(
                max(
                    range(len(CLASSES)),
                    key=lambda index: (
                        artifact.global_transition[hungry_index][index]
                    ),
                ),
                hungry_index,
            )
            adjusted = apply_event(artifact, event)
            self.assertEqual(
                max(range(len(CLASSES)), key=lambda index: adjusted[index]),
                sleepy_index,
            )

    def test_family_transition_learns_household_specific_shift(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            for index in range(30):
                event_id = store.add_event(
                    family_id="family_A",
                    predicted_cause="hungry",
                    probabilities=event_probabilities(
                        "discomfort", predicted="hungry"
                    ),
                    occurred_at=1000 + index,
                    model_fingerprint=TEST_MODEL_FINGERPRINT,
                )
                store.record_feedback(
                    event_id,
                    status="wrong",
                    actual_cause="discomfort",
                )
            events = store.list_events(reliable_only=True)
            artifact = fit_calibration(events)
            adjusted = apply_event(artifact, events[0])
            self.assertEqual(
                max(range(len(CLASSES)), key=lambda index: adjusted[index]),
                CLASSES.index("discomfort"),
            )
            self.assertGreater(adjusted[CLASSES.index("discomfort")], 0.70)

    def test_family_shrinkage_reduces_single_feedback_impact(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            event_id = store.add_event(
                family_id="new_family",
                predicted_cause="hungry",
                probabilities=event_probabilities("sleepy"),
                model_fingerprint=TEST_MODEL_FINGERPRINT,
            )
            store.record_feedback(
                event_id, status="wrong", actual_cause="sleepy"
            )
            artifact = fit_calibration(
                store.list_events(reliable_only=True),
                family_prior_strength=100.0,
            )
            global_transition = artifact.global_transition
            family_transition = artifact.family_transitions["new_family"]
            distance = sum(
                abs(
                    family_transition[row][column]
                    - global_transition[row][column]
                )
                for row in range(len(CLASSES))
                for column in range(len(CLASSES))
            )
            self.assertLess(distance, 0.2)

    def test_model_contract_is_required_for_artifact_application(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            event_id = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities=event_probabilities("sleepy"),
                model_version="classifier-v1",
                model_fingerprint=TEST_MODEL_FINGERPRINT,
            )
            store.record_feedback(
                event_id, status="wrong", actual_cause="sleepy"
            )
            event = store.get_event(event_id)
            artifact = fit_calibration([event])
            matched = apply_event(artifact, event)
            fallback = artifact.apply(
                event.probabilities,
                event.family_id,
                model_version="classifier-v2",
                model_fingerprint=f"sha256:{'d' * 64}",
                score_schema=event.score_schema,
                class_order=event.class_order,
            )
            self.assertEqual(
                fallback,
                [
                    float(event.probabilities[CLASSES.index(cause)])
                    for cause in CLASSES
                ],
            )
            self.assertNotEqual(matched, fallback)

    def test_fit_rejects_mixed_model_contracts(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            for model_version in ("classifier-v1", "classifier-v2"):
                event_id = store.add_event(
                    family_id="family_A",
                    predicted_cause="hungry",
                    probabilities=event_probabilities("hungry"),
                    model_version=model_version,
                    model_fingerprint=TEST_MODEL_FINGERPRINT,
                )
                store.record_feedback(event_id, status="correct")
            with self.assertRaisesRegex(
                FeedbackDataError, "incompatible model contracts"
            ):
                fit_calibration(store.list_events(reliable_only=True))

    def test_fixed_class_metrics_report_missing_support(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            seed_demo_data(store, events_per_family=20)
            config = LearningConfig(
                min_train_events=10,
                min_eval_events=5,
                min_families=2,
                require_pain_evaluation=False,
            )
            loop = LearningLoop(
                store, Path(root) / "artifacts", config=config
            )
            report = loop.run_cycle(auto_promote=False)
            discovery = family_disjoint_evaluation(
                store.list_events(reliable_only=True)
            )
            metrics = discovery["calibrated"]
            self.assertEqual(set(metrics["support"]), set(CLASSES))
            self.assertEqual(metrics["observed_classes"], 4)
            self.assertIsNone(metrics["recall"]["pain"])
            self.assertIn("family_disjoint", report["metrics"])
            self.assertIn(
                "family_disjoint_log_loss_regression", report["reasons"]
            )

    def test_global_transition_does_not_let_large_family_dominate(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            for index in range(100):
                event_id = store.add_event(
                    family_id="large_family",
                    predicted_cause="hungry",
                    probabilities=event_probabilities("pain"),
                    occurred_at=index,
                    model_fingerprint=TEST_MODEL_FINGERPRINT,
                )
                store.record_feedback(
                    event_id, status="wrong", actual_cause="pain"
                )
            event_id = store.add_event(
                family_id="small_family",
                predicted_cause="hungry",
                probabilities=event_probabilities("hungry"),
                occurred_at=101,
                model_fingerprint=TEST_MODEL_FINGERPRINT,
            )
            store.record_feedback(event_id, status="correct")
            artifact = fit_calibration(
                store.list_events(reliable_only=True)
            )
            hungry_row = artifact.global_transition[CLASSES.index("hungry")]
            self.assertLess(
                hungry_row[CLASSES.index("pain")],
                hungry_row[CLASSES.index("hungry")],
            )

    def test_artifact_round_trip_is_atomic_and_stable(self):
        with tempfile.TemporaryDirectory() as root:
            artifact = CalibrationArtifact.identity()
            artifact.version = 7
            path = Path(root) / "artifact.json"
            artifact.save(path)
            loaded = CalibrationArtifact.load(path)
            self.assertEqual(loaded.version, 7)
            self.assertEqual(
                loaded.apply(
                    {"hungry": 0.8, "discomfort": 0.2}, "family_A"
                ),
                [0.0, 0.2, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0],
            )


class LearningLoopTests(unittest.TestCase):
    def test_demo_cycle_promotes_only_when_gate_passes(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            seed_demo_data(store, events_per_family=80)
            config = LearningConfig(
                min_train_events=20,
                min_eval_events=8,
                min_families=2,
                require_pain_evaluation=False,
                require_family_disjoint_evaluation=False,
            )
            loop = LearningLoop(
                store, Path(root) / "artifacts", config=config
            )
            shadow = loop.run_cycle(auto_promote=False)
            self.assertEqual(shadow["decision"], "shadow_ready")
            promoted = loop.run_cycle(auto_promote=True)
            self.assertTrue(promoted["promoted"])
            self.assertEqual(promoted["active_version"], 1)
            self.assertTrue((Path(root) / "artifacts" / "champion.json").exists())

    def test_active_model_does_not_consume_new_model_feedback(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            seed_demo_data(store, events_per_family=40)
            loop = LearningLoop(
                store,
                Path(root) / "artifacts",
                config=LearningConfig(
                    min_train_events=20,
                    min_eval_events=8,
                    min_families=2,
                    require_pain_evaluation=False,
                    require_family_disjoint_evaluation=False,
                ),
            )
            promoted = loop.run_cycle(auto_promote=True)
            self.assertTrue(promoted["promoted"])
            for index in range(30):
                event_id = store.add_event(
                    family_id="new_model_family",
                    predicted_cause="hungry",
                    probabilities=event_probabilities("hungry"),
                    model_version="classifier-v2",
                    occurred_at=100_000 + index,
                    model_fingerprint=f"sha256:{'e' * 64}",
                )
                store.record_feedback(event_id, status="correct")
            mixed = loop.run_cycle(auto_promote=True)
            self.assertGreaterEqual(mixed["events"]["incompatible"], 30)
            champion = CalibrationArtifact.load(loop.champion_path)
            self.assertEqual(champion.model_version, "synthetic-global-v1")

    def test_legacy_artifact_without_contract_cannot_auto_promote(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            seed_demo_data(store, events_per_family=30)
            loop = LearningLoop(store, Path(root) / "artifacts")
            legacy = CalibrationArtifact.identity()
            legacy.version = 3
            legacy.save(loop.champion_path)

            report = loop.run_cycle(auto_promote=True)
            self.assertFalse(report["promoted"])
            self.assertEqual(report["champion_version"], 3)
            self.assertIn(
                "active_artifact_missing_compatibility",
                report["reasons"],
            )

    def test_pain_gate_blocks_missing_pain_evaluation(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            seed_demo_data(store, events_per_family=40)
            loop = LearningLoop(
                store,
                Path(root) / "artifacts",
                config=LearningConfig(
                    min_train_events=10,
                    min_eval_events=5,
                    min_families=2,
                    require_pain_evaluation=True,
                ),
            )
            report = loop.run_cycle(auto_promote=True)
            self.assertFalse(report["promoted"])
            self.assertEqual(report["decision"], "shadow_rejected")
            self.assertIn(
                "insufficient_pain_evaluation", report["reasons"]
            )

    def test_family_disjoint_pain_gate_checks_aggregate_and_folds(self):
        with tempfile.TemporaryDirectory() as root:
            store = FeedbackStore(Path(root) / "feedback.db")
            loop = LearningLoop(
                store,
                Path(root) / "artifacts",
                config=LearningConfig(
                    require_pain_evaluation=True,
                    min_pain_eval_events=5,
                    min_non_pain_eval_events=10,
                    max_false_pain_rate=0.02,
                ),
            )
            champion = {
                "calibrated": {
                    "log_loss": 0.8,
                    "accuracy": 0.8,
                    "ece": 0.1,
                    "pain_recall": 0.8,
                    "n_pain": 10,
                    "n_non_pain": 40,
                    "false_pain_rate": 0.01,
                }
            }
            candidate = {
                "calibrated": {
                    "log_loss": 0.8,
                    "accuracy": 0.8,
                    "ece": 0.1,
                    "pain_recall": 0.8,
                    "n_pain": 10,
                    "n_non_pain": 40,
                    "false_pain_rate": 0.01,
                }
            }
            family_disjoint = {
                "base": {
                    "n": 50,
                    "log_loss": 0.8,
                    "accuracy": 0.8,
                    "ece": 0.1,
                    "pain_recall": 0.9,
                    "n_pain": 10,
                    "n_non_pain": 40,
                    "false_pain_rate": 0.01,
                },
                "calibrated": {
                    "n": 50,
                    "log_loss": 0.8,
                    "accuracy": 0.8,
                    "ece": 0.1,
                    "pain_recall": 0.7,
                    "n_pain": 10,
                    "n_non_pain": 40,
                    "false_pain_rate": 0.05,
                },
                "folds": [
                    {
                        "held_out_family": "family_safe",
                        "metrics": {
                            "base": {"pain_recall": 0.9},
                            "calibrated": {
                                "n_pain": 5,
                                "n_non_pain": 20,
                                "pain_recall": 0.9,
                                "false_pain_rate": 0.0,
                            },
                        },
                    },
                    {
                        "held_out_family": "family_risk",
                        "metrics": {
                            "base": {"pain_recall": 0.9},
                            "calibrated": {
                                "n_pain": 5,
                                "n_non_pain": 20,
                                "pain_recall": 0.6,
                                "false_pain_rate": 0.10,
                            },
                        },
                    },
                ],
            }
            reasons = loop._promotion_reasons(
                train=[],
                evaluation=[],
                champion_metrics=champion,
                candidate_metrics=candidate,
                family_disjoint_metrics=family_disjoint,
            )
            self.assertIn(
                "family_disjoint_false_pain_rate_above_limit", reasons
            )
            self.assertIn(
                "family_disjoint_pain_recall_regression", reasons
            )
            self.assertIn(
                "family_disjoint_fold_false_pain_rate:family_risk",
                reasons,
            )
            self.assertIn(
                "family_disjoint_fold_pain_recall:family_risk",
                reasons,
            )


class PilotImportTests(unittest.TestCase):
    def test_import_reads_metadata_only_and_does_not_copy_audio_path(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            source_path = root_path / "pilot.db"
            connection = sqlite3.connect(source_path)
            connection.executescript(
                """
                CREATE TABLE families (
                    family_id TEXT PRIMARY KEY,
                    withdrawn INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE events (
                    id INTEGER PRIMARY KEY,
                    family_id TEXT,
                    ts REAL,
                    cause TEXT,
                    confidence REAL,
                    model TEXT,
                    trusted INTEGER DEFAULT 1,
                    ood INTEGER DEFAULT 0,
                    signals_json TEXT,
                    feedback_cause TEXT,
                    feedback_correct INTEGER,
                    feedback_ts REAL
                );
                """
            )
            connection.execute(
                "INSERT INTO families VALUES ('family_A', 0)"
            )
            probabilities = event_probabilities(
                "discomfort", predicted="hungry"
            )
            connection.execute(
                """
                INSERT INTO events VALUES (
                    1, 'family_A', 1000, 'hungry', 0.7, 'base',
                    1, 0, ?, 'discomfort', 0, 2000
                )
                """,
                (json.dumps({"probabilities": probabilities}),),
            )
            connection.commit()
            connection.close()

            store = FeedbackStore(root_path / "isolated.db")
            stats = import_pilot_database(source_path, store)
            event = store.get_event("pilot:1")
            self.assertEqual(stats["imported_full_probabilities"], 1)
            self.assertEqual(event.reliable_label(), "discomfort")
            with store._connect() as isolated:
                columns = {
                    row[1]
                    for row in isolated.execute("PRAGMA table_info(events)")
                }
            self.assertNotIn("audio_path", columns)

    def test_import_prefers_new_probability_and_contract_columns(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            source_path = root_path / "pilot.db"
            connection = sqlite3.connect(source_path)
            connection.executescript(
                """
                CREATE TABLE families (
                    family_id TEXT PRIMARY KEY,
                    withdrawn INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE events (
                    id INTEGER PRIMARY KEY,
                    family_id TEXT,
                    ts REAL,
                    cause TEXT,
                    confidence REAL,
                    model TEXT,
                    trusted INTEGER DEFAULT 1,
                    ood INTEGER DEFAULT 0,
                    signals_json TEXT,
                    probabilities_json TEXT,
                    model_fingerprint TEXT,
                    score_schema TEXT,
                    class_order_json TEXT,
                    feedback_cause TEXT,
                    feedback_correct INTEGER,
                    feedback_ts REAL
                );
                """
            )
            connection.execute(
                "INSERT INTO families VALUES ('family_A', 0)"
            )
            old_scores = {cause: 0.01 for cause in CLASSES}
            old_scores["hungry"] = 0.93
            new_scores = {cause: 0.0 for cause in CLASSES}
            new_scores["pain"] = 0.30
            new_scores["hungry"] = 0.16
            new_scores["sleepy"] = 0.54
            connection.execute(
                """
                INSERT INTO events VALUES (
                    1, 'family_A', 1000, 'hungry', 0.93, 'fusion', 1, 0,
                    ?, ?, ?, ?, ?, NULL, NULL, NULL
                )
                """,
                (
                    json.dumps({"probabilities": old_scores}),
                    json.dumps(new_scores),
                    TEST_MODEL_FINGERPRINT,
                    SCORE_SCHEMA,
                    json.dumps(CLASSES),
                ),
            )
            connection.execute(
                """
                INSERT INTO events VALUES (
                    2, 'family_A', 1001, 'hungry', 0.93, 'fusion', 1, 0,
                    ?, ?, NULL, 'incompatible-schema', ?, NULL, NULL, NULL
                )
                """,
                (
                    json.dumps({"probabilities": old_scores}),
                    json.dumps(new_scores),
                    json.dumps(CLASSES),
                ),
            )
            connection.commit()
            connection.close()

            store = FeedbackStore(root_path / "isolated.db")
            stats = import_pilot_database(source_path, store)
            event = store.get_event("pilot:1")
            self.assertIsNotNone(event)
            self.assertAlmostEqual(
                event.probabilities[CLASSES.index("pain")], 0.30
            )
            self.assertAlmostEqual(
                event.probabilities[CLASSES.index("hungry")], 0.16
            )
            self.assertEqual(
                event.model_fingerprint, TEST_MODEL_FINGERPRINT
            )
            self.assertEqual(stats["imported_full_probabilities"], 1)
            self.assertEqual(stats["skipped_incompatible_contract"], 1)
            self.assertIsNone(store.get_event("pilot:2"))


class PilotRuntimeSafetyTests(unittest.TestCase):
    @staticmethod
    def result(cause):
        return type(
            "Result",
            (),
            {
                "cause": cause,
                "confidence": 0.8,
                "model": "classifier-v1",
                "model_fingerprint": TEST_MODEL_FINGERPRINT,
                "score_schema": SCORE_SCHEMA,
                "class_order": CLASSES,
                "fused_cause": cause,
                "fused_confidence": 0.8,
                "audio_cause": cause,
                "audio_confidence": 0.8,
                "vision_cause": None,
                "vision_confidence": 0.0,
                "escalated": False,
                "critical_override": False,
                "audio_ood": False,
                "session_ood": False,
                "latency_ms": 10.0,
                "trusted": True,
                "scenario": "baby_cry",
                "per_signal": {},
                "all_scores": {
                    label: (0.8 if label == cause else 0.02)
                    for label in CLASSES
                },
            },
        )()

    def test_unknown_event_is_skipped_and_hook_failure_is_retriable(self):
        with tempfile.TemporaryDirectory() as root:
            store = PilotStore(root)
            family = store.add_family(
                age_days=42, family_id="family_unknown"
            )

            def broken_hook(_event_id):
                raise RuntimeError("temporary derived-store outage")

            store.set_event_created_hook(broken_hook)
            unknown_id = store.log_result(family, self.result("unknown"))
            valid_id = store.log_result(family, self.result("hungry"))
            self.assertEqual(len(store.feedback_sync_events()), 2)

            reopened = PilotStore(root)
            runtime = FamilyFeedbackRuntime(reopened)
            stats = runtime.sync_all()
            self.assertEqual(stats["failed"], 0)
            self.assertEqual(stats["skipped"], 1)
            self.assertEqual(stats["synced"], 1)
            self.assertEqual(reopened.feedback_sync_events(), [])
            self.assertIsNone(runtime.store.get_event(f"pilot:{unknown_id}"))
            self.assertIsNotNone(runtime.store.get_event(f"pilot:{valid_id}"))

    def test_pilot_display_name_never_becomes_model_fingerprint(self):
        with tempfile.TemporaryDirectory() as root:
            store = PilotStore(root)
            family = store.add_family(
                age_days=42, family_id="family_unverified_model"
            )
            result = self.result("hungry")
            result.model_fingerprint = ""
            event_id = store.log_result(family, result)
            runtime = FamilyFeedbackRuntime(
                store, root=os.path.join(root, "feedback")
            )

            candidate = runtime.active_learning_candidates(limit=20)[0]
            self.assertIn(
                "unverified_model_fingerprint", candidate["reasons"]
            )
            synced = runtime.store.get_event(f"pilot:{event_id}")
            self.assertEqual(synced.model_fingerprint, "")

            store.record_feedback(event_id, actual_cause="hungry")
            report = runtime.run_cycle(profile="safe-default")
            self.assertFalse(report["promoted"])
            self.assertEqual(report["events"]["all_reliable"], 1)
            self.assertEqual(
                report["events"]["missing_model_fingerprint"], 1
            )
            self.assertIn(
                "no_feedback_with_model_fingerprint", report["reasons"]
            )

    def test_withdrawal_syncs_before_cycle_and_active_learning(self):
        with tempfile.TemporaryDirectory() as root:
            store = PilotStore(root)
            family = store.add_family(
                age_days=42, family_id="family_withdraw"
            )
            token = store.issue_parent_token(family)
            runtime = FamilyFeedbackRuntime(
                store, root=os.path.join(root, "feedback")
            )
            event_id = store.log_result(family, self.result("hungry"))
            store.record_feedback(event_id, actual_cause="hungry")
            runtime.sync_feedback(event_id)
            self.assertIsNotNone(
                runtime.store.get_event(f"pilot:{event_id}")
            )
            champion = CalibrationArtifact.identity()
            champion.version = 1
            champion.save(runtime.loop.champion_path)

            store.withdraw(family)
            self.assertIsNone(store.authenticate_parent_token(token))
            self.assertIsNotNone(
                runtime.store.get_event(f"pilot:{event_id}")
            )
            self.assertEqual(
                runtime.active_learning_candidates(limit=20), []
            )
            self.assertIsNone(
                runtime.store.get_event(f"pilot:{event_id}")
            )
            self.assertFalse(runtime.loop.champion_path.exists())

            # The cycle must remain safe when it is the first operation after
            # withdrawal, without relying on an earlier manual sync.
            runtime.store.add_event(
                event_id=f"pilot:{event_id}",
                family_id=family,
                predicted_cause="hungry",
                probabilities=event_probabilities("hungry"),
                model_fingerprint=TEST_MODEL_FINGERPRINT,
                trusted=True,
            )
            report = runtime.run_cycle(profile="safe-default")
            self.assertEqual(report["events"]["all_reliable"], 0)
            self.assertIsNone(
                runtime.store.get_event(f"pilot:{event_id}")
            )
            self.assertFalse(runtime.loop.champion_path.exists())

    def test_withdrawal_syncs_before_calibration(self):
        with tempfile.TemporaryDirectory() as root:
            store = PilotStore(root)
            family = store.add_family(
                age_days=42, family_id="family_calibrate"
            )
            runtime = FamilyFeedbackRuntime(
                store, root=os.path.join(root, "feedback")
            )
            event_id = store.log_result(family, self.result("hungry"))
            store.record_feedback(event_id, actual_cause="hungry")
            runtime.sync_feedback(event_id)
            champion = CalibrationArtifact.identity()
            champion.version = 1
            champion.save(runtime.loop.champion_path)

            store.withdraw(family)
            self.assertIsNotNone(
                runtime.store.get_event(f"pilot:{event_id}")
            )
            result = runtime.calibrate(
                event_probabilities("hungry"),
                family,
                model_version="classifier-v1",
                model_fingerprint=TEST_MODEL_FINGERPRINT,
                score_schema=SCORE_SCHEMA,
                class_order=CLASSES,
            )
            self.assertEqual(result["family_support"], 0)
            self.assertIsNone(
                runtime.store.get_event(f"pilot:{event_id}")
            )
            self.assertFalse(runtime.loop.champion_path.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
