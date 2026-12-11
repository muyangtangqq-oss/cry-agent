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
    family_disjoint_evaluation,
    fit_calibration,
    import_pilot_database,
    seed_demo_data,
)
from feedback_runtime import FamilyFeedbackRuntime
from pilot import PilotStore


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
            )
            store.record_feedback(correct, status="correct")
            wrong = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities=event_probabilities("discomfort"),
            )
            store.record_feedback(
                wrong, status="wrong", actual_cause="discomfort"
            )
            unknown = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities=event_probabilities("sleepy"),
            )
            store.record_feedback(unknown, status="unknown")
            pending = store.add_event(
                family_id="family_A",
                predicted_cause="hungry",
                probabilities={"hungry": 0.36, "sleepy": 0.34},
                trusted=False,
                ood=True,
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
            )
            with self.assertRaises(FeedbackDataError):
                store.record_feedback(event_id, status="wrong")
            store.record_feedback(
                event_id,
                status="wrong",
                allow_partial_wrong=True,
            )
            self.assertIsNone(store.get_event(event_id).reliable_label())


class CalibrationTests(unittest.TestCase):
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
                model_fingerprint="different-model",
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
                )
                store.record_feedback(
                    event_id, status="wrong", actual_cause="pain"
                )
            event_id = store.add_event(
                family_id="small_family",
                predicted_cause="hungry",
                probabilities=event_probabilities("hungry"),
                occurred_at=101,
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

    def test_withdrawal_purges_derived_events_and_revokes_token(self):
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
            stats = runtime.sync_all()
            self.assertEqual(stats["purged_families"], 1)
            self.assertIsNone(
                runtime.store.get_event(f"pilot:{event_id}")
            )
            self.assertEqual(
                runtime.active_learning_candidates(limit=20), []
            )
            self.assertFalse(runtime.loop.champion_path.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
