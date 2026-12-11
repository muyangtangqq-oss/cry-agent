"""API and page tests for the parent feedback workflow."""
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import api_server
from feedback_learning import (
    CalibrationArtifact,
    CLASSES,
    SCORE_SCHEMA,
    SYNTHETIC_MODEL_FINGERPRINT,
)
from pilot import PilotStore
from feedback_runtime import FamilyFeedbackRuntime


def fake_result(cause="hungry", confidence=0.82):
    scores = {label: 0.02 for label in CLASSES}
    scores[cause] = 0.86
    return SimpleNamespace(
        cause=cause,
        confidence=confidence,
        model="fusion",
        model_fingerprint=SYNTHETIC_MODEL_FINGERPRINT,
        score_schema=SCORE_SCHEMA,
        class_order=CLASSES,
        judge_model="",
        fused_cause=cause,
        fused_confidence=confidence,
        audio_cause=cause,
        audio_confidence=confidence,
        vision_cause="unknown",
        vision_confidence=0.0,
        escalated=False,
        critical_override=False,
        audio_ood=False,
        session_ood=False,
        audio_ood_score=0.1,
        audio_rms=0.2,
        audio_flatness=0.1,
        audio_silent=False,
        audio_noise_like=False,
        audio_non_cry=False,
        cry_probability=0.9,
        low_trust=False,
        ood_decision="ok",
        latency_ms=120.0,
        trusted=True,
        scenario="baby_cry",
        per_signal={"audio": {"value": cause}},
        all_scores=scores,
    )


def run():
    with tempfile.TemporaryDirectory() as tmp:
        store = PilotStore(tmp)
        runtime = FamilyFeedbackRuntime(
            store, root=os.path.join(tmp, "feedback_learning")
        )
        family = store.add_family(
            age_days=42,
            audio_retention=True,
            family_id="fam_testpage",
        )
        other_family = store.add_family(
            age_days=60,
            audio_retention=False,
            family_id="fam_other",
        )
        parent_token = store.issue_parent_token(family)
        other_token = store.issue_parent_token(other_family)
        admin_token = "admin-test-token-0123456789abcdef"
        clip = os.path.join(tmp, "cry.wav")
        with open(clip, "wb") as audio:
            audio.write(b"RIFFfake")

        correct_event = store.log_result(family, fake_result())
        wrong_event = store.log_result(family, fake_result(), audio_path=clip)
        unknown_event = store.log_result(family, fake_result(), audio_path=clip)
        pending_event = store.log_result(family, fake_result(), audio_path=clip)

        parent_headers = {"Authorization": f"Bearer {parent_token}"}
        other_headers = {"Authorization": f"Bearer {other_token}"}
        admin_headers = {"Authorization": f"Bearer {admin_token}"}
        for field, value in (
            ("cause", "unknown"),
            ("trusted", False),
            ("low_trust", True),
            ("audio_ood", True),
            ("audio_silent", True),
            ("audio_noise_like", True),
            ("audio_non_cry", True),
            ("ood_decision", "blocked"),
        ):
            guarded = fake_result()
            setattr(guarded, field, value)
            assert not api_server._family_calibration_allowed(guarded)
        assert api_server._family_calibration_allowed(fake_result())

        with patch.dict(
            os.environ, {"CRY_AGENT_ADMIN_TOKEN": admin_token}, clear=False
        ):
            with (
                patch.object(api_server, "pilot_store", store),
                patch.object(api_server, "feedback_runtime", runtime),
            ):
                client = TestClient(api_server.app)

                page = client.get("/parent")
                assert page.status_code == 200
                assert "宝宝哭声反馈" in page.text
                assert "判断正确" in page.text
                assert "/api/pilot/families" not in page.text

                assert client.get("/api/pilot/families").status_code == 401
                assert client.get(
                    "/api/pilot/families", headers=parent_headers
                ).status_code == 401
                families = client.get(
                    "/api/pilot/families", headers=admin_headers
                )
                assert families.status_code == 200
                family_ids = {
                    row["family_id"] for row in families.json()["families"]
                }
                assert family_ids == {family, other_family}

                context = client.get(
                    "/api/pilot/context", headers=parent_headers
                )
                assert context.status_code == 200
                assert context.json()["family"]["family_id"] == family
                assert "families" not in context.json()

                assert client.get("/api/pilot/events").status_code == 401
                events = client.get(
                    "/api/pilot/events",
                    params={"limit": 10},
                    headers=parent_headers,
                )
                assert events.status_code == 200
                assert len(events.json()["events"]) == 4
                assert "audio_path" not in events.json()["events"][0]
                cross_family = client.get(
                    "/api/pilot/events",
                    params={"family_id": other_family},
                    headers=parent_headers,
                )
                assert cross_family.status_code == 403

                correct = client.post(
                    "/api/pilot/feedback",
                    headers=parent_headers,
                    json={
                        "family_id": family,
                        "event_id": correct_event,
                        "outcome": "correct",
                    },
                )
                assert correct.status_code == 200

                wrong = client.post(
                    "/api/pilot/feedback",
                    headers=parent_headers,
                    json={
                        "family_id": family,
                        "event_id": wrong_event,
                        "outcome": "wrong",
                        "actual_cause": "sleepy",
                        "notes": "拍睡后停止",
                    },
                )
                assert wrong.status_code == 200

                unknown = client.post(
                    "/api/pilot/feedback",
                    headers=parent_headers,
                    json={
                        "family_id": family,
                        "event_id": unknown_event,
                        "outcome": "unknown",
                    },
                )
                assert unknown.status_code == 200

                cross_feedback = client.post(
                    "/api/pilot/feedback",
                    headers=other_headers,
                    json={
                        "event_id": pending_event,
                        "outcome": "correct",
                    },
                )
                assert cross_feedback.status_code == 404

                duplicate = client.post(
                    "/api/pilot/feedback",
                    headers=parent_headers,
                    json={
                        "event_id": correct_event,
                        "outcome": "correct",
                    },
                )
                assert duplicate.status_code == 409

                pending = client.get(
                    "/api/pilot/events",
                    params={"pending_only": True},
                    headers=parent_headers,
                )
                assert [row["id"] for row in pending.json()["events"]] == [
                    pending_event
                ]

                assert client.get(
                    "/api/feedback-learning/summary"
                ).status_code == 401
                assert client.get(
                    "/api/feedback-learning/summary",
                    headers=parent_headers,
                ).status_code == 401
                learning = client.get(
                    "/api/feedback-learning/summary",
                    headers=admin_headers,
                )
                assert learning.status_code == 200
                assert learning.json()["events"] == 4
                assert learning.json()["reliable_feedback"] == 2
                with patch.dict(
                    os.environ,
                    {"CRY_AGENT_ADMIN_TOKEN": ""},
                    clear=False,
                ):
                    assert client.get(
                        "/api/feedback-learning/summary",
                        headers=admin_headers,
                    ).status_code == 503
                assert client.post(
                    "/api/feedback-learning/cycle",
                    headers=parent_headers,
                    json={"profile": "safe-default", "auto_promote": True},
                ).status_code == 401
                assert client.post(
                    "/api/feedback-learning/test/seed",
                    headers=parent_headers,
                ).status_code == 401

                retry_event = store.log_result(
                    family, fake_result()
                )
                with patch.object(
                    runtime,
                    "sync_feedback",
                    side_effect=RuntimeError("temporary failure"),
                ):
                    partial = client.post(
                        "/api/pilot/feedback",
                        headers=parent_headers,
                        json={
                            "event_id": retry_event,
                            "outcome": "wrong",
                            "actual_cause": "sleepy",
                        },
                    )
                assert partial.status_code == 200, partial.text
                assert partial.json()["feedback_synced"] is False
                assert any(
                    row["event_id"] == retry_event
                    for row in store.feedback_sync_events()
                )
                runtime.sync_all()
                assert not any(
                    row["event_id"] == retry_event
                    for row in store.feedback_sync_events()
                )
                retry_sidecar = runtime.store.get_event(
                    f"pilot:{retry_event}"
                )
                assert retry_sidecar.feedback_status == "wrong"
                assert retry_sidecar.actual_cause == "sleepy"

                champion = CalibrationArtifact.identity()
                champion.version = 3
                champion.model_version = "fusion"
                champion.model_fingerprint = SYNTHETIC_MODEL_FINGERPRINT
                champion.score_schema = SCORE_SCHEMA
                champion.class_order = CLASSES
                hungry_index = CLASSES.index("hungry")
                sleepy_index = CLASSES.index("sleepy")
                champion.global_transition[hungry_index] = [
                    1.0 if index == sleepy_index else 0.0
                    for index in range(len(CLASSES))
                ]
                champion.save(runtime.loop.champion_path)

                profile_stub = MagicMock()
                profile_stub.cry_history = []
                profile_stub.signal_weights = {}
                critical_result = fake_result(cause="hungry")
                critical_result.cause = "pain"
                critical_result.fused_cause = "hungry"
                critical_result.critical_override = True
                with (
                    patch.object(api_server, "profile", profile_stub),
                    patch.object(
                        api_server.pipeline,
                        "run",
                        side_effect=[
                            fake_result(),
                            critical_result,
                        ],
                    ),
                ):
                    classified = client.post(
                        "/api/classify",
                        headers=parent_headers,
                        data={"family_id": family, "age_days": "42"},
                        files={
                            "file": (
                                "cry.wav",
                                b"RIFF synthetic test bytes",
                                "audio/wav",
                            )
                        },
                    )
                    critical_classified = client.post(
                        "/api/classify",
                        headers=parent_headers,
                        data={"family_id": family, "age_days": "42"},
                        files={
                            "file": (
                                "cry.wav",
                                b"RIFF synthetic test bytes",
                                "audio/wav",
                            )
                        },
                    )
                assert classified.status_code == 200, classified.text
                pilot_event_id = classified.json()["pilot_event_id"]
                assert isinstance(pilot_event_id, int)
                assert classified.json()["raw_cause"] == "hungry"
                assert classified.json()["cause"] == "sleepy"
                assert classified.json()["family_calibration"][
                    "active_version"
                ] == 3
                assert classified.json()["family_calibration"][
                    "compatibility"
                ]["matched"] is True
                assert classified.json()["calibration_applied"] is True
                assert critical_classified.status_code == 200
                assert critical_classified.json()["cause"] == "pain"
                assert critical_classified.json()["raw_cause"] == "pain"
                assert critical_classified.json()["calibration_applied"] is False
                assert critical_classified.json()["family_calibration"][
                    "selected_cause"
                ] == "sleepy"
                critical_event_id = critical_classified.json()[
                    "pilot_event_id"
                ]
                critical_event = store.get_event(critical_event_id)
                assert critical_event["cause"] == "pain"
                assert critical_event["raw_cause"] == "pain"
                assert critical_event["critical_override"] == 1

                http_events = client.get(
                    "/api/pilot/events",
                    params={"pending_only": True},
                    headers=parent_headers,
                )
                http_event_ids = {
                    row["id"] for row in http_events.json()["events"]
                }
                assert pilot_event_id in http_event_ids
                calibrated_event = store.get_event(pilot_event_id)
                assert calibrated_event["raw_cause"] == "hungry"
                assert calibrated_event["cause"] == "sleepy"
                assert (
                    calibrated_event["confidence"]
                    == classified.json()["confidence"]
                )
                http_feedback = client.post(
                    "/api/pilot/feedback",
                    headers=parent_headers,
                    json={
                        "event_id": pilot_event_id,
                        "outcome": "correct",
                    },
                )
                assert http_feedback.status_code == 200, http_feedback.text

                unauthorized_classify = client.post(
                    "/api/classify",
                    data={"family_id": family},
                    files={"file": ("cry.wav", b"RIFF", "audio/wav")},
                )
                assert unauthorized_classify.status_code == 401
                cross_classify = client.post(
                    "/api/classify",
                    headers=parent_headers,
                    data={"family_id": other_family},
                    files={"file": ("cry.wav", b"RIFF", "audio/wav")},
                )
                assert cross_classify.status_code == 403

        store.withdraw(family)
        assert store.authenticate_parent_token(parent_token) is None
        sync_result = runtime.sync_all()
        assert sync_result["purged_families"] == 1
        assert runtime.store.get_event(f"pilot:{pending_event}") is None
        assert not any(
            row["family_id"] == family
            for row in runtime.store.active_learning_candidates(100)
        )

        report = store.report(family)
        assert report["feedback_events"] == 5
        assert report["feedback_coverage"] == 0.714
        assert report["accuracy_on_feedback"] == 0.5
        assert "unknown" not in report["per_cause_feedback"]

        training_dir = os.path.join(tmp, "training")
        training = store.export_training_set(training_dir)
        assert training["clips"] == 0
        assert training["per_class"] == {}

        print("parent family and event endpoint coverage")
        print("admin and household token permissions enforced")
        print("real /api/classify -> event -> feedback HTTP path verified")
        print("correct / wrong / unknown feedback accepted once")
        print("unknown feedback excluded from accuracy and training labels")
        print("withdrawal revoked tokens and excluded retained training audio")
        print("Parent feedback API and page tests passed.")


if __name__ == "__main__":
    run()
