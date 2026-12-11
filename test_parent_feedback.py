"""API and page tests for the parent feedback workflow."""
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import api_server
from pilot import PilotStore
from feedback_runtime import FamilyFeedbackRuntime


def fake_result(cause="hungry", confidence=0.82):
    return SimpleNamespace(
        cause=cause,
        confidence=confidence,
        model="fusion",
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
        latency_ms=120.0,
        trusted=True,
        scenario="baby_cry",
        per_signal={"audio": {"value": cause}},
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
        clip = os.path.join(tmp, "cry.wav")
        with open(clip, "wb") as audio:
            audio.write(b"RIFFfake")

        correct_event = store.log_result(family, fake_result())
        wrong_event = store.log_result(family, fake_result(), audio_path=clip)
        unknown_event = store.log_result(family, fake_result(), audio_path=clip)
        pending_event = store.log_result(family, fake_result(), audio_path=clip)

        with (
            patch.object(api_server, "pilot_store", store),
            patch.object(api_server, "feedback_runtime", runtime),
        ):
            client = TestClient(api_server.app)

            page = client.get("/parent")
            assert page.status_code == 200
            assert "宝宝哭声反馈" in page.text
            assert "判断正确" in page.text

            families = client.get("/api/pilot/families")
            assert families.status_code == 200
            family_summary = families.json()["families"][0]
            assert family_summary["family_id"] == family
            assert family_summary["events"] == 4
            assert family_summary["pending_events"] == 4

            events = client.get(
                "/api/pilot/events",
                params={"family_id": family, "limit": 10},
            )
            assert events.status_code == 200
            assert len(events.json()["events"]) == 4
            assert "audio_path" not in events.json()["events"][0]

            correct = client.post("/api/pilot/feedback", json={
                "family_id": family,
                "event_id": correct_event,
                "outcome": "correct",
            })
            assert correct.status_code == 200

            wrong = client.post("/api/pilot/feedback", json={
                "family_id": family,
                "event_id": wrong_event,
                "outcome": "wrong",
                "actual_cause": "sleepy",
                "notes": "拍睡后停止",
            })
            assert wrong.status_code == 200

            unknown = client.post("/api/pilot/feedback", json={
                "family_id": family,
                "event_id": unknown_event,
                "outcome": "unknown",
            })
            assert unknown.status_code == 200

            duplicate = client.post("/api/pilot/feedback", json={
                "family_id": family,
                "event_id": correct_event,
                "outcome": "correct",
            })
            assert duplicate.status_code == 409

            pending = client.get(
                "/api/pilot/events",
                params={
                    "family_id": family,
                    "pending_only": True,
                },
            )
            assert [row["id"] for row in pending.json()["events"]] == [pending_event]

            learning = client.get("/api/feedback-learning/summary")
            assert learning.status_code == 200
            assert learning.json()["events"] == 4
            assert learning.json()["reliable_feedback"] == 2

        report = store.report(family)
        assert report["feedback_events"] == 3
        assert report["feedback_coverage"] == 0.75
        assert report["accuracy_on_feedback"] == 0.5
        assert "unknown" not in report["per_cause_feedback"]

        training_dir = os.path.join(tmp, "training")
        training = store.export_training_set(training_dir)
        assert training["clips"] == 1
        assert training["per_class"] == {"sleepy": 1}

        print("parent family and event endpoint coverage")
        print("correct / wrong / unknown feedback accepted once")
        print("unknown feedback excluded from accuracy and training labels")
        print("Parent feedback API and page tests passed.")


if __name__ == "__main__":
    run()
