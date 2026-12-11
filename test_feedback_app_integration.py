"""End-to-end checks for feedback learning inside the full app copy.

The test uses synthetic probability records only. It does not submit, read,
decode, or play audio.
"""
import atexit
import os
import shutil
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from feedback_learning import (
    CLASSES,
    SYNTHETIC_MODEL_FINGERPRINT,
    compatibility_contract,
)


ROOT = Path(tempfile.mkdtemp(prefix="cry-agent-full-app-test-"))
os.environ["CRY_AGENT_MODEL_DIR"] = str(
    Path(__file__).resolve().parent / "test_models" / "models"
)
os.environ["CRY_AGENT_PILOT_DIR"] = str(ROOT / "pilot")
os.environ["CRY_AGENT_PROFILE_PATH"] = str(ROOT / "profile.json")
os.environ["CRY_AGENT_FEEDBACK_RUNTIME_DIR"] = str(
    ROOT / "feedback"
)
os.environ["CRY_AGENT_FEEDBACK_TEST_MODE"] = "1"
os.environ["CRY_AGENT_ADMIN_TOKEN"] = "admin-integration-token-0123456789"


def _cleanup():
    shutil.rmtree(ROOT, ignore_errors=True)


atexit.register(_cleanup)


from api_server import app, feedback_runtime, pilot_store  # noqa: E402


def main():
    client = TestClient(app)
    model_contract = compatibility_contract(
        "synthetic-full-app-v1",
        class_order=CLASSES,
        model_fingerprint=SYNTHETIC_MODEL_FINGERPRINT,
    )
    admin_headers = {
        "Authorization": "Bearer admin-integration-token-0123456789"
    }

    health = client.get("/")
    assert health.status_code == 200
    page = client.get("/parent")
    assert page.status_code == 200
    assert "家长" in page.text

    seeded = client.post(
        "/api/feedback-learning/test/seed",
        params={"events_per_family": 60, "seed": 23},
        headers=admin_headers,
    )
    assert seeded.status_code == 200, seeded.text
    seed_stats = seeded.json()
    assert seed_stats["families"] == 3
    assert seed_stats["events"] == 180

    families = client.get(
        "/api/pilot/families", headers=admin_headers
    )
    assert families.status_code == 200
    family_ids = {
        row["family_id"] for row in families.json()["families"]
    }
    assert {"fam_http_A", "fam_http_B", "fam_http_C"} <= family_ids
    parent_token = pilot_store.issue_parent_token("fam_http_A")
    parent_headers = {"Authorization": f"Bearer {parent_token}"}

    pending = client.get(
        "/api/pilot/events",
        params={
            "family_id": "fam_http_A",
            "limit": 20,
            "pending_only": True,
        },
        headers=parent_headers,
    )
    assert pending.status_code == 200
    events = pending.json()["events"]
    assert events
    event = events[0]
    actual_cause = next(
        cause
        for cause in ("hungry", "sleepy", "discomfort", "lonely")
        if cause != event["cause"]
    )
    before = feedback_runtime.summary()
    feedback = client.post(
        "/api/pilot/feedback",
        json={
            "event_id": event["id"],
            "outcome": "wrong",
            "actual_cause": actual_cause,
            "notes": "synthetic integration feedback",
        },
        headers=parent_headers,
    )
    assert feedback.status_code == 200, feedback.text
    after = feedback_runtime.summary()
    assert (
        after["reliable_feedback"]
        >= before["reliable_feedback"]
    )

    active = client.get(
        "/api/feedback-learning/active-learning",
        params={"limit": 10},
        headers=admin_headers,
    )
    assert active.status_code == 200
    assert active.json()["candidates"]
    candidate = active.json()["candidates"][0]
    assert isinstance(candidate["pilot_event_id"], int)
    candidate_token = pilot_store.issue_parent_token(
        candidate["family_id"]
    )
    candidate_headers = {
        "Authorization": f"Bearer {candidate_token}"
    }
    candidate_actual = next(
        cause
        for cause in ("hungry", "sleepy", "discomfort", "lonely")
        if cause != candidate["predicted_cause"]
    )
    candidate_feedback = client.post(
        "/api/pilot/feedback",
        json={
            "event_id": candidate["pilot_event_id"],
            "outcome": "wrong",
            "actual_cause": candidate_actual,
        },
        headers=candidate_headers,
    )
    assert candidate_feedback.status_code == 200, candidate_feedback.text
    assert candidate_feedback.json()["feedback_synced"] is True

    safe_cycle = client.post(
        "/api/feedback-learning/cycle",
        json={"profile": "safe-default", "auto_promote": True},
        headers=admin_headers,
    )
    assert safe_cycle.status_code == 200, safe_cycle.text
    assert safe_cycle.json()["decision"] == "shadow_rejected"
    assert "insufficient_pain_evaluation" in safe_cycle.json()["reasons"]

    os.environ["CRY_AGENT_FEEDBACK_TEST_MODE"] = "0"
    denied_smoke = client.post(
        "/api/feedback-learning/cycle",
        json={"profile": "synthetic-smoke", "auto_promote": True},
        headers=admin_headers,
    )
    assert denied_smoke.status_code == 422, denied_smoke.text
    os.environ["CRY_AGENT_FEEDBACK_TEST_MODE"] = "1"

    smoke_cycle = client.post(
        "/api/feedback-learning/cycle",
        json={"profile": "synthetic-smoke", "auto_promote": True},
        headers=admin_headers,
    )
    assert smoke_cycle.status_code == 200, smoke_cycle.text
    assert smoke_cycle.json()["promoted"] is True
    assert smoke_cycle.json()["active_version"] == 1

    calibrated = client.post(
        "/api/feedback-learning/calibrate",
        json={
            "family_id": "fam_http_A",
            "probabilities": {
                "burp": 0.02,
                "discomfort": 0.20,
                "hungry": 0.68,
                "lonely": 0.02,
                "pain": 0.02,
                "sleepy": 0.02,
                "startle": 0.01,
                "temperature": 0.01,
            },
            "model_version": "synthetic-full-app-v1",
            "model_fingerprint": model_contract["model_fingerprint"],
            "score_schema": model_contract["score_schema"],
            "class_order": model_contract["class_order"],
        },
        headers=admin_headers,
    )
    assert calibrated.status_code == 200, calibrated.text
    assert calibrated.json()["active_version"] == 1
    assert calibrated.json()["compatibility"]["matched"] is True
    assert calibrated.json()["selected_cause"] in {
        "burp",
        "discomfort",
        "hungry",
        "lonely",
        "pain",
        "sleepy",
        "startle",
        "temperature",
    }

    runs = client.get(
        "/api/feedback-learning/runs",
        params={"limit": 10},
        headers=admin_headers,
    )
    assert runs.status_code == 200
    decisions = {row["decision"] for row in runs.json()["runs"]}
    assert {"shadow_rejected", "promoted"} <= decisions

    with pilot_store._connect() as connection:
        stored = connection.execute(
            "SELECT probabilities_json FROM events "
            "WHERE probabilities_json IS NOT NULL LIMIT 1"
        ).fetchone()
    assert stored is not None and stored["probabilities_json"]

    print(
        "full-app feedback integration passed: "
        f"events={seed_stats['events']} "
        f"reliable_feedback={after['reliable_feedback']} "
        f"decision={smoke_cycle.json()['decision']} "
        f"active_version={smoke_cycle.json()['active_version']}"
    )


if __name__ == "__main__":
    main()
