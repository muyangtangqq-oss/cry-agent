"""FastAPI server — exposes cry-agent as a REST API.

Endpoints:
  POST /api/classify       — upload audio file, get judgment
  POST /api/feedback       — submit parent feedback (correct/wrong)
  GET  /api/pilot/context  — authenticated household summary
  GET  /api/pilot/events   — authenticated household's safe events
  POST /api/pilot/feedback — household token-bound parent feedback
  GET  /api/pilot/families — administrator-only pilot family list
  GET  /api/feedback-learning/summary — administrator-only status
  GET  /api/profile        — get baby profile + signal weights
  GET  /api/history        — get cry history
  GET  /api/stats          — get accuracy stats
  GET  /parent             — mobile parent feedback page
  WS   /ws/live            — WebSocket for real-time results
"""
import os
import time
import json
import hmac
import copy
import tempfile
from typing import Literal, Optional

from fastapi import (
    Depends,
    FastAPI,
    WebSocket,
    UploadFile,
    File,
    Form,
    Header,
    HTTPException,
)
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import load_config
from pipeline import CryAgentPipeline
from baby_profile import BabyProfile
from pilot import FEEDBACK_CAUSES, PilotStore
from feedback_runtime import FamilyFeedbackRuntime
from feedback_learning import CLASSES, compatibility_contract

app = FastAPI(title="Cry-Agent API", version="0.1.0")

# Global state
cfg = load_config()
pipeline = CryAgentPipeline(cfg)
profile_path = os.path.expanduser(
    os.environ.get(
        "CRY_AGENT_PROFILE_PATH",
        "~/.config/cry-agent/profile.json",
    )
)
profile = BabyProfile.load(profile_path)
pilot_store = PilotStore()
feedback_runtime = FamilyFeedbackRuntime(pilot_store)
feedback_runtime.sync_all()


class ClassifyRequest(BaseModel):
    postures: list[str] = []
    face_state: Optional[str] = None
    room_temp: Optional[float] = None
    ambient_noise_db: Optional[float] = None
    feed_gap_hours: float = 2.0
    sleep_gap_hours: float = 3.0
    age_days: int = 42


class FeedbackRequest(BaseModel):
    event_index: int
    actual_cause: str


class PilotFeedbackRequest(BaseModel):
    family_id: Optional[str] = None
    event_id: int
    outcome: Literal["correct", "wrong", "unknown"]
    actual_cause: Optional[str] = None
    notes: str = ""


class FamilyCalibrationRequest(BaseModel):
    family_id: str
    probabilities: dict[str, float]
    model_version: Optional[str] = None
    model_fingerprint: Optional[str] = None
    score_schema: Optional[str] = None
    class_order: Optional[list[str]] = None


class LearningCycleRequest(BaseModel):
    profile: Literal["safe-default", "synthetic-smoke"] = "safe-default"
    auto_promote: bool = False


def _bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    scheme, separator, token = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def require_admin_token(
    authorization: Optional[str] = Header(None),
) -> None:
    expected = os.environ.get("CRY_AGENT_ADMIN_TOKEN", "").strip()
    if len(expected) < 24:
        raise HTTPException(
            status_code=503,
            detail="管理员接口未配置至少 24 位的访问令牌",
        )
    provided = _bearer_token(authorization)
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="管理员鉴权失败",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_parent_token(
    authorization: Optional[str] = Header(None),
) -> dict:
    provided = _bearer_token(authorization)
    family = (
        pilot_store.authenticate_parent_token(provided)
        if provided
        else None
    )
    if family is None:
        raise HTTPException(
            status_code=401,
            detail="家庭访问令牌无效或已撤销",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return family


def _family_calibration_allowed(result) -> bool:
    """Only calibrate unguarded local-fusion decisions."""
    if getattr(result, "model", "") not in ("fusion", "fusion-fast"):
        return False
    if getattr(result, "cause", None) not in CLASSES:
        return False
    if bool(getattr(result, "critical_override", False)):
        return False
    if not bool(getattr(result, "trusted", True)):
        return False
    if bool(getattr(result, "low_trust", False)):
        return False
    if bool(getattr(result, "audio_ood", False)):
        return False
    if bool(getattr(result, "session_ood", False)):
        return False
    if bool(getattr(result, "audio_silent", False)):
        return False
    if bool(getattr(result, "audio_noise_like", False)):
        return False
    if bool(getattr(result, "audio_non_cry", False)):
        return False
    return getattr(result, "ood_decision", "ok") == "ok"


@app.post("/api/classify")
async def classify_audio(
    file: UploadFile = File(...),
    postures: str = Form(""),
    face_state: str = Form(None),
    room_temp: float = Form(None),
    noise_db: float = Form(None),
    feed_gap: float = Form(2.0),
    sleep_gap: float = Form(3.0),
    age_days: int = Form(42),
    family_id: str = Form(None),
    authorization: Optional[str] = Header(None),
):
    """Upload audio file and get cry cause judgment."""
    authenticated_family = None
    provided_token = _bearer_token(authorization)
    if family_id or provided_token:
        authenticated_family = (
            pilot_store.authenticate_parent_token(provided_token)
            if provided_token
            else None
        )
        if authenticated_family is None:
            raise HTTPException(
                status_code=401,
                detail="记录家庭事件需要有效的家庭访问令牌",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if family_id and family_id != authenticated_family["family_id"]:
            raise HTTPException(
                status_code=403,
                detail="家庭访问令牌与请求的家庭不一致",
            )
        family_id = authenticated_family["family_id"]

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        content = await file.read()
        tmp.write(content)
        tmp.close()

        profile.age_days = age_days
        profile.last_feed_time = time.time() - feed_gap * 3600
        profile.last_sleep_end = time.time() - sleep_gap * 3600
        posture_list = [p.strip() for p in postures.split(",") if p.strip()]
        result = pipeline.run(
            audio_path=tmp.name,
            postures=posture_list,
            face_state=face_state,
            room_temp=room_temp,
            ambient_noise_db=noise_db,
            profile=profile,
        )
        family_calibration = None
        calibrated_scores = None
        calibration_applied = False
        effective_cause = result.cause
        effective_confidence = result.confidence
        if family_id and result.all_scores:
            try:
                contract = compatibility_contract(
                    result.model or "pilot",
                    score_schema=result.score_schema,
                    class_order=result.class_order,
                    model_fingerprint=result.model_fingerprint,
                )
                family_calibration = feedback_runtime.calibrate(
                    result.all_scores,
                    family_id,
                    model_version=contract["model_version"],
                    model_fingerprint=contract["model_fingerprint"],
                    score_schema=contract["score_schema"],
                    class_order=contract["class_order"],
                )
                if (
                    family_calibration["active_version"] > 0
                    and family_calibration["compatibility"]["matched"]
                    and _family_calibration_allowed(result)
                ):
                    calibrated_scores = family_calibration["calibrated"]
                    effective_cause = family_calibration["selected_cause"]
                    effective_confidence = calibrated_scores[
                        effective_cause
                    ]
                    calibration_applied = True
            except (ValueError, TypeError):
                family_calibration = None

        event_result = copy.copy(result)
        event_result.cause = effective_cause
        event_result.confidence = effective_confidence
        event_result.raw_cause = result.cause
        event_result.raw_confidence = result.confidence
        event_result.family_calibration = family_calibration
        event_result.calibrated_scores = calibrated_scores
        pilot_event_id = None
        if family_id:
            pilot_event_id = pilot_store.log_result(
                family_id,
                event_result,
                audio_path=tmp.name,
                signals={"audio": result.audio_cause, "vision": posture_list},
            )
    finally:
        try:
            tmp.close()
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)

    # Record event
    from baby_profile import CryEvent
    event_idx = len(profile.cry_history)
    profile.record_cry(CryEvent(
        timestamp=time.time(),
        cause=effective_cause,
        confidence=effective_confidence,
        signals={"audio": result.audio_cause, "vision": posture_list},
    ))
    profile.save(profile_path)

    return {
        "cause": effective_cause,
        "confidence": effective_confidence,
        "raw_cause": result.cause,
        "raw_confidence": result.confidence,
        "model": result.model,
        "model_fingerprint": result.model_fingerprint,
        "score_schema": result.score_schema,
        "class_order": result.class_order,
        "judge_model": result.judge_model,
        "audio_cause": result.audio_cause,
        "audio_confidence": result.audio_confidence,
        "fused_cause": result.fused_cause,
        "fused_confidence": result.fused_confidence,
        "escalated": result.escalated,
        "critical_override": result.critical_override,
        "audio_ood": result.audio_ood,
        "session_ood": result.session_ood,
        "audio_ood_score": result.audio_ood_score,
        "audio_rms": result.audio_rms,
        "audio_flatness": result.audio_flatness,
        "audio_silent": result.audio_silent,
        "audio_noise_like": result.audio_noise_like,
        "audio_non_cry": result.audio_non_cry,
        "cry_probability": result.cry_probability,
        "non_cry_gate": getattr(result, "non_cry_gate", False),
        "non_cry_probability": getattr(
            result, "non_cry_probability", None
        ),
        "noise_robust_cause": getattr(
            result, "noise_robust_cause", None
        ),
        "noise_robust_confidence": getattr(
            result, "noise_robust_confidence", None
        ),
        "audio_cause_source": getattr(
            result, "audio_cause_source", "primary"
        ),
        "low_trust": result.low_trust,
        "ood_decision": result.ood_decision,
        "trusted": result.trusted,
        "latency_ms": result.latency_ms,
        "all_scores": result.all_scores,
        "calibrated_scores": calibrated_scores,
        "calibration_applied": calibration_applied,
        "family_calibration": family_calibration,
        "event_index": event_idx,
        "pilot_event_id": pilot_event_id,
    }


@app.post("/api/feedback")
async def submit_feedback(req: FeedbackRequest):
    """Submit parent feedback to adjust signal weights."""
    profile.record_feedback(req.event_index, req.actual_cause)
    profile.save(profile_path)
    return {
        "status": "ok",
        "signal_weights": profile.signal_weights,
        "library_size": len(profile.cry_history),
    }


@app.get("/api/profile")
async def get_profile():
    """Get baby profile and current signal weights."""
    return {
        "age_days": profile.age_days,
        "signal_weights": profile.signal_weights,
        "cry_count": len(profile.cry_history),
        "misjudgment_notes": profile.misjudgment_notes[-5:],
        "feed_interval_mean": profile.feed_interval_mean_hours,
    }


@app.get("/api/history")
async def get_history(limit: int = 20):
    """Get recent cry events."""
    history = profile.cry_history[-limit:]
    return {"events": history, "total": len(profile.cry_history)}


@app.get("/api/stats")
async def get_stats():
    """Get accuracy statistics."""
    total = len(profile.cry_history)
    feedback_count = sum(1 for e in profile.cry_history if e.get("feedback"))
    correct = sum(1 for e in profile.cry_history
                  if e.get("feedback") and e["feedback"] == e["cause"])

    return {
        "total_events": total,
        "feedback_count": feedback_count,
        "correct_count": correct,
        "accuracy": correct / max(feedback_count, 1),
        "signal_weights": profile.signal_weights,
    }


@app.get("/api/pilot/families")
async def pilot_families(_admin: None = Depends(require_admin_token)):
    """List active pseudonymous families for administrators only."""
    return {"families": pilot_store.parent_family_summaries()}


@app.get("/api/pilot/context")
async def pilot_context(family: dict = Depends(require_parent_token)):
    """Return only the authenticated household's safe summary."""
    summaries = {
        row["family_id"]: row for row in pilot_store.parent_family_summaries()
    }
    summary = summaries.get(family["family_id"], {})
    return {
        "family": {
            "family_id": family["family_id"],
            "age_days": family["age_days"],
            "audio_retention": bool(family["audio_retention"]),
            "events": int(summary.get("events", 0)),
            "feedback_events": int(summary.get("feedback_events", 0)),
            "pending_events": int(summary.get("pending_events", 0)),
        }
    }


@app.get("/api/pilot/events")
async def pilot_events(
    family_id: Optional[str] = None,
    limit: int = 20,
    pending_only: bool = False,
    family: dict = Depends(require_parent_token),
):
    """Return recent parent-safe feedback events for one family."""
    if family_id and family_id != family["family_id"]:
        raise HTTPException(
            status_code=403,
            detail="家庭访问令牌无权读取其他家庭",
        )
    family_id = family["family_id"]
    events = pilot_store.list_parent_events(
        family_id, limit=limit, pending_only=pending_only
    )
    for event in events:
        event["feedback_status"] = (
            None if event["feedback_ts"] is None
            else (
                "unknown" if event["feedback_cause"] == "unknown"
                else "correct" if event["feedback_correct"]
                else "wrong"
            )
        )
    return {
        "family": {
            "family_id": family["family_id"],
            "age_days": family["age_days"],
            "audio_retention": bool(family["audio_retention"]),
        },
        "events": events,
        "feedback_causes": list(FEEDBACK_CAUSES),
    }


@app.post("/api/pilot/feedback")
async def submit_pilot_feedback(
    req: PilotFeedbackRequest,
    family: dict = Depends(require_parent_token),
):
    """Record one parent feedback response against a pilot event."""
    if req.family_id and req.family_id != family["family_id"]:
        raise HTTPException(
            status_code=403,
            detail="家庭访问令牌无权修改其他家庭",
        )
    family_id = family["family_id"]

    event = pilot_store.get_event(req.event_id)
    if not event or event["family_id"] != family_id:
        raise HTTPException(status_code=404, detail="事件不存在")
    if event["feedback_ts"] is not None:
        raise HTTPException(status_code=409, detail="这条事件已经反馈过了")

    notes = req.notes.strip()[:500]
    if req.outcome == "correct":
        actual_cause = event["cause"]
        correct = True
    elif req.outcome == "unknown":
        actual_cause = "unknown"
        correct = False
    else:
        actual_cause = (req.actual_cause or "").strip()
        if actual_cause not in FEEDBACK_CAUSES:
            raise HTTPException(status_code=422, detail="请选择真实原因")
        if actual_cause == event["cause"]:
            raise HTTPException(
                status_code=422,
                detail="真实原因与系统判断相同，请选择“判断正确”",
            )
        correct = False

    try:
        pilot_store.record_feedback(
            req.event_id,
            actual_cause=actual_cause,
            correct=correct,
            notes=notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    feedback_synced = True
    try:
        feedback_runtime.sync_feedback(req.event_id)
    except Exception as exc:
        pilot_store.mark_feedback_sync_failed(req.event_id, exc)
        feedback_synced = False
    else:
        pilot_store.mark_feedback_synced(req.event_id)

    return {
        "status": "ok",
        "event_id": req.event_id,
        "feedback_status": req.outcome,
        "feedback_synced": feedback_synced,
    }


@app.get("/api/feedback-learning/summary")
async def feedback_learning_summary(
    _admin: None = Depends(require_admin_token),
):
    """Show feedback counts and the active family-calibration artifact."""
    return feedback_runtime.summary()


@app.get("/api/feedback-learning/active-learning")
async def feedback_learning_active(
    limit: int = 20,
    _admin: None = Depends(require_admin_token),
):
    """Rank unlabeled events that are most useful for parent confirmation."""
    return {
        "candidates": feedback_runtime.active_learning_candidates(limit)
    }


@app.get("/api/feedback-learning/runs")
async def feedback_learning_runs(
    limit: int = 20,
    _admin: None = Depends(require_admin_token),
):
    """Return the audit history for shadow evaluations and promotions."""
    return {"runs": feedback_runtime.learning_runs(limit)}


@app.post("/api/feedback-learning/calibrate")
async def feedback_learning_calibrate(
    req: FamilyCalibrationRequest,
    _admin: None = Depends(require_admin_token),
):
    """Apply the active family calibration to a stored probability vector."""
    try:
        return feedback_runtime.calibrate(
            req.probabilities,
            req.family_id,
            model_version=req.model_version,
            model_fingerprint=req.model_fingerprint,
            score_schema=req.score_schema,
            class_order=req.class_order,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/feedback-learning/cycle")
async def feedback_learning_cycle(
    req: LearningCycleRequest,
    _admin: None = Depends(require_admin_token),
):
    """Run a shadow or guarded promotion cycle in this isolated app."""
    try:
        return feedback_runtime.run_cycle(
            profile=req.profile,
            auto_promote=req.auto_promote,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/feedback-learning/test/seed")
async def feedback_learning_test_seed(
    events_per_family: int = 60,
    seed: int = 23,
    _admin: None = Depends(require_admin_token),
):
    """Create synthetic app events in isolated test mode; no audio is used."""
    enabled = os.environ.get("CRY_AGENT_FEEDBACK_TEST_MODE", "0")
    if enabled not in ("1", "true", "yes"):
        raise HTTPException(status_code=404, detail="Not found")
    events_per_family = max(8, min(int(events_per_family), 200))
    return feedback_runtime.seed_test_data(
        events_per_family=events_per_family,
        seed=int(seed),
    )


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket):
    """WebSocket for real-time results (for dashboard live mode)."""
    await ws.accept()
    try:
        while True:
            data = await ws.receive_text()
            msg = json.loads(data)

            if msg.get("type") == "classify":
                # Expect base64 audio or file path
                # For simplicity, expect a file path
                audio_path = msg.get("audio_path")
                if audio_path and os.path.exists(audio_path):
                    profile.last_feed_time = time.time() - msg.get("feed_gap", 2.0) * 3600
                    profile.last_sleep_end = time.time() - msg.get("sleep_gap", 3.0) * 3600

                    result = pipeline.run(
                        audio_path=audio_path,
                        postures=msg.get("postures", []),
                        face_state=msg.get("face_state"),
                        room_temp=msg.get("room_temp"),
                        ambient_noise_db=msg.get("noise_db"),
                        profile=profile,
                    )
                    await ws.send_json({
                        "type": "result",
                        "cause": result.cause,
                        "confidence": result.confidence,
                        "model": result.model,
                        "judge_model": result.judge_model,
                        "latency_ms": result.latency_ms,
                        "trusted": result.trusted,
                        "low_trust": result.low_trust,
                        "audio_silent": result.audio_silent,
                        "audio_non_cry": result.audio_non_cry,
                        "cry_probability": result.cry_probability,
                        "non_cry_gate": getattr(
                            result, "non_cry_gate", False
                        ),
                        "non_cry_probability": getattr(
                            result, "non_cry_probability", None
                        ),
                        "noise_robust_cause": getattr(
                            result, "noise_robust_cause", None
                        ),
                        "noise_robust_confidence": (
                            getattr(
                                result,
                                "noise_robust_confidence",
                                None,
                            )
                        ),
                        "audio_cause_source": getattr(
                            result,
                            "audio_cause_source",
                            "primary",
                        ),
                        "ood_decision": result.ood_decision,
                    })
    except Exception:
        pass


# Serve dashboard
DASHBOARD_DIR = os.path.join(os.path.dirname(__file__), "dashboard")
if os.path.exists(DASHBOARD_DIR):
    app.mount("/dashboard", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")


@app.get("/parent", response_class=HTMLResponse)
async def parent_feedback_page():
    """Serve the mobile-first parent feedback form."""
    page_path = os.path.join(DASHBOARD_DIR, "parent.html")
    if not os.path.exists(page_path):
        raise HTTPException(status_code=404, detail="反馈页面尚未安装")
    with open(page_path, encoding="utf-8") as page:
        return HTMLResponse(page.read())


@app.get("/")
async def root():
    return HTMLResponse("""
    <html lang="zh-CN"><head><meta charset="utf-8"></head><body>
    <h1>Cry-Agent</h1>
    <p><a href="/parent">家长反馈</a></p>
    <p><a href="/dashboard">研究 Dashboard</a></p>
    <p><a href="/docs">API Docs</a></p>
    </body></html>
    """)
