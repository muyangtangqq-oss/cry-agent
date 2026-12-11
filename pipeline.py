"""Full end-to-end pipeline: multimodal fusion + layered judge.

Connects:
  audio_inference → multimodal_signals (fusion) → judge (layered)
  
Fusion output feeds into the judge:
  - fused confidence ≥ 0.80 → direct output
  - 0.40-0.80 → Tachyone
  - < 0.40 → Jev
  - escalate flag → always goes to Tachyone/Jev
"""
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from config import Config
from multimodal_signals import Signal
from scenario_engine import Scenario, load_scenario
from tachyone_client import TachyoneClient
from judge_factory import build_cloud_judge
from baby_profile import BabyProfile
from model_identity import (
    SCORE_SCHEMA,
    decision_stack_fingerprint,
    score_stack_fingerprint,
)


@dataclass
class PipelineResult:
    cause: str
    confidence: float
    model: str
    fused_cause: str
    fused_confidence: float
    audio_cause: str
    audio_confidence: float
    vision_cause: str
    vision_confidence: float
    escalated: bool
    critical_override: bool
    latency_ms: float
    per_signal: dict
    all_scores: dict
    model_fingerprint: str = ""
    score_schema: str = SCORE_SCHEMA
    class_order: tuple[str, ...] = ()
    scenario: str = "baby_cry"
    audio_ood: bool = False
    session_ood: bool = False
    audio_ood_score: float = 0.0
    audio_rms: float = 0.0
    audio_flatness: float = 0.0
    audio_silent: bool = False
    audio_noise_like: bool = False
    audio_non_cry: bool = False
    cry_probability: float | None = None
    low_trust: bool = False
    ood_decision: str = "ok"
    trusted: bool = True
    judge_model: str = ""
    non_cry_gate: bool = False
    non_cry_probability: float | None = None
    noise_robust_cause: str | None = None
    noise_robust_confidence: float | None = None
    audio_cause_source: str = "primary"


class CryAgentPipeline:
    """Full multimodal → layered judge pipeline."""

    def __init__(self, cfg: Config, scenario=None):
        self.cfg = cfg
        if isinstance(scenario, Scenario):
            self.scenario = scenario
        else:
            self.scenario = load_scenario(scenario or cfg.scenario)

        self.audio_clf = None
        self.vision_ext = self.scenario.build_vision_extractor()
        self.context_ext = self.scenario.build_context_extractor()
        self.env_ext = self.scenario.build_env_extractor()
        self.fuser = self.scenario.build_fuser()
        self.direct_threshold = self.scenario.threshold("direct_output", 0.85)
        self.tachyone_high = self.scenario.threshold("tachyone_high", 0.70)
        self.tachyone_low = self.scenario.threshold("tachyone_low", 0.40)
        self.tachyone = TachyoneClient(cfg)
        self.jev = build_cloud_judge(cfg)
        self.cloud_tier = getattr(self.jev, "tier_name", "jev")
        ood_gate = self.scenario.fusion_cfg.get("ood_gate", {}) or {}
        self.ood_policy = str(
            ood_gate.get("policy", "confidence_aware")
        )
        self.ood_high_confidence = float(
            ood_gate.get("high_confidence", 0.60)
        )
        self.ood_min_margin = float(ood_gate.get("min_margin", 0.30))
        self.ood_cry_gate_high = float(
            ood_gate.get("cry_gate_high", 0.75)
        )
        self.audio_only_cause_certainty = float(
            ood_gate.get("audio_only_cause_certainty", 0.75)
        )
        self.noise_robust_ood_min_confidence = float(
            ood_gate.get("noise_robust_ood_min_confidence", 0.70)
        )
        self.ood_hard_factor = float(ood_gate.get("hard_factor", 1.6))
        self.low_trust_min_confidence = float(
            ood_gate.get("low_trust_min_confidence", 0.25)
        )
        self.audio_min_rms = float(ood_gate.get("min_rms", 0.003))
        self.audio_noise_flatness = float(
            ood_gate.get("noise_flatness", 0.30)
        )
        self._ood_window = deque(maxlen=12)
        self.session_min_samples = int(
            ood_gate.get("session_min_samples", 8)
        )
        self.session_ood_threshold = float(
            ood_gate.get("session_ood_threshold", 0.40)
        )

    def _audio(self):
        if self.audio_clf is None:
            self.audio_clf = self.scenario.build_audio_classifier()
        return self.audio_clf

    def scoring_identity(self) -> str:
        """Fingerprint the actual artifacts and configuration producing scores."""
        return score_stack_fingerprint(self.scenario, self.audio_clf)

    @staticmethod
    def _audio_stats(audio_path=None, audio_array=None):
        if audio_array is not None:
            arr = np.asarray(audio_array, dtype=np.float64)
        elif audio_path:
            import librosa

            arr, _ = librosa.load(audio_path, sr=None, mono=True)
        else:
            return 0.0, 0.0
        if arr.size == 0:
            return 0.0, 0.0
        import librosa

        rms = float(np.sqrt(np.mean(arr ** 2)))
        flatness = float(np.median(
            librosa.feature.spectral_flatness(
                y=arr.astype(np.float32)
            )[0]
        ))
        return rms, flatness

    def reset_session(self):
        self._ood_window.clear()
        if self.audio_clf is not None:
            self.audio_clf.reset_session()

    def run(
        self,
        audio_path: str = None,
        audio_array=None,
        sr: int = None,
        postures: list[str] = None,
        face_state: str = None,
        room_temp: float = None,
        ambient_noise_db: float = None,
        profile: BabyProfile = None,
        context_values: dict = None,
        env_values: dict = None,
        judge: bool = True,
    ) -> PipelineResult:
        """Run the full pipeline.

        Args:
            audio_path: path to .wav file (or None for audio-less)
            postures: detected posture keywords from vision
            face_state: "red", "pale", or None
            room_temp: room temperature in Celsius
            ambient_noise_db: ambient noise level
            profile: baby profile with context timings
            context_values: extra context fields declared in the scenario
            env_values: extra sensor fields declared in the scenario
            judge: set False for a local-only fast path (skip Tachyone/Jev)
        """
        audio_clf = (
            self._audio() if (audio_path or audio_array is not None) else None
        )
        t0 = time.perf_counter()
        if profile is None:
            profile = BabyProfile(age_days=self.scenario.default_age_days)
        postures = postures or []

        # Tier 0: Extract all signals
        signals = []

        # Audio signal
        audio_raw_cause = "unknown"
        audio_raw_conf = 0.0
        audio_ood = False
        session_ood = False
        audio_ood_score = 0.0
        low_trust = False
        audio_non_cry = False
        cry_probability = None
        non_cry_probability = None
        non_cry_gate = False
        noise_robust_cause = None
        noise_robust_confidence = None
        noise_robust_confident = False
        audio_cause_source = "primary"
        ood_decision = "ok"
        audio_rms, audio_flatness = (
            self._audio_stats(audio_path, audio_array)
            if audio_clf else (0.0, 0.0)
        )
        audio_silent = bool(audio_clf and audio_rms < self.audio_min_rms)
        audio_noise_like = bool(
            audio_clf and not audio_silent
            and audio_flatness >= self.audio_noise_flatness
        )
        if audio_clf is not None:
            if audio_silent:
                ood_decision = "silent"
                audio_sig = Signal(
                    name="cry_classification", value="unknown",
                    confidence=0.0, source="audio",
                    raw={"rms": round(audio_rms, 5), "silent": True},
                )
            elif audio_noise_like:
                ood_decision = "noise_like"
                audio_sig = Signal(
                    name="cry_classification", value="unknown",
                    confidence=0.0, source="audio",
                    raw={"rms": round(audio_rms, 5),
                         "flatness": round(audio_flatness, 4)},
                )
            else:
                if audio_path:
                    audio_result = audio_clf.classify_file(audio_path)
                else:
                    audio_result = audio_clf.classify_array(
                        audio_array,
                        sr or int(
                            self.scenario.audio_cfg.get("sample_rate", 16000)
                        ),
                    )
                audio_raw_cause = audio_result["cause"]
                audio_raw_conf = audio_result["confidence"]
                cry_probability = audio_result.get("cry_probability")
                non_cry_probability = audio_result.get("non_cry_probability")
                non_cry_gate = bool(audio_result.get("non_cry_gate", False))
                noise_robust_cause = audio_result.get(
                    "noise_robust_cause"
                )
                noise_robust_confidence = audio_result.get(
                    "noise_robust_confidence"
                )
                audio_cause_source = str(audio_result.get(
                    "audio_cause_source", "primary"
                ))
                noise_robust_confident = bool(
                    audio_cause_source == "noise-robust-ood"
                    and noise_robust_confidence is not None
                    and float(noise_robust_confidence)
                    >= (
                        self.noise_robust_ood_min_confidence
                        if noise_robust_cause == "pain"
                        else min(
                            0.50,
                            self.noise_robust_ood_min_confidence,
                        )
                    )
                )
                if non_cry_gate:
                    audio_non_cry = True
                    ood_decision = "non_cry_secondary"
                elif audio_result.get("cry_gate"):
                    audio_non_cry = True
                    ood_decision = "non_cry"
                audio_ood = bool(audio_result.get("ood", False))
                audio_ood_score = float(audio_result.get("ood_score", 0.0))
                self._ood_window.append(audio_ood)
                if len(self._ood_window) >= self.session_min_samples:
                    ood_rate = sum(self._ood_window) / len(self._ood_window)
                    session_ood = ood_rate >= self.session_ood_threshold

                probabilities = audio_result.get("probabilities", {}) or {}
                ranked_probs = sorted(
                    probabilities.values(), reverse=True
                )
                margin = (
                    ranked_probs[0] - ranked_probs[1]
                    if len(ranked_probs) >= 2 else 1.0
                )
                threshold = float(
                    audio_result.get("ood_threshold") or 0.0
                )
                gate_confident = (
                    cry_probability is not None
                    and float(cry_probability) >= self.ood_cry_gate_high
                )
                mild_ood = (
                    gate_confident
                    or threshold <= 0
                    or audio_ood_score <= threshold * self.ood_hard_factor
                )
                confident = (
                    audio_raw_cause != "unknown"
                    and audio_raw_conf >= self.ood_high_confidence
                    and margin >= self.ood_min_margin
                )
                confident = (
                    confident
                    or gate_confident
                    or noise_robust_confident
                )

                audio_raw = {
                    "probabilities": probabilities,
                    "ood": audio_ood,
                    "ood_score": audio_ood_score,
                    "ood_threshold": audio_result.get("ood_threshold"),
                    "raw_cause": audio_raw_cause,
                    "rms": round(audio_rms, 5),
                    "flatness": round(audio_flatness, 4),
                    "cry_probability": cry_probability,
                }
                if not audio_non_cry and (audio_ood or session_ood):
                    if (self.ood_policy == "confidence_aware"
                            and confident and mild_ood):
                        low_trust = True
                        ood_decision = "low_trust"
                        audio_sig = Signal(
                            name="cry_classification",
                            value=audio_raw_cause,
                            confidence=audio_raw_conf,
                            source="audio", raw=audio_raw,
                        )
                    else:
                        ood_decision = "blocked"
                        # Do not let an out-of-distribution classifier steer
                        # fusion.
                        audio_sig = Signal(
                            name="cry_classification", value="unknown",
                            confidence=0.0, source="audio", raw=audio_raw,
                        )
                else:
                    audio_sig = Signal(
                        name="cry_classification", value=audio_raw_cause,
                        confidence=audio_raw_conf, source="audio",
                        raw=audio_raw,
                    )
        else:
            audio_sig = Signal(
                name="cry_classification", value="unknown",
                confidence=0.0, source="audio",
            )
        signals.append(audio_sig)

        # Vision signal
        if postures or face_state:
            vision_sig = self.vision_ext.extract(postures, face_state)
        else:
            vision_sig = Signal(
                name="posture", value="unknown",
                confidence=0.0, source="vision",
            )
        signals.append(vision_sig)

        # Context signal
        context_sig = self.context_ext.extract(profile, values=context_values)
        signals.append(context_sig)

        # Env signal
        env_sig = self.env_ext.extract(
            room_temp, None, ambient_noise_db, values=env_values
        )
        signals.append(env_sig)

        # Tier 1: Fuse signals
        fused = self.fuser.fuse(signals)
        fused_cause = fused["fused_cause"]
        fused_conf = fused["fused_confidence"]
        escalate = fused.get("escalate", False)
        critical_override = fused.get("critical_override", False)

        # Tier 2: Layered judge decision
        # High confidence → direct output
        # Escalate flag or medium confidence → Tachyone
        # Low confidence → Jev
        judge_model = ""
        has_context_input = bool(context_values) or any(
            float(getattr(profile, field_name, 0.0) or 0.0) > 0.0
            for field_name in (
                "last_feed_time",
                "last_sleep_end",
                "last_diaper_change",
            )
        )
        evidence_signals = []
        if postures or face_state:
            evidence_signals.append(vision_sig)
        if has_context_input:
            evidence_signals.append(context_sig)
        if (
            room_temp is not None
            or ambient_noise_db is not None
            or env_values
        ):
            evidence_signals.append(env_sig)
        non_audio_strong = [
            sig for sig in evidence_signals
            if sig.value not in ("unknown", "neutral", "normal")
            and sig.confidence >= 0.55
        ]
        low_audio_certainty = bool(
            not non_audio_strong
            and cry_probability is not None
            and float(cry_probability) < self.audio_only_cause_certainty
            and not (
                noise_robust_confident
                or audio_cause_source == "primary-pain-safety"
            )
        )
        if ood_decision in (
            "blocked", "noise_like", "non_cry", "non_cry_secondary"
        ):
            escalate = False
            if (non_audio_strong and fused_cause != "unknown"
                    and fused_conf >= 0.30):
                # Audio is unfamiliar, but vision/context/env still carry
                # evidence. Never invoke a text judge on a bad audio signal.
                final_cause = fused_cause
                final_conf = fused_conf
                model = "fusion-nonaudio"
            else:
                final_cause = "unknown"
                final_conf = 0.1
                model = (
                    {"noise_like": "noise-gate",
                     "non_cry": "cry-gate",
                     "non_cry_secondary": "non-cry-gate"}.get(
                         ood_decision, "ood-gate"
                     )
                )
        elif ood_decision == "silent":
            escalate = False
            if (non_audio_strong and fused_cause != "unknown"
                    and fused_conf >= 0.30):
                final_cause = fused_cause
                final_conf = fused_conf
                model = "fusion-nonaudio-silent"
            else:
                final_cause = "unknown"
                final_conf = 0.1
                model = "silence-gate"
        elif low_audio_certainty:
            # The low cry-gate threshold keeps quiet cries in the pipeline.
            # It does not justify assigning a cause from audio alone, because
            # continuous household sounds can also clear that threshold.
            escalate = False
            final_cause = "unknown"
            final_conf = 0.1
            model = "cry-certainty-gate"
            low_trust = True
            ood_decision = "low_cry_certainty"
        elif low_trust:
            # Unfamiliar channel, but the audio evidence is strong and only
            # mildly out of distribution. Return the best local guess without
            # sending it to a cloud judge.
            escalate = False
            if (fused_cause != "unknown"
                    and fused_conf >= self.low_trust_min_confidence):
                final_cause = fused_cause
                final_conf = fused_conf
                model = "fusion-low-trust"
            else:
                final_cause = "unknown"
                final_conf = 0.1
                model = "ood-gate"
        elif fused_conf >= self.direct_threshold and not escalate:
            final_cause = fused_cause
            final_conf = fused_conf
            model = "fusion"
        else:
            if not judge:
                final_cause = fused_cause
                final_conf = fused_conf
                model = "fusion-fast"
                judge_model = ""
            else:
                # Build question for Tachyone/Jev
                causes = self.scenario.classes or self.cfg.cry_causes
                question = (
                    f"Fused analysis: {fused_cause} ({fused_conf:.0%}). "
                    f"Audio: {audio_sig.value} ({audio_sig.confidence:.0%})"
                    + (f" [OOD score={audio_ood_score:.1f}]"
                       if (audio_ood or session_ood) else "")
                    + ". "
                    f"Vision: {vision_sig.value} ({vision_sig.confidence:.0%}). "
                    f"Context: {context_sig.value} ({context_sig.confidence:.0%}). "
                    f"Env: {env_sig.value} ({env_sig.confidence:.0%}). "
                    f"Feed gap: {profile.hours_since_feed():.1f}h. "
                    f"Sleep gap: {profile.hours_since_sleep():.1f}h. "
                    f"What is the cause?"
                )

                # Tachyone
                t_result = self.tachyone.judge(question, causes, {
                    "fused": fused, "profile": profile.to_context(),
                })
                t_conf = t_result.get("confidence", 0.0)
                t_answer = t_result.get("answer")

                if t_conf >= self.tachyone_high and not escalate:
                    final_cause = t_answer
                    final_conf = t_conf
                    model = "tachyone"
                    judge_model = t_result.get("model", "")
                else:
                    # Jev
                    j_result = self.jev.judge(question, causes, {
                        "fused": fused,
                        "profile": profile.to_context(),
                        "misjudgment_hints": profile.to_context().get("misjudgment_hints", []),
                    })
                    j_conf = j_result.get("confidence", 0.0)
                    j_answer = j_result.get("answer")

                    # Tiered arbitration: the highest tier that produced a
                    # confident answer wins. The engines are not calibrated
                    # against each other, so taking a raw max() would let the
                    # heuristic Tachyone outvote a calibrated Jev.
                    if j_answer and j_conf > 0:
                        final_cause, final_conf, model = (
                            j_answer, j_conf, self.cloud_tier
                        )
                        judge_model = j_result.get("model", "")
                        if j_answer == fused_cause and fused_conf > final_conf:
                            final_conf = fused_conf
                    elif t_answer and t_conf > 0:
                        final_cause, final_conf, model = t_answer, t_conf, "tachyone"
                        judge_model = t_result.get("model", "")
                    else:
                        final_cause, final_conf, model = fused_cause, fused_conf, "fusion"

        latency = (time.perf_counter() - t0) * 1000
        model_fingerprint = decision_stack_fingerprint(
            score_stack_fingerprint(self.scenario, audio_clf),
            model,
            judge_model,
        )

        return PipelineResult(
            cause=final_cause,
            confidence=round(final_conf, 3),
            model=model,
            fused_cause=fused_cause,
            fused_confidence=fused_conf,
            audio_cause=audio_raw_cause,
            audio_confidence=audio_raw_conf,
            vision_cause=vision_sig.value,
            vision_confidence=vision_sig.confidence,
            escalated=escalate,
            critical_override=critical_override,
            latency_ms=round(latency, 1),
            per_signal=fused["per_signal"],
            all_scores=fused["all_scores"],
            model_fingerprint=model_fingerprint,
            score_schema=SCORE_SCHEMA,
            class_order=tuple(self.scenario.classes or self.cfg.cry_causes),
            scenario=self.scenario.name,
            audio_ood=audio_ood,
            session_ood=session_ood,
            audio_ood_score=round(audio_ood_score, 3),
            audio_rms=round(audio_rms, 5),
            audio_flatness=round(audio_flatness, 4),
            audio_silent=audio_silent,
            audio_noise_like=audio_noise_like,
            audio_non_cry=audio_non_cry,
            cry_probability=cry_probability,
            low_trust=low_trust,
            ood_decision=ood_decision,
            trusted=not (
                audio_ood or session_ood or low_trust or audio_noise_like
                or audio_non_cry
            ),
            judge_model=judge_model,
            non_cry_gate=non_cry_gate,
            non_cry_probability=(
                round(float(non_cry_probability), 3)
                if non_cry_probability is not None else None
            ),
            noise_robust_cause=noise_robust_cause,
            noise_robust_confidence=(
                round(float(noise_robust_confidence), 3)
                if noise_robust_confidence is not None else None
            ),
            audio_cause_source=audio_cause_source,
        )
