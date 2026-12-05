"""Event trigger state machine for always-on cry monitoring."""
from dataclasses import asdict, dataclass
import json
import os
import time


@dataclass
class AlertEvent:
    timestamp: float
    cause: str
    confidence: float
    cry_probability: float
    audio_cause: str
    audio_confidence: float
    ood_score: float
    stable: bool
    window: int = 0

    def to_dict(self):
        payload = asdict(self)
        payload["time"] = time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(self.timestamp)
        )
        return payload


class CryAlertState:
    """Turn per-window cry scores into one alert per cry episode.

    States:
      armed -> confirm_windows consecutive cry windows -> alert
      alert -> cooldown and rearm_quiet_windows quiet windows -> armed
    """

    def __init__(self, trigger_gate=0.5, confirm_windows=2,
                 cooldown=30.0, rearm_quiet_windows=5):
        self.trigger_gate = float(trigger_gate)
        self.confirm_windows = max(1, int(confirm_windows))
        self.cooldown = max(0.0, float(cooldown))
        self.rearm_quiet_windows = max(1, int(rearm_quiet_windows))
        self.armed = True
        self.cry_streak = 0
        self.quiet_streak = 0
        self.last_alert = None

    @staticmethod
    def _is_quiet(result):
        return bool(
            getattr(result, "audio_silent", False)
            or getattr(result, "audio_non_cry", False)
            or getattr(result, "audio_noise_like", False)
        )

    def _is_cry(self, result):
        probability = getattr(result, "cry_probability", None)
        if probability is None or self._is_quiet(result):
            return False
        return float(probability) >= self.trigger_gate

    @staticmethod
    def _pick_cause(result, stable):
        if stable:
            cause, confidence = stable
            return str(cause), float(confidence), True
        cause = str(getattr(result, "audio_cause", "unknown") or "unknown")
        confidence = float(
            getattr(result, "audio_confidence", 0.0) or 0.0
        )
        if cause not in ("unknown", "") and confidence >= 0.5:
            return cause, confidence, False
        return "cry", float(
            getattr(result, "cry_probability", 0.0) or 0.0
        ), False

    def update(self, result, now=None, stable=None, window=0):
        """Return (AlertEvent or None, rearmed)."""
        now = time.time() if now is None else float(now)
        is_cry = self._is_cry(result)
        is_quiet = self._is_quiet(result)

        if is_cry:
            self.cry_streak += 1
            self.quiet_streak = 0
        else:
            self.cry_streak = 0
            if is_quiet:
                self.quiet_streak += 1
            else:
                self.quiet_streak = 0

        rearmed = False
        if not self.armed and self.last_alert is not None:
            cooled = now - self.last_alert >= self.cooldown
            if cooled and self.quiet_streak >= self.rearm_quiet_windows:
                self.armed = True
                self.quiet_streak = 0
                rearmed = True

        if self.armed and self.cry_streak >= self.confirm_windows:
            cause, confidence, used_stable = self._pick_cause(result, stable)
            event = AlertEvent(
                timestamp=now,
                cause=cause,
                confidence=round(confidence, 3),
                cry_probability=round(float(
                    getattr(result, "cry_probability", 0.0) or 0.0
                ), 3),
                audio_cause=str(
                    getattr(result, "audio_cause", "unknown") or "unknown"
                ),
                audio_confidence=round(float(
                    getattr(result, "audio_confidence", 0.0) or 0.0
                ), 3),
                ood_score=round(float(
                    getattr(result, "audio_ood_score", 0.0) or 0.0
                ), 3),
                stable=used_stable,
                window=int(window),
            )
            self.armed = False
            self.last_alert = now
            self.cry_streak = 0
            return event, rearmed

        return None, rearmed


def append_alert_log(path, event):
    """Append one alert event as JSONL, creating the parent directory."""
    path = os.path.expanduser(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
    return path
