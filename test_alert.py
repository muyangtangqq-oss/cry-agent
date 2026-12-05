"""Unit checks for the always-on alert state machine."""
import json
import os
import tempfile

from alert_state import CryAlertState, append_alert_log


class FakeResult:
    def __init__(self, p=0.0, silent=False, non_cry=False, noise=False,
                 cause="hungry", confidence=0.8, ood=10.0):
        self.cry_probability = p
        self.audio_silent = silent
        self.audio_non_cry = non_cry
        self.audio_noise_like = noise
        self.audio_cause = cause
        self.audio_confidence = confidence
        self.audio_ood_score = ood


def main():
    state = CryAlertState(
        trigger_gate=0.5, confirm_windows=2,
        cooldown=30.0, rearm_quiet_windows=5,
    )
    t = 1000.0

    event, _ = state.update(FakeResult(p=0.8), now=t)
    assert event is None, "one window must not alert"

    event, _ = state.update(
        FakeResult(p=0.9), now=t + 1, stable=("sleepy", 0.91)
    )
    assert event is not None, "second cry window must alert"
    assert event.cause == "sleepy" and event.stable
    assert event.cry_probability == 0.9
    assert not state.armed
    print(f"alert: {event.cause} {event.confidence:.0%} "
          f"p={event.cry_probability:.2f}")

    for i in range(10):
        event, _ = state.update(FakeResult(p=0.9), now=t + 2 + i)
        assert event is None, "continuous cry must not re-alert"

    for i in range(5):
        event, rearmed = state.update(
            FakeResult(silent=True), now=t + 20 + i
        )
        assert event is None
        assert not rearmed, "cooldown must gate re-arming"

    event, rearmed = state.update(FakeResult(silent=True), now=t + 40)
    assert event is None and rearmed and state.armed
    print("re-armed after cooldown + quiet windows")

    event, _ = state.update(FakeResult(p=0.4), now=t + 41)
    assert event is None, "below trigger gate must not alert"
    event, _ = state.update(FakeResult(p=0.9), now=t + 42)
    assert event is None, "confirm needs consecutive windows"
    event, _ = state.update(FakeResult(p=0.9), now=t + 43)
    assert event is not None, "second episode must alert"
    assert event.cause == "hungry" and not event.stable

    event, _ = state.update(
        FakeResult(p=0.9, non_cry=True), now=t + 100
    )
    assert event is None, "cry-gate rejection wins over probability"

    event, _ = state.update(
        FakeResult(p=0.9, noise=True), now=t + 101
    )
    assert event is None, "noise gate must not alert"

    state3 = CryAlertState(confirm_windows=1)
    event, _ = state3.update(
        FakeResult(p=0.93, cause="sleepy", confidence=0.37), now=t + 150
    )
    assert event is not None and event.cause == "cry"
    assert event.confidence == 0.93
    print("weak cause falls back to generic cry")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "alerts.jsonl")
        assert not os.path.exists(path)

        state2 = CryAlertState(confirm_windows=1)
        event2, _ = state2.update(FakeResult(p=0.9), now=t + 200)
        assert event2 is not None
        append_alert_log(path, event2)
        with open(path, encoding="utf-8") as handle:
            row = json.loads(handle.readline())
        assert row["cause"] == "hungry" and row["cry_probability"] == 0.9

    print("all alert tests passed")


if __name__ == "__main__":
    main()
