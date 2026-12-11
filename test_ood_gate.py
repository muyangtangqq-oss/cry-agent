"""Unit checks for the silence / OOD gating policy."""
import numpy as np

from config import load_config
from pipeline import CryAgentPipeline


class FakeAudio:
    def __init__(self, **result):
        self.result = result

    def classify_array(self, y, sr):
        return dict(self.result)

    def classify_file(self, path):
        return dict(self.result)

    def reset_session(self):
        pass


class FakeJudge:
    def judge(self, question, causes, context=None):
        return {"answer": "hungry", "confidence": 0.9, "model": "fake"}


def make_pipeline(audio):
    pipe = CryAgentPipeline(load_config())
    pipe.audio_clf = audio
    pipe.tachyone = FakeJudge()
    pipe.jev = FakeJudge()
    return pipe


def run_case(name, audio, samples, **expect):
    rms = float(np.sqrt(np.mean(np.asarray(samples) ** 2)))
    result = make_pipeline(audio).run(audio_array=samples, sr=16000)
    print(f"{name:10s} rms={rms:.4f} -> {result.cause:10s} "
          f"{result.confidence:.2f} via {result.model} "
          f"[{result.ood_decision}] silent={result.audio_silent} "
          f"low={result.low_trust} trusted={result.trusted}")
    for key, value in expect.items():
        actual = getattr(result, key)
        assert actual == value, f"{name}: {key}={actual!r}, expected {value!r}"
    return result


def main():
    silence = np.zeros(32000, dtype=np.float32) + 0.001
    rng = np.random.default_rng(0)
    t = np.arange(32000) / 16000.0
    loud = (
        0.25 * np.sin(2 * np.pi * 300 * t)
        + 0.12 * np.sin(2 * np.pi * 600 * t)
        + 0.06 * np.sin(2 * np.pi * 900 * t)
    ).astype(np.float32)
    noise = rng.normal(0, 0.05, 32000).astype(np.float32)

    run_case(
        "silence", FakeAudio(cause="hungry", confidence=1.0,
                             probabilities={"hungry": 1.0}, ood=True,
                             ood_score=99.0, ood_threshold=12.0),
        silence, audio_silent=True, ood_decision="silent",
        cause="unknown", model="silence-gate",
    )

    run_case(
        "low-trust", FakeAudio(
            cause="hungry", confidence=0.90,
            probabilities={"hungry": 0.90, "sleepy": 0.05,
                           "pain": 0.05},
            ood=True, ood_score=14.0, ood_threshold=12.0,
        ),
        loud, audio_silent=False, ood_decision="low_trust",
        low_trust=True, cause="hungry", model="fusion-low-trust",
    )

    run_case(
        "hard-ood", FakeAudio(
            cause="hungry", confidence=0.90,
            probabilities={"hungry": 0.90, "sleepy": 0.05,
                           "pain": 0.05},
            ood=True, ood_score=25.0, ood_threshold=12.0,
        ),
        loud, ood_decision="blocked", cause="unknown",
        model="ood-gate",
    )

    run_case(
        "cry-gate-ood", FakeAudio(
            cause="hungry", confidence=0.55,
            probabilities={"hungry": 0.55, "sleepy": 0.40,
                           "pain": 0.05},
            cry_probability=0.98,
            ood=True, ood_score=20.0, ood_threshold=12.0,
        ),
        loud, ood_decision="low_trust", low_trust=True,
        cause="hungry", model="fusion-low-trust",
    )

    run_case(
        "cry-gate-far", FakeAudio(
            cause="hungry", confidence=0.55,
            probabilities={"hungry": 0.55, "sleepy": 0.40,
                           "pain": 0.05},
            cry_probability=0.98,
            ood=True, ood_score=30.0, ood_threshold=12.0,
        ),
        loud, ood_decision="low_trust", low_trust=True,
        cause="hungry", model="fusion-low-trust",
    )

    run_case(
        "ambiguous-gate", FakeAudio(
            cause="hungry", confidence=0.55,
            probabilities={"hungry": 0.55, "sleepy": 0.40,
                           "pain": 0.05},
            cry_probability=0.70,
            ood=True, ood_score=20.0, ood_threshold=12.0,
        ),
        loud, ood_decision="blocked", cause="unknown",
        model="ood-gate",
    )

    run_case(
        "low-cry-only", FakeAudio(
            cause="pain", confidence=0.99,
            probabilities={"pain": 0.99, "hungry": 0.01},
            cry_probability=0.46,
            ood=False, ood_score=8.0, ood_threshold=12.0,
        ),
        loud, ood_decision="low_cry_certainty", low_trust=True,
        cause="unknown", model="cry-certainty-gate", trusted=False,
    )

    run_case(
        "noise", FakeAudio(
            cause="hungry", confidence=0.90,
            probabilities={"hungry": 0.90, "sleepy": 0.05,
                           "pain": 0.05},
            ood=True, ood_score=18.0, ood_threshold=12.0,
        ),
        noise, ood_decision="noise_like", cause="unknown",
        model="noise-gate", audio_noise_like=True,
    )

    run_case(
        "weak-ood", FakeAudio(
            cause="hungry", confidence=0.45,
            probabilities={"hungry": 0.45, "sleepy": 0.35,
                           "pain": 0.20},
            ood=True, ood_score=13.0, ood_threshold=12.0,
        ),
        loud, ood_decision="blocked", cause="unknown",
        model="ood-gate",
    )

    run_case(
        "in-domain", FakeAudio(
            cause="hungry", confidence=0.90,
            probabilities={"hungry": 0.90, "sleepy": 0.05,
                           "pain": 0.05},
            ood=False, ood_score=8.0, ood_threshold=12.0,
        ),
        loud, ood_decision="ok", low_trust=False, cause="hungry",
    )

    fast = make_pipeline(FakeAudio(
        cause="hungry", confidence=0.55,
        probabilities={"hungry": 0.55, "sleepy": 0.30, "pain": 0.15},
        ood=False, ood_score=8.0, ood_threshold=12.0,
    )).run(audio_array=loud, sr=16000, judge=False)
    print(f"{'fast-path':10s} -> {fast.cause:10s} "
          f"{fast.confidence:.2f} via {fast.model}")
    assert fast.cause == "hungry" and fast.model == "fusion-fast"

    print("all ood-gate tests passed")


if __name__ == "__main__":
    main()
