"""Checks that calibration fingerprints track real score-producing artifacts."""
import tempfile
from pathlib import Path

from model_identity import (
    decision_stack_fingerprint,
    score_stack_fingerprint,
)


class FakeScenario:
    name = "test-scenario"
    path = ""
    raw = {"classes": ["hungry", "sleepy"]}
    classes = ["hungry", "sleepy"]


class FakeAudioClassifier:
    def __init__(self, model_path, encoder_path, adapter_path=None):
        self.model_path = model_path
        self.encoder_path = encoder_path
        self.adapter_path = adapter_path

    def scoring_identity(self):
        return {
            "artifacts": {
                "classifier": self.model_path,
                "label_encoder": self.encoder_path,
                "family_adapter": self.adapter_path,
            },
            "settings": {
                "family_adapter_present": self.adapter_path is not None,
                "threshold": 0.5,
            },
        }


class LegacyAudioClassifier:
    pass


def run():
    with tempfile.TemporaryDirectory() as root:
        root_path = Path(root)
        model_path = root_path / "classifier.joblib"
        encoder_path = root_path / "encoder.joblib"
        model_path.write_bytes(b"model-v1")
        encoder_path.write_bytes(b"encoder-v1")
        classifier = FakeAudioClassifier(model_path, encoder_path)
        scenario = FakeScenario()

        first = score_stack_fingerprint(scenario, classifier)
        second = score_stack_fingerprint(scenario, classifier)
        assert first == second
        assert first.startswith("sha256:")
        assert len(first) == len("sha256:") + 64

        model_path.write_bytes(b"model-v2-with-new-weights")
        changed = score_stack_fingerprint(scenario, classifier)
        assert changed != first
        decision = decision_stack_fingerprint(
            changed, "fusion", ""
        )
        changed_judge = decision_stack_fingerprint(
            changed, "guardian", "guardian-v2"
        )
        assert decision != changed_judge

        unbound_adapter = FakeAudioClassifier(
            model_path,
            encoder_path,
            adapter_path=root_path / "missing-adapter.joblib",
        )
        assert score_stack_fingerprint(scenario, unbound_adapter) == ""
        assert (
            score_stack_fingerprint(
                scenario, LegacyAudioClassifier()
            )
            == ""
        )

    print("real artifact fingerprint is stable and changes with model bytes")
    print("decision branch and judge identifiers are bound into fingerprints")
    print("unverifiable in-memory adapters produce no fingerprint")
    print("legacy classifiers keep inference available without a fingerprint")
    print("Model identity tests passed.")


if __name__ == "__main__":
    run()
