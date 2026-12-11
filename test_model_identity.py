"""Checks that calibration fingerprints track real score-producing artifacts."""
import os
import tempfile
from pathlib import Path

from model_identity import (
    decision_stack_fingerprint,
    file_sha256,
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
        self.extra_artifacts = {}
        self.extra_settings = {}

    def scoring_identity(self):
        return {
            "artifacts": {
                "classifier": self.model_path,
                "label_encoder": self.encoder_path,
                "family_adapter": self.adapter_path,
                **self.extra_artifacts,
            },
            "settings": {
                "family_adapter_present": self.adapter_path is not None,
                "threshold": 0.5,
                **self.extra_settings,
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

        secondary_paths = {
            "non_cry_gate": root_path / "non_cry_gate-v1.joblib",
            "non_cry_gate_meta": root_path / "non_cry_gate-v1.json",
            "noise_robust_cause": root_path / "noise-model-v1.joblib",
            "noise_robust_label_encoder": (
                root_path / "noise-encoder-v1.joblib"
            ),
            "noise_robust_model_config": root_path / "noise-config-v1.json",
        }
        for name, path in secondary_paths.items():
            path.write_bytes(f"{name}-v1".encode("ascii"))
        secondary = FakeAudioClassifier(model_path, encoder_path)
        secondary.extra_artifacts = secondary_paths
        secondary.extra_settings = {
            "non_cry_gate_enabled": True,
            "non_cry_threshold": 0.575,
            "non_cry_primary_max": 0.60,
            "noise_robust_cause_enabled": True,
        }
        secondary_base = score_stack_fingerprint(scenario, secondary)
        assert secondary_base
        for name, path in secondary_paths.items():
            original = path.read_bytes()
            path.write_bytes(original + f"-changed-{name}".encode("ascii"))
            changed_secondary = score_stack_fingerprint(scenario, secondary)
            assert changed_secondary != secondary_base, name
            path.write_bytes(original)

        secondary.extra_settings["non_cry_threshold"] = 0.65
        assert score_stack_fingerprint(scenario, secondary) != secondary_base
        secondary.extra_settings["non_cry_threshold"] = 0.575
        secondary.extra_artifacts["noise_robust_label_encoder"] = (
            root_path / "missing-noise-encoder.joblib"
        )
        assert score_stack_fingerprint(scenario, secondary) == ""

        gate_paths = {
            "cry_gate": root_path / "cry_gate.joblib",
            "cry_gate_meta": root_path / "cry_gate.json",
            "cry_gate_calibration": root_path / "cry_gate_calibration.json",
            "ood_detector": root_path / "ood_detector.joblib",
        }
        for name, path in gate_paths.items():
            path.write_bytes(f"{name}-v1".encode("ascii"))
        gate_classifier = FakeAudioClassifier(model_path, encoder_path)
        gate_classifier.extra_artifacts = dict(gate_paths)
        gate_classifier.extra_settings = {
            "cry_gate_enabled": True,
            "ood_detector_enabled": True,
        }
        gate_base = score_stack_fingerprint(scenario, gate_classifier)
        assert gate_base

        gate_paths["ood_detector"].write_bytes(b"ood-detector-v2")
        assert score_stack_fingerprint(scenario, gate_classifier) != gate_base
        gate_paths["ood_detector"].write_bytes(b"ood_detector-v1")
        assert score_stack_fingerprint(scenario, gate_classifier) == gate_base

        gate_paths["cry_gate"].write_bytes(b"cry-gate-v2")
        assert score_stack_fingerprint(scenario, gate_classifier) != gate_base
        gate_paths["cry_gate"].write_bytes(b"cry_gate-v1")

        gate_classifier.extra_artifacts["cry_gate"] = (
            root_path / "missing-gate.joblib"
        )
        assert score_stack_fingerprint(scenario, gate_classifier) == ""
        gate_classifier.extra_artifacts["cry_gate"] = gate_paths["cry_gate"]
        gate_classifier.extra_artifacts["cry_gate_meta"] = (
            root_path / "missing-gate-meta.json"
        )
        assert score_stack_fingerprint(scenario, gate_classifier) == ""
        gate_classifier.extra_artifacts["cry_gate_meta"] = (
            gate_paths["cry_gate_meta"]
        )
        gate_classifier.extra_artifacts["ood_detector"] = (
            root_path / "missing-ood.joblib"
        )
        assert score_stack_fingerprint(scenario, gate_classifier) == ""

        spoof_path = root_path / "spoof.bin"
        spoof_path.write_bytes(b"content-a")
        original_stat = spoof_path.stat()
        original_hash = file_sha256(spoof_path)
        spoof_path.write_bytes(b"content-b")
        os.utime(
            spoof_path,
            ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
        )
        assert file_sha256(spoof_path) != original_hash

    print("real artifact fingerprint is stable and changes with model bytes")
    print("secondary models, metadata, and effective thresholds are isolated")
    print("cry gate and OOD artifacts are required when enabled")
    print("hash cache invalidates when mtime is restored")
    print("an enabled secondary artifact without a verifiable hash fails closed")
    print("decision branch and judge identifiers are bound into fingerprints")
    print("unverifiable in-memory adapters produce no fingerprint")
    print("legacy classifiers keep inference available without a fingerprint")
    print("Model identity tests passed.")


if __name__ == "__main__":
    run()
