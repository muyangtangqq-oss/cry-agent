"""Contract tests for reproducible training inputs and runtime artifacts."""
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import joblib
from sklearn.preprocessing import LabelEncoder

from audio_inference import CryAudioClassifier
import train_noise_robust_cause as noise_trainer
from train_non_cry_gate import (
    challenge_exclusions as non_cry_challenge_exclusions,
)
from train_noise_robust_cause import (
    challenge_exclusions as noise_challenge_exclusions,
    write_artifacts,
)


class DummyPrimaryModel:
    def predict_proba(self, features):
        return [[0.5, 0.5] for _ in features]


def main():
    manifest_path = "manifests/environment_challenge_sources.json"
    exclusions = non_cry_challenge_exclusions(manifest_path)
    assert len(exclusions) == 5, exclusions
    assert noise_challenge_exclusions(manifest_path) == exclusions
    report = json.load(open("reports/non_cry_gate.json", encoding="utf-8"))
    assert exclusions == set(report["excluded_challenge_positive_files"])
    assert noise_trainer.CHALLENGE_MANIFEST == manifest_path
    assert noise_trainer.ENV_MANIFEST == "test_audio/environment/manifest.json"

    def fake_predict_file(*args, **kwargs):
        del args, kwargs
        return "hungry", 0.9, {"hungry": 0.9, "sleepy": 0.1}

    with patch.object(noise_trainer, "predict_file", fake_predict_file):
        environment_rows = noise_trainer.evaluate_environment(
            object(),
            ["hungry", "sleepy"],
        )
    assert environment_rows
    assert all(
        {"file", "expected", "predicted", "correct"} <= set(row)
        for row in environment_rows
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        missing_manifest = root / "missing.json"
        bad_schema_manifest = root / "bad-schema.json"
        empty_manifest = root / "empty.json"
        bad_schema_manifest.write_text(
            json.dumps({"schema": "wrong", "files": []}),
            encoding="utf-8",
        )
        empty_manifest.write_text(
            json.dumps({
                "schema": "cry-agent-external-challenge-sources-v1",
                "files": [],
            }),
            encoding="utf-8",
        )
        for function in (
            non_cry_challenge_exclusions,
            noise_challenge_exclusions,
        ):
            for path in (missing_manifest, bad_schema_manifest, empty_manifest):
                try:
                    function(path)
                except (FileNotFoundError, ValueError):
                    pass
                else:
                    raise AssertionError(
                        f"{function.__name__} accepted invalid manifest {path}"
                    )

        primary_dir = root / "models"
        primary_dir.mkdir()
        primary_model_path = primary_dir / "cry_classifier.joblib"
        primary_encoder_path = primary_dir / "label_encoder.joblib"
        primary_config_path = primary_dir / "model_config.json"
        joblib.dump(DummyPrimaryModel(), primary_model_path)

        encoder = LabelEncoder().fit(["hungry", "sleepy"])
        joblib.dump(encoder, primary_encoder_path)
        primary_config_path.write_text(
            json.dumps({
                "classes": list(encoder.classes_),
                "feature_loudness": "peak",
                "file_cmvn": False,
                "session_norm": False,
            }),
            encoding="utf-8",
        )

        output_dir = root / "noise_robust_cause"
        config = {
            "schema": "cry-agent-noise-robust-cause-config-v1",
            "training": "test",
            "noise_robust_cause": True,
            "selected_mode": "noise_aug",
            "n_features": 95,
            "classes": list(encoder.classes_),
            "feature_loudness": "peak",
            "file_cmvn": False,
            "session_norm": False,
        }
        paths = write_artifacts(
            output_dir,
            DummyPrimaryModel(),
            encoder,
            config,
            {"schema": "test"},
        )
        assert Path(paths["model"]).name == "noise_robust_cause.joblib"
        assert Path(paths["label_encoder"]).name == (
            "noise_robust_label_encoder.joblib"
        )
        assert Path(paths["config"]).name == "model_config.json"

        environment_keys = (
            "CRY_AGENT_CRY_GATE",
            "CRY_AGENT_NON_CRY_GATE",
            "CRY_AGENT_NOISE_ROBUST_CAUSE",
            "CRY_AGENT_NOISE_ROBUST_CAUSE_PATH",
            "CRY_AGENT_NOISE_ROBUST_LABEL_PATH",
            "CRY_AGENT_NOISE_ROBUST_CONFIG_PATH",
        )
        previous = {key: os.environ.get(key) for key in environment_keys}
        try:
            os.environ["CRY_AGENT_CRY_GATE"] = "0"
            os.environ["CRY_AGENT_NON_CRY_GATE"] = "0"
            os.environ["CRY_AGENT_NOISE_ROBUST_CAUSE"] = "1"
            os.environ["CRY_AGENT_NOISE_ROBUST_CAUSE_PATH"] = paths["model"]
            os.environ["CRY_AGENT_NOISE_ROBUST_LABEL_PATH"] = (
                paths["label_encoder"]
            )
            os.environ["CRY_AGENT_NOISE_ROBUST_CONFIG_PATH"] = paths["config"]
            classifier = CryAudioClassifier(
                model_path=primary_model_path,
                label_encoder_path=primary_encoder_path,
                ood_enabled=False,
            )
            assert classifier.noise_robust_cause is not None
            assert classifier.noise_robust_encoder is not None
            identity = classifier.scoring_identity()
            assert identity["artifacts"]["noise_robust_cause"] == paths["model"]
            assert identity["settings"]["noise_robust_cause_enabled"] is True
            assert identity["settings"]["non_cry_gate_enabled"] is False

            bad_config = dict(config)
            bad_config["schema"] = "wrong-schema"
            Path(paths["config"]).write_text(
                json.dumps(bad_config),
                encoding="utf-8",
            )
            try:
                CryAudioClassifier(
                    model_path=primary_model_path,
                    label_encoder_path=primary_encoder_path,
                    ood_enabled=False,
                )
            except ValueError:
                pass
            else:
                raise AssertionError(
                    "mismatched noise config schema must fail"
                )

            Path(paths["config"]).unlink()
            try:
                CryAudioClassifier(
                    model_path=primary_model_path,
                    label_encoder_path=primary_encoder_path,
                    ood_enabled=False,
                )
            except FileNotFoundError:
                pass
            else:
                raise AssertionError(
                    "missing noise config must fail an explicit artifact path"
                )
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    print("challenge exclusions are versioned and match the training report")
    print("environment regression keeps its separate labeled manifest")
    print("missing, invalid, and empty challenge manifests fail closed")
    print("training writes the complete runtime-loadable noise model contract")
    print("runtime rejects invalid schemas and incomplete artifact paths")
    print("Training contract tests passed.")


if __name__ == "__main__":
    main()
