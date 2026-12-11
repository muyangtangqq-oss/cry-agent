"""Contract tests for reproducible training inputs and runtime artifacts."""
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import soundfile as sf
from sklearn.preprocessing import LabelEncoder

import audio_inference
import test_environment_audio as env_audio
import train_cry_gate
import train_non_cry_gate
from external_challenges import (
    challenge_source_files,
    environment_regression_background_files,
    environment_regression_background_names,
    file_sha256_16,
    is_reserved_training_source,
    load_background_manifest,
    validate_challenge_sources,
)
from audio_inference import CryAudioClassifier
import train_noise_robust_cause as noise_trainer
from train_augmented import _iter_class_dirs
from train_combined_v2 import iter_class_wavs
from train_non_cry_gate import (
    challenge_exclusions as non_cry_challenge_exclusions,
    load_mic_data,
    load_public_data,
)
from train_noise_robust_cause import (
    challenge_exclusions as noise_challenge_exclusions,
    write_artifacts,
)


class DummyPrimaryModel:
    def predict_proba(self, features):
        return [[0.5, 0.5] for _ in features]


def _write_test_wav(path, seconds=1.0):
    sample_rate = 16000
    samples = int(sample_rate * seconds)
    t = np.arange(samples, dtype=np.float32) / sample_rate
    sf.write(
        str(path),
        0.1 * np.sin(2 * np.pi * 220.0 * t),
        sample_rate,
        subtype="PCM_16",
    )


def main():
    manifest_path = "manifests/environment_challenge_sources.json"
    exclusions = non_cry_challenge_exclusions(manifest_path)
    assert len(exclusions) == 5, exclusions
    assert noise_challenge_exclusions(manifest_path) == exclusions
    environment_manifest = json.load(
        open("test_audio/environment/manifest.json", encoding="utf-8")
    )
    challenge_sources = {
        row["source_file"]
        for row in environment_manifest["files"]
        if row.get("kind") == "cry_mix"
    }
    assert exclusions == challenge_sources, (exclusions, challenge_sources)
    environments = {
        row["environment_file"] for row in load_background_manifest()["files"]
    }
    assert environments == {
        row["file"]
        for row in environment_manifest["files"]
        if row["file"].startswith("realenv_")
    }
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
        class_dir = root / "hungry"
        class_dir.mkdir()
        challenge_name = sorted(exclusions)[0]
        (class_dir / challenge_name).write_bytes(b"")
        (class_dir / "normal.wav").write_bytes(b"")
        rows = list(iter_class_wavs(
            root, {"hungry": "hungry"}, exclude_files=exclusions
        ))
        assert [os.path.basename(path) for path, _ in rows] == ["normal.wav"]

        _write_test_wav(class_dir / "challenge.wav")
        _write_test_wav(class_dir / "normal.wav")
        aug_rows = list(_iter_class_dirs(
            root,
            {"hungry": "hungry"},
            "donate",
            exclude_files={"challenge.wav"},
        ))
        assert {Path(row[3]).name for row in aug_rows} == {"normal.wav"}

        reserved_names = environment_regression_background_names()
        assert {"rain.wav", "laughing", "realenv_03_rain.wav"} <= reserved_names
        assert is_reserved_training_source("noise_rain.wav")
        assert is_reserved_training_source("rain.wav")
        _write_test_wav(class_dir / "rain.wav")
        _write_test_wav(class_dir / "laughing.wav")
        _write_test_wav(class_dir / "noise_footsteps.wav")
        alias_rows = list(_iter_class_dirs(
            root,
            {"hungry": "hungry"},
            "extra",
            exclude_files=reserved_names | {"challenge.wav"},
        ))
        assert {Path(row[3]).name for row in alias_rows} == {"normal.wav"}

        source_root = root / "donate"
        source_dir = source_root / "hungry"
        source_dir.mkdir(parents=True)
        source = source_dir / "challenge.wav"
        source.write_bytes(b"abc")
        manifest = root / "challenge-manifest.json"
        manifest.write_text(json.dumps({
            "schema": "cry-agent-external-challenge-sources-v1",
            "files": [{
                "kind": "cry_mix",
                "source_corpus": "Donate-a-Cry",
                "source_file": "challenge.wav",
                "source_sha256_16": file_sha256_16(source),
            }],
        }), encoding="utf-8")
        validate_challenge_sources(source_root, manifest_path=manifest)
        source.write_bytes(b"abd")
        try:
            validate_challenge_sources(source_root, manifest_path=manifest)
        except ValueError:
            pass
        else:
            raise AssertionError("challenge source hash mismatch must fail")
        source.unlink()
        try:
            validate_challenge_sources(source_root, manifest_path=manifest)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("missing challenge source must fail")
        validate_challenge_sources(
            source_root,
            manifest_path=manifest,
            require_present=False,
        )

        backgrounds = environment_regression_background_files()
        assert len(backgrounds) == 8
        assert len(load_background_manifest()["files"]) == 8
        neg_cache = root / "neg-cache.npz"
        np.savez_compressed(
            neg_cache,
            X=np.zeros((4, 2), dtype=np.float32),
            category=np.array(["rain", "rain", "fan", "tv"]),
            fold=np.array([1, 1, 1, 2]),
            clip=np.array([
                "1-100210-A-36.wav",
                "1-other-A-0.wav",
                "1-21896-A-35.wav",
                "1-other2.wav",
            ]),
        )
        with patch.object(train_cry_gate, "NEG_CACHE", str(neg_cache)):
            _, _, folds, clips = train_cry_gate.build_negatives(
                "unused", jobs=1
            )
        assert list(clips) == ["1-other-A-0.wav", "1-other2.wav"]
        assert list(folds) == [1, 2]

        pos_cache = root / "pos-cache.npz"
        np.savez_compressed(
            pos_cache,
            X=np.zeros((2, 95), dtype=np.float32),
            files=np.array(["challenge.wav", "normal.wav"]),
            sources=np.array(["donate", "dynamic"]),
        )
        non_cry_neg_cache = root / "non-cry-neg-cache.npz"
        np.savez_compressed(
            non_cry_neg_cache,
            X=np.zeros((2, 95), dtype=np.float32),
            clip=np.array(["1-100210-A-36.wav", "1-other.wav"]),
            category=np.array(["rain", "fan"]),
            fold=np.array([1, 1]),
        )
        with (
            patch.object(train_non_cry_gate, "POS_CACHE", str(pos_cache)),
            patch.object(
                train_non_cry_gate, "NEG_CACHE", str(non_cry_neg_cache)
            ),
        ):
            _, y, groups, _, _, _ = load_public_data({"challenge.wav"})
        assert len(y) == 2
        assert "cry:challenge.wav" not in groups
        assert "neg:1-100210-A-36.wav" not in groups
        assert "neg:1-other.wav" in groups

        noise_cache = root / "noise-cache.npz"
        noise_meta = np.asarray([
            {
                "file": "challenge.wav",
                "label": "hungry",
                "background": "rain.wav",
                "background_fold": 2,
            },
            {
                "file": "normal.wav",
                "label": "hungry",
                "background": "1-100210-A-36.wav",
                "background_fold": 2,
            },
            {
                "file": "normal2.wav",
                "label": "hungry",
                "background": "rain.wav",
                "background_fold": 1,
            },
            {
                "file": "normal3.wav",
                "label": "hungry",
                "background": "synthetic:rain:1",
                "background_fold": None,
            },
        ], dtype=object)
        np.savez_compressed(
            noise_cache,
            train_x=np.zeros((4, 2), dtype=np.float32),
            train_meta=noise_meta,
            validation_x=np.zeros((4, 2), dtype=np.float32),
            validation_meta=noise_meta,
        )
        with (
            patch.object(noise_trainer, "NOISE_CACHE", str(noise_cache)),
            patch.object(
                noise_trainer,
                "challenge_exclusions",
                lambda: {"challenge.wav"},
            ),
            patch.object(
                noise_trainer,
                "environment_regression_background_names",
                lambda: {"1-100210-A-36.wav"},
            ),
        ):
            bank = noise_trainer.build_cache(1, rebuild=False)
        assert bank["train_x"].shape[0] == 1
        assert [row["file"] for row in bank["train_meta"]] == ["normal3.wav"]
        assert bank["validation_x"].shape[0] == 1
        assert [
            row["file"] for row in bank["validation_meta"]
        ] == ["normal3.wav"]

        mic_dir = root / "mic"
        mic_dir.mkdir()
        _write_test_wav(mic_dir / "cry_challenge.wav")
        _write_test_wav(mic_dir / "ambient.wav")
        _write_test_wav(mic_dir / "1-100210-A-36.wav")
        _write_test_wav(mic_dir / "noise_rain.wav")
        (mic_dir / "meta.json").write_text(json.dumps([
            {"file": "cry_challenge.wav", "label": "cry"},
            {"file": "ambient.wav", "label": "ambient"},
            {"file": "1-100210-A-36.wav", "label": "ambient"},
            {"file": "noise_rain.wav", "label": "noise"},
        ]), encoding="utf-8")
        _, _, gate_groups = train_cry_gate.build_real_mic(
            str(mic_dir), excluded={"challenge.wav"}
        )
        assert all("cry_challenge" not in str(group) for group in gate_groups)
        assert all("1-100210-A-36" not in str(group) for group in gate_groups)
        assert all("noise_rain" not in str(group) for group in gate_groups)
        _, _, mic_groups, _, _, _ = load_mic_data(
            str(mic_dir), 1.0, excluded={"challenge.wav"}
        )
        assert all("cry_challenge" not in str(group) for group in mic_groups)
        assert all("1-100210-A-36" not in str(group) for group in mic_groups)
        assert all("noise_rain" not in str(group) for group in mic_groups)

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
        assert Path(paths["report"]).name == (
            "noise_robust_cause_report.json"
        )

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

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        classes = [
            "burp", "discomfort", "hungry", "lonely",
            "pain", "sleepy", "startle", "temperature",
        ]

        def write_primary(directory):
            directory.mkdir()
            model_path = directory / "cry_classifier.joblib"
            encoder_path = directory / "label_encoder.joblib"
            joblib.dump(DummyPrimaryModel(), model_path)
            encoder = LabelEncoder().fit(classes)
            joblib.dump(encoder, encoder_path)
            (directory / "model_config.json").write_text(
                json.dumps({
                    "classes": classes,
                    "feature_loudness": "peak",
                    "file_cmvn": False,
                    "session_norm": False,
                }),
                encoding="utf-8",
            )
            return model_path, encoder_path

        global_dir = root / "global"
        custom_dir = root / "custom"
        global_model, global_encoder = write_primary(global_dir)
        custom_model, custom_encoder = write_primary(custom_dir)
        joblib.dump(
            DummyPrimaryModel(), global_dir / "noise_robust_cause.joblib"
        )
        joblib.dump(
            LabelEncoder().fit(classes),
            global_dir / "noise_robust_label_encoder.joblib",
        )
        (global_dir / "noise_robust_cause.json").write_text(
            json.dumps({
                "schema": "cry-agent-noise-robust-cause-config-v1",
                "noise_robust_cause": True,
                "n_features": 95,
                "classes": classes,
                "feature_loudness": "peak",
                "file_cmvn": False,
                "session_norm": False,
            }),
            encoding="utf-8",
        )

        keys = (
            "CRY_AGENT_CRY_GATE",
            "CRY_AGENT_NON_CRY_GATE",
            "CRY_AGENT_NOISE_ROBUST_CAUSE",
            "CRY_AGENT_NOISE_ROBUST_CAUSE_PATH",
            "CRY_AGENT_NOISE_ROBUST_LABEL_PATH",
            "CRY_AGENT_NOISE_ROBUST_CONFIG_PATH",
        )
        previous = {key: os.environ.get(key) for key in keys}
        try:
            os.environ["CRY_AGENT_CRY_GATE"] = "0"
            os.environ["CRY_AGENT_NON_CRY_GATE"] = "0"
            os.environ["CRY_AGENT_NOISE_ROBUST_CAUSE"] = "1"
            for key in keys[3:]:
                os.environ.pop(key, None)
            with patch.object(
                audio_inference, "MODEL_DIR", str(global_dir)
            ):
                custom = CryAudioClassifier(
                    model_path=custom_model,
                    label_encoder_path=custom_encoder,
                    ood_enabled=False,
                )
                assert custom.noise_robust_cause is None, (
                    "custom primary dir must not inherit the global "
                    "legacy noise model"
                )
                parent = CryAudioClassifier(
                    model_path=global_model,
                    label_encoder_path=global_encoder,
                    ood_enabled=False,
                )
                assert parent.noise_robust_cause is not None

                flat_dir = root / "flat"
                flat_model, flat_encoder = write_primary(flat_dir)
                joblib.dump(
                    DummyPrimaryModel(),
                    flat_dir / "noise_robust_cause.joblib",
                )
                joblib.dump(
                    LabelEncoder().fit(classes),
                    flat_dir / "noise_robust_label_encoder.joblib",
                )
                flat_config = {
                    "schema": "cry-agent-noise-robust-cause-config-v1",
                    "noise_robust_cause": True,
                    "n_features": 95,
                    "classes": classes,
                    "feature_loudness": "peak",
                    "file_cmvn": False,
                    "session_norm": False,
                }
                flat_legacy_config = {
                    key: value
                    for key, value in flat_config.items()
                    if key != "schema"
                }
                (
                    flat_dir / "noise_robust_cause_config.json"
                ).write_text(
                    json.dumps(flat_legacy_config), encoding="utf-8"
                )
                flat = CryAudioClassifier(
                    model_path=flat_model,
                    label_encoder_path=flat_encoder,
                    ood_enabled=False,
                )
                assert flat.noise_robust_cause is not None

                report_dir = root / "flat_report"
                report_model, report_encoder = write_primary(report_dir)
                joblib.dump(
                    DummyPrimaryModel(),
                    report_dir / "noise_robust_cause.joblib",
                )
                joblib.dump(
                    LabelEncoder().fit(classes),
                    report_dir / "noise_robust_label_encoder.joblib",
                )
                (report_dir / "noise_robust_cause.json").write_text(
                    json.dumps({
                        "schema": (
                            "cry-agent-noise-robust-cause-report-v1"
                        ),
                        "selected_mode": "noise_aug",
                    }),
                    encoding="utf-8",
                )
                try:
                    CryAudioClassifier(
                        model_path=report_model,
                        label_encoder_path=report_encoder,
                        ood_enabled=False,
                    )
                except ValueError as exc:
                    assert "noise_robust_cause_config.json" in str(exc)
                else:
                    raise AssertionError(
                        "a report file must not be accepted as a flat config"
                    )

                nested_dir = root / "nested"
                nested_model, nested_encoder = write_primary(nested_dir)
                nested_contract = nested_dir / "noise_robust_cause"
                nested_contract.mkdir()
                joblib.dump(
                    DummyPrimaryModel(),
                    nested_contract / "noise_robust_cause.joblib",
                )
                joblib.dump(
                    LabelEncoder().fit(classes),
                    nested_contract / "noise_robust_label_encoder.joblib",
                )
                (nested_contract / "model_config.json").write_text(
                    json.dumps(flat_config), encoding="utf-8"
                )
                nested = CryAudioClassifier(
                    model_path=nested_model,
                    label_encoder_path=nested_encoder,
                    ood_enabled=False,
                )
                assert nested.noise_robust_cause is not None

                partial_dir = root / "partial"
                partial_model, partial_encoder = write_primary(partial_dir)
                joblib.dump(
                    DummyPrimaryModel(),
                    partial_dir / "noise_robust_cause.joblib",
                )
                try:
                    CryAudioClassifier(
                        model_path=partial_model,
                        label_encoder_path=partial_encoder,
                        ood_enabled=False,
                    )
                except FileNotFoundError:
                    pass
                else:
                    raise AssertionError(
                        "a partial noise contract must fail closed"
                    )

                malformed_dir = root / "malformed"
                malformed_model, malformed_encoder = write_primary(
                    malformed_dir
                )
                joblib.dump(
                    DummyPrimaryModel(),
                    malformed_dir / "noise_robust_cause.joblib",
                )
                joblib.dump(
                    LabelEncoder().fit(classes),
                    malformed_dir / "noise_robust_label_encoder.joblib",
                )
                (
                    malformed_dir / "noise_robust_cause_config.json"
                ).write_text("{not-json", encoding="utf-8")
                try:
                    CryAudioClassifier(
                        model_path=malformed_model,
                        label_encoder_path=malformed_encoder,
                        ood_enabled=False,
                    )
                except ValueError:
                    pass
                else:
                    raise AssertionError(
                        "malformed noise config JSON must fail closed"
                    )

                mismatch_dir = root / "class_mismatch"
                mismatch_model, mismatch_encoder = write_primary(
                    mismatch_dir
                )
                joblib.dump(
                    DummyPrimaryModel(),
                    mismatch_dir / "noise_robust_cause.joblib",
                )
                joblib.dump(
                    LabelEncoder().fit(classes),
                    mismatch_dir / "noise_robust_label_encoder.joblib",
                )
                mismatch_config = dict(flat_config)
                mismatch_config["classes"] = list(reversed(classes))
                (
                    mismatch_dir / "noise_robust_cause_config.json"
                ).write_text(
                    json.dumps(mismatch_config), encoding="utf-8"
                )
                try:
                    CryAudioClassifier(
                        model_path=mismatch_model,
                        label_encoder_path=mismatch_encoder,
                        ood_enabled=False,
                    )
                except ValueError:
                    pass
                else:
                    raise AssertionError(
                        "noise config class order must match the encoder"
                    )
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    with tempfile.TemporaryDirectory() as tmp:
        custom_models = Path(tmp) / "custom_models"
        previous_noise_dir = os.environ.pop(
            "CRY_AGENT_NOISE_MODEL_DIR", None
        )
        try:
            with patch.dict(
                os.environ,
                {"CRY_AGENT_MODEL_DIR": str(custom_models)},
            ):
                assert noise_trainer.default_noise_model_dir() == str(
                    custom_models / "noise_robust_cause"
                )
        finally:
            if previous_noise_dir is not None:
                os.environ["CRY_AGENT_NOISE_MODEL_DIR"] = previous_noise_dir

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        summary = {
            "environment_rejected": 0,
            "environment_total": 0,
            "cry_mixes_accepted": 0,
            "cry_mixes_total": 0,
            "accepted_cry_cause_correct": 0,
            "source_baseline_available": 0,
            "source_baseline_cause_correct": 0,
            "pipeline_cause_correct": 0,
            "environment_false_positives": [],
        }
        previous_argv = sys.argv
        try:
            with (
                patch.object(
                    env_audio,
                    "validate_challenge_sources",
                    side_effect=AssertionError(
                        "evaluate-only must not require raw cry sources"
                    ),
                ),
                patch.object(
                    env_audio,
                    "validate_background_sources",
                    side_effect=AssertionError(
                        "evaluate-only must not require ESC-50 sources"
                    ),
                ),
                patch.object(
                    env_audio,
                    "evaluate",
                    return_value=("report.json", {"summary": summary}),
                ),
            ):
                sys.argv = [
                    "test_environment_audio.py",
                    "--evaluate-only",
                    "--out-dir", str(root / "environment"),
                    "--report", str(root / "report.json"),
                ]
                env_audio.main()
        finally:
            sys.argv = previous_argv

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        output_dir = root / "environment"
        output_dir.mkdir()
        (output_dir / "mix.wav").write_bytes(b"")
        (output_dir / "manifest.json").write_text(json.dumps({
            "schema": "cry-agent-synthetic-environment-tests-v1",
            "files": [{
                "file": "mix.wav",
                "kind": "cry_mix",
                "expected_cause": "hungry",
                "source_file": "unavailable.wav",
            }],
        }), encoding="utf-8")

        class StubClassifier:
            def classify_file(self, path):
                if not os.path.isfile(path):
                    raise FileNotFoundError(path)
                return {
                    "cause": "hungry",
                    "confidence": 0.9,
                    "cry_probability": 0.8,
                    "cry_gate": False,
                    "non_cry_gate": False,
                }

        class StubPipeline:
            def __init__(self, config):
                del config

            def reset_session(self):
                pass

            def run(self, **kwargs):
                del kwargs
                return type("Result", (), {
                    "cause": "hungry",
                    "confidence": 0.9,
                    "model": "stub",
                    "trusted": True,
                    "ood_decision": "ok",
                })()

        with (
            patch.object(env_audio, "CryAudioClassifier", StubClassifier),
            patch.object(env_audio, "CryAgentPipeline", StubPipeline),
            patch.object(env_audio, "load_config", lambda: {}),
            patch.object(
                env_audio, "CRY_ROOT", str(root / "missing-donate")
            ),
        ):
            report_path, report = env_audio.evaluate(
                str(output_dir), str(root / "report.json")
            )
        assert os.path.isfile(report_path)
        assert report["summary"]["source_baseline_available"] == 0
        assert report["summary"]["source_baseline_cause_correct"] == 0
        assert report["summary"]["cause_changed_by_mixture"] == 0
        assert report["rows"][0]["source_baseline"] is None

    print("challenge exclusions are versioned and match the training report")
    print("environment regression keeps its separate labeled manifest")
    print("missing, invalid, and empty challenge manifests fail closed")
    print("primary/gate training excludes challenge sources and backgrounds")
    print("custom model directories do not inherit global noise artifacts")
    print("noise cache hits are filtered against the challenge manifest")
    print("flat legacy layouts use a distinct config filename")
    print("automatic nested noise lookup works without explicit paths")
    print("partial and malformed noise contracts fail closed")
    print("noise config class order must match the label encoder")
    print("clean source subsets are accepted without raw challenge files")
    print("mic loaders exclude reserved environment backgrounds")
    print("evaluate-only skips raw-source validation")
    print("evaluate-only tolerates missing Donate source baselines")
    print("training output defaults follow CRY_AGENT_MODEL_DIR")
    print("training writes the complete runtime-loadable noise model contract")
    print("runtime rejects invalid schemas and incomplete artifact paths")
    print("Training contract tests passed.")


if __name__ == "__main__":
    main()
