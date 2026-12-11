"""Focused checks for the independent secondary non-cry classifier.

The test writes and reads WAV files only. It never opens a playback device.
"""
import json
import os
import tempfile

from audio_inference import CryAudioClassifier
from config import load_config
from pipeline import CryAgentPipeline
from test_environment_audio import (
    _mix_at_snr,
    _select_real_cry,
    _write,
    synthesize_environment,
)


MODEL = os.path.expanduser("~/.config/cry-agent/models/non_cry_gate.joblib")
METADATA = os.path.expanduser("~/.config/cry-agent/models/non_cry_gate.json")


def _environment_file(directory, kind, seed):
    path = os.path.join(directory, f"{kind}.wav")
    _write(path, synthesize_environment(kind, seed=seed))
    return path


def _high_confidence_mix(directory):
    path = os.path.join(directory, "sleepy_air_conditioner_15db.wav")
    cry, _ = _select_real_cry("sleepy")
    background = synthesize_environment("air_conditioner", seed=2402)
    _write(path, _mix_at_snr(cry, background, 15.0))
    return path


def _accepted_as_cry(result):
    return (
        not bool(result.get("cry_gate"))
        and not bool(result.get("non_cry_gate"))
    )


def main():
    assert os.path.exists(MODEL), f"missing secondary model: {MODEL}"
    assert os.path.exists(METADATA), f"missing secondary metadata: {METADATA}"
    with open(METADATA, encoding="utf-8") as handle:
        metadata = json.load(handle)

    classifier = CryAudioClassifier()
    assert classifier.non_cry_gate is not None, "secondary model did not load"
    assert classifier.non_cry_threshold == metadata["threshold"]
    assert (
        classifier.non_cry_primary_max
        == metadata["primary_max_cry_probability"]
    )

    pipeline = CryAgentPipeline(load_config())
    pipeline.audio_clf = classifier

    with tempfile.TemporaryDirectory() as tmp:
        household_cases = (
            ("ceiling_fan", 1703, "secondary"),
            ("tv_murmur", 1705, "secondary"),
            ("door_close", 1706, "primary"),
        )
        for kind, seed, expected_gate in household_cases:
            path = _environment_file(tmp, kind, seed)
            result = classifier.classify_file(path)
            assert result["cause"] == "unknown", (kind, result)
            assert not _accepted_as_cry(result), (kind, result)
            if expected_gate == "secondary":
                assert result["non_cry_gate"], (kind, result)
                assert (
                    result["non_cry_probability"]
                    >= classifier.non_cry_threshold
                ), (kind, result)
            else:
                assert result["cry_gate"], (kind, result)

            pipeline.reset_session()
            pipeline_result = pipeline.run(audio_path=path, judge=False)
            assert pipeline_result.cause == "unknown", (
                kind,
                pipeline_result,
            )
            assert not pipeline_result.trusted, (kind, pipeline_result)
            expected_model = (
                "non-cry-gate"
                if expected_gate == "secondary"
                else "cry-gate"
            )
            assert pipeline_result.model == expected_model, (
                kind,
                pipeline_result,
            )
            print(
                f"{kind:12s} rejected by {pipeline_result.model} "
                f"(cry={result['cry_probability']:.3f}, "
                f"non-cry={result.get('non_cry_probability')})"
            )

        mix_path = _high_confidence_mix(tmp)
        mix_result = classifier.classify_file(mix_path)
        assert _accepted_as_cry(mix_result), mix_result
        assert not mix_result["non_cry_gate"], mix_result
        assert mix_result["cause"] == "sleepy", mix_result
        assert (
            mix_result["cry_probability"]
            >= classifier.non_cry_primary_max
        ), mix_result

        pipeline.reset_session()
        mix_pipeline = pipeline.run(audio_path=mix_path, judge=False)
        assert mix_pipeline.cause == "sleepy", mix_pipeline
        assert mix_pipeline.trusted, mix_pipeline
        print(
            f"high-confidence cry admitted as {mix_result['cause']} "
            f"(cry={mix_result['cry_probability']:.3f}, "
            f"non-cry={mix_result['non_cry_probability']:.3f})"
        )

    print("all independent non-cry gate tests passed")


if __name__ == "__main__":
    main()
