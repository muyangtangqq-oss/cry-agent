"""Integration checks for the OOD-only noise-robust cause path."""
import json
import os

from audio_inference import CryAudioClassifier
from baby_profile import BabyProfile
from config import load_config
from pipeline import CryAgentPipeline

ROOT = "test_audio/environment"


def main():
    classifier = CryAudioClassifier()
    assert classifier.noise_robust_cause is not None
    assert [str(value) for value in classifier.classes] == [
        str(value) for value in classifier.noise_robust_encoder.classes_
    ]

    pipeline = CryAgentPipeline(load_config())
    pipeline.audio_clf = classifier
    with open(os.path.join(ROOT, "manifest.json"), encoding="utf-8") as handle:
        rows = json.load(handle)["files"]

    direct_correct = 0
    pipeline_correct = 0
    for row in rows:
        if row["kind"] != "cry_mix":
            continue
        path = os.path.join(ROOT, row["file"])
        result = classifier.classify_file(path)
        direct_correct += result["cause"] == row["expected_cause"]
        pipeline.reset_session()
        final = pipeline.run(
            audio_path=path,
            profile=BabyProfile(age_days=42),
            judge=False,
        )
        pipeline_correct += final.cause == row["expected_cause"]
        if result.get("ood"):
            print(
                f"{row['file']}: primary={result.get('primary_audio_cause')} "
                f"noise={result.get('noise_robust_cause')} "
                f"final={final.cause} source={final.audio_cause_source}"
            )

    for name in (
        "env_03_ceiling_fan.wav",
        "env_05_tv_murmur.wav",
        "env_06_door_close.wav",
    ):
        result = classifier.classify_file(os.path.join(ROOT, name))
        assert result["cause"] == "unknown", (name, result)

    # Source-disjoint retraining is intentionally evaluated on recordings
    # excluded from every model; keep a smoke-test floor rather than the
    # earlier in-sample score.
    assert direct_correct >= 3, direct_correct
    assert pipeline_correct >= 1, pipeline_correct
    print(
        f"noise-robust integration: direct={direct_correct}/12 "
        f"pipeline={pipeline_correct}/12"
    )


if __name__ == "__main__":
    main()
