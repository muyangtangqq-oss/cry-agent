"""Audio inference module — classify real cry audio.

Loads the trained SVM classifier and provides:
  - classify_file(path) -> {cause, confidence, probabilities}
  - classify_array(y, sr) -> same
  - get_cry_pattern_description(probabilities) -> text for the judge layer
"""
import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")
from collections import deque

import numpy as np
import librosa
import joblib

from train_combined_v2 import extract_features

MODEL_DIR = os.path.expanduser(
    os.environ.get("CRY_AGENT_MODEL_DIR", "~/.config/cry-agent/models")
)
SR = 16000
SEGMENT_DURATION = 2.0
NOISE_ROBUST_DIRNAME = "noise_robust_cause"
NOISE_ROBUST_MODEL_FILENAME = "noise_robust_cause.joblib"
NOISE_ROBUST_ENCODER_FILENAME = "noise_robust_label_encoder.joblib"
NOISE_ROBUST_CONFIG_FILENAME = "model_config.json"
NOISE_ROBUST_LEGACY_CONFIG_FILENAME = "noise_robust_cause_config.json"
NOISE_ROBUST_LEGACY_REPORT_FILENAME = "noise_robust_cause.json"
NOISE_ROBUST_CONFIG_SCHEMA = "cry-agent-noise-robust-cause-config-v1"


class CryAudioClassifier:
    def __init__(self, model_path=None, label_encoder_path=None,
                 segment_duration=None, sample_rate=None,
                 ood_path=None, ood_enabled=True, family_adapter=None):
        self.model_path = os.path.expanduser(
            model_path or os.path.join(MODEL_DIR, "cry_classifier.joblib")
        )
        self.label_encoder_path = os.path.expanduser(
            label_encoder_path or os.path.join(MODEL_DIR, "label_encoder.joblib")
        )
        self.sample_rate = int(sample_rate or SR)
        self.segment_duration = float(segment_duration or SEGMENT_DURATION)
        self.model_config_path = None
        self.ood_path = None
        self.cry_gate_path = None
        self.cry_gate_meta_path = None
        self.cry_gate_calibration_path = None
        self.family_adapter_path = None
        self.non_cry_gate_path = None
        self.non_cry_gate_meta_path = None
        self.noise_robust_cause_path = None
        self.noise_robust_label_path = None
        self.noise_robust_model_config_path = None

        for path, hint in (
            (self.model_path, "audio classifier model"),
            (self.label_encoder_path, "label encoder"),
        ):
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"{hint} not found: {path}. Train one first "
                    "(see train_combined_v2.py) or point "
                    "signals.audio.model_path at an existing model."
                )

        self.pipeline = joblib.load(self.model_path)
        self.label_encoder = joblib.load(self.label_encoder_path)
        self.classes = list(self.label_encoder.classes_)
        config_path = os.path.join(
            os.path.dirname(self.model_path), "model_config.json"
        )
        self.model_config_path = config_path
        self.model_config = {}
        if os.path.exists(config_path):
            with open(config_path) as f:
                self.model_config = json.load(f)
        self.feature_loudness = self.model_config.get(
            "feature_loudness", "peak"
        )
        self.file_cmvn = bool(self.model_config.get("file_cmvn", False))
        self.ood_on_raw = bool(
            self.model_config.get("ood_on_raw_features", False)
        )
        self.cmvn_min_segments = int(
            self.model_config.get("cmvn_min_segments", 2)
        )
        self.cmvn_window = int(self.model_config.get("cmvn_window", 8))
        self._cmvn_buffer = deque(maxlen=max(self.cmvn_window, 2))

        env_norm = os.environ.get("CRY_AGENT_SESSION_NORM")
        if env_norm is None:
            self.session_norm = bool(self.model_config.get("session_norm", False))
        else:
            self.session_norm = env_norm.strip().lower() not in ("", "0", "false", "no")
        self.session_window = int(self.model_config.get("session_window", 0))
        self.session_min_history = int(
            self.model_config.get("session_min_history", 5)
        )
        self._session_buffer = deque(
            maxlen=self.session_window if self.session_window > 0 else None
        )
        self._session_norm_warned = False

        self.ood = None
        ood_path = os.path.expanduser(
            ood_path or os.path.join(
                os.path.dirname(self.model_path), "ood_detector.joblib"
            )
        )
        self.ood_path = ood_path
        if ood_enabled and os.path.exists(ood_path):
            from ood import OODDetector
            self.ood = joblib.load(ood_path)

        self.family_adapter = None
        if family_adapter is not None:
            self.set_family_adapter(family_adapter)

        self.cry_gate = None
        self.cry_gate_threshold = 0.10
        self.cry_gate_device = None
        gate_enabled = os.environ.get(
            "CRY_AGENT_CRY_GATE", "1"
        ).strip().lower() not in ("0", "false", "no")
        if gate_enabled:
            gate_path = os.environ.get("CRY_AGENT_CRY_GATE_PATH")
            if not gate_path:
                gate_path = os.path.join(
                    os.path.dirname(self.model_path), "cry_gate.joblib"
                )
            if not os.path.exists(gate_path):
                gate_path = os.path.expanduser(
                    "~/.config/cry-agent/models/cry_gate.joblib"
                )
            self.cry_gate_path = gate_path
            if os.path.exists(gate_path):
                self.cry_gate = joblib.load(gate_path)
                meta_path = os.path.join(
                    os.path.dirname(gate_path), "cry_gate.json"
                )
                if os.path.exists(meta_path):
                    self.cry_gate_meta_path = meta_path
                    with open(meta_path) as f:
                        meta = json.load(f)
                    self.cry_gate_threshold = float(
                        meta.get("threshold")
                        or (meta.get("cv") or {}).get("threshold", 0.10)
                    )
                calib_path = os.environ.get(
                    "CRY_AGENT_CRY_GATE_CALIBRATION",
                    os.path.expanduser(
                        "~/.config/cry-agent/cry_gate_calibration.json"
                    ),
                )
                if os.path.exists(calib_path):
                    self.cry_gate_calibration_path = calib_path
                    with open(calib_path) as f:
                        calib = json.load(f)
                    device = os.environ.get("CRY_AGENT_CRY_GATE_DEVICE")
                    if not device:
                        try:
                            import sounddevice as sd

                            device = sd.query_devices(kind="input")["name"]
                        except Exception:
                            device = None
                    self.cry_gate_device = device
                    entry = (
                        (calib.get("devices") or {}).get(device)
                        or calib.get("default")
                    )
                    if entry and entry.get("threshold") is not None:
                        self.cry_gate_threshold = float(entry["threshold"])
        env_threshold = os.environ.get("CRY_AGENT_CRY_GATE_THRESHOLD")
        if env_threshold:
            self.cry_gate_threshold = float(env_threshold)

        self.non_cry_gate = None
        self.non_cry_threshold = 0.575
        self.non_cry_primary_max = 0.60
        non_cry_enabled = os.environ.get(
            "CRY_AGENT_NON_CRY_GATE", "1"
        ).strip().lower() not in ("0", "false", "no")
        if non_cry_enabled:
            non_cry_path = os.environ.get(
                "CRY_AGENT_NON_CRY_GATE_PATH",
                os.path.join(
                    os.path.dirname(self.model_path), "non_cry_gate.joblib"
                ),
            )
            non_cry_path = os.path.expanduser(non_cry_path)
            if os.path.exists(non_cry_path):
                self.non_cry_gate_path = non_cry_path
                self.non_cry_gate = joblib.load(non_cry_path)
                non_cry_meta_path = os.path.join(
                    os.path.dirname(non_cry_path), "non_cry_gate.json"
                )
                self.non_cry_gate_meta_path = non_cry_meta_path
                if os.path.exists(non_cry_meta_path):
                    with open(non_cry_meta_path) as handle:
                        metadata = json.load(handle)
                    self.non_cry_threshold = float(
                        metadata.get("threshold", self.non_cry_threshold)
                    )
                    self.non_cry_primary_max = float(
                        metadata.get(
                            "primary_max_cry_probability",
                            self.non_cry_primary_max,
                        )
                    )
        env_non_cry_threshold = os.environ.get(
            "CRY_AGENT_NON_CRY_THRESHOLD"
        )
        if env_non_cry_threshold:
            self.non_cry_threshold = float(env_non_cry_threshold)
        env_non_cry_primary_max = os.environ.get(
            "CRY_AGENT_NON_CRY_PRIMARY_MAX"
        )
        if env_non_cry_primary_max:
            self.non_cry_primary_max = float(env_non_cry_primary_max)

        self.noise_robust_cause = None
        self.noise_robust_encoder = None
        self.noise_robust_config = None
        noise_robust_enabled = os.environ.get(
            "CRY_AGENT_NOISE_ROBUST_CAUSE", "1"
        ).strip().lower() not in ("0", "false", "no")
        if noise_robust_enabled:
            artifact_paths = self._noise_robust_artifact_paths()
            if artifact_paths is not None:
                (
                    noise_model_path,
                    noise_label_path,
                    noise_config_path,
                    legacy_layout,
                ) = artifact_paths
                with open(noise_config_path, encoding="utf-8") as handle:
                    noise_config = json.load(handle)
                self._validate_noise_robust_config(
                    noise_config,
                    noise_config_path,
                    legacy_layout=legacy_layout,
                )
                self.noise_robust_cause = joblib.load(noise_model_path)
                self.noise_robust_encoder = joblib.load(noise_label_path)
                noise_classes = [
                    str(value)
                    for value in self.noise_robust_encoder.classes_
                ]
                if noise_classes != [str(value) for value in self.classes]:
                    raise ValueError(
                        "noise-robust cause classes do not match primary "
                        f"classes: {noise_classes} vs {self.classes}"
                    )
                if noise_classes != [
                    str(value) for value in noise_config["classes"]
                ]:
                    raise ValueError(
                        "noise-robust label encoder does not match its "
                        f"model config: {noise_classes} vs "
                        f"{noise_config['classes']}"
                    )
                self.noise_robust_cause_path = noise_model_path
                self.noise_robust_label_path = noise_label_path
                self.noise_robust_model_config_path = noise_config_path
                self.noise_robust_config = noise_config

    def _noise_robust_artifact_paths(self):
        """Resolve the complete three-file noise model contract or none."""
        explicit = {
            "model": os.environ.get("CRY_AGENT_NOISE_ROBUST_CAUSE_PATH"),
            "label_encoder": os.environ.get(
                "CRY_AGENT_NOISE_ROBUST_LABEL_PATH"
            ),
            "config": os.environ.get("CRY_AGENT_NOISE_ROBUST_CONFIG_PATH"),
        }
        if any(explicit.values()):
            missing = [name for name, value in explicit.items() if not value]
            if missing:
                raise ValueError(
                    "noise-robust path overrides must set model, label encoder, "
                    f"and config together; missing: {missing}"
                )
            paths = tuple(
                os.path.abspath(os.path.expanduser(explicit[name]))
                for name in ("model", "label_encoder", "config")
            )
            missing_files = [path for path in paths if not os.path.isfile(path)]
            if missing_files:
                raise FileNotFoundError(
                    f"noise-robust artifact not found: {missing_files}"
                )
            return (*paths, False)

        primary_dir = os.path.dirname(self.model_path)
        candidates = [
            (
                os.path.join(primary_dir, NOISE_ROBUST_DIRNAME),
                NOISE_ROBUST_MODEL_FILENAME,
                NOISE_ROBUST_ENCODER_FILENAME,
                NOISE_ROBUST_CONFIG_FILENAME,
                False,
            ),
            (
                primary_dir,
                NOISE_ROBUST_MODEL_FILENAME,
                NOISE_ROBUST_ENCODER_FILENAME,
                NOISE_ROBUST_LEGACY_CONFIG_FILENAME,
                False,
            ),
            (
                primary_dir,
                NOISE_ROBUST_MODEL_FILENAME,
                NOISE_ROBUST_ENCODER_FILENAME,
                NOISE_ROBUST_LEGACY_REPORT_FILENAME,
                True,
            ),
        ]
        seen = set()
        saw_artifact = False
        for (
            directory,
            model_name,
            encoder_name,
            config_name,
            legacy_layout,
        ) in candidates:
            paths = (
                os.path.abspath(os.path.join(directory, model_name)),
                os.path.abspath(os.path.join(directory, encoder_name)),
                os.path.abspath(os.path.join(directory, config_name)),
            )
            if paths in seen:
                continue
            seen.add(paths)
            present = [os.path.isfile(path) for path in paths]
            if not any(present):
                continue
            saw_artifact = True
            if not all(present):
                model_ok, encoder_ok, config_ok = present
                if model_ok == encoder_ok and not (
                    config_ok and not model_ok
                ):
                    # The model and encoder exist but this candidate's
                    # config filename does not; try the next spelling.
                    continue
                missing = [
                    path for path, exists in zip(paths, present) if not exists
                ]
                raise FileNotFoundError(
                    "incomplete noise-robust artifact contract; missing "
                    f"{missing}"
                )
            if config_name == NOISE_ROBUST_LEGACY_REPORT_FILENAME:
                with open(paths[2], encoding="utf-8") as handle:
                    legacy_config = json.load(handle)
                if (
                    not isinstance(legacy_config, dict)
                    or legacy_config.get("noise_robust_cause") is not True
                ):
                    raise ValueError(
                        f"{paths[2]} is not a noise-robust config; flat "
                        "layouts must use "
                        f"{NOISE_ROBUST_LEGACY_CONFIG_FILENAME}"
                    )
            return (*paths, legacy_layout)
        if saw_artifact:
            raise FileNotFoundError(
                "incomplete noise-robust artifact contract; expected config "
                f"{NOISE_ROBUST_CONFIG_FILENAME} in "
                f"{os.path.join(primary_dir, NOISE_ROBUST_DIRNAME)} or "
                f"{NOISE_ROBUST_LEGACY_CONFIG_FILENAME} / "
                f"{NOISE_ROBUST_LEGACY_REPORT_FILENAME} in {primary_dir}"
            )
        return None

    def _validate_noise_robust_config(
        self, config, path, *, legacy_layout=False
    ):
        if not isinstance(config, dict):
            raise ValueError(f"{path}: noise-robust config must be an object")
        if (
            not legacy_layout
            and config.get("schema") != NOISE_ROBUST_CONFIG_SCHEMA
        ):
            raise ValueError(
                f"{path}: unexpected noise-robust config schema "
                f"{config.get('schema')!r}"
            )
        if config.get("noise_robust_cause") is not True:
            raise ValueError(f"{path}: noise-robust model is not enabled")
        required = {
            "n_features",
            "classes",
            "feature_loudness",
            "file_cmvn",
            "session_norm",
        }
        missing = sorted(required - set(config))
        if missing:
            raise ValueError(
                f"{path}: missing noise-robust config fields {missing}"
            )
        if type(config["n_features"]) is not int or config["n_features"] != 95:
            raise ValueError(
                f"{path}: unsupported feature count {config['n_features']}"
            )
        if (
            not isinstance(config["classes"], list)
            or not config["classes"]
            or not all(isinstance(value, str) for value in config["classes"])
        ):
            raise ValueError(f"{path}: invalid noise-robust class order")
        if (
            not isinstance(config["feature_loudness"], str)
            or config["feature_loudness"] != self.feature_loudness
        ):
            raise ValueError(
                f"{path}: feature loudness {config['feature_loudness']!r} "
                f"does not match runtime {self.feature_loudness!r}"
            )
        if (
            type(config["file_cmvn"]) is not bool
            or type(config["session_norm"]) is not bool
        ):
            raise ValueError(
                f"{path}: CMVN/session-normalization flags must be booleans"
            )
        if config["file_cmvn"] or config["session_norm"]:
            raise ValueError(
                f"{path}: noise model normalization is unsupported by the "
                "current runtime contract"
            )

    def set_family_adapter(self, adapter, source_path=None):
        """Attach a per-family calibrator, rebinding it to this pipeline."""
        if hasattr(adapter, "bind"):
            adapter.bind(self.pipeline, self.pipeline.named_steps["scaler"])
        if [str(c) for c in adapter.classes] != [str(c) for c in self.classes]:
            raise ValueError(
                "family adapter classes do not match the audio model: "
                f"{list(adapter.classes)} vs {list(self.classes)}"
            )
        self.family_adapter = adapter
        self.family_adapter_path = (
            os.path.expanduser(str(source_path)) if source_path else None
        )
        return adapter

    def load_family_adapter(self, path):
        resolved = os.path.expanduser(path)
        return self.set_family_adapter(
            joblib.load(resolved),
            source_path=resolved,
        )

    def scoring_identity(self):
        """Describe files and effective settings that shape predictions."""
        return {
            "artifacts": {
                "classifier": self.model_path,
                "label_encoder": self.label_encoder_path,
                "model_config": self.model_config_path,
                "ood_detector": self.ood_path,
                "cry_gate": self.cry_gate_path,
                "cry_gate_meta": self.cry_gate_meta_path,
                "cry_gate_calibration": (
                    self.cry_gate_calibration_path
                ),
                "family_adapter": self.family_adapter_path,
                "non_cry_gate": self.non_cry_gate_path,
                "non_cry_gate_meta": self.non_cry_gate_meta_path,
                "noise_robust_cause": self.noise_robust_cause_path,
                "noise_robust_label_encoder": self.noise_robust_label_path,
                "noise_robust_model_config": (
                    self.noise_robust_model_config_path
                ),
            },
            "settings": {
                "classes": list(self.classes),
                "sample_rate": self.sample_rate,
                "segment_duration": self.segment_duration,
                "feature_loudness": self.feature_loudness,
                "file_cmvn": self.file_cmvn,
                "ood_on_raw_features": self.ood_on_raw,
                "cmvn_min_segments": self.cmvn_min_segments,
                "cmvn_window": self.cmvn_window,
                "session_norm": self.session_norm,
                "session_window": self.session_window,
                "session_min_history": self.session_min_history,
                "cry_gate_enabled": self.cry_gate is not None,
                "cry_gate_threshold": self.cry_gate_threshold,
                "cry_gate_device": self.cry_gate_device,
                "ood_detector_enabled": self.ood is not None,
                "non_cry_gate_enabled": self.non_cry_gate is not None,
                "non_cry_threshold": self.non_cry_threshold,
                "non_cry_primary_max": self.non_cry_primary_max,
                "noise_robust_cause_enabled": (
                    self.noise_robust_cause is not None
                ),
                "noise_robust_feature_loudness": (
                    self.noise_robust_config or {}
                ).get("feature_loudness"),
                "noise_robust_file_cmvn": (
                    self.noise_robust_config or {}
                ).get("file_cmvn"),
                "noise_robust_session_norm": (
                    self.noise_robust_config or {}
                ).get("session_norm"),
                "noise_robust_n_features": (
                    self.noise_robust_config or {}
                ).get("n_features"),
                "ood_threshold": (
                    float(self.ood.threshold)
                    if self.ood is not None else None
                ),
                "family_adapter_present": self.family_adapter is not None,
            },
        }

    def _extract_features(self, y, sr=None):
        return extract_features(
            y, sr or self.sample_rate, loudness=self.feature_loudness
        )

    @staticmethod
    def _model_probabilities(model, features):
        """Return comparable class scores for calibrated or ranking models."""
        try:
            return np.asarray(model.predict_proba(features))
        except (AttributeError, ValueError):
            scores = np.asarray(model.decision_function(features))
            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])
            scores = scores - scores.max(axis=1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            return probabilities

    def reset_session(self):
        self._cmvn_buffer.clear()
        self._session_buffer.clear()

    def _normalize_features(self, features):
        """Apply session centering, file CMVN, or a rolling buffer."""
        if self.session_norm and len(features) > 0:
            arr = np.asarray(features, dtype=np.float32)
            out = arr.copy()
            used = 0
            for i, feat in enumerate(arr):
                if len(self._session_buffer) >= self.session_min_history:
                    mean = np.mean(
                        np.stack(self._session_buffer), axis=0
                    )
                    out[i] = feat - mean
                    used += 1
                self._session_buffer.append(
                    np.asarray(feat, dtype=np.float32)
                )
            if not self._session_norm_warned and not self.model_config.get(
                "trained_with_session_norm", False
            ):
                print(
                    "WARN: session_norm is enabled but the loaded model was "
                    "not trained with it; predictions may be miscalibrated.",
                    file=sys.stderr,
                )
                self._session_norm_warned = True
            return out, used > 0

        if not self.file_cmvn or len(features) == 0:
            return np.asarray(features), False
        arr = np.asarray(features, dtype=np.float32)
        if len(arr) >= self.cmvn_min_segments:
            return arr - arr.mean(axis=0, keepdims=True), True

        for feat in arr:
            self._cmvn_buffer.append(feat)
        if len(self._cmvn_buffer) >= self.cmvn_min_segments:
            mean = np.mean(np.stack(self._cmvn_buffer), axis=0)
            return arr - mean, True
        return arr, False

    def _segments(self, y, sr=None):
        seg_len = int((sr or self.sample_rate) * self.segment_duration)
        if len(y) < seg_len:
            y = np.pad(y, (0, seg_len - len(y)))
            return [y]
        segs = []
        hop = seg_len // 2
        for start in range(0, len(y) - seg_len + 1, hop):
            segs.append(y[start:start + seg_len])
        return segs

    def classify_array(self, y, sr):
        """Classify audio array. Returns aggregated result over segments."""
        segments = self._segments(y, sr)
        features_all = []
        for seg in segments:
            feat = self._extract_features(seg, sr)
            if feat is not None:
                features_all.append(feat)

        if not features_all:
            return {"cause": "unknown", "confidence": 0.0, "probabilities": {}}

        raw_features = list(features_all)
        if (
            self.noise_robust_config is not None
            and len(raw_features[0]) != int(
                self.noise_robust_config["n_features"]
            )
        ):
            raise ValueError(
                "runtime feature shape does not match noise-robust model: "
                f"{len(raw_features[0])} vs "
                f"{self.noise_robust_config['n_features']}"
            )
        cry_probability = None
        non_cry_probability = None
        if self.cry_gate is not None and raw_features:
            gate_probs = self.cry_gate.predict_proba(
                np.asarray(raw_features)
            )[:, 1]
            cry_probability = float(np.mean(gate_probs))
            if cry_probability < self.cry_gate_threshold:
                return {
                    "cause": "unknown",
                    "confidence": 0.0,
                    "probabilities": {},
                    "n_segments": len(raw_features),
                    "cmvn": False,
                    "cmvn_warmup": bool(self.file_cmvn),
                    "session_norm": self.session_norm,
                    "session_norm_warmup": bool(self.session_norm),
                    "cry_probability": round(cry_probability, 3),
                    "cry_gate_threshold": self.cry_gate_threshold,
                    "cry_gate": True,
                    "non_cry_gate": False,
                }

        if self.non_cry_gate is not None and raw_features:
            probabilities = self.non_cry_gate.predict_proba(
                np.asarray(raw_features)
            )
            class_index = list(self.non_cry_gate.classes_).index(0)
            non_cry_probability = float(
                np.mean(probabilities[:, class_index])
            )
            if (
                non_cry_probability >= self.non_cry_threshold
                and cry_probability is not None
                and cry_probability < self.non_cry_primary_max
            ):
                return {
                    "cause": "unknown",
                    "confidence": 0.0,
                    "probabilities": {},
                    "n_segments": len(raw_features),
                    "cmvn": False,
                    "cmvn_warmup": bool(self.file_cmvn),
                    "session_norm": self.session_norm,
                    "session_norm_warmup": bool(self.session_norm),
                    "cry_probability": round(cry_probability, 3),
                    "cry_gate_threshold": self.cry_gate_threshold,
                    "cry_gate": False,
                    "non_cry_gate": True,
                    "non_cry_probability": round(non_cry_probability, 3),
                    "non_cry_threshold": round(self.non_cry_threshold, 3),
                    "non_cry_primary_max": round(
                        self.non_cry_primary_max, 3
                    ),
                }

        normalized, used_cmvn = self._normalize_features(features_all)
        features_all = list(normalized)

        if self.family_adapter is not None:
            probs_all = [
                self.family_adapter.predict_proba(np.array([feat]))[0]
                for feat in features_all
            ]
        else:
            probs_all = [
                self.pipeline.predict_proba(np.array([feat]))[0]
                for feat in features_all
            ]

        # Average probabilities across segments
        avg_probs = np.mean(probs_all, axis=0)
        best_idx = np.argmax(avg_probs)

        cause = self.classes[best_idx]
        confidence = float(avg_probs[best_idx])
        probabilities = {
            self.classes[i]: round(float(p), 3)
            for i, p in enumerate(avg_probs)
        }

        result = {
            "cause": cause,
            "confidence": round(confidence, 3),
            "probabilities": probabilities,
            "n_segments": len(probs_all),
            "cmvn": bool(used_cmvn and not self.session_norm),
            "cmvn_warmup": bool(
                self.file_cmvn and not self.session_norm and not used_cmvn
            ),
            "session_norm": self.session_norm,
            "session_norm_warmup": bool(
                self.session_norm and not used_cmvn
            ),
            "cry_probability": (
                round(cry_probability, 3)
                if cry_probability is not None else None
            ),
            "cry_gate": False,
            "cry_gate_threshold": self.cry_gate_threshold,
            "non_cry_gate": False,
            "non_cry_probability": (
                round(non_cry_probability, 3)
                if non_cry_probability is not None else None
            ),
            "non_cry_threshold": round(self.non_cry_threshold, 3),
            "non_cry_primary_max": round(self.non_cry_primary_max, 3),
            "audio_cause_source": "primary",
        }
        if self.ood is not None and features_all:
            ood_feats = raw_features if self.ood_on_raw else features_all
            ood_scores = [self.ood.score_one(f) for f in ood_feats]
            worst = float(max(ood_scores))
            result["ood_score"] = round(worst, 3)
            result["ood_threshold"] = round(float(self.ood.threshold), 3)
            result["ood"] = bool(worst > self.ood.threshold)

        if self.noise_robust_cause is not None:
            noise_probabilities = np.asarray([
                self._model_probabilities(
                    self.noise_robust_cause,
                    np.asarray([feature])
                )[0]
                for feature in raw_features
            ]).mean(axis=0)
            noise_index = int(np.argmax(noise_probabilities))
            noise_cause = str(
                self.noise_robust_encoder.classes_[noise_index]
            )
            noise_confidence = float(noise_probabilities[noise_index])
            noise_scores = {
                str(label): round(float(probability), 3)
                for label, probability in zip(
                    self.noise_robust_encoder.classes_,
                    noise_probabilities,
                )
            }
            result["noise_robust_cause"] = noise_cause
            result["noise_robust_confidence"] = round(
                noise_confidence, 3
            )
            result["noise_robust_probabilities"] = noise_scores
            preserve_pain = bool(
                result["cause"] == "pain"
                and result["confidence"] >= 0.50
                and noise_cause != "pain"
            )
            if result.get("ood") and not preserve_pain:
                result["primary_audio_cause"] = result["cause"]
                result["primary_audio_confidence"] = result["confidence"]
                result["cause"] = noise_cause
                result["confidence"] = round(noise_confidence, 3)
                result["probabilities"] = noise_scores
                result["audio_cause_source"] = "noise-robust-ood"
            elif preserve_pain:
                result["audio_cause_source"] = "primary-pain-safety"
        return result

    def classify_file(self, path):
        """Classify a .wav file."""
        self.reset_session()
        y, sr = librosa.load(path, sr=None)
        result = self.classify_array(y, sr)
        result["file"] = os.path.basename(path)
        return result

    def features_from_file(self, path):
        """Per-segment feature vectors, used by family calibration."""
        y, sr = librosa.load(path, sr=None)
        feats = []
        for seg in self._segments(y, sr):
            feat = self._extract_features(seg, sr)
            if feat is not None:
                feats.append(feat)
        if self.session_norm and feats:
            feats, _ = self._normalize_features(feats)
        if self.file_cmvn and len(feats) >= self.cmvn_min_segments:
            feats = list(
                np.asarray(feats) - np.asarray(feats).mean(
                    axis=0, keepdims=True
                )
            )
        return feats

    def get_cry_pattern(self, probabilities):
        """Convert probabilities to a text description for the judge."""
        sorted_p = sorted(probabilities.items(), key=lambda x: -x[1])
        top = sorted_p[:3]
        desc = ", ".join(f"{c}({p:.0%})" for c, p in top)
        return desc


if __name__ == "__main__":
    import glob

    DATA_DIR = os.path.expanduser(
        "~/.cache/huggingface/hub/"
        "datasets--Nooon--Donate_a_cry/snapshots/"
        "491487c4258287aa2be7cc179b7928768be7008d"
    )

    clf = CryAudioClassifier()
    print(f"Loaded model. Classes: {clf.classes}")
    print()

    # Test on one file per class
    test_files = []
    for class_dir in os.listdir(DATA_DIR):
        full = os.path.join(DATA_DIR, class_dir)
        if os.path.isdir(full):
            wavs = sorted(glob.glob(os.path.join(full, "*.wav")))
            if wavs:
                test_files.append((class_dir, wavs[0]))

    print(f"{'File':<50s} {'Predicted':>12s} {'Conf':>6s}  Top-3")
    print("-" * 100)

    correct = 0
    total = 0
    for true_label, wav_file in test_files:
        result = clf.classify_file(wav_file)
        mapped = {"belly_pain": "pain", "burping": "burp",
                  "discomfort": "discomfort", "hungry": "hungry",
                  "tired": "sleepy"}.get(true_label, true_label)
        is_correct = result["cause"] == mapped
        correct += is_correct
        total += 1

        top3 = clf.get_cry_pattern(result["probabilities"])
        mark = "✓" if is_correct else "✗"
        print(f" {mark} {result['file'][:48]:<48s} {result['cause']:>12s} "
              f"{result['confidence']:>5.0%}  {top3}")

    print(f"\nAccuracy on sample: {correct}/{total} ({correct/total*100:.0f}%)")
