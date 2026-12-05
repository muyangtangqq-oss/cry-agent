"""Live camera + microphone demo for Jetson/Pi deployment.

Combines:
  - Real-time camera input → MediaPipe BlazePose posture detection
  - Real-time microphone input → audio cry classification
  - Environment sensors → temperature + noise
  - Multimodal fusion → layered judge → final output

Runs continuously, processing one cycle every N seconds.

Usage on Jetson:
  python3 live_camera.py [--camera 0] [--mic-device 2] [--interval 1]

Audio-only with stable voting:
  python3 live_camera.py --audio-only --mic-device 2 --hop 1

Usage without camera (replay mode):
  python3 live_camera.py --replay-audio <wav> [--postures rooting]
"""
import sys
import os
import time
import argparse
import json
import subprocess
import threading
import warnings
from collections import deque
warnings.filterwarnings("ignore")

import numpy as np

from config import load_config
from pipeline import CryAgentPipeline
from baby_profile import BabyProfile
from alert_state import CryAlertState, append_alert_log
from vision_mediapipe import create_vision_detector, CameraStream, HAS_MEDIAPIPE


def summarize_votes(votes):
    """Return (cause, weighted share, count, total) or None."""
    if not votes:
        return None
    scores = {}
    counts = {}
    for cause, confidence in votes:
        scores[cause] = scores.get(cause, 0.0) + confidence
        counts[cause] = counts.get(cause, 0) + 1
    best = max(scores, key=scores.get)
    share = scores[best] / max(sum(scores.values()), 1e-9)
    return best, share, counts[best], len(votes)


def notify_alert(event):
    """Send a silent desktop notification without blocking the audio loop."""
    message = (
        f"{event.cause} {event.confidence:.0%} · "
        f"cry_p {event.cry_probability:.2f}"
    )
    try:
        if sys.platform == "darwin":
            script = (
                f"display notification {json.dumps(message, ensure_ascii=False)} "
                'with title "Cry-Agent" subtitle "检测到哭声"'
            )
            subprocess.run(
                ["osascript", "-e", script],
                check=False, timeout=5,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        elif sys.platform.startswith("linux"):
            subprocess.run(
                ["notify-send", "--urgency=normal",
                 "Cry-Agent · 检测到哭声", message],
                check=False, timeout=5,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
    except Exception:
        pass


class MicrophoneStream:
    """Real-time microphone input using sounddevice.

    Falls back to file replay if no microphone available.
    """
    def __init__(self, device=None, sample_rate=16000, segment_duration=2.0,
                 hop_duration=None):
        self.device = device
        self.sample_rate = sample_rate
        self.segment_duration = segment_duration
        self.segment_samples = int(sample_rate * segment_duration)
        hop = hop_duration if hop_duration is not None else segment_duration
        self.hop_samples = max(
            1, min(int(sample_rate * hop), self.segment_samples)
        )
        self.buffer = []
        self.is_recording = False
        self._stream = None

        try:
            import sounddevice as sd
            self.has_mic = True
            self.sd = sd
        except ImportError:
            self.has_mic = False
            print("[mic] sounddevice not installed — use --replay-audio")

    def start(self):
        if not self.has_mic:
            return
        self.is_recording = True
        self.buffer = []
        self._stream = self.sd.InputStream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32',
            callback=self._callback,
        )
        self._stream.start()

    def _callback(self, indata, frames, time_info, status):
        if self.is_recording:
            self.buffer.extend(indata[:, 0].tolist())

    def get_segment(self):
        """Get one segment of audio. Returns numpy array."""
        if not self.has_mic:
            return None

        # Wait until we have enough samples
        while len(self.buffer) < self.segment_samples and self.is_recording:
            time.sleep(0.1)

        if len(self.buffer) >= self.segment_samples:
            segment = np.array(self.buffer[:self.segment_samples])
            self.buffer = self.buffer[self.hop_samples:]
            return segment
        return None

    def stop(self):
        self.is_recording = False
        if self._stream:
            self._stream.stop()
            self._stream.close()


class ReplayAudioStream:
    """Simulate microphone from a .wav file for testing without hardware."""

    def __init__(self, wav_path, segment_duration=2.0, hop_duration=None):
        import librosa
        self.y, self.sr = librosa.load(wav_path, sr=16000)
        self.seg_len = int(16000 * segment_duration)
        hop = hop_duration if hop_duration is not None else segment_duration
        self.hop_len = max(1, min(int(16000 * hop), self.seg_len))
        self.pos = 0

    def get_segment(self):
        if self.pos >= len(self.y):
            return None
        end = min(self.pos + self.seg_len, len(self.y))
        seg = self.y[self.pos:end]
        if len(seg) < self.seg_len:
            seg = np.pad(seg, (0, self.seg_len - len(seg)))
        self.pos += self.hop_len
        return seg


def run_live(camera_index=0, mic_device=None, replay_audio=None,
             postures=None, room_temp=None, noise_db=None,
             interval=1.0, feed_gap=2.0, sleep_gap=3.0, age_days=42,
             audio_only=False, hop_seconds=1.0, vote_window=10, vote_min=5,
             alert=False, trigger_gate=0.5, confirm_windows=2,
             cooldown=30.0, rearm_quiet_windows=5,
             alert_log="~/.cache/cry-agent/alerts.jsonl", quiet=False):
    """Run the live multimodal demo."""
    cfg = load_config()
    pipeline = CryAgentPipeline(cfg)
    profile = BabyProfile(age_days=age_days)
    profile.last_feed_time = time.time() - feed_gap * 3600
    profile.last_sleep_end = time.time() - sleep_gap * 3600

    # Init vision
    vision = None if audio_only else create_vision_detector()
    camera = None
    if HAS_MEDIAPIPE and replay_audio is None and not audio_only:
        try:
            camera = CameraStream(camera_index=camera_index)
            print(f"[camera] Opened camera {camera_index}")
        except Exception as e:
            print(f"[camera] Cannot open camera: {e}")

    # Init audio
    if replay_audio:
        audio_stream = ReplayAudioStream(
            replay_audio, hop_duration=hop_seconds
        )
        print(f"[audio] Replay mode: {os.path.basename(replay_audio)}")
    else:
        audio_stream = MicrophoneStream(
            device=mic_device, hop_duration=hop_seconds
        )
        if audio_stream.has_mic:
            try:
                audio_stream.start()
                print(f"[audio] Microphone started (device={mic_device})")
            except Exception as e:
                audio_stream.has_mic = False
                print(f"[audio] Microphone unavailable ({e}) — audio will be skipped")
        else:
            print("[audio] No microphone — audio will be skipped")

    print()
    print("=" * 70)
    print("LIVE MULTIMODAL DEMO")
    print("=" * 70)
    if audio_only:
        print("Vision: disabled (audio-only)")
    else:
        print(f"Vision: {'MediaPipe BlazePose' if HAS_MEDIAPIPE else 'annotation fallback'}")
    audio_mode = 'microphone' if hasattr(audio_stream, 'has_mic') and audio_stream.has_mic else ('replay' if replay_audio else 'none')
    print(f"Audio:  {audio_mode}")
    print(f"Context: feed={feed_gap}h ago, sleep={sleep_gap}h ago, age={age_days}d")
    if room_temp:
        print(f"Env:   temp={room_temp}°C, noise={noise_db}dB")
    print(f"Window: 2.0s, hop: {hop_seconds}s, output: {interval}s")
    print(f"Vote: last {vote_window} windows, min {vote_min}")
    alert_log = os.path.expanduser(alert_log)
    alert_state = None
    if alert:
        alert_state = CryAlertState(
            trigger_gate=trigger_gate,
            confirm_windows=confirm_windows,
            cooldown=cooldown,
            rearm_quiet_windows=rearm_quiet_windows,
        )
        print(f"Alert: P(cry)>={trigger_gate}, "
              f"{confirm_windows} windows, cooldown {cooldown}s, "
              f"rearm after {rearm_quiet_windows} quiet windows")
        print(f"Alert log: {alert_log}")
    if audio_mode != "none":
        pipeline._audio()
        warm = (
            0.001 * np.random.default_rng(0).standard_normal(32000)
        ).astype(np.float32)
        pipeline.audio_clf.classify_array(warm, 16000)
        print("Audio classifier warmed up")
    print()
    print("Press Ctrl+C to stop")
    print()

    cycle = 0
    votes = deque(maxlen=vote_window)
    inactive_streak = 0
    try:
        while True:
            cycle += 1
            t0 = time.time()

            # Get vision data
            detected_postures = postures or []
            face_state = None

            if camera is not None:
                ret, frame = camera.read()
                if ret:
                    vision_result = vision.detect_from_frame_full(frame)
                    detected_postures = vision_result["postures"]
                    face_state = vision_result["face_state"]

            # Get audio segment
            audio_seg = audio_stream.get_segment()

            if audio_seg is None and replay_audio is not None:
                print(f"[{cycle:3d}] Audio replay finished.")
                break
            audio_array = audio_seg

            # Run pipeline
            result = pipeline.run(
                audio_array=audio_array,
                sr=16000,
                postures=detected_postures,
                face_state=face_state,
                room_temp=room_temp,
                ambient_noise_db=noise_db,
                profile=profile,
                judge=not audio_only,
            )

            timestamp = time.strftime("%H:%M:%S")
            posture_str = ",".join(detected_postures) if detected_postures else "—"
            face_str = f" face={face_state}" if face_state and face_state != "normal" else ""

            usable = (
                result.audio_cause != "unknown"
                and not result.audio_silent
                and not result.audio_noise_like
                and not result.audio_non_cry
                and result.ood_decision not in
                ("blocked", "noise_like", "non_cry", "silent")
            )
            if usable:
                inactive_streak = 0
                votes.append((
                    result.audio_cause,
                    max(float(result.audio_confidence), 0.01),
                ))
            elif (result.audio_silent or result.audio_noise_like
                  or result.audio_non_cry):
                inactive_streak += 1
                if inactive_streak >= 3:
                    votes.clear()
            else:
                inactive_streak = 0

            summary = (
                summarize_votes(votes)
                if len(votes) >= vote_min else None
            )
            if not quiet:
                print(f"[{timestamp}] Cycle {cycle:3d}")
                print(f"  Audio:   {result.audio_cause:>12s} "
                      f"({result.audio_confidence:.0%})")
                print(f"  Vision:  {posture_str}{face_str}")
                print(f"  Fused:   {result.fused_cause:>12s} "
                      f"({result.fused_confidence:.0%})")
                details = []
                if result.cry_probability is not None:
                    details.append(f"cry_p={result.cry_probability:.3f}")
                if result.audio_ood or result.session_ood:
                    threshold = getattr(
                        getattr(pipeline.audio_clf, "ood", None),
                        "threshold", 0.0,
                    )
                    if ((result.cry_probability or 0.0)
                            >= pipeline.ood_cry_gate_high):
                        details.append(
                            f"ood={result.audio_ood_score:.1f} "
                            f"thr={threshold:.1f} (gate-bypass)"
                        )
                    else:
                        details.append(
                            f"ood={result.audio_ood_score:.1f} "
                            f"thr={threshold:.1f} "
                            f"hard={threshold * pipeline.ood_hard_factor:.1f}"
                        )
                details.append(
                    f"rms={result.audio_rms:.4f} "
                    f"flat={result.audio_flatness:.3f}"
                )
                print(f"  Detail:  {' '.join(details)}")
                override = " [OVR]" if result.critical_override else ""
                escalate = " [ESC]" if result.escalated else ""
                ood = " [OOD]" if (result.audio_ood or result.session_ood) else ""
                if result.low_trust:
                    ood += " [LOW]"
                if result.audio_silent:
                    ood += " [SILENT]"
                if result.audio_non_cry:
                    ood += " [NOCRY]"
                print(f"  WINDOW:  {result.cause:>12s} "
                      f"({result.confidence:.0%}) "
                      f"via {result.model}{override}{escalate}{ood}")
                if summary:
                    best, share, count, total = summary
                    print(f"  STABLE:  {best:>12s} "
                          f"({share:.0%} weighted vote, "
                          f"{count}/{total} windows)")
                else:
                    print(f"  STABLE:  collecting "
                          f"({len(votes)}/{vote_min})")
                print(f"  Latency: {result.latency_ms:.0f}ms")
                print()
            elif cycle % 30 == 1:
                p = result.cry_probability
                p_text = f"{p:.2f}" if p is not None else "-"
                if summary:
                    best, share, _, _ = summary
                    print(f"[{timestamp}] listening · {best} "
                          f"{share:.0%} · cry_p={p_text}")
                else:
                    print(f"[{timestamp}] listening · cry_p={p_text}")

            if alert_state is not None:
                event, rearmed = alert_state.update(
                    result, now=time.time(),
                    stable=(summary[0], summary[1]) if summary else None,
                    window=cycle,
                )
                if event:
                    try:
                        log_path = append_alert_log(alert_log, event)
                    except Exception as exc:
                        log_path = f"log-failed: {exc}"
                    threading.Thread(
                        target=notify_alert, args=(event,), daemon=True
                    ).start()
                    print(f"[{timestamp}] ALERT  {event.cause} "
                          f"{event.confidence:.0%} "
                          f"cry_p={event.cry_probability:.2f} "
                          f"-> {log_path}")
                if rearmed:
                    print(f"[{timestamp}] ALERT  re-armed")

            # Wait for next cycle
            elapsed = time.time() - t0
            wait = max(0, interval - elapsed)
            time.sleep(wait)

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        if camera:
            camera.release()
        if hasattr(audio_stream, 'stop'):
            audio_stream.stop()
        if vision is not None and hasattr(vision, 'close'):
            vision.close()
        print("Stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live multimodal demo")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0)")
    parser.add_argument("--mic-device", type=int, default=None,
                        help="Microphone device index")
    parser.add_argument("--replay-audio", type=str, default=None,
                        help="Replay a .wav file instead of microphone")
    parser.add_argument("--postures", type=str, default="",
                        help="Simulated postures (no camera)")
    parser.add_argument("--temp", type=float, default=None)
    parser.add_argument("--noise", type=float, default=None)
    parser.add_argument("--interval", type=float, default=1.0,
                        help="Processing interval in seconds")
    parser.add_argument("--hop", type=float, default=1.0,
                        help="New audio per window in seconds")
    parser.add_argument("--vote-window", type=int, default=10,
                        help="Windows in the stable-cause vote")
    parser.add_argument("--vote-min", type=int, default=5,
                        help="Minimum windows before showing a stable cause")
    parser.add_argument("--feed-gap", type=float, default=2.0)
    parser.add_argument("--sleep-gap", type=float, default=3.0)
    parser.add_argument("--age", type=int, default=42)
    parser.add_argument("--audio-only", action="store_true",
                        help="Skip camera/vision (audio-only test)")
    parser.add_argument("--alert", action="store_true",
                        help="Trigger one notification/log per cry episode")
    parser.add_argument("--quiet", action="store_true",
                        help="Only print alerts and periodic status")
    parser.add_argument("--trigger-gate", type=float, default=0.5,
                        help="P(cry) threshold for an alert candidate")
    parser.add_argument("--confirm-windows", type=int, default=2,
                        help="Consecutive cry windows before alerting")
    parser.add_argument("--cooldown", type=float, default=30.0,
                        help="Minimum seconds between alerts")
    parser.add_argument("--rearm-quiet", type=int, default=5,
                        help="Quiet windows needed to re-arm after an alert")
    parser.add_argument("--alert-log", type=str,
                        default="~/.cache/cry-agent/alerts.jsonl")
    args = parser.parse_args()

    postures = [p.strip() for p in args.postures.split(",") if p.strip()]

    run_live(
        camera_index=args.camera,
        mic_device=args.mic_device,
        replay_audio=args.replay_audio,
        postures=postures or None,
        room_temp=args.temp,
        noise_db=args.noise,
        interval=args.interval,
        feed_gap=args.feed_gap,
        sleep_gap=args.sleep_gap,
        age_days=args.age,
        audio_only=args.audio_only,
        hop_seconds=args.hop,
        vote_window=args.vote_window,
        vote_min=args.vote_min,
        alert=args.alert,
        trigger_gate=args.trigger_gate,
        confirm_windows=args.confirm_windows,
        cooldown=args.cooldown,
        rearm_quiet_windows=args.rearm_quiet,
        alert_log=args.alert_log,
        quiet=args.quiet,
    )
