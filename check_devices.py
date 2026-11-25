#!/usr/bin/env python3
"""List cameras/microphones visible to cry-agent and print a ready-to-run command.

Run inside the deployment venv:
    .venv/bin/python check_devices.py

On a Mac mini there is no built-in camera or microphone, so this normally
reports nothing until a USB device or an iPhone (Continuity Camera) is
connected and authorized.
"""

import re
import shutil
import subprocess
import sys


def list_avfoundation():
    """Use ffmpeg to enumerate AVFoundation video/audio devices."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ffmpeg not found; install it with: brew install ffmpeg")
        return [], []

    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        capture_output=True,
        text=True,
    )
    text = proc.stderr

    videos, audios = [], []
    section = None
    for line in text.splitlines():
        if "AVFoundation video devices" in line:
            section = videos
            continue
        if "AVFoundation audio devices" in line:
            section = audios
            continue
        match = re.search(r"\[(\d+)\]\s+(.+)$", line)
        if section is not None and match:
            name = match.group(2).strip()
            if section is videos and name.lower().startswith("capture screen"):
                continue
            section.append((int(match.group(1)), name))
    return videos, audios


def list_portaudio():
    try:
        import sounddevice as sd
    except Exception as exc:
        print(f"sounddevice unavailable: {exc}")
        return []
    try:
        return [
            (idx, dev["name"], int(dev["max_input_channels"]))
            for idx, dev in enumerate(sd.query_devices())
            if dev["max_input_channels"] > 0
        ]
    except Exception as exc:
        print(f"cannot query audio devices: {exc}")
        return []


def main():
    videos, audios = list_avfoundation()
    mics = list_portaudio()

    print("Cameras (AVFoundation)")
    print("  none" if not videos else "")
    for idx, name in videos:
        print(f"  [{idx}] {name}")

    print("\nMicrophones (AVFoundation)")
    print("  none" if not audios else "")
    for idx, name in audios:
        print(f"  [{idx}] {name}")

    print("\nInput devices (PortAudio, used by --mic-device)")
    print("  none" if not mics else "")
    for idx, name, channels in mics:
        print(f"  [{idx}] {name} ({channels} in)")

    if not videos or not mics:
        print(
            "\nNo complete input set. A Mac mini has no built-in camera or mic.\n"
            "Connect a USB camera/mic, or enable iPhone Continuity Camera\n"
            "(iPhone: Settings > General > AirPlay & Continuity > Continuity Camera)."
        )
        return 1

    camera_idx = videos[0][0]
    mic_idx = mics[0][0]
    print("\nSuggested command:")
    print(
        f"  .venv/bin/python live_camera.py --camera {camera_idx} --mic-device {mic_idx}"
    )
    print(
        "\nIf macOS shows a permission prompt, allow camera and microphone,\n"
        "then rerun from the same Terminal."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
