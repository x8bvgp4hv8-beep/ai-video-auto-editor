"""Small helpers around FFmpeg/FFprobe and the filesystem.

Why a separate module:
    These functions are mostly "shell out and parse stdout".
    Keeping them isolated means the rest of the code can pretend
    the video is already a clean WAV with a known duration.

If you're new to Python:
    `subprocess.run` runs an external program. We use it because:
      - It's batteries-included (no pip install).
      - FFmpeg's CLI is rock-solid; the Python wrappers add bugs.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import List


# Custom exception so callers can `except FFmpegError` specifically
# rather than catch generic RuntimeError.
class FFmpegError(RuntimeError):
    """Raised when FFmpeg or FFprobe is missing or returns non-zero."""


def check_ffmpeg_available() -> None:
    """Raise FFmpegError unless both `ffmpeg` and `ffprobe` are on PATH.

    Call this FIRST in main(). A clear error here saves hours of
    "why is my transcript empty" debugging.
    """
    missing: List[str] = []
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            missing.append(tool)
    if missing:
        raise FFmpegError(
            f"Missing required tools: {', '.join(missing)}.\n"
            "Install them on macOS with:  brew install ffmpeg"
        )


def extract_audio(
    video_path: Path,
    audio_path: Path,
    sample_rate: int = 16_000,
) -> None:
    """Extract mono 16-kHz WAV from a video file.

    Whisper was trained on 16 kHz mono audio. Giving it anything else
    forces an internal resample — slower, sometimes worse quality.

    Args:
        video_path: source video (mp4/mov/mkv/...).
        audio_path: where to write the WAV. Parent dir must exist.
        sample_rate: target sample rate, default 16 000 Hz.

    Raises:
        FFmpegError: if ffmpeg returns non-zero. The original stderr
            is attached so you can see WHY (codec, permissions, ...).
    """
    check_ffmpeg_available()

    cmd = [
        "ffmpeg",
        "-y",                 # overwrite without asking
        "-i", str(video_path),
        "-ac", "1",           # 1 audio channel (mono)
        "-ar", str(sample_rate),
        "-vn",                # drop video stream
        "-loglevel", "error", # quiet unless something breaks
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(
            f"ffmpeg failed (exit {proc.returncode}):\n{proc.stderr.strip()}"
        )


def get_media_duration(media_path: Path) -> float:
    """Return media duration in seconds via ffprobe.

    ffprobe gives JSON when asked nicely — much safer to parse than
    free-text output.
    """
    check_ffmpeg_available()

    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(media_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(
            f"ffprobe failed (exit {proc.returncode}):\n{proc.stderr.strip()}"
        )
    data = json.loads(proc.stdout)
    return float(data["format"]["duration"])


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if absent. Return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path
