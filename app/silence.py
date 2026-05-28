"""Detect silences directly in the audio waveform via FFmpeg.

WHY this module exists:
    Whisper word-level timestamps are interpolated from cross-attention
    weights — they're known to drift by 200-500 ms on the `small` model
    and worse on shorter clips. Concretely, Whisper sometimes assigns a
    single word a duration of 3-4 seconds when most of that span is
    silence, because it spreads the segment time across the words.

    Using Whisper to find pauses → cuts land in the wrong places and
    long real-world silences sneak through the final timeline.

    The audio waveform is the source of truth. FFmpeg's `silencedetect`
    audio filter walks the samples and tells us exactly where the volume
    drops below a threshold and for how long. That's what professional
    auto-editors (Descript, AutoEdit AI) use.

How `silencedetect` works:
    ffmpeg -i audio.wav -af silencedetect=noise=-35dB:d=0.5 -f null -
    prints messages like:
        [silencedetect @ 0x...] silence_start: 11.04
        [silencedetect @ 0x...] silence_end:   11.62 | silence_duration: 0.58

    We parse those, return a sorted list of (start, end) intervals.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List

from .utils import FFmpegError, check_ffmpeg_available


@dataclass
class SilenceInterval:
    """A continuous low-volume region in the audio."""
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


# Compiled once, reused on every call.
_RE_START = re.compile(r"silence_start:\s*(-?\d+\.?\d*)")
_RE_END = re.compile(
    r"silence_end:\s*(-?\d+\.?\d*)\s*\|\s*silence_duration:\s*(-?\d+\.?\d*)"
)


def detect_silences(
    audio_path: Path,
    min_duration_sec: float = 0.4,
    threshold_db: float = -35.0,
) -> List[SilenceInterval]:
    """Return all silence intervals in `audio_path` as detected by FFmpeg.

    Args:
        audio_path: WAV (mono 16 kHz preferred — what utils.extract_audio
            produces).
        min_duration_sec: minimum silence length to report. We typically
            pass the same value as the pause threshold so we don't waste
            CPU on micro-pauses we'd ignore anyway.
        threshold_db: anything quieter than this is silence. Tradeoffs:
            -45 dB: very lenient, catches breaths and room tone
            -35 dB: speech-friendly default
            -25 dB: aggressive; loud-room footage
            If the speaker is very soft, raise (less negative) the value.

    Returns:
        List of SilenceInterval, ordered by start time.
    """
    check_ffmpeg_available()
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i", str(audio_path),
        "-af", f"silencedetect=noise={threshold_db}dB:d={min_duration_sec}",
        "-f", "null",
        "-",
    ]
    # silencedetect logs to stderr.
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(
            f"silencedetect failed (exit {proc.returncode}):\n{proc.stderr.strip()}"
        )

    return parse_silencedetect_output(proc.stderr)


def parse_silencedetect_output(stderr_text: str) -> List[SilenceInterval]:
    """Parse the raw stderr from FFmpeg silencedetect → SilenceInterval list.

    Public so we can unit-test it without invoking FFmpeg.
    """
    starts: List[float] = []
    end_pairs: List[tuple[float, float]] = []  # (end_time, duration)
    for line in stderr_text.splitlines():
        m = _RE_START.search(line)
        if m:
            starts.append(max(0.0, float(m.group(1))))
            continue
        m = _RE_END.search(line)
        if m:
            end_pairs.append((float(m.group(1)), float(m.group(2))))

    intervals: List[SilenceInterval] = []
    # Pair starts with ends in order.
    for i, s in enumerate(starts):
        if i < len(end_pairs):
            e, _dur = end_pairs[i]
        else:
            # File ended while still in silence — close with implausibly
            # large end so callers can still use the start.
            e = s
        if e > s:
            intervals.append(SilenceInterval(start=s, end=e))
    return intervals
