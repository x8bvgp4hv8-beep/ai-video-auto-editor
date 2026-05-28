"""Tests for silence-based pause detection (no FFmpeg invocation here —
we feed the parser fake stderr text)."""

from __future__ import annotations

from app.editor import (
    RemovalDecision,
    detect_pauses_from_silences,
)
from app.silence import SilenceInterval, parse_silencedetect_output


# ---------------------------------------------------------------------------
# parse_silencedetect_output
# ---------------------------------------------------------------------------

SAMPLE_STDERR = """\
[silencedetect @ 0x7fa] silence_start: 0
[silencedetect @ 0x7fa] silence_end: 4.92 | silence_duration: 4.92
[silencedetect @ 0x7fa] silence_start: 11.04
[silencedetect @ 0x7fa] silence_end: 11.62 | silence_duration: 0.58
[silencedetect @ 0x7fa] silence_start: 18.4
"""


def test_parse_silencedetect_pairs_start_and_end():
    out = parse_silencedetect_output(SAMPLE_STDERR)
    # We expect 2 closed intervals; the trailing unclosed silence is
    # dropped because end == start (file ended in silence).
    assert len(out) == 2
    assert out[0] == SilenceInterval(0.0, 4.92)
    assert out[1] == SilenceInterval(11.04, 11.62)


def test_parse_silencedetect_handles_empty():
    assert parse_silencedetect_output("") == []


# ---------------------------------------------------------------------------
# detect_pauses_from_silences
# ---------------------------------------------------------------------------

def test_pauses_from_silences_marks_head_and_tail():
    silences = [
        SilenceInterval(0.0, 4.9),       # head
        SilenceInterval(11.04, 11.62),   # mid pause
        SilenceInterval(18.4, 19.39),    # tail
    ]
    out = detect_pauses_from_silences(
        silences,
        threshold_sec=0.5,
        cut_padding_sec=0.08,
        source_duration=19.39,
        trim_head_tail=True,
    )
    assert [r.reason for r in out] == ["head", "pause", "tail"]
    # Head: no padding at start, padding at end
    assert out[0].start == 0.0
    assert abs(out[0].end - (4.9 - 0.08)) < 1e-9
    # Mid: padding on both sides
    assert abs(out[1].start - 11.12) < 1e-9
    assert abs(out[1].end - 11.54) < 1e-9
    # Tail: padding at start, no padding at end
    assert abs(out[2].start - 18.48) < 1e-9
    assert out[2].end == 19.39


def test_pauses_from_silences_skips_below_threshold():
    silences = [SilenceInterval(2.0, 2.3)]  # 0.3s
    out = detect_pauses_from_silences(silences, threshold_sec=0.5)
    assert out == []


def test_pauses_from_silences_no_trim_when_disabled():
    silences = [SilenceInterval(0.0, 4.9)]
    out = detect_pauses_from_silences(
        silences,
        threshold_sec=0.5,
        cut_padding_sec=0.0,
        source_duration=10.0,
        trim_head_tail=False,
    )
    # Still removed as a regular pause
    assert len(out) == 1
    assert out[0].reason == "pause"
