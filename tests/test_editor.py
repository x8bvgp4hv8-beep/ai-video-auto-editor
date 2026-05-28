"""Tests for the pure-Python editing logic (no FFmpeg, no Whisper).

These run in milliseconds — perfect target for TDD on filler/pause rules.
"""

from __future__ import annotations

from app.editor import (
    Clip,
    RemovalDecision,
    build_keep_clips,
    detect_fillers,
    detect_pauses,
    merge_removals,
    snap_fillers_to_silence,
)
from app.silence import SilenceInterval
from app.transcriber import Word


def w(start: float, end: float, text: str) -> Word:
    """Shorter constructor for test data."""
    return Word(start=start, end=end, text=text, confidence=1.0)


# ---------------------------------------------------------------------------
# detect_pauses
# ---------------------------------------------------------------------------

def test_detect_pauses_finds_long_gap():
    words = [w(0.0, 1.0, "hello"), w(2.0, 3.0, "world")]
    result = detect_pauses(words, threshold_sec=0.5)
    assert len(result) == 1
    assert result[0].start == 1.0
    assert result[0].end == 2.0
    assert result[0].reason == "pause"


def test_detect_pauses_skips_short_gap():
    words = [w(0.0, 1.0, "hello"), w(1.2, 2.0, "world")]
    result = detect_pauses(words, threshold_sec=0.5)
    assert result == []


def test_detect_pauses_padding_shrinks_cut():
    words = [w(0.0, 1.0, "hello"), w(2.0, 3.0, "world")]
    result = detect_pauses(words, threshold_sec=0.5, cut_padding_sec=0.1)
    assert result[0].start == 1.1
    assert result[0].end == 1.9


# ---------------------------------------------------------------------------
# detect_fillers
# ---------------------------------------------------------------------------

def test_detect_fillers_single_word_russian():
    words = [w(0.0, 0.3, "Ну,"), w(0.4, 0.9, "привет")]
    result = detect_fillers(words, ["ну", "эээ"])
    assert len(result) == 1
    assert result[0].reason == "filler:ну"


def test_detect_fillers_single_word_english_case_insensitive():
    words = [w(0.0, 0.2, "Um"), w(0.3, 0.6, "hello")]
    result = detect_fillers(words, ["um"])
    assert len(result) == 1
    assert result[0].reason == "filler:um"


def test_detect_fillers_multi_word_phrase():
    words = [w(0.0, 0.3, "you"), w(0.3, 0.6, "know"), w(0.7, 1.0, "yeah")]
    result = detect_fillers(words, ["you know", "um"])
    assert len(result) == 1
    assert result[0].start == 0.0
    assert result[0].end == 0.6
    assert result[0].reason == "filler:you know"


def test_detect_fillers_multi_word_takes_priority_over_single():
    # "you" alone is NOT in the list, but if it were, the multi-word
    # match should still consume both tokens together.
    words = [w(0.0, 0.3, "you"), w(0.3, 0.6, "know")]
    result = detect_fillers(words, ["you know", "you"])
    assert len(result) == 1
    assert result[0].reason == "filler:you know"


def test_detect_fillers_ignores_punctuation():
    words = [w(0.0, 0.3, "Ну..."), w(0.4, 0.9, "ладно")]
    result = detect_fillers(words, ["ну"])
    assert len(result) == 1


# ---------------------------------------------------------------------------
# merge_removals
# ---------------------------------------------------------------------------

def test_merge_removals_merges_touching():
    r = [
        RemovalDecision(0.0, 1.0, "pause"),
        RemovalDecision(1.02, 2.0, "filler:um"),
    ]
    merged = merge_removals(r, bridge_gap_sec=0.05)
    assert len(merged) == 1
    assert merged[0].start == 0.0
    assert merged[0].end == 2.0


def test_merge_removals_keeps_separate_when_far_apart():
    r = [
        RemovalDecision(0.0, 1.0, "pause"),
        RemovalDecision(5.0, 6.0, "pause"),
    ]
    merged = merge_removals(r, bridge_gap_sec=0.05)
    assert len(merged) == 2


# ---------------------------------------------------------------------------
# build_keep_clips
# ---------------------------------------------------------------------------

def test_build_keep_clips_inverts_correctly():
    removals = [
        RemovalDecision(2.0, 3.0, "pause"),
        RemovalDecision(5.0, 5.5, "filler:um"),
    ]
    clips = build_keep_clips(total_duration=10.0, removals=removals)
    assert clips == [
        Clip(0.0, 2.0),
        Clip(3.0, 5.0),
        Clip(5.5, 10.0),
    ]


def test_build_keep_clips_drops_tiny_clips():
    removals = [
        RemovalDecision(0.0, 9.99, "pause"),
    ]
    clips = build_keep_clips(total_duration=10.0, removals=removals, min_clip_sec=0.05)
    # remaining clip is 9.99 → 10.0 = 0.01s, below min_clip_sec
    assert clips == []


def test_build_keep_clips_no_removals_returns_full_clip():
    clips = build_keep_clips(total_duration=10.0, removals=[])
    assert clips == [Clip(0.0, 10.0)]


# ---------------------------------------------------------------------------
# snap_fillers_to_silence (Quality v2)
# ---------------------------------------------------------------------------

def test_snap_extends_to_left_silence():
    # Filler 5.50-5.85; silence right before it 5.20-5.50 → snap left edge
    fillers = [RemovalDecision(5.50, 5.85, "filler:ну")]
    silences = [SilenceInterval(5.20, 5.50)]
    out = snap_fillers_to_silence(fillers, silences, snap_window_sec=0.25)
    assert len(out) == 1
    assert out[0].start == 5.20
    assert out[0].end == 5.85
    assert out[0].reason == "filler:ну+snap"


def test_snap_extends_to_right_silence():
    fillers = [RemovalDecision(5.50, 5.85, "filler:um")]
    silences = [SilenceInterval(5.85, 6.10)]
    out = snap_fillers_to_silence(fillers, silences, snap_window_sec=0.25)
    assert out[0].start == 5.50
    assert out[0].end == 6.10


def test_snap_extends_both_sides():
    fillers = [RemovalDecision(5.50, 5.85, "filler:ну")]
    silences = [
        SilenceInterval(5.20, 5.50),
        SilenceInterval(5.85, 6.10),
    ]
    out = snap_fillers_to_silence(fillers, silences, snap_window_sec=0.25)
    assert out[0].start == 5.20
    assert out[0].end == 6.10
    assert out[0].reason == "filler:ну+snap"


def test_snap_no_change_when_silence_too_far():
    fillers = [RemovalDecision(5.50, 5.85, "filler:ну")]
    silences = [SilenceInterval(4.00, 4.50)]  # 1 sec away, > window
    out = snap_fillers_to_silence(fillers, silences, snap_window_sec=0.25)
    assert out[0].start == 5.50
    assert out[0].end == 5.85
    assert out[0].reason == "filler:ну"  # no +snap suffix


def test_snap_leaves_non_filler_decisions_alone():
    decisions = [
        RemovalDecision(5.50, 5.85, "pause"),
        RemovalDecision(7.00, 7.30, "llm:restart"),
    ]
    silences = [SilenceInterval(5.20, 5.50), SilenceInterval(7.30, 7.60)]
    out = snap_fillers_to_silence(decisions, silences)
    # Pause and llm:* pass through unchanged
    assert out[0].start == 5.50
    assert out[0].reason == "pause"
    assert out[1].start == 7.00
    assert out[1].reason == "llm:restart"


def test_snap_disabled_by_zero_window():
    fillers = [RemovalDecision(5.50, 5.85, "filler:ну")]
    silences = [SilenceInterval(5.20, 5.50)]
    out = snap_fillers_to_silence(fillers, silences, snap_window_sec=0.0)
    assert out[0].start == 5.50
    assert out[0].reason == "filler:ну"


def test_snap_uses_max_when_multiple_silences_qualify():
    # Two silences both near the right edge; we should pick the outer one
    fillers = [RemovalDecision(5.50, 5.85, "filler:ну")]
    silences = [
        SilenceInterval(5.85, 6.00),  # close
        SilenceInterval(5.86, 6.20),  # also close, ends later
    ]
    out = snap_fillers_to_silence(fillers, silences, snap_window_sec=0.25)
    assert out[0].end == 6.20  # extended to the further endpoint
