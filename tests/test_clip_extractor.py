"""Tests for LLM-driven highlight extraction.

No real LLM calls here. We test:
    - the prompt builder
    - JSON parsing with various edge cases
    - sub-EDL math for rendering a single highlight
"""

from __future__ import annotations

from app.clip_extractor import (
    Highlight,
    REASON_LABELS_RU,
    VALID_REASONS,
    build_prompt,
    edl_for_highlight,
    extract_highlights,
    parse_highlight_response,
)
from app.editor import Clip, EditDecisionList
from app.transcriber import Segment, TranscriptionResult


def seg(start: float, end: float, text: str) -> Segment:
    return Segment(start=start, end=end, text=text, words=[])


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def test_build_prompt_lists_segments_with_indices():
    segments = [seg(0.0, 2.0, "первое"), seg(2.5, 5.0, "второе")]
    sys_p, user_p = build_prompt(
        segments=segments,
        target_count=3,
        min_dur=20.0,
        max_dur=75.0,
        language="ru",
    )
    assert "Language of transcript: ru" in user_p
    assert "[0] (0.00-2.00) первое" in user_p
    assert "[1] (2.50-5.00) второе" in user_p
    # Targets are baked into the system prompt
    assert "20.0" in sys_p
    assert "75.0" in sys_p


# ---------------------------------------------------------------------------
# parse_highlight_response
# ---------------------------------------------------------------------------

def test_parse_valid_response():
    segments = [seg(i * 5.0, (i + 1) * 5.0, f"line {i}") for i in range(10)]
    raw = """
    {
      "highlights": [
        {"start_segment": 1, "end_segment": 3, "title": "Hook one",
         "reason": "hook", "confidence": 0.92},
        {"start_segment": 6, "end_segment": 8, "title": "Punchy bit",
         "reason": "punchline", "confidence": 0.78}
      ]
    }
    """
    result = parse_highlight_response(raw, segments)
    assert len(result) == 2
    # Sorted by confidence desc — hook first
    assert result[0].title == "Hook one"
    assert result[0].start == 5.0    # segment 1's start
    assert result[0].end == 20.0     # segment 3's end
    assert result[0].reason == "hook"
    assert result[1].title == "Punchy bit"


def test_parse_drops_out_of_range_segments():
    segments = [seg(0, 5, "x")]
    raw = '{"highlights": [{"start_segment": 0, "end_segment": 99, ' \
          '"title": "bad", "reason": "hook", "confidence": 0.9}]}'
    assert parse_highlight_response(raw, segments) == []


def test_parse_drops_reversed_ranges():
    segments = [seg(0, 5, "a"), seg(5, 10, "b")]
    raw = '{"highlights": [{"start_segment": 1, "end_segment": 0, ' \
          '"title": "bad", "reason": "hook", "confidence": 0.9}]}'
    assert parse_highlight_response(raw, segments) == []


def test_parse_drops_unknown_reason():
    segments = [seg(0, 5, "a"), seg(5, 10, "b")]
    raw = '{"highlights": [{"start_segment": 0, "end_segment": 1, ' \
          '"title": "x", "reason": "mystery", "confidence": 0.5}]}'
    assert parse_highlight_response(raw, segments) == []


def test_parse_clamps_confidence_to_0_1():
    segments = [seg(0, 5, "a")]
    raw = '{"highlights": [{"start_segment": 0, "end_segment": 0, ' \
          '"title": "x", "reason": "hook", "confidence": 5.0}]}'
    out = parse_highlight_response(raw, segments)
    assert len(out) == 1
    assert 0.0 <= out[0].confidence <= 1.0


def test_parse_handles_markdown_wrapped_json():
    segments = [seg(0, 5, "a")]
    raw = ('Here you go:\n```json\n'
           '{"highlights": [{"start_segment": 0, "end_segment": 0, '
           '"title": "x", "reason": "hook", "confidence": 0.8}]}\n```')
    out = parse_highlight_response(raw, segments)
    assert len(out) == 1


def test_parse_returns_empty_on_no_json():
    segments = [seg(0, 5, "a")]
    assert parse_highlight_response("I don't know.", segments) == []


def test_parse_drops_too_short_highlights():
    """Regression for the '3-second reel from 3 minutes' bug.

    LLM sometimes returns single-segment highlights where the segment
    is only 1-2 seconds long. We must enforce a minimum duration in
    code — prompt-level guidance is not enough.
    """
    # Segment 0 is only 1.5 seconds — too short on its own.
    segments = [seg(0, 1.5, "blip"), seg(2, 20, "long thought")]
    raw = ('{"highlights": [{"start_segment": 0, "end_segment": 0, '
           '"title": "blip", "reason": "hook", "confidence": 0.9}]}')
    out = parse_highlight_response(raw, segments, min_duration_sec=5.0)
    assert out == []  # the 1.5s highlight was dropped


def test_parse_keeps_highlights_at_or_above_min():
    segments = [seg(0, 10, "long enough")]
    raw = ('{"highlights": [{"start_segment": 0, "end_segment": 0, '
           '"title": "OK", "reason": "hook", "confidence": 0.9}]}')
    # 10s is comfortably above 5s min.
    out = parse_highlight_response(raw, segments, min_duration_sec=5.0)
    assert len(out) == 1
    assert out[0].duration == 10.0


def test_parse_min_duration_default_is_5sec():
    """Even when caller doesn't specify, default min should reject blink-clips."""
    segments = [seg(0, 1, "x")]
    raw = ('{"highlights": [{"start_segment": 0, "end_segment": 0, '
           '"title": "x", "reason": "hook", "confidence": 0.9}]}')
    out = parse_highlight_response(raw, segments)  # no min_duration_sec arg
    assert out == []


# ---------------------------------------------------------------------------
# edl_for_highlight (sub-EDL math)
# ---------------------------------------------------------------------------

def test_edl_for_highlight_keeps_only_intersecting_clips():
    # Main video has 3 clips. Highlight covers only the middle one.
    main = EditDecisionList(
        source_path="/x/v.mp4",
        source_duration=100.0,
        frame_rate=25.0,
        removals=[],
        clips=[Clip(0, 10), Clip(20, 40), Clip(50, 60)],
    )
    h = Highlight(start=25.0, end=35.0, title="x", reason="hook", confidence=0.9)
    sub = edl_for_highlight(main, h)
    assert len(sub.clips) == 1
    # Truncated to overlap with highlight range
    assert sub.clips[0].source_start == 25.0
    assert sub.clips[0].source_end == 35.0
    # source_duration on sub = highlight duration
    assert sub.source_duration == 10.0


def test_edl_for_highlight_spanning_cuts_keeps_all_pieces():
    # Highlight spans across multiple kept-clips with gaps between.
    main = EditDecisionList(
        source_path="/x/v.mp4",
        source_duration=100.0,
        frame_rate=25.0,
        removals=[],
        clips=[Clip(20, 30), Clip(35, 45), Clip(50, 60)],
    )
    h = Highlight(start=25.0, end=55.0, title="x", reason="hook", confidence=0.9)
    sub = edl_for_highlight(main, h)
    # Three sub-clips: 25-30, 35-45, 50-55
    assert len(sub.clips) == 3
    assert (sub.clips[0].source_start, sub.clips[0].source_end) == (25.0, 30.0)
    assert (sub.clips[1].source_start, sub.clips[1].source_end) == (35.0, 45.0)
    assert (sub.clips[2].source_start, sub.clips[2].source_end) == (50.0, 55.0)


def test_edl_for_highlight_with_no_overlap_returns_empty():
    main = EditDecisionList(
        source_path="/x/v.mp4",
        source_duration=100.0,
        frame_rate=25.0,
        removals=[],
        clips=[Clip(0, 5), Clip(80, 90)],
    )
    h = Highlight(start=40.0, end=50.0, title="x", reason="hook", confidence=0.9)
    sub = edl_for_highlight(main, h)
    assert sub.clips == []


# ---------------------------------------------------------------------------
# extract_highlights with a fake analyzer
# ---------------------------------------------------------------------------

def test_extract_highlights_with_fake_analyzer():
    from app.analyzer import BaseAnalyzer

    class FakeAnalyzer(BaseAnalyzer):
        DEFAULT_MODEL = "fake"

        def __init__(self, response: str):
            super().__init__()
            self.response = response
            self.calls = 0

        def call_llm(self, user_prompt: str, system_prompt=None) -> str:
            self.calls += 1
            # Sanity: highlight-mode must pass an OVERRIDE system prompt.
            assert system_prompt is not None, (
                "extract_highlights must pass its own system_prompt — "
                "otherwise Gemini will follow the Stage-2 'find removals' prompt."
            )
            return self.response

    segments = [seg(i * 10.0, (i + 1) * 10.0, f"line {i}") for i in range(5)]
    transcript = TranscriptionResult(
        language="en", language_probability=0.99, duration=50.0, segments=segments,
    )
    fake_response = (
        '{"highlights": [{"start_segment": 1, "end_segment": 2, '
        '"title": "Big idea", "reason": "key_insight", "confidence": 0.9}]}'
    )
    analyzer = FakeAnalyzer(fake_response)
    highlights = extract_highlights(transcript, analyzer, target_count=3)
    assert len(highlights) == 1
    assert highlights[0].title == "Big idea"
    assert analyzer.calls == 1


def test_extract_highlights_empty_transcript_returns_empty():
    from app.analyzer import BaseAnalyzer

    class NeverCalled(BaseAnalyzer):
        DEFAULT_MODEL = "fake"

        def call_llm(self, user_prompt, system_prompt=None):
            raise AssertionError("Should not be called for empty transcript")

    transcript = TranscriptionResult(
        language="en", language_probability=0.99, duration=0.0, segments=[]
    )
    assert extract_highlights(transcript, NeverCalled()) == []


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def test_reason_labels_cover_all_valid_reasons():
    """Make sure UI has a Russian label for every reason the LLM can return."""
    for reason in VALID_REASONS:
        assert reason in REASON_LABELS_RU, f"Missing RU label for {reason!r}"
