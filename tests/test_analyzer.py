"""Tests for the LLM analyzer — chunking, parsing, mapping.

We do NOT call Claude here. The HTTP call lives in `ClaudeAnalyzer.call_llm`;
everything else is pure Python and is what we test.
"""

from __future__ import annotations

import pytest

from app.analyzer import (
    BaseAnalyzer,
    Chunk,
    ClaudeAnalyzer,
    GeminiAnalyzer,
    LLMItem,
    LLMParseError,
    PROVIDER_ALIASES,
    build_user_prompt,
    chunk_segments,
    extract_json_blob,
    get_analyzer,
    map_items_to_decisions,
    parse_llm_response,
)
from app.transcriber import Segment, TranscriptionResult, Word


def seg(start: float, end: float, text: str) -> Segment:
    return Segment(start=start, end=end, text=text, words=[])


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def test_chunk_segments_basic_no_overlap_needed_for_small_input():
    segments = [seg(i, i + 1, f"s{i}") for i in range(5)]
    chunks = chunk_segments(segments, chunk_size=10, overlap=2)
    assert len(chunks) == 1
    assert chunks[0].global_offset == 0
    assert len(chunks[0].segments) == 5


def test_chunk_segments_splits_with_overlap():
    segments = [seg(i, i + 1, f"s{i}") for i in range(25)]
    chunks = chunk_segments(segments, chunk_size=10, overlap=3)
    # 25 segments, window 10, step 7 → starts at 0, 7, 14, 21 → 4 chunks
    assert [c.global_offset for c in chunks] == [0, 7, 14, 21]
    # Last chunk has only 4 segments
    assert [len(c.segments) for c in chunks] == [10, 10, 10, 4]


def test_chunk_segments_rejects_bad_overlap():
    segments = [seg(0, 1, "x")]
    with pytest.raises(ValueError):
        chunk_segments(segments, chunk_size=5, overlap=5)
    with pytest.raises(ValueError):
        chunk_segments(segments, chunk_size=0, overlap=0)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def test_build_user_prompt_lists_segments_with_local_indices():
    chunk = Chunk(
        global_offset=42,
        segments=[seg(0.0, 1.0, "первое"), seg(1.0, 2.0, "второе")],
    )
    p = build_user_prompt(chunk, language_hint="ru")
    assert "Language: ru" in p
    # Local indices, NOT global
    assert "[0] (0.00-1.00) первое" in p
    assert "[1] (1.00-2.00) второе" in p
    assert "Return JSON only." in p


# ---------------------------------------------------------------------------
# extract_json_blob
# ---------------------------------------------------------------------------

def test_extract_json_clean():
    s = '{"removals": []}'
    assert extract_json_blob(s) == s


def test_extract_json_from_markdown_fences():
    s = 'Sure!\n```json\n{"removals": [{"start_segment": 1, "end_segment": 2, "reason": "restart"}]}\n```\nDone.'
    out = extract_json_blob(s)
    assert out.startswith("{") and out.endswith("}")
    assert '"restart"' in out


def test_extract_json_with_prose_before_and_after():
    s = 'Here is the answer: {"removals": []} -- hope that helps.'
    out = extract_json_blob(s)
    assert out == '{"removals": []}'


def test_extract_json_raises_when_no_object():
    with pytest.raises(LLMParseError):
        extract_json_blob("I don't know.")


# ---------------------------------------------------------------------------
# parse_llm_response
# ---------------------------------------------------------------------------

def test_parse_valid_response():
    raw = """
    {
      "removals": [
        {"start_segment": 0, "end_segment": 1, "reason": "repetition", "evidence": "intro repeated"},
        {"start_segment": 5, "end_segment": 5, "reason": "self_correction", "evidence": "color fix"}
      ]
    }
    """
    items = parse_llm_response(raw)
    assert len(items) == 2
    assert items[0].reason == "repetition"
    assert items[1].start_segment == 5


def test_parse_skips_unknown_reasons():
    raw = '{"removals": [{"start_segment": 0, "end_segment": 0, "reason": "bogus"}]}'
    assert parse_llm_response(raw) == []


def test_parse_skips_malformed_items_but_keeps_good_ones():
    raw = """{"removals": [
        {"start_segment": "not-an-int", "end_segment": 1, "reason": "repetition"},
        {"start_segment": 2, "end_segment": 3, "reason": "restart", "evidence": "ok"}
    ]}"""
    items = parse_llm_response(raw)
    assert len(items) == 1
    assert items[0].reason == "restart"


def test_parse_raises_when_top_level_wrong():
    with pytest.raises(LLMParseError):
        parse_llm_response('{"foo": []}')
    with pytest.raises(LLMParseError):
        parse_llm_response('{"removals": "not a list"}')


def test_parse_handles_markdown_wrapped_response():
    raw = 'Sure! ```json\n{"removals": [{"start_segment": 0, "end_segment": 0, "reason": "weak_take"}]}\n```'
    items = parse_llm_response(raw)
    assert len(items) == 1
    assert items[0].reason == "weak_take"


# ---------------------------------------------------------------------------
# map_items_to_decisions
# ---------------------------------------------------------------------------

def test_map_local_indices_to_global_seconds():
    full = [seg(i * 1.0, (i + 1) * 1.0, f"s{i}") for i in range(20)]
    chunk = Chunk(global_offset=7, segments=full[7:17])  # 10 segments
    items = [
        LLMItem(start_segment=0, end_segment=0, reason="repetition", evidence=""),
        LLMItem(start_segment=3, end_segment=5, reason="restart", evidence=""),
    ]
    decisions = map_items_to_decisions(items, chunk, full)
    # First: local 0 → global 7 → seconds (7.0, 8.0)
    assert decisions[0].start == 7.0
    assert decisions[0].end == 8.0
    assert decisions[0].reason == "llm:repetition"
    # Second: local 3..5 → global 10..12 → seconds (10.0, 13.0)
    assert decisions[1].start == 10.0
    assert decisions[1].end == 13.0
    assert decisions[1].reason == "llm:restart"


def test_map_drops_out_of_range_indices():
    full = [seg(0, 1, "a"), seg(1, 2, "b")]
    chunk = Chunk(global_offset=0, segments=full)
    items = [LLMItem(start_segment=99, end_segment=99, reason="repetition")]
    assert map_items_to_decisions(items, chunk, full) == []


def test_map_drops_reversed_ranges():
    full = [seg(0, 1, "a"), seg(1, 2, "b")]
    chunk = Chunk(global_offset=0, segments=full)
    items = [LLMItem(start_segment=1, end_segment=0, reason="repetition")]
    assert map_items_to_decisions(items, chunk, full) == []


# ---------------------------------------------------------------------------
# Provider factory + key validation
# ---------------------------------------------------------------------------

def test_factory_returns_gemini_by_default(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    a = get_analyzer()  # default provider
    assert isinstance(a, GeminiAnalyzer)


def test_factory_supports_claude_alias(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    a = get_analyzer(provider="claude")
    assert isinstance(a, ClaudeAnalyzer)
    a2 = get_analyzer(provider="anthropic")
    assert isinstance(a2, ClaudeAnalyzer)


def test_factory_supports_gemini_alias(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    a = get_analyzer(provider="google")
    assert isinstance(a, GeminiAnalyzer)


def test_factory_raises_on_unknown_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    with pytest.raises(ValueError):
        get_analyzer(provider="grok")


def test_gemini_requires_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiAnalyzer()


def test_claude_requires_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        ClaudeAnalyzer()


def test_gemini_accepts_google_api_key_too(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "fallback-key")
    a = GeminiAnalyzer()
    assert a.api_key == "fallback-key"


# ---------------------------------------------------------------------------
# Shared BaseAnalyzer flow — using a fake subclass that doesn't touch the network
# ---------------------------------------------------------------------------

class FakeAnalyzer(BaseAnalyzer):
    """Returns a hardcoded response so we can test the orchestration."""

    DEFAULT_MODEL = "fake-1"

    def __init__(self, response_text: str, **kwargs):
        super().__init__(**kwargs)
        self.response_text = response_text
        self.calls = 0

    def call_llm(self, user_prompt: str, system_prompt=None) -> str:
        self.calls += 1
        return self.response_text


def test_analyze_transcript_end_to_end_with_fake_llm():
    segments = [seg(i * 1.0, (i + 1) * 1.0, f"line {i}") for i in range(5)]
    transcript = TranscriptionResult(
        language="en",
        language_probability=0.99,
        duration=5.0,
        segments=segments,
    )
    response = (
        '{"removals": [{"start_segment": 1, "end_segment": 2, '
        '"reason": "repetition", "evidence": "intro restart"}]}'
    )
    analyzer = FakeAnalyzer(response_text=response)
    decisions = analyzer.analyze_transcript(
        transcript, chunk_size=10, overlap=0, progress_print=False
    )
    assert analyzer.calls == 1
    assert len(decisions) == 1
    assert decisions[0].reason == "llm:repetition"
    assert decisions[0].start == 1.0
    assert decisions[0].end == 3.0


def test_analyze_chunk_retries_on_bad_json_then_succeeds():
    chunk = Chunk(
        global_offset=0,
        segments=[seg(0, 1, "a"), seg(1, 2, "b")],
    )
    # Bad JSON twice, then good.
    class FlakyAnalyzer(BaseAnalyzer):
        DEFAULT_MODEL = "flaky"

        def __init__(self):
            super().__init__(retry_delay_sec=0)
            self.calls = 0

        def call_llm(self, user_prompt: str, system_prompt=None) -> str:
            self.calls += 1
            if self.calls == 1:
                return "I don't know."
            return '{"removals": [{"start_segment": 0, "end_segment": 0, "reason": "restart"}]}'

    a = FlakyAnalyzer()
    items = a.analyze_chunk(chunk)
    assert a.calls == 2
    assert len(items) == 1
    assert items[0].reason == "restart"


def test_analyze_chunk_gives_up_after_max_retries_returns_empty():
    chunk = Chunk(global_offset=0, segments=[seg(0, 1, "a")])

    class AlwaysBadAnalyzer(BaseAnalyzer):
        DEFAULT_MODEL = "bad"

        def __init__(self):
            super().__init__(retry_delay_sec=0, max_retries=1)
            self.calls = 0

        def call_llm(self, user_prompt: str, system_prompt=None) -> str:
            self.calls += 1
            return "still not JSON"

    a = AlwaysBadAnalyzer()
    items = a.analyze_chunk(chunk)
    # max_retries=1 means initial + 1 retry == 2 calls
    assert a.calls == 2
    assert items == []
