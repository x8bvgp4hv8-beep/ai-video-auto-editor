"""Tests for the long-form edit builder."""

from __future__ import annotations

from pathlib import Path

from app.analyzer import BaseAnalyzer
from app.editor import Clip, EditDecisionList
from app.longform_builder import (
    LongformPlan,
    SourceSummary,
    _format_summaries_for_prompt,
    _parse_plan_response,
    _source_to_full_clip,
    plan_longform_edit,
    summarize_sources,
)
from app.reel_builder import SourceVideo
from app.transcriber import Segment, TranscriptionResult, Word


def _mock_source(path: str, duration: float = 60.0, text: str = "hello world") -> SourceVideo:
    return SourceVideo(
        path=Path(path),
        transcript=TranscriptionResult(
            language="ru",
            language_probability=0.99,
            duration=duration,
            segments=[Segment(start=0.0, end=duration, text=text, words=[])],
        ),
        edl=EditDecisionList(
            source_path=path,
            source_duration=duration,
            frame_rate=25.0,
            removals=[],
            clips=[Clip(0.0, duration)],
        ),
    )


class _FakeAnalyzer(BaseAnalyzer):
    DEFAULT_MODEL = "fake"

    def __init__(self, response_chain: list):
        super().__init__()
        # response_chain is a list — pop one per call
        self.responses = list(response_chain)
        self.calls = []  # (user_prompt, system_prompt) tuples

    def call_llm(self, user_prompt: str, system_prompt=None) -> str:
        self.calls.append((user_prompt, system_prompt))
        return self.responses.pop(0) if self.responses else "{}"


# ---------------------------------------------------------------------------
# summarize_sources
# ---------------------------------------------------------------------------

def test_summarize_no_analyzer_returns_filename_topic():
    """Без analyzer возвращаем shallow summary — имя файла как topic."""
    sources = [_mock_source("/a/morning_walk.mp4")]
    out = summarize_sources(sources, analyzer=None)
    assert len(out) == 1
    assert out[0].topic == "morning_walk.mp4"


def test_summarize_with_llm_fills_fields():
    summary_response = (
        '{"topic": "Утренняя прогулка", "scene_type": "talking", '
        '"quality_score": 0.8, "keywords": ["прогулка", "парк"]}'
    )
    analyzer = _FakeAnalyzer([summary_response])
    sources = [_mock_source("/a/walk.mp4", duration=42.0)]
    out = summarize_sources(sources, analyzer=analyzer)
    assert len(out) == 1
    assert out[0].topic == "Утренняя прогулка"
    assert out[0].scene_type == "talking"
    assert out[0].quality_score == 0.8
    assert "прогулка" in out[0].keywords
    # The analyzer should have been called with the summarize system prompt
    user_p, sys_p = analyzer.calls[0]
    assert "Filename: walk.mp4" in user_p
    assert sys_p is not None and "video producer" in sys_p


def test_summarize_handles_bad_json_gracefully():
    analyzer = _FakeAnalyzer(["this is not JSON at all"])
    sources = [_mock_source("/a/clip.mp4")]
    out = summarize_sources(sources, analyzer=analyzer)
    # Should fall back to defaults, not crash.
    assert out[0].topic == "clip.mp4"
    assert out[0].scene_type == "mixed"


def test_summarize_clamps_quality_score():
    """LLM might return out-of-range numbers; we clamp to [0..1]."""
    bad = '{"topic": "x", "scene_type": "talking", "quality_score": 5.0, "keywords": []}'
    analyzer = _FakeAnalyzer([bad])
    out = summarize_sources([_mock_source("/x.mp4")], analyzer=analyzer)
    assert 0.0 <= out[0].quality_score <= 1.0


# ---------------------------------------------------------------------------
# _format_summaries_for_prompt
# ---------------------------------------------------------------------------

def test_format_summaries_includes_index_and_filename():
    s = SourceSummary(
        source=_mock_source("/a/morning.mp4", duration=60),
        topic="Hello",
        scene_type="talking",
        quality_score=0.7,
        keywords=["a", "b"],
    )
    out = _format_summaries_for_prompt([s])
    assert "[1] morning.mp4" in out
    assert "60s" in out
    assert "talking" in out
    assert "Hello" in out


# ---------------------------------------------------------------------------
# _parse_plan_response
# ---------------------------------------------------------------------------

def test_parse_plan_response_valid():
    raw = '{"title": "Прогулка", "summary": "Утром", "ordered_picks": [3, 1, 2]}'
    plan = _parse_plan_response(raw, n_summaries=5)
    assert plan.title == "Прогулка"
    assert plan.ordered_picks == [3, 1, 2]


def test_parse_plan_response_drops_out_of_range_indices():
    raw = '{"title": "X", "summary": "Y", "ordered_picks": [1, 99, 3, -1, 2]}'
    plan = _parse_plan_response(raw, n_summaries=5)
    assert plan.ordered_picks == [1, 3, 2]


def test_parse_plan_response_deduplicates():
    raw = '{"title": "X", "summary": "", "ordered_picks": [1, 2, 1, 3, 2]}'
    plan = _parse_plan_response(raw, n_summaries=5)
    assert plan.ordered_picks == [1, 2, 3]


def test_parse_plan_response_handles_garbage():
    plan = _parse_plan_response("not json", n_summaries=5)
    assert plan.ordered_picks == []


# ---------------------------------------------------------------------------
# plan_longform_edit — fallback paths
# ---------------------------------------------------------------------------

def test_plan_with_no_analyzer_returns_everything_in_order():
    sources = [
        _mock_source("/a/v1.mp4"),
        _mock_source("/a/v2.mp4"),
        _mock_source("/a/v3.mp4"),
    ]
    summaries = [SourceSummary(source=s, topic=s.path.name) for s in sources]
    plan = plan_longform_edit(summaries, analyzer=None, target_minutes=5.0)
    assert plan.title == "Полный монтаж"
    assert len(plan.clips) == 3
    # In upload order
    assert plan.clips[0].source_path.name == "v1.mp4"
    assert plan.clips[2].source_path.name == "v3.mp4"


def test_plan_with_llm_orders_per_picks():
    sources = [_mock_source(f"/a/v{i}.mp4") for i in range(1, 4)]
    summaries = [SourceSummary(source=s, topic=f"clip {i}") for i, s in enumerate(sources, 1)]
    response = '{"title": "Test", "summary": "S", "ordered_picks": [3, 1]}'
    analyzer = _FakeAnalyzer([response])
    plan = plan_longform_edit(summaries, analyzer=analyzer, target_minutes=5.0)
    assert plan.title == "Test"
    assert len(plan.clips) == 2
    assert plan.clips[0].source_path.name == "v3.mp4"
    assert plan.clips[1].source_path.name == "v1.mp4"
    # v2 was dropped — should be in `dropped`
    assert len(plan.dropped) == 1
    assert plan.dropped[0].source.path.name == "v2.mp4"


def test_plan_falls_back_when_llm_returns_empty_picks():
    sources = [_mock_source(f"/v{i}.mp4") for i in range(1, 3)]
    summaries = [SourceSummary(source=s, topic="x") for s in sources]
    # LLM says "no picks" — we fall back to use everything
    analyzer = _FakeAnalyzer(['{"title": "x", "summary": "", "ordered_picks": []}'])
    plan = plan_longform_edit(summaries, analyzer=analyzer, target_minutes=5.0)
    assert len(plan.clips) == 2  # fallback kept all


def test_plan_empty_summaries_returns_empty_plan():
    plan = plan_longform_edit([], analyzer=None)
    assert plan.clips == []


# ---------------------------------------------------------------------------
# _source_to_full_clip
# ---------------------------------------------------------------------------

def test_source_to_full_clip_spans_first_to_last_kept_clip():
    src = SourceVideo(
        path=Path("/v.mp4"),
        transcript=TranscriptionResult(
            language="ru", language_probability=0.99, duration=60.0,
            segments=[Segment(0, 60, "x", [
                Word(5, 6, "first", 1.0),
                Word(40, 41, "last", 1.0),
                Word(70, 71, "out_of_range", 1.0),  # should be filtered
            ])],
        ),
        edl=EditDecisionList(
            source_path="/v.mp4", source_duration=60.0, frame_rate=25.0,
            removals=[],
            clips=[Clip(2.0, 20.0), Clip(30.0, 50.0)],
        ),
    )
    clip = _source_to_full_clip(src)
    assert clip.source_start == 2.0
    assert clip.source_end == 50.0
    # Words: 5 and 40 fall in [2..50], 70 doesn't
    word_texts = [w.text for w in clip.words]
    assert "first" in word_texts
    assert "last" in word_texts
    assert "out_of_range" not in word_texts
