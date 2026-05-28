"""Tests for SRT export."""

from __future__ import annotations

from app.editor import Clip
from app.srt import (
    SrtEntry,
    build_entries,
    format_srt_time,
    remap_entries_to_edited,
    render_srt,
    split_segment_into_entries,
)
from app.transcriber import Segment, Word


def w(start: float, end: float, text: str) -> Word:
    return Word(start=start, end=end, text=text, confidence=1.0)


def seg(start: float, end: float, text: str, words=None) -> Segment:
    return Segment(start=start, end=end, text=text, words=words or [])


# ---------------------------------------------------------------------------
# format_srt_time
# ---------------------------------------------------------------------------

def test_format_srt_time_zero():
    assert format_srt_time(0.0) == "00:00:00,000"


def test_format_srt_time_basic():
    assert format_srt_time(3.5) == "00:00:03,500"


def test_format_srt_time_hour_boundary():
    # 1h 2m 3s 456ms
    t = 3600 + 2 * 60 + 3 + 0.456
    assert format_srt_time(t) == "01:02:03,456"


def test_format_srt_time_negative_clamps_to_zero():
    assert format_srt_time(-1.0) == "00:00:00,000"


def test_format_srt_time_rounds_ms():
    # 1.2349 -> 1235ms
    assert format_srt_time(1.2349) == "00:00:01,235"


# ---------------------------------------------------------------------------
# split_segment_into_entries
# ---------------------------------------------------------------------------

def test_split_short_segment_emits_one_entry():
    s = seg(0.0, 2.0, "Привет мир", words=[w(0.0, 1.0, "Привет"), w(1.0, 2.0, "мир")])
    entries = split_segment_into_entries(s, starting_index=1)
    assert len(entries) == 1
    assert entries[0].index == 1
    assert entries[0].start == 0.0
    assert entries[0].end == 2.0


def test_split_long_segment_breaks_by_duration():
    # 12-second segment, 6 short words evenly spaced 2s apart
    words = [w(i * 2.0, i * 2.0 + 1.0, f"слово{i}") for i in range(6)]
    s = seg(0.0, 12.0, " ".join(x.text for x in words), words=words)
    entries = split_segment_into_entries(s, starting_index=10, max_duration=5.0)
    # 12s segment, 5s max → must split into at least 2
    assert len(entries) >= 2
    # No entry overshoots the duration cap by more than one-word slack
    for e in entries:
        assert e.end - e.start <= 5.5
    # Indices are consecutive starting from 10
    assert [e.index for e in entries] == list(range(10, 10 + len(entries)))


def test_split_long_segment_breaks_by_chars():
    # 14 short-time words, but very long text → must split by chars
    words = [w(0.05 * i, 0.05 * (i + 1), "wordwordword") for i in range(14)]
    s = seg(0.0, 0.7, " ".join(x.text for x in words), words=words)
    entries = split_segment_into_entries(s, starting_index=1, max_chars=40)
    assert len(entries) >= 2


# ---------------------------------------------------------------------------
# build_entries
# ---------------------------------------------------------------------------

def test_build_entries_assigns_consecutive_indices():
    s1 = seg(0.0, 2.0, "первое", words=[w(0.0, 2.0, "первое")])
    s2 = seg(2.5, 4.5, "второе", words=[w(2.5, 4.5, "второе")])
    entries = build_entries([s1, s2])
    assert [e.index for e in entries] == [1, 2]


# ---------------------------------------------------------------------------
# remap_entries_to_edited
# ---------------------------------------------------------------------------

def test_remap_entries_fully_inside_clip_shifts_correctly():
    # Source: 3 clips, each 2s, separated by 1s cuts.
    clips = [
        Clip(0.0, 2.0),   # edited offset 0
        Clip(3.0, 5.0),   # edited offset 2.0
        Clip(6.0, 8.0),   # edited offset 4.0
    ]
    entries = [
        SrtEntry(1, 0.5, 1.5, "первый"),   # in clip 0
        SrtEntry(2, 3.5, 4.5, "второй"),   # in clip 1
        SrtEntry(3, 6.5, 7.5, "третий"),   # in clip 2
    ]
    out = remap_entries_to_edited(entries, clips)
    assert len(out) == 3
    # entry 1: 0.5-1.5 in clip 0 → 0.5-1.5
    assert out[0].start == 0.5 and out[0].end == 1.5
    # entry 2: 3.5-4.5 in clip 1 (offset 2.0) → 2.5-3.5
    assert out[1].start == 2.5 and out[1].end == 3.5
    # entry 3: 6.5-7.5 in clip 2 (offset 4.0) → 4.5-5.5
    assert out[2].start == 4.5 and out[2].end == 5.5
    # indices are renumbered 1..3
    assert [e.index for e in out] == [1, 2, 3]


def test_remap_drops_entries_inside_a_cut():
    clips = [Clip(0.0, 2.0), Clip(5.0, 7.0)]
    # Entry sits entirely in 2.0-5.0 (the removed region)
    entries = [SrtEntry(1, 3.0, 4.0, "пропавший")]
    assert remap_entries_to_edited(entries, clips) == []


def test_remap_splits_entry_across_a_cut():
    # Entry 0.5-6.0 spans cut 2.0-5.0 in two clips.
    clips = [Clip(0.0, 2.0), Clip(5.0, 7.0)]
    entries = [SrtEntry(1, 0.5, 6.0, "очень длинный")]
    out = remap_entries_to_edited(entries, clips)
    assert len(out) == 2
    # First piece: 0.5-2.0 in clip 0 → 0.5-2.0
    assert out[0].start == 0.5 and out[0].end == 2.0
    # Second piece: 5.0-6.0 in clip 1 (offset 2.0) → 2.0-3.0
    assert out[1].start == 2.0 and out[1].end == 3.0


# ---------------------------------------------------------------------------
# render_srt
# ---------------------------------------------------------------------------

def test_render_srt_format_basic():
    entries = [
        SrtEntry(1, 0.0, 2.5, "Привет"),
        SrtEntry(2, 3.0, 5.5, "мир"),
    ]
    text = render_srt(entries)
    # Has CRLF line endings, blank-line separators, comma-millisecond format
    assert "00:00:00,000 --> 00:00:02,500" in text
    assert "00:00:03,000 --> 00:00:05,500" in text
    assert "1\r\n" in text
    assert "2\r\n" in text


def test_render_srt_empty():
    assert render_srt([]) == ""
